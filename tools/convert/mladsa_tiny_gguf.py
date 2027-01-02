"""A tiny random GGUF with every feature the mladsa engine reads: a leading dense layer, layers that share an
indexer's selection, sigmoid routing with a bias, a shared expert. `deepseek32` has YaRN; `glm-loop` (--arch) has no
rope scaling and a loop over its middle layers, with a gate per cycle and a window. Widths are the smallest the kernels
take (head widths are the releases').

    python3 tools/convert/mladsa_tiny_gguf.py OUT.gguf [--arch glm-loop] [--experts Q8_0] [--weights F32]
                                              [--ggml-lib libggml-base.so]

A quantized type other than F32 and Q8_0 needs --ggml-lib, which packs it with ggml_quantize_chunk. --experts and
--weights also take `mixed`: the types of the GLM-5.4 IQ2_M file.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gguf_writer import TYPE_IDS, GGUFWriter  # noqa: E402
from tokenizer import bytes_to_unicode  # noqa: E402

E, HEADS, Q_LORA, KV_LORA, NOPE, ROPE, V = 512, 16, 96, 512, 128, 64, 128
IDX_HEADS, IDX_DIM = 8, 128
FF, N_EXPERT, TOP_K, FF_EXP, TOPK_IDX, VOCAB = 256, 32, 4, 256, 12, 1024
FULL = [True, True, False, False, True, False]
LEAD = 2
LOOP_FULL = [True, True, True, False, False, False, True, False, False, False]
LOOP_START, LOOP_END, WINDOW = 4, 8, 16
# the GLM-5.4 IQ2_M file's types: (gate and up, down) by MoE layer, and the other matrices by name
MIXED_EXPERTS = (("IQ2_S", "IQ3_S"), ("IQ3_S", "IQ3_S"), ("IQ3_XXS", "IQ3_S"), ("IQ1_M", "IQ1_M"),
                 ("IQ2_XXS", "IQ3_XXS"), ("IQ2_XXS", "IQ2_S"), ("IQ1_M", "IQ2_XXS"), ("IQ1_M", "IQ2_S"),
                 ("IQ2_S", "IQ3_XXS"))
MIXED_WEIGHTS = {"token_embd": "Q4_K", "output": "Q8_0", "attn_k_b": "Q8_0", "indexer.attn_k": "Q8_0",
                 "indexer.attn_q_b": "Q8_0", "indexer.proj": "F32", "loop_gate_0": "BF16", "loop_gate_1": "BF16"}
BIAS_STD = 0.05                      # of the router's selection bias; 0 and another TOPK_IDX make a parity control
SPECIALS = ("<_start>", "<_end>", "<_pad>", "<_user>", "<_bot>", "<_system>", "<_sep>", "<_observation>",
            "<think>", "</think>", "<tool_call>", "</tool_call>")
# the names GLM-5.4's adapter looks up, at the same ids
LOOP_SPECIALS = ("<sop>", "<|endoftext|>", "[MASK]", "<|user|>", "<|assistant|>", "<|system|>", "<eop>",
                 "<|observation|>", "<think>", "</think>", "<tool_call>", "</tool_call>")
BLOCKS = {"Q8_0": (32, 34), "Q4_K": (256, 144), "Q6_K": (256, 210), "IQ1_M": (256, 56), "IQ2_XXS": (256, 66),
          "IQ2_XS": (256, 74), "IQ2_S": (256, 82), "IQ3_XXS": (256, 98), "IQ3_S": (256, 110)}


class Quantizer:
    def __init__(self, lib):
        self.g = None
        if lib:
            self.g = ctypes.CDLL(lib)
            self.g.ggml_quantize_chunk.restype = ctypes.c_size_t
            self.g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                                   ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]

    def pack(self, x: np.ndarray, type_name: str) -> bytes:
        """`x` (rows, n) float32 in `type_name`'s blocks."""
        if type_name == "F32":
            return x.tobytes()
        if type_name == "BF16":
            return (x.view(np.uint32) >> 16).astype("<u2").tobytes()
        rows, n = x.shape
        if type_name == "Q8_0" and self.g is None:
            b = x.reshape(-1, 32)
            scale = np.abs(b).max(axis=1) / 127.0
            scale[scale == 0] = 1.0
            q = np.clip(np.rint(b / scale[:, None]), -127, 127).astype(np.int8)
            out = np.empty((len(b), 34), np.uint8)
            out[:, :2] = scale.astype("<f2").view(np.uint8).reshape(-1, 2)
            out[:, 2:] = q.view(np.uint8)
            return out.tobytes()
        if self.g is None:
            raise SystemExit(f"{type_name} needs --ggml-lib")
        vals, size = BLOCKS[type_name]
        out = np.empty((rows, n // vals * size), np.uint8)
        weights = np.ones(n, np.float32)
        self.g.ggml_quantize_init(TYPE_IDS[type_name])
        self.g.ggml_quantize_chunk(TYPE_IDS[type_name], x.ctypes.data, out.ctypes.data, 0, rows, n, weights.ctypes.data)
        return out.tobytes()


def build(out, weights="F32", experts="Q8_0", ggml_lib=None, seed=7, template=None, arch="deepseek32",
          penalty_repeat=None, expert_outputs=True) -> Path:
    rng = np.random.default_rng(seed)
    quant = Quantizer(ggml_lib)
    g = GGUFWriter()
    loop = arch == "glm-loop"
    full = LOOP_FULL if loop else FULL
    n_layers, P = len(full), arch + "."
    q_lora = 256 if loop else Q_LORA          # Q6_K takes rows in blocks of 256
    nope, v_dim = (192, 256) if loop else (NOPE, V)          # GLM-5.4's query and value widths per head

    def matrix(name, n_in, n_out, type_name=None, scale=None, n_stack=None):
        if type_name is None:
            type_name = weights
            if weights == "mixed":
                short = name.split(".", 2)[2] if name.startswith("blk.") else name
                type_name = MIXED_WEIGHTS.get(short.removesuffix(".weight"), "Q6_K")
        shape = [n_in, n_out] if n_stack is None else [n_in, n_out, n_stack]
        rows = math.prod(shape[1:])
        x = (rng.standard_normal((rows, n_in)) * (scale or n_in ** -0.5)).astype(np.float32)
        g.add_raw(name, shape, type_name, quant.pack(x, type_name))

    def vector(name, n, mean=1.0, std=0.2):
        g.add_f32(name, (mean + std * rng.standard_normal(n)).astype(np.float32))

    g.add("general.architecture", arch)
    g.add("general.name", "Tiny MLA-DSA")
    g.add("general.license", "mit")
    if penalty_repeat is not None:   # the model's own sampling default, as a release states it
        g.add("general.sampling.penalty_repeat", penalty_repeat, "f32")
    for key, value in (("block_count", n_layers), ("context_length", 4096), ("embedding_length", E),
                       ("feed_forward_length", FF), ("attention.head_count", HEADS), ("attention.head_count_kv", 1),
                       ("expert_count", N_EXPERT), ("expert_used_count", TOP_K), ("expert_shared_count", 1),
                       ("expert_feed_forward_length", FF_EXP), ("expert_gating_func", 2),
                       ("leading_dense_block_count", LEAD), ("vocab_size", VOCAB),
                       ("attention.q_lora_rank", q_lora), ("attention.kv_lora_rank", KV_LORA),
                       ("attention.key_length", KV_LORA + ROPE), ("attention.value_length", KV_LORA),
                       ("attention.key_length_mla", nope + ROPE), ("attention.value_length_mla", v_dim),
                       ("rope.dimension_count", ROPE),
                       ("attention.indexer.head_count", IDX_HEADS),
                       ("attention.indexer.key_length", IDX_DIM), ("attention.indexer.top_k", TOPK_IDX)):
        g.add(P + key, value, "u32")
    for key, value in (("attention.layer_norm_rms_epsilon", 1e-5), ("expert_weights_scale", 2.5),
                       ("attention.layer_norm_epsilon", 1e-6)):
        g.add(P + key, value, "f32")
    if loop:          # as GLM-5.4's file has them: no nextn_predict_layers, and MRope sections that nothing reads
        g.add(P + "rope.dimension_sections", [8, 12, 12, 0])
        for key in ("expert_group_count", "expert_group_used_count"):
            g.add(P + key, 1, "u32")
        g.add(P + "rope.freq_base", 8000000.0, "f32")
        for key, value in (("loop.start", LOOP_START), ("loop.end", LOOP_END), ("loop.count", 2),
                           ("attention.sliding_window", WINDOW)):
            g.add(P + key, value, "u32")
    else:
        g.add(P + "nextn_predict_layers", 0, "u32")
        for key, value in (("rope.freq_base", 100000.0), ("rope.scaling.factor", 32.0),
                           ("rope.scaling.yarn_beta_fast", 32.0), ("rope.scaling.yarn_beta_slow", 1.0),
                           ("rope.scaling.yarn_log_multiplier", 0.1)):
            g.add(P + key, value, "f32")
        g.add(P + "rope.scaling.original_context_length", 32768, "u32")
        g.add(P + "rope.scaling.type", "yarn")
    g.add(P + "expert_weights_norm", True)
    g.add(P + "attention.indexer.types", full)

    byte_chars = bytes_to_unicode()
    specials = LOOP_SPECIALS if loop else SPECIALS
    tokens = [byte_chars[b] for b in range(256)] + list(specials)
    types = [1] * 256 + [3] * len(specials)
    tokens += [f"<unused{i}>" for i in range(VOCAB - len(tokens))]
    types += [5] * (VOCAB - len(types))
    g.add("tokenizer.ggml.model", "gpt2")
    g.add("tokenizer.ggml.pre", "glm4" if loop else "llama-bpe")
    g.add("tokenizer.ggml.tokens", tokens)
    g.add("tokenizer.ggml.token_type", types)
    g.add("tokenizer.ggml.merges", ["a b"])
    g.add("tokenizer.ggml.bos_token_id", 256, "u32")
    g.add("tokenizer.ggml.eos_token_id", 257, "u32")
    g.add("tokenizer.ggml.add_bos_token", False)
    if template:
        g.add("tokenizer.chat_template", Path(template).read_text(encoding="utf-8"))

    matrix("token_embd.weight", E, VOCAB, scale=1.0)
    matrix("output.weight", E, VOCAB)
    vector("output_norm.weight", E)
    if loop:
        for c in range(2):
            matrix(f"loop_gate_{c}.weight", E, 1, type_name="BF16" if weights == "mixed" else "F32", scale=0.3)
            vector(f"loop_gate_{c}.bias", 1, mean=0.0, std=1.0)
    for l in range(n_layers):
        b = f"blk.{l}."
        for name, n in (("attn_norm", E), ("attn_q_a_norm", q_lora), ("attn_kv_a_norm", KV_LORA), ("ffn_norm", E)):
            vector(b + name + ".weight", n)
        matrix(b + "attn_q_a.weight", E, q_lora)
        matrix(b + "attn_q_b.weight", q_lora, HEADS * (nope + ROPE))
        matrix(b + "attn_kv_a_mqa.weight", E, KV_LORA + ROPE)
        matrix(b + "attn_k_b.weight", nope, KV_LORA, n_stack=HEADS)
        matrix(b + "attn_v_b.weight", KV_LORA, v_dim, n_stack=HEADS)
        matrix(b + "attn_output.weight", HEADS * v_dim, E)
        if full[l]:
            vector(b + "indexer.k_norm.weight", IDX_DIM)
            vector(b + "indexer.k_norm.bias", IDX_DIM, mean=0.0)
            matrix(b + "indexer.proj.weight", E, IDX_HEADS)
            matrix(b + "indexer.attn_k.weight", E, IDX_DIM)
            matrix(b + "indexer.attn_q_b.weight", q_lora, IDX_HEADS * IDX_DIM)
        if l < LEAD:
            matrix(b + "ffn_gate.weight", E, FF)
            matrix(b + "ffn_up.weight", E, FF)
            matrix(b + "ffn_down.weight", FF, E)
        else:
            matrix(b + "ffn_gate_inp.weight", E, N_EXPERT, type_name="F32")
            vector(b + "exp_probs_b.bias", N_EXPERT, mean=0.0, std=BIAS_STD)
            matrix(b + "ffn_gate_shexp.weight", E, FF_EXP)
            matrix(b + "ffn_up_shexp.weight", E, FF_EXP)
            matrix(b + "ffn_down_shexp.weight", FF_EXP, E)
            gu, down = MIXED_EXPERTS[(l - LEAD) % len(MIXED_EXPERTS)] if experts == "mixed" else (experts, experts)
            matrix(b + "ffn_gate_exps.weight", E, FF_EXP, type_name=gu, n_stack=N_EXPERT)
            matrix(b + "ffn_up_exps.weight", E, FF_EXP, type_name=gu, n_stack=N_EXPERT)
            # zero outputs take the experts' activation rounding out of a comparison of two paths
            matrix(b + "ffn_down_exps.weight", FF_EXP, E, type_name=down, n_stack=N_EXPERT,
                   scale=None if expert_outputs else 1e-30)
    return Path(g.write(Path(out)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--arch", default="deepseek32", choices=["deepseek32", "glm-loop"])
    ap.add_argument("--weights", default="F32", choices=["F32", "Q8_0", "Q6_K", "mixed"])
    ap.add_argument("--experts", default="Q8_0", choices=list(BLOCKS) + ["mixed"])
    ap.add_argument("--ggml-lib")
    ap.add_argument("--template")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(build(a.out, a.weights, a.experts, a.ggml_lib, a.seed, a.template, a.arch))


if __name__ == "__main__":
    main()
