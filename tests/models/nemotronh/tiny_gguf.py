"""A tiny runnable nemotron_h_moe GGUF with finite random weights: Mamba-2, attention, latent MoE with a shared expert
and a dense MLP layer. The output head is BF16, whose product is in another kernel module than the Q8_0 ones.

    python3 tiny_gguf.py OUT.gguf [--experts-n 96]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from gguf_writer import GGUFWriter  # noqa: E402

E, W, FF, FFE, USED, HD, NH, NKV = 512, 256, 768, 256, 3, 128, 4, 2
CONV, STATE, GROUPS, INNER, RANK = 4, 32, 8, 1024, 8
KINDS = "ME*E-M*E"
V = 512
P = "nemotron_h_moe."


def pack(x: np.ndarray, type_name: str) -> bytes:
    """`x` float32 in F32, BF16 or Q8_0 blocks."""
    if type_name == "F32":
        return x.tobytes()
    if type_name == "BF16":
        return (x.reshape(-1).view(np.uint32) >> 16).astype("<u2").tobytes()
    b = x.reshape(-1, 32)
    scale = np.abs(b).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    out = np.empty((len(b), 34), np.uint8)
    out[:, :2] = scale.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = np.clip(np.rint(b / scale[:, None]), -127, 127).astype(np.int8).view(np.uint8)
    return out.tobytes()


def byte_vocab(g) -> None:
    """A byte-level BPE vocabulary of V tokens."""
    keep = [b for b in range(256) if chr(b).isprintable() and b not in (32, 127, 160, 173)]
    units = {b: chr(b) for b in keep}
    for n, b in enumerate(b for b in range(256) if b not in units):
        units[b] = chr(256 + n)
    special = ["<|bos|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    tokens = [units[b] for b in range(256)] + special
    tokens += [f"<t{i}>" for i in range(V - len(tokens))]
    g.add("tokenizer.ggml.model", "gpt2")
    g.add("tokenizer.ggml.pre", "deepseek-v3")
    g.add("tokenizer.ggml.tokens", tokens)
    g.add("tokenizer.ggml.token_type", [3 if t in special else 1 for t in tokens])
    g.add("tokenizer.ggml.merges", [f"{units[97]} {units[98]}"])
    g.add("tokenizer.ggml.bos_token_id", 256, "u32")
    g.add("tokenizer.ggml.eos_token_id", 258, "u32")
    g.add("tokenizer.ggml.add_bos_token", False)
    g.add("tokenizer.chat_template", "{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}")


def build(out, experts_n: int = 96, seed: int = 13, heads: int = NH, attn_gain: float = 1.0) -> None:
    NE = experts_n
    rng = np.random.default_rng(seed)
    g = GGUFWriter()

    def put(name, arr, t="F32"):
        arr = np.asarray(arr, dtype=np.float32)
        g.add_raw(name, list(reversed(arr.shape)), t, pack(arr, t))

    def mat(name, out, inp, std=None, t="Q8_0"):
        put(name, rng.standard_normal((out, inp)) * (std or inp ** -0.5), t)

    def norm(name, n):
        put(name, 1.0 + 0.1 * rng.standard_normal(n))

    g.add("general.architecture", "nemotron_h_moe")
    g.add("general.name", "Tiny Nemotron")
    g.add("general.license", "apache-2.0")
    for k, v in (("block_count", len(KINDS)), ("context_length", 4096), ("embedding_length", E),
                 ("attention.head_count", heads), ("attention.key_length", HD), ("attention.value_length", HD),
                 ("ssm.conv_kernel", CONV), ("ssm.state_size", STATE), ("ssm.group_count", GROUPS), ("ssm.inner_size", INNER),
                 ("ssm.time_step_rank", RANK), ("expert_count", NE), ("expert_used_count", USED), ("expert_shared_count", 1),
                 ("expert_feed_forward_length", FFE), ("expert_shared_feed_forward_length", FF), ("moe_latent_size", W), ("vocab_size", V)):
        g.add(P + k, v, "u32")
    g.add(P + "feed_forward_length", [FF if k in "E-" else 0 for k in KINDS])
    g.add(P + "attention.head_count_kv", [NKV if k == "*" else 0 for k in KINDS])
    g.add(P + "attention.layer_norm_rms_epsilon", 1e-5, "f32")
    g.add(P + "expert_weights_scale", 3.0, "f32")
    g.add(P + "expert_weights_norm", True)
    byte_vocab(g)

    put("token_embd.weight", rng.standard_normal((V, E)))
    mat("output.weight", V, E, t="BF16")
    norm("output_norm.weight", E)
    for l, k in enumerate(KINDS):
        b = f"blk.{l}."
        norm(b + "attn_norm.weight", E)
        if k == "M":
            mat(b + "ssm_in.weight", 2 * INNER + 2 * GROUPS * STATE + RANK, E)
            put(b + "ssm_conv1d.weight", 0.3 * rng.standard_normal((INNER + 2 * GROUPS * STATE, CONV)))
            put(b + "ssm_conv1d.bias", 0.1 * rng.standard_normal(INNER + 2 * GROUPS * STATE))
            put(b + "ssm_dt.bias", -3.0 + 0.1 * rng.standard_normal(RANK))
            put(b + "ssm_a", -(0.5 + rng.random(RANK)))
            put(b + "ssm_d", 1.0 + 0.1 * rng.standard_normal(RANK))
            put(b + "ssm_norm.weight", 1.0 + 0.1 * rng.standard_normal((GROUPS, INNER // GROUPS)))
            mat(b + "ssm_out.weight", E, INNER)
        elif k == "*":
            mat(b + "attn_q.weight", heads * HD, E, std=attn_gain * E ** -0.5, t="Q8_0")
            mat(b + "attn_k.weight", NKV * HD, E, std=attn_gain * E ** -0.5)
            mat(b + "attn_v.weight", NKV * HD, E)
            mat(b + "attn_output.weight", E, heads * HD)
        elif k == "-":
            mat(b + "ffn_up.weight", FF, E)
            mat(b + "ffn_down.weight", E, FF)
        else:
            mat(b + "ffn_gate_inp.weight", NE, E, std=4.0 / np.sqrt(E), t="F32")
            put(b + "exp_probs_b.bias", 0.2 * rng.standard_normal(NE))
            mat(b + "ffn_latent_down.weight", W, E)
            mat(b + "ffn_latent_up.weight", E, W)
            mat(b + "ffn_up_shexp.weight", FF, E)
            mat(b + "ffn_down_shexp.weight", E, FF)
            put(b + "ffn_up_exps.weight", rng.standard_normal((NE, FFE, W)) / np.sqrt(W), "Q8_0")
            put(b + "ffn_down_exps.weight", rng.standard_normal((NE, W, FFE)) / np.sqrt(FFE), "Q8_0")
    g.write(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--experts-n", type=int, default=96)
    a = ap.parse_args()
    build(a.out, a.experts_n)
