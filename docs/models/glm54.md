# GLM-5.4
<!-- agent-hint
covers: what GLM-5.4 computes and how to pack and run it
source: src/models/mladsa
generated: no
verify: python3 tools/check_docs.py docs/models/glm54.md
see: minimax-m3-1-flash.md
-->

The `mladsa` adapter also runs GLM-5.4 (GGUF architecture `glm-loop`). This page gives the commands, then what the model
computes.

```sh
python3 tools/convert/convert.py --gguf GLM-5.4-IQ2_M-00001-of-00007.gguf --out GLM-5.4-IQ2_M.basalt
bin/basalt serve GLM-5.4-IQ2_M.basalt --max-context 32768
```

The source is `glm-dsa.cpp` of llama.cpp and the metadata of `Xylolabs/GLM-5.4-GGUF` (`IQ2_M`).

## Which file to choose

<!-- files:begin -->
**Short answer:** Take the IQ2_M GGUF, the file that we ran. With 96 GB of RAM it wrote 2 tokens/s. The IQ1_M pack is for one DGX Spark (its maker).

| File | Experts (bits per weight) | Size | Write, tokens/s | Read, tokens/s | Use it when |
| --- | --- | --- | --- | --- | --- |
| [Xylolabs IQ2_M GGUF](https://huggingface.co/Xylolabs/GLM-5.4-GGUF) | IQ1_M (1.75) / IQ2_XXS (2.06) / IQ2_S (2.56) / IQ3_XXS (3.06) / IQ3_S (3.44) | 268.5 GB | 2 | 29 | You convert it yourself. We ran it. Other weights: Q6_K (6.56) / Q8_0 (8.5) / Q4_K (4.5). |
| [GLM-5.4-IQ1_M.basalt](https://huggingface.co/Xylolabs/GLM-5.4-Basalt) | IQ1_M (1.75) / IQ2_XXS (2.06) | 183.8 GB | not measured | not measured | For one DGX Spark (its maker). Untested in Dolerite. |
| Other GGUF types | gate and up: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0, MXFP4, NVFP4, MXFP8; down: these, IQ4_NL and Q5_1 | not recorded | not measured | not measured | The engine has expert kernels for these types, but not for every pair of them. This table has no measurement for the others. |

Measured by us on an RTX 5090 with 96 GB of RAM, in Dolerite (or in Basalt, which it is forked from) unless the cell names another engine. Write and read speeds are for one request.
<!-- files:end -->

**In simple words.** IQ2_M is the larger file that we ran: it keeps more detail and is about 268 GB. The IQ1_M pack is much smaller because it rounds the experts harder, and its maker built it for a different computer. Its maker's page gives its error figures. This is a very large model: IQ2_M runs slowly on one 32 GB card, and we did not run IQ1_M.

What the file types and bits mean: [choosing a file](../choosing-a-file.md).

## Model

| Property | Value |
| --- | --- |
| Layers with weights | 78, width 6,144, 154,880 tokens |
| Attention | MLA, 64 heads, q_lora 2,048, KV latent 512, query and key 192 + 64 rotated, value 256 |
| Rope | frequency base 8,000,000, no scaling, rotation of consecutive dimensions |
| Indexer | 32 heads of 128, top 2,048, on 21 layers: 0, 1, 2 and then each fourth layer (6, 10, ... 74) |
| MLP | layers 0 to 2 dense (12,288); the others 256 experts top 8 of 2,048, sigmoid gate with bias, weights normalized and scaled by 2.5, one shared expert |
| Loop | layers 26 to 53 run two times, with a window of 128 |

A layer without an indexer uses the selection of the last layer that has one. The indexer rotates the first 64
dimensions of its query and key in consecutive pairs. The Xing4.1 Flash indexer rotates dimension `i` with `i + 32`.

## Loop

The pass visits 106 layers: layers 0 to 25, then layers 26 to 53 (cycle 1), then layers 26 to 53 again (cycle 2),
then layers 54 to 77. Cycle 2 uses the weights of cycle 1. The positions and the rope are the same in both cycles.

**Gate.** Before each cycle, the model keeps the input `x` of the cycle. It computes one number per token:
`b = sigmoid(w · rms_norm(x) + c)`. The RMS norm has no weight and an epsilon of the FP32 machine epsilon. Each cycle
has its own `w` and `c` (`loop_gate_0`, `loop_gate_1`). After the last layer of the cycle, the hidden state is
`x + b (y - x)`, where `y` is the output of that layer.

**Caches.** Each of the 78 layers has a cache of its KV latent and rotated key dimensions. Cycle 2 has 28 caches more.
Cycle 2 writes only those. The 21 indexer key caches are written by the first visit of a layer only.

**Selection.** Cycle 2 does not run the indexer. Each layer of cycle 2 uses the selection that the same layer used
in cycle 1. Layers 26 and 54 have an indexer, thus no layer takes a selection from the other side of a cycle.

**Attention in cycle 2.** The query of a token attends two sets of cells in one softmax:

1. the selected cells of the cache that cycle 1 wrote for this layer;
2. the last 128 cells of the cache of cycle 2 for this layer, up to and with the token's own position.

A position that is in both sets counts two times, with different keys and values. The value of a cell is its latent.

## Pack

The first command above makes a pack from the GGUF. Give the first shard. The converter reads the others.

The converter keeps the type of each tensor, so the pack has the size of the GGUF. The `IQ2_M` file is 268 GB. Its
types are:

| Part | Types |
| --- | --- |
| Experts, gate and up | IQ1_M, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, one type per layer |
| Experts, down | IQ1_M, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S |
| Attention, dense MLP, shared expert | Q6_K |
| `attn_k_b`, the indexer's query and key matrices, `output` | Q8_0 |
| `token_embd` | Q4_K |
| Loop gates | BF16 weight, F32 bias |

## Run

```json
{
  "version": 2,
  "models": [{ "model": "GLM-5.4-IQ2_M.basalt", "alias": "glm", "gpu": 0, "max-context": 32768 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The experts do not fit the card and the RAM of a desktop computer. The card holds as many experts as fit, the RAM holds
the next ones, and the other experts stay in the pack file. The engine reads them from the file when a token needs them.
Put the pack on an SSD.

The caches of the full context are allocated at start: 106 latent caches and 21 indexer key caches, 129 KiB per token.
The default context is 32,768 tokens (4 GiB).

The limits are those of [Xing4.1 Flash](xing41.md#limits). The prompt path is necessary: the card multiplies the Q6_K
per-head matrices (`attn_v_b`) with the same products. Its attention is on the tensor cores in FP16
([precision](../precision/xing41.md)); GLM-5.4 has a loop, so its spans are 4,096 tokens.

## Parity

`tools/convert/mladsa_tiny_gguf.py --arch glm-loop` makes a small random model with the loop: 10 layers, width 512,
the query and value widths of GLM-5.4, a loop of layers 4 to 7, a window of 16, 32 experts. The engine was compared
with llama.cpp (CPU, fp32 caches) on it. The differences of layer outputs are relative, for 100 tokens.

| Compared | Result |
| --- | --- |
| F32 matrices, expert outputs zero: the output of each of the 14 layer visits, windows and prompt path | at most 4e-4 |
| The same file: log-probabilities of the top 8, mean and largest difference | 1.5e-4, 7e-4 |
| 700 tokens, expert outputs zero, the indexer selects every cell, windows and prompt path | mean 9e-5, largest 7e-4 |
| Control: llama.cpp with a window that holds the whole context | mean 0.042, largest 0.42 |
| The first MoE layer with IQ1_M, IQ2_XXS, IQ2_S, IQ3_XXS or IQ3_S experts, on the card and in RAM | 1e-2 |
| The tensor types of the `IQ2_M` file, each layer against llama.cpp on the same weights in F32 | median 1e-2 at layer 0 for both; at each layer the median of the engine is at most that of llama.cpp |

The prompt path rows were taken with an FP32 attention in both paths. The [precision page](../precision/xing41.md) gives
the effect of the FP16 attention.

The activations are rounded differently in the quantized products, and the difference grows with the layers of a
random model. A token also takes another selected cell or expert where two scores are almost equal. With the
experts of the released file's types, the final log-probabilities of such a model do not agree, in the engine or in llama.cpp.
The quality on real weights is not measured.

The `mladsa_parity` test compares the loop's kernels with a CPU reference.

---
[← Flint 1.1 precision](../precision/flint.md) · [Home](../index.md) · [Ling 3.3 Flash →](ling-3-3-flash.md)
