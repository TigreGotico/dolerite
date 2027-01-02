# Step 5 Preview
<!-- agent-hint
covers: how to pack and run Step 5 Preview
source: src/models/gqamoe
generated: no
verify: python3 tools/check_docs.py docs/models/step-5-preview.md
see: xing41.md
-->

Step 5 Preview is a text model with a sparse indexer that Dolerite runs from a pack made from a GGUF. This page gives
the commands, the layers and the limits.

```sh
python3 tools/convert/convert.py --gguf Step-5-Preview-IQ2_XXS-GU-Q2_K-Down-00001-of-00008.gguf --out Step-5-Preview-Q2_a.basalt
bin/basalt serve Step-5-Preview-Q2_a.basalt --max-context 32768
```

Architecture id `gqamoe`, file architecture `step35`. It is [Step 3.7 Flash](step-3-7-flash.md)'s model at another size,
with a sparse indexer in its full layers. What it supports next to the others: [models](index.md).

## Which file to choose

<!-- files:begin -->
**Short answer:** Take the `IQ2_XXS-GU-Q2_K-Down` GGUF, the only file that we ran. With 96 GB of RAM it wrote 11 tokens/s.

| File | Experts (bits per weight) | Size | Write, tokens/s | Read, tokens/s | Use it when |
| --- | --- | --- | --- | --- | --- |
| [IQ2_XXS-GU-Q2_K-Down GGUF](https://huggingface.co/smalinin/Step-5-Preview-GGUF) | IQ2_XXS (2.06) / Q2_K down | 182.5 GB | 11 | 223 | You convert it yourself. We ran it. |
| Other GGUF types | gate and up: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0, MXFP4, NVFP4, MXFP8; down: these, IQ4_NL and Q5_1 | not recorded | not measured | not measured | The engine has expert kernels for these types, but not for every pair of them. This table has no measurement for the others. |

Measured by us on an RTX 5090 with 96 GB of RAM, in Dolerite (or in Basalt, which it is forked from) unless the cell names another engine. Write and read speeds are for one request.
<!-- files:end -->

**In simple words.** This file uses 2 bits for most of the experts, so the big model fits a smaller machine. It is like a photo with very few colours: as a general rule the picture is there and small details can be wrong, but we did not test that for this model. It is slow on one card. We have not measured its quality.

What the file types and bits mean: [choosing a file](../choosing-a-file.md).

## Layers

92 layers, hidden 4,096, heads of 192 values. Each layer is `x + attention(rms_norm(x))` then `x + ffn(rms_norm(x))`.

- Every fourth layer (3, 7, ... 91; 23 layers) attends to earlier positions: 64 query heads over 4 KV heads, rotary
  encoding on the first 64 values of each head (base 1e7, the file's llama3 factors), and the sparse indexer below.
- The other layers attend to the last 512 positions: 64 query heads over 4 KV heads, rotary encoding on all of each
  head.
- Queries and keys have an RMS norm per head. A sigmoid gate per head scales the attention output.
- The first 3 layers and the last one (91) have a dense SwiGLU MLP (13,824 wide). Layers 3 to 90 have 352 experts
  (1,536 wide), a sigmoid router with a correction bias that takes 8, normalized weights scaled by 3.0, and one shared
  expert (1,536 wide).
- Every layer clamps the SwiGLU gate and up values at 7.

## The sparse indexer

A full layer does not attend to every earlier position. For each query it picks blocks of 8 positions and attends to
those only. The indexer is a small model of its own in each full layer. Its input is the layer's attention input.

- Projections (BF16 weights, BF16 results): a query of 16 heads of 256 values, one key of 256 values, one weighting
  vector `z` of 256 values, and one weight for each of the 16 heads (the F32 `proj` weights, read as BF16).
- Each query head has an RMS norm with weight `1 + w`. The key has a layer norm with a weight and a bias. Both rotate
  their first 32 values (base 1e7). The query is rounded to E4M3.
- A block that has all its 8 positions gets one summary: for each of the 256 values, the mean of the 8 keys weighted by
  `exp(z - max z)`, the maximum over the whole block. The summary is E4M3.
- The 16 indexer heads divide among the 4 KV heads, 4 each. A block's score for KV head `g` is the sum over `g`'s 4
  indexer heads of `max(0, query . summary)` times the head's weight times 0.5.
- KV head `g` takes the 512 blocks before the query's own with the highest scores (a tie takes the lower block), then
  the positions of its own block up to its own. Its 16 query heads attend to these positions only, with the usual
  scale `1 / sqrt(192)`.

A query with no more than 512 blocks before it takes every block. So a prompt of up to 4,104 tokens gives the same
result as attention over every position.

The GGUF has no metadata keys for these numbers. The converter writes StepFun's values (`indexer.*` in the pack's
geometry).

`attn_ssmax_s` is in the file, one value for each query head of a full layer. In the released file it is 0.0849576
everywhere. StepFun's released inference code does not read it, and the engine does not read it.

## Pack

This fork publishes no pack. The first command above converts a GGUF, split or whole. The converter keeps the file's tensors as they are and leaves out the next-n drafter layers. The file is about 183 GB.

## Running

- One card and one conversation slot.
- The routed experts live in the expert tier. Experts that do not fit in the card and the RAM are read from the pack on
  the SSD.
- The dense layers, the caches, the indexer's block summaries and the window scratch stay on the card. A full layer's
  summaries take 64 bytes for each token of context.
- The KV caches are FP16. The 23 full layers keep the whole context: about 69 KiB for each token, so 6.6 GiB at
  100,000 tokens. Set `--max-context` to what the card holds.
- A window is at most 8 tokens. A prompt is read a layer at a time over spans of up to 8,192 tokens.
- The session keeps no checkpoints. A request that goes back further than 512 positions reads its prompt from the
  start.
- No drafter: the file's 3 next-n layers are not used.

## Chat

The server renders the pack's chat template. The turn and tool call forms are those of
[Step 3.7 Flash](step-3-7-flash.md#chat).

## Known differences

- A clamped routed expert computes `silu(min(g, L))`, and StepFun's code computes `min(silu(g), L)`. With `L = 7` they
  differ by less than 0.1 % of a value.
- Upstream llama.cpp has no sparse indexer: past 4,104 tokens its result differs from this engine's.

---
[← Step 3.7 Flash](step-3-7-flash.md) · [Home](../index.md) · [Xing4.1 Flash →](xing41.md)
