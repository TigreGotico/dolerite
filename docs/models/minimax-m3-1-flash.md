# MiniMax M3.1 Flash
<!-- agent-hint
covers: how to pack and run MiniMax M3.1 Flash
source: src/models/gqamoe
generated: no
verify: python3 tools/check_docs.py docs/models/minimax-m3-1-flash.md
see: nemotron-3.md
-->

MiniMax M3.1 Flash is a text model with block sparse attention that Dolerite runs from a pack made from a GGUF. This
page gives the commands, the layers and the limits.

```sh
python3 tools/convert/convert.py --gguf MiniMax-M3.1-Flash-UD-IQ3_XXS-00001-of-00005.gguf --out MiniMax-M3.1-Flash-UD-IQ3_XXS.basalt
bin/basalt serve MiniMax-M3.1-Flash-UD-IQ3_XXS.basalt --max-context 32768
```

Architecture id `gqamoe`, file architecture `minimax-m3`. What it supports next to the others: [models](index.md).
Text only: the vision encoder is not ported.

## Which file to choose

<!-- files:begin -->
**Short answer:** Take UD-IQ3_XXS, the only file that we ran.

| File | Experts (bits per weight) | Size | Write, tokens/s | Read, tokens/s | Use it when |
| --- | --- | --- | --- | --- | --- |
| [Unsloth UD-IQ3_XXS GGUF](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) | IQ3_XXS (3.06) | 160.0 GB | 8 | 193 | You convert it yourself. We ran it; writing is slow. |
| Other GGUF types | gate and up: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0, MXFP4, NVFP4, MXFP8; down: these, IQ4_NL and Q5_1 | not recorded | not measured | not measured | The engine has expert kernels for these types, but not for every pair of them. This table has no measurement for the others. |

Measured by us on an RTX 5090 with 96 GB of RAM, in Dolerite (or in Basalt, which it is forked from) unless the cell names another engine. Write and read speeds are for one request.
<!-- files:end -->

**In simple words.** One GGUF file is the one we ran: 3-bit experts, a common middle ground. It writes slowly on one 32 GB card. The converter accepts other rounding types, but nobody has run them here, so a smaller file is a test of your own.

What the file types and bits mean: [choosing a file](../choosing-a-file.md).

## Layers

60 layers, hidden 6,144. Each layer is `x + attention(rms_norm(x))` then `x + ffn(rms_norm(x))`.

- Grouped-query attention: 64 query heads over 4 KV heads of 128 values, rotary encoding on the first 64 values of
  each head, an RMS norm per head on queries and keys.
- Block sparse attention in every layer. The indexer has one head of 128 values for each KV head. A position scores
  each block of 128 earlier positions by the largest dot product in the block. It attends its own block and the 15
  blocks with the largest scores. A context of at most 2,048 positions is attended as a whole.
- The first 3 layers have a dense MLP (12,288 wide). The others have 128 experts, a sigmoid router with a bias that
  takes 4, normalized weights scaled by 2.0, and one shared expert (3,072 wide).
- All MLPs and experts use SwiGLU-OAI: `min(g, 7) sigmoid(1.702 min(g, 7)) (clamp(u, -7, 7) + 1)`.

The KV cache and the indexer keys are FP16 and hold the whole context. Set `--max-context`: the file states 1,048,576
positions, and each position uses 135 KB of card memory for the 60 layers (4.5 GB for 32,768 positions).

## Pack

This fork publishes no pack. The first command above converts a GGUF, split or whole.

The converter keeps the file's tensors as they are. The router and indexer tensors must be F32.
Every layer must have its indexer: a GGUF without the indexers of the first layers, which attends those layers as a whole, is
refused by name.

## Running

- One card (`--gpu-mode` peer and split are refused) and one conversation slot.
- The routed experts live in the expert tier: on the card, in RAM, or read from the pack on disk.
- A window is at most 8 tokens. A prompt is read a layer at a time over spans of up to 8,192 tokens.
- The session keeps no checkpoints.
- No drafter.

## Chat

The server renders the pack's chat template. Turns are `]~b]` ROLE, closed by `[e~[`. Thinking is adaptive: the model
decides. `enable_thinking: false` ends the prompt with `</mm:think>`. `reasoning_effort` writes an `<effort>` line.
Tool calls are XML elements, each tag after `]<]minimax[>[`. The calls are not grammar-constrained. A `strict` tool is served the same way, and a JSON `response_format`
with tools is not enforced.

---
[← Ling 3.3 Flash](ling-3-3-flash.md) · [Home](../index.md) · [Nemotron 3 →](nemotron-3.md)
