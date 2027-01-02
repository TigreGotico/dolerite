# Step 3.7 Flash
<!-- agent-hint
covers: how to pack and run Step 3.7 Flash
source: src/models/gqamoe
generated: no
verify: python3 tools/check_docs.py docs/models/step-3-7-flash.md
see: step-5-preview.md
-->

Step 3.7 Flash is a text model with gated experts that Dolerite runs from a pack made from a GGUF. This page gives the
commands, the layers and the limits.

```sh
python3 tools/convert/convert.py --gguf Step-3.7-Flash-UD-IQ3_XXS-00001-of-00004.gguf --out Step-3.7-Flash-UD-IQ3_XXS.basalt
bin/basalt serve Step-3.7-Flash-UD-IQ3_XXS.basalt --max-context 32768
```

Architecture id `gqamoe`, file architecture `step35`. What it supports next to the others: [models](index.md).

## Which file to choose

<!-- files:begin -->
**Short answer:** Take the one ready file. We tested it with a 32 GB card and 96 GB of RAM.

| File | Experts (bits per weight) | Size | Card memory | Write, tokens/s | Read, tokens/s | Use it when |
| --- | --- | --- | --- | --- | --- | --- |
| [Step-3.7-Flash-UD-IQ3_XXS.basalt](https://huggingface.co/Dolerite-Models/Step-3.7-Flash-UD-IQ3_XXS-Basalt) | IQ3_XXS (3.06) | 73.8 GB | 28,787 MiB | 84 | 3,197 | We tested it on a 32 GB card with 96 GB of RAM. The speeds are the mean of two runs with `--vram-reserve-mib 1000`. Text only, no drafter. You can also convert the GGUF yourself. |
| Other GGUF types | gate and up: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0, MXFP4, NVFP4, MXFP8; down: these, IQ4_NL and Q5_1 | not recorded | not measured | not measured | not measured | The engine has expert kernels for these types, but not for every pair of them. This table has no measurement for the others. |

Measured by us on an RTX 5090 with 96 GB of RAM, in Dolerite (or in Basalt, which it is forked from) unless the cell names another engine. Write and read speeds are for one request. Card memory is at a context of 32K.
<!-- files:end -->

**In simple words.** There is one ready file, with 3-bit experts. The model is much larger than a 32 GB card, so the experts live in RAM and the busiest move to the card. A 2-bit file would need less RAM and, as a general rule, make more mistakes; nobody has run one here. We did not measure the quality of this file.

What the file types and bits mean: [choosing a file](../choosing-a-file.md).

## Layers

45 layers, hidden 4,096, heads of 128 values. Each layer is `x + attention(rms_norm(x))` then `x + ffn(rms_norm(x))`.

- Every fourth layer (0, 4, ... 44) attends to all earlier positions: 64 query heads over 8 KV heads, rotary
  encoding on the first half of each head with the file's llama3-scaled frequencies.
- The other layers attend to the last 512 positions: 96 query heads over 8 KV heads, rotary encoding on all of each
  head.
- Queries and keys have an RMS norm per head. A sigmoid gate per head scales the attention output.
- The first 3 layers have a dense SwiGLU MLP (11,264 wide). The others have 288 experts, a sigmoid router with a
  correction bias that takes 8, normalized weights scaled by 3.0, and one shared expert (1,280 wide).
- Layers 43 and 44 clamp the SwiGLU gate and up values.

The KV cache is FP16. A full layer keeps the whole context, a sliding layer keeps a ring of 1,024 cells.

## Pack

Ready pack: [Step 3.7 Flash, 3-bit experts](https://huggingface.co/Dolerite-Models/Step-3.7-Flash-UD-IQ3_XXS-Basalt).
To build one, the first command above converts a GGUF, split or whole.

The converter keeps the file's tensors as they are and leaves out the next-n drafter layers. The router tensors must
be F32. The projections must have an MMQ product for the prompt path (without it the engine reads prompts in windows
of 8 tokens).

## Running

- One card (`--gpu-mode` peer and split are refused) and one conversation slot.
- The routed experts live in the expert tier: in RAM, with the copies the card has room for. The dense layers, the
  caches and the window scratch stay on the card.
- A window is at most 8 tokens. A prompt is read a layer at a time over spans of up to 8,192 tokens: the dense parts
  in chunks of 512 rows, the routed experts once for each layer.
- The session keeps no checkpoints. A request that goes back further than 512 positions reads its prompt from the
  start.
- No drafter.
- The default `--vram-reserve-mib` is 3 GiB. A smaller value leaves more card memory for experts. On an RTX 5090 with
  96 GB of RAM, `--vram-reserve-mib 1000` wrote 84.2 tokens per second and read 3,197, against 79.6 and 3,142 with the
  default (each the mean of two runs). The engine leaves the reserve free when it
  gives card memory to experts. If the experts' memory cannot be allocated, the engine adds 512 MiB to the reserve and
  tries again, up to 8 times, and then the load fails.

The engine copies each expert miss that it can to the card ([`--bus-share 1`](../configuration/index.md#expert-cache-and-memory)).
Give `--bus-share auto` to learn the split with the CPU while the engine runs. A Step 3.5 Flash pack has the same layers
and takes the same default, with no measurement of its own. The share has no effect while experts are read from the pack
file.

## Chat

The server renders the pack's chat template. Turns are `<|im_start|>` ROLE, closed by `<|im_end|>`. The model always
opens a `<think>` block: a request that turns thinking off gets effort `low`. `reasoning_effort` writes a
`Reasoning: ...` line in the system turn; a request that names no effort gets `medium`. Tools are called as `<tool_call><function=NAME><parameter=P>` blocks.

## Known differences from llama.cpp

A clamped routed expert computes `silu(min(g, L))`, and llama.cpp computes `min(silu(g), L)`. With `L = 7` they
differ only when a gate value is above about 7.006, by less than 0.1 % of that value. The dense and shared-expert
MLPs compute `min(silu(g), L)`.

---
[← Nemotron 3 precision](../precision/nemotron-3.md) · [Home](../index.md) · [Step 5 Preview →](step-5-preview.md)
