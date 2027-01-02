# Ling 3.3 Flash
<!-- agent-hint
covers: how to pack and run Ling 3.3 Flash
source: src/models/glm5next
generated: no
verify: python3 tools/check_docs.py docs/models/ling-3-3-flash.md
see: glm-5-3-flash.md
-->

Ling 3.3 Flash, by [inclusionAI](https://huggingface.co/inclusionAI), is a text model with routed experts that Dolerite
runs from a pack made from a GGUF. This page gives the commands, the layers and the limits.

```sh
python3 tools/convert/convert.py --gguf Ling-3.3-flash-IQ3_M-00001-of-00006.gguf --out Ling-3.3-flash-IQ3_M.basalt
bin/basalt serve Ling-3.3-flash-IQ3_M.basalt --max-context 32768
```

Architecture id `glm5next`, file architecture `bailingmoe3`. It runs on the engine model of
[GLM-5.3-Flash](glm-5-3-flash.md). What it supports next to the others: [models](index.md).

## Which file to choose

<!-- files:begin -->
**Short answer:** Take the IQ3_M GGUF, the only file that we ran. With 96 GB of RAM it wrote 10 tokens/s. The smaller files read less from the SSD and are farther from the original (their maker).

| File | Experts (bits per weight) | Size | Write, tokens/s | Read, tokens/s | KLD (its maker) | Use it when |
| --- | --- | --- | --- | --- | --- | --- |
| [Q5_K_M GGUF](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF) | 5-bit mix | 406.0 GB | not measured | not measured | 0.041 | The closest to the original. Not run by us. Top-1 94.2% (its maker). |
| [Q4_K_M GGUF](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF) | 4-bit mix | 336.9 GB | not measured | not measured | 0.056 | A little less close, in less space. Not run by us. Top-1 93.1% (its maker). |
| [Q3_K_M GGUF](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF) | 3-bit mix | 277.7 GB | not measured | not measured | 0.095 | A step above IQ3_M. Not run by us. Top-1 90.8% (its maker). |
| [IQ3_M GGUF](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF) | 3-bit mix | 255.2 GB | 10 | 54 | 0.125 | You convert it yourself. We ran it. Its next word matches the original 89.5% of the time (its maker). |
| [IQ2_M GGUF](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF) | 2-bit mix | 194.4 GB | not measured | not measured | 0.211 | You want to read less from the SSD. Not run by us. Top-1 85.7% (its maker). |
| [IQ2_S GGUF](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF) | 2-bit mix | 171.0 GB | not measured | not measured | 0.264 | Smaller again. Not run by us. Top-1 84.1% (its maker). |
| [IQ1_M GGUF](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF) | below 2 bits | 139.1 GB | not measured | not measured | 0.425 | The smallest. Test your own task. Not run by us. Top-1 78.8% (its maker). |
| Other GGUF types | gate and up: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0, MXFP4, NVFP4, MXFP8; down: these, IQ4_NL and Q5_1 | not recorded | not measured | not measured | not measured | The engine has expert kernels for these types, but not for every pair of them. This table has no measurement for the others. |

Measured by us on an RTX 5090 with 96 GB of RAM, in Dolerite (or in Basalt, which it is forked from) unless the cell names another engine. Write and read speeds are for one request. KLD is the distance from the original model, from the pack author's own test: lower is closer.
<!-- files:end -->

**In simple words.** The model is far larger than a 32 GB card, and its 3-bit file is larger than 96 GB of RAM too. So
many experts come from the SSD, and that is why it writes slowly here. Down to 3 bits the files stay close to the original: the
IQ3_M file picks the same next word about nine times of ten. At 2 bits and below they drift away faster: the IQ1_M file
picks another word about one time in five. These figures are from the maker of the files, on chat text. We measured the
speed of IQ3_M, and not its quality.

What the file types and bits mean: [choosing a file](../choosing-a-file.md).

## Layers

72 layers, hidden 4,096, 64 heads. Each layer is `x + attention(rms_norm(x))` then `x + ffn(rms_norm(x))`.

- 63 layers are KDA linear attention with full-rank gates and a convolution of 4 taps.
- 9 layers, every eighth, are sparse MLA with a pooled indexer. The heads have 128 dims that the key matrix takes and
  64 rotary dims (base 2e7). The indexer keys are rotary at the position of their pool. A sigmoid gate per head scales
  the output.
- The first 4 layers have a dense SwiGLU MLP (10,240 wide). The others have 512 experts and one shared expert.
- The router uses a sigmoid. The experts are 8 groups; a group scores the sum of its two best experts. The router
  keeps 4 groups and picks 8 experts in them, with normalized weights scaled by 2.5.
- Layers 64 to 71 have a SwiGLU limit of 10. The engine applies it to the gate before SiLU, and the release applies it
  after. At this limit the two results differ by less than 0.005 percent.

The caches are fp32. There are no hyper-connections and no next-n block.

## Pack

This fork publishes no pack. Xylolabs publishes one for its own patched Basalt, which Dolerite does not load. The first
command above converts a GGUF, split or whole.

The converter keeps the file's tensors as they are. `tools/convert/bailingmoe3_tiny_gguf.py` writes a tiny random GGUF
of this architecture for a comparison with llama.cpp.

## Running

- The routed experts live in the expert tier: in RAM, with the copies the card has room for. The dense layers, the
  caches and the window scratch stay on the card.
- A prompt window leaves 512 MiB of device memory free beside its plan.

## Chat

The server renders the pack's chat template. Turns are `<role>ROLE</role>` text, closed by `<|role_end|>`. Thinking is
on by default; `enable_thinking` false turns it off, and there are no reasoning levels. Tools are called as
`<tool_call>NAME`, then `<arg_key>` and `<arg_value>` lines, then `</tool_call>`.

## Limits

- Text only.
- One conversation slot.
- One card. `--gpu-mode peer` accepts a second card, and Ling is not run on two cards.
- No drafter: `--spec 2` or more is turned off with a warning.
- With a 3-bit pack on an RTX 5090 with 96 GB of RAM, the engine writes 10 tokens per second and reads 54. llama.cpp writes 9
  and reads 428 with the same file type ([Benchmarks](../benchmarks.md)). Quality is
  not measured on the release weights: the engine is compared with a numpy forward of the authors' modeling file on a
  tiny random pack.

---
[← GLM-5.4](glm54.md) · [Home](../index.md) · [MiniMax M3.1 Flash →](minimax-m3-1-flash.md)
