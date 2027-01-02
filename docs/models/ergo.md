# Amazon Ergo
<!-- agent-hint
covers: how to pack and run Amazon Ergo
source: src/models/gqamoe
generated: no
verify: python3 tools/check_docs.py docs/models/ergo.md
see: flint.md
-->

Amazon Ergo is a text model with routed experts that Dolerite runs from a pack made from a GGUF. This page gives the
commands, the layers and the memory it needs.

```sh
python3 tools/convert/convert.py --gguf Ergo-IQ2_XXS-onecard-00001-of-00007.gguf --out Ergo-IQ2_XXS.basalt
bin/basalt serve Ergo-IQ2_XXS.basalt --max-context 32768
```

Architecture id `gqamoe`, file architecture `ergo`. What it supports next to the others: [models](index.md).

## Which file to choose

<!-- files:begin -->
**Short answer:** Take the `IQ2_XXS` GGUF, the only file that we ran. With 96 GB of RAM it wrote 3 tokens/s in our test.

| File | Experts (bits per weight) | Size | Write, tokens/s | Use it when |
| --- | --- | --- | --- | --- |
| Ergo-IQ2_XXS-onecard GGUF | IQ2_XXS (2.06) | 285 GB | 3 | You want to run this model on one card. It is very slow. |
| Other GGUF types | gate and up: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0, MXFP4, NVFP4, MXFP8; down: these, IQ4_NL and Q5_1 | not recorded | not measured | The engine has expert kernels for these types, but not for every pair of them. This table has no measurement for the others. |

Measured by us on an RTX 5090 with 96 GB of RAM, in Dolerite (or in Basalt, which it is forked from) unless the cell names another engine. Write and read speeds are for one request.
<!-- files:end -->

**In simple words.** The model is huge, so a 2-bit file is the one we ran. Each value keeps only a few levels, and most of the model sits on the SSD or in RAM, like a library where you fetch almost every book from the basement. Expect to wait. The fork publishes no pack, so you convert the GGUF yourself.

What the file types and bits mean: [choosing a file](../choosing-a-file.md).

## Layers

64 layers, hidden 8,192, heads of 128 values. Each sublayer's output goes through an RMS norm, and the residual has a
learned scale: `x * scale + rms_norm(sublayer(rms_norm(x)))`.

- Every fourth layer (3, 7, ... 63) attends to all earlier positions, without a rotary encoding.
- The other layers attend to the last 512 positions, with a rotary encoding of the value pairs (2i, 2i + 1).
- All layers have 64 query heads over 8 KV heads. Queries and keys have an RMS norm per head.
- The first layer has a dense MLP (32,768 wide). The others have 256 experts, a sigmoid router with a correction bias
  that takes 8, normalized weights scaled by 2.83, and one shared expert (8,192 wide).
- Each MLP is `down(relu(up(x))^2)`. Each routed expert's output and the shared expert's output have their own norm.

The KV cache is FP16. A full layer keeps the whole context, a sliding layer keeps a ring of 1,024 cells.

## Pack

This fork publishes no pack. The first command above converts a GGUF, split or whole.

The converter keeps the file's tensors as they are. The router tensors and the norms must be F32. The projections must
have an MMQ product for the prompt path (without it the engine reads prompts in windows of 8 tokens).

## Running

- One card (`--gpu-mode` peer and split are refused) and one conversation slot.
- The routed experts live in the expert tier: on the card, in RAM, and in the file for the experts that neither holds.
  A file of about 285 GB is larger than the RAM of a desktop, so the speed depends on the SSD.
- `--resident-budget-gib` limits the RAM that the tier takes.
- A window is at most 8 tokens. A prompt is read a layer at a time over spans of up to 8,192 tokens.
- The session keeps no checkpoints. A request that goes back further than 512 positions reads its prompt from the
  start.
- No drafter.
- The default `--vram-reserve-mib` is 1 GiB.

## Memory on a 32 GB card

The `IQ2_XXS-onecard` file puts 22.5 GiB of dense weights on the card. The embedding stays in the file. These are the
engine's plans on an RTX 5090 for a pack with the sizes of that file (the weights were zeros):

| `--max-context` | KV cache | Experts of 256 on the card, in each layer |
|---|---|---|
| 32768 | 2.2 GiB | 3 |
| 65536 | 4.2 GiB | 1 |

The other experts stay in RAM and in the file, and the CPU computes their rows. A context that leaves no room for one
expert in each layer fails the start.

## Chat

The server renders the pack's chat template. A turn is the role's label, `<ctrl0>`, the text and `<ctrl100>`. The
reasoning is between `<ctrl1>` and `<ctrl2>`. A request can turn thinking off. There are no effort levels. A tool call
is `<ctrl3>{"name":...,"arguments":...}<ctrl4>`.

## Tokenizer

The GGUF holds a SentencePiece vocabulary without merges. The engine reads it as merges, ordered by the scores. Its
ids differ from llama.cpp's for `<mask>` and `</th>` written as text, and for runs of more than 31 tabs.

---
[← Dory 2.0 precision](../precision/dory2.md) · [Home](../index.md) · [Flint 1.1 →](flint.md)
