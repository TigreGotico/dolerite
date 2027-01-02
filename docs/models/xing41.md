# Xing4.1 Flash
<!-- agent-hint
covers: how to pack and run Xing4.1 Flash
source: src/models/mladsa
generated: no
verify: python3 tools/check_docs.py docs/models/xing41.md
see: ../about.md
-->

The `mladsa` adapter runs Xing4.1 Flash, from a GGUF of architecture `deepseek32`. This page gives the commands, the
types and the limits.

```sh
python3 tools/convert/convert.py --gguf Xing4.1-Flash-00001-of-00004.gguf --out Xing4.1-Flash.basalt
bin/basalt serve Xing4.1-Flash.basalt --max-context 32768
```

The adapter reads each such file
with Xing4.1's `llama-bpe` pre-tokenizer, so it does not support a model that has another one.
Xing4.1 has 45 layers, 128 heads of MLA attention, a lightning indexer that selects 2,048 cells, 3 dense layers, and
256 sigmoid-routed experts with 8 in use and one shared expert.

## Which file to choose

<!-- files:begin -->
**Short answer:** With 128 GB of RAM take a 3-bit GGUF. With 96 GB take zephel01's 2-bit GGUF, which loses much more (its maker), or try wsjwong's 3-bit file: its maker ran it with 96 GB. We ran only our own 2-bit file.

| File | Experts (bits per weight) | Size | Write, tokens/s | Read, tokens/s | KLD (by zephel01) | Use it when |
| --- | --- | --- | --- | --- | --- | --- |
| [zephel01 32G128G GGUF](https://huggingface.co/zephel01/Xing4.1-Flash-GGUF) | IQ3_XXS (3.06) | 116.8 GB | not measured | not measured | 0.255 | Made for 128 GB of RAM (its maker). Not run by us. |
| [wsjwong IQ3_XXS GGUF](https://huggingface.co/wsjwong/Xing4.1-Flash-IQ3_XXS-GGUF) | IQ3_XXS (3.06) | 113.2 GB | not measured | not measured | 0.275 | About equal to the file above (measured by zephel01). Not run by us. |
| [zephel01 32G96G GGUF](https://huggingface.co/zephel01/Xing4.1-Flash-GGUF) | IQ2_XS (2.31) | 91.4 GB | not measured | not measured | 0.695 | Made for 96 GB of RAM (its maker). Not run by us. |
| IQ2_XS GGUF | IQ2_XS (2.31) | 87.8 GB | 33 | 1,397 | not measured | Our own 2-bit quantization, not published. We ran it, and the speeds are with `--vram-reserve-mib 400`. In our patched llama.cpp it scored 68 out of 100 on 160 of our questions, and 36 answers were cut off: a low score. Other weights: Q8_0 (8.5). |
| Other GGUF types | gate and up: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0, MXFP4, NVFP4, MXFP8; down: these, IQ4_NL and Q5_1 | not recorded | not measured | not measured | not measured | The engine has expert kernels for these types, but not for every pair of them. This table has no measurement for the others. |

Measured by us on an RTX 5090 with 96 GB of RAM, in Dolerite (or in Basalt, which it is forked from) unless the cell names another engine. Write and read speeds are for one request. KLD is the distance from an 8-bit conversion, measured by zephel01: lower is closer.
<!-- files:end -->

**In simple words.** This model suffers from a 2-bit file. At 3 bits it picks the same next word as its 8-bit version about
four times of five, and at 2 bits about two times of three. It is like a photo with very few colours: you still see what it
is, and small things are wrong. The KLD figures in the table and these figures are from zephel01, who compared the files
with an 8-bit version and not with the original. Our own 2-bit file often thought until it reached the length limit.

What the file types and bits mean: [choosing a file](../choosing-a-file.md).

## Pack

The first command above makes a pack from a GGUF. The converter keeps the type of each tensor. It leaves out the MTP layer.

| Part | Types that the engine reads |
| --- | --- |
| Experts | the grouped kernel types, for example IQ2_XXS, IQ2_XS, IQ3_XXS, Q4_K, Q8_0 |
| Other matrices | F32, BF16 and the packed types of the decode product, for example Q8_0 |
| Per-head matrices (`attn_k_b`, `attn_v_b`) | F32, BF16, Q8_0 |
| Norms, router | F32 |

A 2-bit GGUF made with IQ2_XS experts has Q8_0 for all the other matrices (`token_embd`, `output`, the per-head
matrices and the indexer included) and F32 for the vectors and the router's gate.

## Run

To set an alias and a port, save this as `basalt_config.json` in the repository folder:

```json
{
  "version": 2,
  "models": [{ "model": "Xing4.1-Flash.basalt", "alias": "xing", "gpu": 0, "max-context": 32768 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

A smaller `--vram-reserve-mib` can make the reply faster. On an RTX 5090 with 96 GB of RAM, `--vram-reserve-mib 400` wrote 32.7
tokens per second and read 1,397, against 31.8 and 1,402 with the default of 1 GiB: the reply is a little faster and the
prompt is read about as fast. The engine leaves the reserve free when it gives card
memory to experts. If the experts' memory cannot be allocated, the engine adds 512 MiB to the reserve and tries again,
up to 8 times, and then the load fails.

The card holds the dense tensors and as many experts as fit. When RAM has room for
every expert, it holds them all in locked memory, the card holds copies of the most used ones, and the PCIe bus brings the
others when a token needs them. With less free RAM at the start, the card holds the only copy of some experts.
The CPU rounds an expert's input differently from the card. Thus a run with experts in RAM can pick another token
where two tokens are close, and it can differ from the run before.

A prompt of 64 tokens or more goes through the prompt path: spans of up to 8,192 tokens, one layer at a time, in
chunks of 256. A model with a loop has spans of up to 4,096 tokens. The card computes all routed experts of a span, also the experts that are in RAM. The attention of
this path runs on the tensor cores, with the queries and the attention weights in FP16
([precision](../precision/xing41.md)).

The card buffers of a span take about 99 KiB per token of the span, 0.8 GiB for 8,192 tokens. A span of 4,096 tokens
takes half of that, and the server uses it where the larger span does not fit. The engine allocates them at start, and
the experts get the card memory that stays. If the buffers of the smaller span do not fit either, the server says so and
reads prompts in windows of 8 tokens. The prompt path needs the MMQ products for every matrix that is not F32 or BF16.
If one is missing, the server says so and reads prompts in windows of 8 tokens.

The caches of the full context are allocated at start: 52 KiB per token for Xing4.1 Flash. The default context is
32,768 tokens.

## Limits

- One card and one conversation.
- No drafter and no checkpoints.
- Layer 0 must have an indexer. A layer without one uses the selection of the last layer that has one.

## Parity

`tools/convert/mladsa_tiny_gguf.py` makes a small random model with all the features of the architecture: 6 layers,
width 512, 32 experts, an indexer that selects 12 cells. The engine was compared with llama.cpp (CPU, fp32 caches) on
that file and 100 random tokens.

| Compared | Result |
| --- | --- |
| Outputs of the two dense layers, relative difference | 2e-5 (layer 0), 1e-4 (layer 1) |
| Cells the indexer selects, layers 0 and 1 | the same for all 99 tokens |
| Q8_0 expert layers against exact arithmetic from the same input | engine and llama.cpp 9e-3 to 1e-2; the same experts |
| Final log-probabilities, Q8_0 experts, mean difference of the top 8 | 0.05 |
| The same with Q4_K, IQ2_XXS, IQ2_XS, IQ3_XXS experts | 0.09 to 0.11 |
| Control: a pack with the router's bias set to zero | 0.59 |

The final difference comes from the two programs' activation rounding in the quantized experts.

The prompt path was compared with the windows of 8 tokens on the same kind of file, with an FP32 attention in both.
The [precision page](../precision/xing41.md) gives the effect of the FP16 attention. The experts round their input
differently in the two paths, and both are about 1e-2 from exact arithmetic. With F32 matrices and expert outputs
set to zero, the two paths give the same log-probabilities.

The table above has F32 matrices. A 2-bit file has Q8_0 matrices, and each product then rounds its input. On such a
file the output of the first attention layer is 1.1e-2 from the F32 one, in both paths. The difference grows with
the layers in the random model: the final log-probabilities of the engine and of llama.cpp are each 0.41 from
llama.cpp's on F32 weights (mean of the top 8). The quality of Dolerite's answers on real
weights is not measured.

The `mladsa_parity` test compares each kernel with a double-precision CPU reference.

---
[← Step 5 Preview](step-5-preview.md) · [Home](../index.md) · [About →](../about.md)
