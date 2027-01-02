# Xing4.1 Flash and GLM-5.4 precision
<!-- agent-hint
covers: what the mladsa adapter computes in, and the measured kernel errors
source: src/models/mladsa, src/kernels/cuda/idx_score.cu
generated: no
verify: python3 tools/check_docs.py docs/precision/xing41.md
see: ../models/xing41.md, ../models/glm54.md
-->

## What is in FP16

| Part | Decode | Prompt path |
| --- | --- | --- |
| Attention caches (latent and rotated key dimensions) | FP16 | FP16 |
| Attention query, after its scale | FP32 | FP16 |
| Attention weights after the softmax | FP32 | FP16 |
| Attention sums of the softmax and of the values | FP32 | FP32 |
| Indexer queries, keys and scores | FP32 | FP32 |

## Kernel errors

The parity tests compare each kernel with a double-precision CPU reference on random inputs.

| Kernel | Test | Largest error |
| --- | --- | --- |
| Prompt attention, 128 and 72 heads | `mladsa_parity` | 5.2e-5 relative, 1.5e-4 absolute |
| Indexer scores, 64 heads of 128 (Xing4.1 Flash) | `idx_score_parity` | 6.8e-5 relative, 2.1e-7 absolute |

The prompt attention was also run beside the decode kernel on the engine's own rows (a 2,000-token read of the random
test model). The largest relative difference of a row was 2.5e-3.

GLM-5.4 and GLM-5.3-Flash have indexers of 32 heads. They use the indexer kernel for other head counts, which is
FP32 too.

On the random test model, the prompt path with the FP32 attention gives the logits of token-by-token decoding. With the
FP16 attention, the relative distance of the last row is from 0.02 to 0.33 for prompts of 600 to 8,232 tokens. The
indexer of that model takes 12 cells, so a small difference changes which cells a later layer reads.

With quantized matrices on the random test model, the decode path and the prompt path take different integer products,
and their last rows differ by 0.15 to 0.8 (prompts of 64 to 600 tokens). With the same products and the FP32 attention in
both paths, the rows were equal for the plain model and within 1.3e-2 for the looping one. That comparison is not a test:
it needs a changed build. With an indexer that takes every cell, the two paths as built differ by 0.03 to 0.05 at 600
tokens.

## Real weights

The `IQ2_XS` file of Xing4.1 Flash was read on the prompt path over six real texts. The baseline is the prompt path with
the FP32 attention and with the indexer kernel for other head counts, which takes one head at a time. Token-by-token
decoding does not use that kernel for this model. Each figure is the KL divergence of the next-token distribution from
the baseline. At 30 positions, token-by-token decoding was compared with the same baseline. It was not run at the 17
longer positions.

| Path | Positions | Mean | Median | Largest | Same top token |
| --- | --- | --- | --- | --- | --- |
| Prompt path | 30 | 0.052 | 0.014 | 0.37 | 24 of 30 |
| Token-by-token decoding | 30 | 0.064 | 0.016 | 0.70 | 25 of 30 |
| Prompt path | 17 longer | 0.061 | 0.028 | 0.39 | 16 of 17 |

These figures are a distance between two paths of the engine. They are not a score of quality: the baseline is not a
reference answer.

---
[← Precision](index.md) · [Home](../index.md)
