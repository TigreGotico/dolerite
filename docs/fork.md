# The Dolerite fork
<!-- agent-hint
covers: what Dolerite adds to Basalt, how it follows Basalt and what stays compatible
source: cmake/models.cmake, docs/models/models.json
generated: no
verify: python3 tools/check_docs.py docs/fork.md
see: benchmarks.md
-->

Dolerite is TigreGotico's fork of [Basalt](https://github.com/jesdga95/basalt). This page says what differs from Basalt
and where to report a problem.

## What Dolerite adds

| Change | What it does | Origin |
|---|---|---|
| [Mistral 5 Flash 422B](models/mistral5.md) | Runs the released weights on one card or several. A smaller pack takes 2-bit or 3-bit experts from a GGUF and runs on one card only | blublub and operantboog ([#4503](https://github.com/jesdga95/basalt/pull/4503)); the packs with GGUF experts by Aurélien Amsellem and this fork ([#2](https://github.com/TigreGotico/dolerite/pull/2)) |
| [Flint 1.1](models/flint.md) | Runs the model from a pack made from its NVFP4 GGUF, with experts on the card or in RAM | this fork |
| [Nemotron 3](models/nemotron-3.md) | Runs NVIDIA's Nemotron-H hybrids and the models built on them, such as Nemotron Cascade 3 | Andrea Taini ([#2338](https://github.com/jesdga95/basalt/pull/2338)); fixes by this fork |
| [Nemotron 3 drafter and speed](models/nemotron-3.md#speed) | Takes a DFlash 2 drafter into a pack of Cascade 3 30B. Its attention runs on tensor-core kernels, and its write speed [falls little after a long prompt](benchmarks.md#long-chats) | this fork |
| [Dory 2.0 4B](models/dory2.md) | Runs NVIDIA's 4B looped model from a pack made from its NVFP4 or BF16 release, with 1 to 4 loops | indicozy ([#4612](https://github.com/jesdga95/basalt/pull/4612), with the kernels of [#4610](https://github.com/jesdga95/basalt/pull/4610), [#4611](https://github.com/jesdga95/basalt/pull/4611) and [#4647](https://github.com/jesdga95/basalt/pull/4647)); the server's tokenizer rule by this fork |
| [GLM-5.3-Flash](models/glm-5-3-flash.md) | Matches llama.cpp in what the sparse attention reads in sequences (prompt and reply) of more than about 2,000 tokens. Two SwiGLU clamps are correct for packs that differ from the released one | this fork ([#5](https://github.com/TigreGotico/dolerite/pull/5)) |
| [GLM-5.3-Flash files with mixed expert types](models/glm-5-3-flash.md) | Loads GGUF files whose layers differ in expert block type, and reads file experts in parallel during a prompt | this fork ([#27](https://github.com/TigreGotico/dolerite/pull/27)) |
| [Ora's GGUFs](model-file/qwen4-35b-a3b.md#pack-from-a-gguf-with-mixed-expert-types) | Runs the 2-bit and 3-bit GGUFs of Qwen4-35B-A3B, and of [Inkling 2 Mini](model-file/inkling2.md#from-a-gguf), from packs that `convert.py` makes | this fork |
| [Step 3.7 Flash](models/step-3-7-flash.md) | Runs the model from a pack made from its GGUF, with experts on the card or in RAM | this fork ([#9](https://github.com/TigreGotico/dolerite/pull/9)) |
| [Amazon Ergo](models/ergo.md) | Runs the model from a pack made from its GGUF, with experts on the card or in RAM | this fork ([#9](https://github.com/TigreGotico/dolerite/pull/9)) |
| [Step 5 Preview](models/step-5-preview.md) | Runs the model from a pack made from its GGUF. The model file reader keeps JSON arrays of up to 1,024 items | this fork |
| [MiniMax M3.1 Flash](models/minimax-m3-1-flash.md) | Runs the text part of the model from a pack made from its GGUF, with its block sparse attention | this fork |
| [Xing4.1 Flash](models/xing41.md) | Runs MLA attention with a lightning indexer, on one card. When RAM has room for every expert, RAM holds them all and the card holds copies. Its parity is checked on tiny packs only, and its quality is not measured | this fork |
| [GLM-5.4](models/glm54.md) | Runs the looped model from a pack made from its GGUF, on one card | this fork |
| [Ling 3.3 Flash](models/ling-3-3-flash.md) | Runs the model from a pack made from its GGUF, with experts on the card or in RAM | this fork |
| [`qwen35moe` experts off the card](models/qwen36-35b-a3b.md#experts-off-the-card) | Runs a pack whose routed experts do not fit on the card, at token widths of 2,048 and 3,072 (the sizes of Ornith 122B) | this fork |
| [`--bus-share`](configuration/index.md#expert-cache-and-memory) | Sets the share of the expert misses that the PCIe bus carries to the card, in place of the learned share | this fork |

Ready packs: [Mistral 5 Flash, 2-bit experts](https://huggingface.co/Dolerite-Models/Mistral-5-Flash-IQ2_XXS-Basalt),
[Flint 1.1, NVFP4](https://huggingface.co/Dolerite-Models/Flint-v1.1-NVFP4-Basalt),
[Dory 2.0 4B, NVFP4](https://huggingface.co/Dolerite-Models/Dory-2.0-4B-NVFP4-Basalt),
[Inkling 2 Mini, Ora 2.6-bit](https://huggingface.co/Dolerite-Models/Inkling-2-Mini-Ora-2.6bpw-Basalt),
[Qwen4-35B-A3B, Ora 3.5-bit](https://huggingface.co/Dolerite-Models/Qwen4-35B-A3B-Ora-3.5bpw-Basalt) and
[Step 3.7 Flash, 3-bit experts](https://huggingface.co/Dolerite-Models/Step-3.7-Flash-UD-IQ3_XXS-Basalt).
The Inkling and Qwen4 packs take images. The others take text only.

## How Dolerite follows Basalt

The `dev` branch is the default branch and holds Dolerite. Basalt's `main` branch is merged into `dev` with a merge
commit, so the history of both stays. A change of Dolerite goes to `dev` as a pull request, which is squashed.

Dolerite has no releases and no container images. Basalt's releases and images do not hold Dolerite's changes. A page
from Basalt that names a release, or `git clone https://github.com/jesdga95/basalt`, gives Basalt. To get Dolerite,
[build from source](quickstart.md).

## What stays compatible

The program, its commands, the `.basalt` file format and its extension keep their names. `basalt`, `basalt-bench`,
`basalt_config.json` and the `-DBASALT_...` build options work as in Basalt.

A pack that the merged Basalt code reads also loads in Dolerite. A pack of a model that only Dolerite has does not load
in Basalt.

## Report a problem

Report each problem that you see in Dolerite in
[this repository's issues](https://github.com/TigreGotico/dolerite/issues). Basalt's authors do not support this fork.

Give the output of `bin/basalt --version` and `bin/basalt doctor`, the model pack and the command that fails.

To change the code, read [AGENTS.md](../AGENTS.md) and [CONTRIBUTING.md](../CONTRIBUTING.md).

---
[← Quickstart](quickstart.md) · [Home](index.md) · [Benchmarks →](benchmarks.md)
