<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/dolerite-lockup-dark.svg"><img src="assets/dolerite-lockup-light.svg" alt="Dolerite" width="480"></picture></p>

# Dolerite
<!-- agent-hint
covers: what Dolerite is, how to build and run it, which models it runs
source: CMakePresets.json, data/flags.toml, cmake/models.cmake, benchmarks/results/speed-rtx5090.json
generated: the alt texts of the speed figures, by docs/img/speed_table.py
verify: python3 tools/check_docs.py README.md && python3 docs/img/speed_table.py --check
see: docs/index.md
-->

Dolerite is a local inference engine for large language models on NVIDIA Blackwell GPUs. It is for people who run big
models on their own computer. For a mixture-of-experts model, the experts that do not fit on the card stay in system
RAM. A dense model must fit in the memory of the GPU or GPUs. The server speaks the OpenAI and Anthropic APIs and has a
[web console](docs/console.md).

Dolerite is TigreGotico's fork of [Basalt](https://github.com/jesdga95/basalt) by Jesus Gulfo
([@jesdga95](https://github.com/jesdga95)) and the
[Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors). It runs [more models](docs/fork.md).
Basalt's authors do not support this fork. Report a problem in
[this repository's issues](https://github.com/TigreGotico/dolerite/issues).

The program, its commands, the `.basalt` file format and its extension keep Basalt's names.

![Write speed on NVIDIA RTX 5090 (32 GB), 96 GB RAM: Dolerite is faster than llama.cpp in 22 of 27 cases, llama.cpp in 5.](docs/img/speed-write.png)

![Read speed on NVIDIA RTX 5090 (32 GB), 96 GB RAM: Dolerite is faster than llama.cpp in 22 of 27 cases, llama.cpp in 5.](docs/img/speed-read.png)

Some rows compare different file types, and some models are Basalt's, measured with Basalt or Dolerite.
Step 3.7 Flash writes faster only with a [memory reserve that is smaller than the default](docs/models/step-3-7-flash.md).
[Benchmarks](docs/benchmarks.md) gives each file, the method and each number.

## Requirements

- An NVIDIA Blackwell GPU: compute capability 12.0 on Linux or Windows x64, or the integrated 12.1 GPU of an
  [Arm64 machine](docs/arm64.md). [Platforms](docs/platforms.md) gives the driver versions.
- On x86-64, a processor with AVX2.
- The CUDA 13 toolkit (13.4 or newer for Windows on Arm) and CMake 3.30 or newer.
- On Linux, GCC 13 or newer and Ninja. On Windows, MSVC 19.44 or newer, from Visual Studio 2022 or newer with the C++
  workload.
- Disk space and memory for the model ([sizing](docs/metrics.md)).

## Other graphics cards

Dolerite's main card must be a Blackwell GPU, such as the RTX 50 series. For another card, use a project that other people
made from Basalt:

| Your card | Project |
|---|---|
| RTX 40 series | [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), or [Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40), which also lists the laptop cards |
| RTX 4090 | [Basalt-4090](https://github.com/antoinewakim/Basalt-4090), tuned for this card |
| RTX 30 series | [Basalt-Ampere-Next](https://github.com/Nevern1y/Basalt-Ampere-Next) |
| RTX 30, 40 and 50 series with one program | [Basalt LumaByte](https://github.com/amurgola/basalt). Its page says that its current version has not been run on an RTX 40 card |
| GTX 10, GTX 16, RTX 20 and RTX 30 series, also with little memory | [Tegel](https://github.com/inferometer/tegel) |
| Quadro RTX 8000 (Turing) | [Basalt-Turing](https://github.com/Wixely/Basalt-Turing) |
| Tesla V100 | [Lapilli](https://github.com/chris83-dev/lapilli-v100) |
| AMD Radeon RX 7000 and RX 9000, RX 6800 and RX 6900 (for Gemma 4 and Inkling 2 only), and the integrated Radeon 780M, 890M and Strix Halo | [Caldera](https://github.com/yassinsolim/caldera) |
| AMD Radeon RX 9000 | [basalt-rocm](https://github.com/dardeaw/basalt-rocm) |

Each project has its own list of models, and its own authors support it. The cards come from the projects' own pages: this
fork has run only Caldera. An RTX 30 or RTX 40 card can also help a Blackwell card
[as a second card](docs/configuration/gpus.md#an-older-peer-card) for some models.

## Install

Dolerite has no releases and no container images. Basalt's releases do not hold Dolerite's changes. Build from source:

```sh
git clone -b dev https://github.com/TigreGotico/dolerite
cd dolerite
cmake --workflow --preset release
```

## Quickstart

Download a pack. This needs [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

Save this as `basalt_config.json` in the repository folder:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

Start the server:

```sh
bin/basalt serve --config basalt_config.json
```

The server answers <http://127.0.0.1:8080/health> while the weights load. Wait until it shows `"loaded": true`, then send
a message from a second terminal:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

The full [quickstart](docs/quickstart.md) covers the installation check, PowerShell, Docker and video.

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [1214](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt), [1017](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B (deprecated, opt-in)](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | DFly2.1 | yes | [NVFP4](https://huggingface.co/jesdga/Hy4.1-flash-Basalt), [standard Q6_K/Q5_K conversion](docs/models/hy41-flash.md#convert-from-bf16), or [community STQ](docs/models/hy41-flash.md#community-stq-packs) | [precision](docs/precision/hy41-flash.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs), [STQ](docs/models/hy4-flash.md#community-stq-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) ([STQ](docs/models/ernie55.md#community-stq-packs)) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Mistral 5 Flash](docs/models/mistral5.md#pack) | 1M | MTP | yes; not in the ready 2-bit pack | [2-bit experts](https://huggingface.co/Dolerite-Models/Mistral-5-Flash-IQ2_XXS-Basalt) or [convert from Mistral's release](docs/models/mistral5.md#pack) | none |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [Flint 1.1](docs/models/flint.md) | 262K | none | no | [convert from the release's GGUF](docs/models/flint.md#pack) | none |
| [Step 3.7 Flash](docs/models/step-3-7-flash.md) | 262K | none | no | [convert from a GGUF](docs/models/step-3-7-flash.md#pack) | none |
| [Amazon Ergo](docs/models/ergo.md) | 1M | none | no | [convert from a GGUF](docs/models/ergo.md#pack) | none |
| [Step 5 Preview](docs/models/step-5-preview.md) | 262K | none | no | [convert from a GGUF](docs/models/step-5-preview.md#pack) | none |
| [MiniMax M3.1 Flash](docs/models/minimax-m3-1-flash.md) | 1M | none | no | [convert from a GGUF](docs/models/minimax-m3-1-flash.md#pack) | none |
| [Nemotron 3](docs/models/nemotron-3.md) | 262K | MTP, off by default | no | [community pack of Cascade 3, or convert from NVIDIA's checkpoint](docs/models/nemotron-3.md#pack) | [precision](docs/precision/nemotron-3.md) |
| [Xing4.1 Flash](docs/models/xing41.md) | 1M | none | no | [convert from a GGUF](docs/models/xing41.md#pack) | none |
| [GLM-5.4](docs/models/glm54.md) | 1M | none | no | [convert from a GGUF](docs/models/glm54.md#pack) | none |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |
| [Ling 3.3 Flash](docs/models/ling-3-3-flash.md) | 1M | none | no | [convert from a GGUF](docs/models/ling-3-3-flash.md#pack) | none |
| [Dory 2.0 4B](docs/models/dory2.md) | 262K | its own weights at 1 loop, off by default | no | [ready pack, or convert from NVIDIA's release](docs/models/dory2.md#pack) | [precision](docs/precision/dory2.md) |

Each model reads documents (PDF, text). Its drafter is on by default unless the table says otherwise.
The [model guide](docs/models/index.md) gives the GPU layouts and the context limits.
[Ready packs from this fork](docs/fork.md#what-dolerite-adds) and [which file to choose](docs/choosing-a-file.md).

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Documentation index](docs/index.md) | every page |
| [Quickstart](docs/quickstart.md) | build, check, first chat, Docker |
| [The fork](docs/fork.md) | what Dolerite adds and how it follows Basalt |
| [Benchmarks](docs/benchmarks.md) | speed against llama.cpp |
| [Configuration](docs/configuration/index.md) | each setting |
| [Building](docs/building.md) | tests and builds of selected models |
| [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md) | rules to change the code |

## Credits

Dolerite is built on [Basalt](https://github.com/jesdga95/basalt). To support its author, use
[Basalt's sponsor page](https://github.com/sponsors/jesdga95).

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started;
  [Infernix](https://github.com/Wallawalla47/Infernix) (Ian Ranson and contributors, Apache-2.0), whose kernels are
  adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); and
  [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert kernels
  are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Salty:** the animated Salty in the chat is [Cobble](https://github.com/DumiFlex/pixel-mascots), drawn by
  [DumiFlex](https://github.com/DumiFlex) (MIT).
- **Models:** [model credits](docs/about.md#model-credits).

## Licence

MIT, see [LICENSE](LICENSE).
