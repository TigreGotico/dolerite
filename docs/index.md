# Dolerite documentation
<!-- agent-hint
covers: the reading order of the docs
source: docs/
generated: no
verify: python3 tools/check_docs.py docs/index.md
see: quickstart.md
-->

Dolerite runs large language models on your own NVIDIA Blackwell GPU. It is a fork of Basalt that runs more models.

![Write speed on NVIDIA RTX 5090 (32 GB), 96 GB RAM: Dolerite is faster than llama.cpp in 22 of 27 cases, llama.cpp in 5.](img/speed-write.png)

Some rows compare different file types, and some models are Basalt's, measured with Basalt or Dolerite.
Step 3.7 Flash writes faster only with a [memory reserve that is smaller than the default](models/step-3-7-flash.md).
[Benchmarks](benchmarks.md) gives each file.

## Quickstart

```sh
git clone -b dev https://github.com/TigreGotico/dolerite
cd dolerite
cmake --workflow --preset release
```

Then [load a model](quickstart.md#load-qwen4).

## Dolerite pages

The model pages are for the models that this fork adds. A model that the fork adds and that has no precision page here has
no quality measurement.

| Page | What you get there |
| :--- | :--- |
| [Quickstart](quickstart.md) | build, check, first chat, Docker, video |
| [The fork](fork.md) | what Dolerite adds, what stays compatible, how to report a problem |
| [Benchmarks](benchmarks.md) | read and write speed against llama.cpp |
| [Choosing a file](choosing-a-file.md) | what the quant names mean and which file fits your machine |
| [Dory 2.0 4B](models/dory2.md) | pack, loop options, memory and speed |
| [Dory 2.0 precision](precision/dory2.md) | where it rounds and its quality against BF16 |
| [Amazon Ergo](models/ergo.md) | pack, layers and memory on a 32 GB card |
| [Flint 1.1](models/flint.md) | pack, architecture and chat form |
| [Flint 1.1 precision](precision/flint.md) | where it rounds and its quality against BF16 |
| [GLM-5.4](models/glm54.md) | the looped model, its pack and parity checks |
| [Ling 3.3 Flash](models/ling-3-3-flash.md) | pack, layers and limits |
| [MiniMax M3.1 Flash](models/minimax-m3-1-flash.md) | pack, block sparse attention and limits |
| [Mistral 5 (Nano and Flash)](models/mistral5.md) | the packs of both; [Nano precision](precision/mistral5.md); Flash precision is not measured |
| [Nemotron 3](models/nemotron-3.md) | layers, pack and drafting |
| [Nemotron 3 precision](precision/nemotron-3.md) | where it rounds and how it compares with a reference |
| [Step 3.7 Flash](models/step-3-7-flash.md) | pack, limits and differences from llama.cpp |
| [Step 5 Preview](models/step-5-preview.md) | pack, sparse indexer and memory |
| [Xing4.1 Flash](models/xing41.md) | pack, limits and parity checks |
| [About](about.md) | who builds Dolerite and Basalt, and the model credits |

## Pages from Basalt

These pages come from Basalt. They keep Basalt's text, so a release or a clone address in them can name Basalt's
repository. [The fork](fork.md) says what differs.

| Topic | Pages |
| :--- | :--- |
| Setup | [install a Basalt release](install.md), [platforms](platforms.md), [Arm64](arm64.md), [building](building.md) |
| Run | [running](running.md), [web console](console.md), [API](api.md), [metrics for sizing](metrics.md) |
| Configure | [configuration](configuration/index.md), [examples](configuration/examples.md), [GPUs](configuration/gpus.md), [placement](configuration/placement.md), [models and the router](configuration/models.md), [sampling](configuration/sampling.md), [adapters](configuration/adapters.md), [adaptive reasoning](configuration/adaptive.md), [documents](configuration/documents.md), [image sources](configuration/image-sources.md), [configuration check](configuration/config-check.md), [doctor report](configuration/doctor-json.md), [diagnostics](configuration/diagnostics.md) |
| Models | [all models](models/index.md), [model file](model-file.md), [file format changes](basalt-file-changelog.md) |
| Quality | [precision](precision/index.md) |
| Engine | [adding a model](architecture/adding-a-model.md), [serving](architecture/serving.md), [batching](architecture/batching.md), [continuous batching](architecture/continuous.md), [more GPUs](architecture/multi-gpu.md), [platform code](architecture/platform-code.md) |
| Project | [changelog](changelog/index.md), [community runs](community.md), [community auto-merge](ci/community-automerge.md), [release manifest](release-manifest.md) |
