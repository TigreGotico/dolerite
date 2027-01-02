# Speed against llama.cpp
<!-- agent-hint
covers: how fast Dolerite and llama.cpp read and write on one RTX 5090
source: benchmarks/results/speed-rtx5090.json, benchmarks/results/long-chat-rtx5090.json
generated: the table, the notes on its rows and the speed alt texts, by docs/img/speed_table.py
verify: python3 docs/img/speed_table.py --check
see: models/dory2.md
-->

This page compares the read and write speed of Dolerite and llama.cpp on one card, with one user.

![Write speed on NVIDIA RTX 5090 (32 GB), 96 GB RAM: Dolerite is faster than llama.cpp in 23 of 28 cases, llama.cpp in 5.](img/speed-write.png)

![Read speed on NVIDIA RTX 5090 (32 GB), 96 GB RAM: Dolerite is faster than llama.cpp in 25 of 28 cases, llama.cpp in 3.](img/speed-read.png)

`img/plot_speed.py` makes these figures from `benchmarks/results/speed-rtx5090.json`.

## Results

"Write" is the generation of a reply. "Read" is the processing of a prompt.

<!-- speed-table:begin -->
Hardware: NVIDIA RTX 5090 (32 GB), 96 GB RAM. Unit: tokens per second.

Method: One user. write: mean of the second run of a code, a prose and a Portuguese prompt, 1,000 tokens each unless a note says otherwise. read: one prompt of about 15,000 tokens. Each engine has its best settings, with a drafter where the model has one.

Builds: Dolerite development builds; models that Dolerite takes unchanged from Basalt were measured with Basalt 0.11.0 or with Dolerite.

Dolerite writes faster in 23 of 28 rows and reads faster in 25 of 28 rows. llama.cpp is faster in the others.

| Rows | Count | Dolerite writes faster | Dolerite reads faster |
| :--- | ---: | ---: | ---: |
| Same file type in both columns | 19 | 18 | 18 |
| Other rows | 9 | 5 | 7 |

| Model | Bits | Dolerite file | Dolerite write | Dolerite read | llama.cpp file | llama.cpp write | llama.cpp read |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: | ---: |
| Qwen4-35B | 4 | NVFP4 | 661.1 | 30,595 | Q4_K_M | 281.0 | 13,117 |
| Qwen4-35B | 2 | Ora 2.6 | 546.0 | 18,817 | Ora 2.6 | 244.8 | 10,123 |
| Qwen4-35B | 3 | Ora 3.5 | 512.6 | 19,637 | Ora 3.5 | 228.3 | 9,824 |
| Dory 2.0 4B, 1 loop | 4 | NVFP4 | 446.0 | 10,129 | NVFP4 | 247.6 | 9,138 |
| Inkling 2 Mini | 2 | Ora 2.4 | 396.1 | 14,349 | Ora 2.4 | 266.6 | 6,838 |
| Mistral 5 Nano 95B | 4 | MXFP4 | 395.7 | 15,729 | 4-bit | 167.8 | 4,066 |
| Flint 1.1 | 4 | NVFP4 | 392.0 | 17,257 | NVFP4 | 312.4 | 17,102 |
| Inkling 2 Mini | 4 | NVFP4 | 352.3 | 20,580 | NVFP4 | 231.6 | 9,185 |
| Muse Glimmer 30B | 4 | NVFP4 | 351.4 | 15,872 | NVFP4 | 203.4 | 7,408 |
| Dory 2.0 4B, 2 loops | 4 | NVFP4 | 312.3 | 6,792 | NVFP4 | 168.5 | 6,265 |
| Qwen3.8 Flash-Next 125B | 3 | IQ3_XXS | 309.0 | 10,601 | IQ3_XXS | 159.1 | 4,261 |
| Nemotron Cascade 3 30B | 4 | NVFP4 + DFlash 2 | 344.2 | 16,862 | Q4_0 | 421.1 | 21,406 |
| Dory 2.0 4B, 4 loops | 4 | NVFP4 | 233.4 | 4,103 | NVFP4 | 102.8 | 3,834 |
| Qwen3.8 Flash-Next 125B | 4 | IQ4_XS | 226.0 | 10,415 | IQ4_XS | 146.7 | 4,015 |
| Hy4.1-flash | 3 | STQ 3.0 | 86.3 | 4,338 | IQ3_XXS | 57.0 | 1,664 |
| Step 3.7 Flash | 3 | IQ3_XXS | 84.2 | 3,197 | IQ3_XXS | 81.9 | 2,848 |
| ERNIE 5.5 Flash | 3 | STQ 2.75 | 64.7 | 2,430 | IQ3_XXS | 24.1 | 649 |
| Ornith 1.5 122B | 4 | NVFP4 | 57.5 | 3,534 | IQ4_XS | 71.9 | 3,692 |
| DeepSeek V4.1 Flash | 2 | IQ2_XXS | 46.0 | 1,569 | IQ2_XXS | 38.0 | 1,144 |
| Mistral 5 Flash 422B | 2 | IQ2_XXS | 45.7 | 1,401 | IQ2_XXS | 29.2 | 345 |
| Hy4.1-flash | 4 | NVFP4 | 37.1 | 2,323 | IQ4_XS | 46.6 | 1,589 |
| Xing4.1 Flash 285B | 2 | IQ2_XS | 32.7 | 1,397 | 2-bit | 34.3 | 855 |
| GLM-5.3-Flash 320B | 3 | IQ3_XXS | 20.7 | 630 | IQ3_XXS | 17.9 | 381 |
| Mistral 5 Flash 422B | 3 | 3-bit | 18.8 | 469 | IQ3_XXS | 12.5 | 207 |
| Ling 3.3 Flash 560B | 3 | IQ3_M | 9.7 | 54 | IQ3_M | 8.6 | 428 |
| MiniMax M3.1 Flash | 3 | IQ3_XXS | 7.9 | 416 | IQ3_XXS | 9.0 | 263 |
| Amazon Ergo 1.1T | 2 | IQ2_XXS | 3.3 | 330 | IQ2_XXS | 3.0 | 102 |
| GLM-5.4 754B | 2 | IQ2_M | 2.3 | 99 | IQ2_M | 1.6 | 91 |
<!-- speed-table:end -->

## Long chats

The figure shows how the write speed changes with the length of the prompt before the reply.

![Write speed after prompts of up to about 31,000 tokens. Nemotron Cascade 3 in Dolerite with and without a drafter, and in llama.cpp. Qwen4-35B, Mistral 5 Nano and Muse Glimmer in Dolerite.](img/long-chat.png)

`img/plot_long_chat.py` makes this figure from `benchmarks/results/long-chat-rtx5090.json`.

- Left: greedy, 300 tokens of one essay. llama.cpp is commit 7635c1fd4 without a drafter. The numbers are in
  [Nemotron 3](models/nemotron-3.md#speed).
- Right: temperature 0.6, 600 tokens, second run, each model with its usual drafter. llama.cpp was not measured here.
- The two panels use different methods. Do not compare a line of one panel with a line of the other.

## Limits

- The speed result file does not record the llama.cpp version.
- The two engines do not always load the same file. The file columns give each one.
- The numbers measure speed only. For the quality of a pack, see [precision](precision/index.md).
- A model that Dolerite takes unchanged from Basalt shows Basalt's speed, not a change of this fork.
<!-- speed-limits:begin -->
- Nemotron Cascade 3 30B: the Dolerite values are the mean of two complete runs. They are from a build without the faster decode of Nemotron, thus they are probably a little low.
- Step 3.7 Flash: Dolerite was measured with `--vram-reserve-mib 1000`. With the default reserve it writes 79.6 and reads 3,142 tokens per second.
- Step 3.7 Flash: the Dolerite values are the mean of two complete runs, with each reserve.
- Xing4.1 Flash 285B: Dolerite was measured with `--vram-reserve-mib 400`. With the default reserve it writes 31.8 and reads 1,402 tokens per second.
- Ling 3.3 Flash 560B: each engine wrote 250 tokens for each prompt.
- Amazon Ergo 1.1T: each engine wrote 250 tokens for each prompt.
- GLM-5.4 754B: each engine wrote 250 tokens for each prompt.
<!-- speed-limits:end -->

## Update the numbers

Edit a result file, then run:

```sh
python3 docs/img/speed_table.py
python3 docs/img/plot_speed.py
python3 docs/img/plot_long_chat.py
```

The plot scripts need matplotlib. `tools/test_docs.py` fails when a page or the data of a figure differs from a result
file.

---
[← The fork](fork.md) · [Home](index.md) · [Dory 2.0 4B →](models/dory2.md)
