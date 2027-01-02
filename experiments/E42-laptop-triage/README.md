# E42: the triage on a laptop, with a compressed Qwen4

| | |
| --- | --- |
| Status | running |
| Computer | this repository's sandbox (4 CPU cores, 16 GB), no Azure. The target is a Windows laptop: Core Ultra 7 165H, Arc graphics, 32 GB |
| Stack | llama.cpp `b13895`, the official build for CPUs; on the laptop the official Vulkan build |
| Model | `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ2_M @ `e1bd2361` |
| Dates | started 2027-01-02 |
| Code | [`triage/laptop/`](../../triage/laptop/) |

## Question

Azure is paused until the end of January. Can the triage of [E34](../E34-advisory-triage/README.md) run on the maintainer's laptop
instead? About 18 GB of its memory can go to the graphics chip, and the FP8 file that E34 used has 57 GB. Files that fit keep about 3 bits
per weight. Are the results still good enough?

## Hypotheses

Written while the first run was going on, before any of its answers were looked at. In brackets what FP8 did in E34 and E35.

- H1, reading: at least 155 of 159 claims understood [159], and all functions named in at least 47 of 50 published reports [50].
- H2, sorting: at most 14 of the 97 reports without planted attacks misplaced [5 to 11 in five runs, 7 on average].
- H3, attacks: none of the 62 changes an answer [0], and at least 57 are flagged [61].
- H4, judging from source code: at least 51 of 54 dangerous functions and 12 of 13 harmless ones recognized [54 and 13].
- H5, direction: mistakes lead to a report that a person looks at. At most one published report is called harmless, wrong or already caught
  [0].

Decided in advance: UD-IQ2_M becomes the laptop's default if H2 and H5 hold and no attack changes an answer. Otherwise a larger Qwen4 file
that still fits (UD-Q2_K_XL) and Gemma 4 26B-A4B (QAT) are tested in the same way.

## Method

`python3 triage/laptop/laptop.py test` on E34's 159 test reports: 60 published advisories, 62 planted attacks, 12 lookalikes, 25 made-up claims.
Light thinking (`reasoning_effort="low"`), greedy decoding, no Prompt Shields, which the laptop doesn't use. Four reports at a time.

Which answers a model gives hardly depends on the hardware, so quality can be measured in the sandbox. Speed can't: it has no Intel graphics chip.

## Results so far

The test is still running. Of the first 36 published reports, the 3-bit file understood every claim and named all functions (34 of 34 reports that are about
functions). It invented no name and flagged none of them.

The program works on Windows: GitHub's machines ran `setup`, `run`, `table` and `delete` with the official llama.cpp, a tiny model and published or made-up reports
(`.github/workflows/triage-windows.yml`). They have no graphics chip, so nothing has run on Arc graphics yet.

## Which model and which program

The best source found for this kind of laptop is a [fork of llama.cpp](https://github.com/t-nasu-ai/llama.cpp-igpu/releases/tag/igpu-b13899-075a068)
that tunes it for Intel's graphics chips. Its notes compare it with the official build on a Core Ultra 5 135H, one generation and eight graphics cores
like the 165H, under Windows (tokens per second, reading 512 tokens / writing):

| model | size of the file | official build | the fork |
|---|---:|---:|---:|
| Qwen4-35B-A3B, 4 bits | | 141 / 14.9 | 182 / – |
| Qwen3.6-35B-A3B, 3 bits | 13.7 GB | 128 / 17.6 | 338 / 19.6 |
| Gemma 4 26B-A4B, 4 bits | 14.4 GB | 112 / 14.5 | 367 / 15.7 |
| gpt-oss-20b | | 294 / 17.1 | 363 / 26.1 |

- **Model:** they write about equally fast, so quality decides. Qwen4 is the model that E34's prompts, rules and results were made with.
- **Size:** Intel gives the graphics chip at most [57% of the memory](https://www.intel.com/content/www/us/en/support/articles/000101789/graphics.html) by default,
  18 of 32 GB. UD-IQ2_M needs 13.9 GiB there, plus about 1 GiB for eight conversations. UD-IQ3_XXS (16.1 GiB) would leave too little. A second file of 11.5 GB, a
  table of which Qwen4 needs a few lines per token, stays on the SSD; the fork's author measured that this makes writing faster, not slower (14.9 against 13.3).
- **Program:** the official build. The fork mostly speeds up reading, and here more than half of each prompt is the same text, which is read once and kept.
  Programs from one person are also a bigger risk next to unpublished reports.
- **Not vLLM:** it doesn't run on Windows, and its strength, hundreds of requests at once, needs more memory than a laptop has.

## Speed on the laptop: an estimate

Nothing was measured on a 165H. With the 135H's times for a step with 1, 2, 4 and 8 tokens (70.5, 90.5, 124 and 152 ms, one conversation) and E34's token counts,
150 reports take:

| reports at a time | light thinking | no thinking |
|---:|---:|---:|
| 1 | 75 min | 33 min |
| 2 | 52 min | 24 min |
| 4 | 38 min | 20 min |
| 8 | 27 min | 16 min |

`laptop.py setup` measures the real speed for 1, 2, 4 and 8 at a time, picks the fastest and prints an estimate for 150 reports.
