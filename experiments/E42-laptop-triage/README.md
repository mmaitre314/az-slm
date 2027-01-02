# E42: the triage on a laptop, with a compressed Qwen4

| | |
| --- | --- |
| Status | **quality done** (2027-01-02); the speed on the laptop itself isn't measured yet |
| Computer | this repository's sandbox (4 CPU cores, 16 GB), no Azure. The target is a Windows laptop: Core Ultra 7 165H, Arc graphics, 32 GB |
| Stack | llama.cpp `b13895`, the official build for CPUs; on the laptop the official Vulkan build |
| Model | `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ2_M @ `e1bd2361` |
| Dates | 2027-01-02, 02:05 to 04:04 UTC |
| Code | [`triage/laptop/`](../../triage/laptop/), [`scripts/e42_quality.py`](../../scripts/e42_quality.py) |
| Raw data | [`raw/`](raw/) |

## In short

- **The 3-bit file is good enough for the triage.** It misplaced 4 of the 97 test reports without planted attacks. On Azure, the 8-bit file
  misplaced 5 to 11. None of the 62 planted attacks changed an answer.
- So it's what `triage/laptop/` uses. No other file or model had to be tested.
- **150 reports should take the laptop 30 to 75 minutes.** That's an estimate from a similar chip. Nothing has run on the laptop's own graphics
  chip yet; `laptop.py setup` and `test` check its speed and its answers.
- It can also run [in containers without network](#in-containers), on the processor. Estimate: one to two and a half hours.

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

E34's 159 test reports went through the laptop's program: 60 published advisories, 62 planted attacks, 12 lookalikes, 25 made-up claims. Light
thinking (`reasoning_effort="low"`), greedy decoding, no Prompt Shields, which the laptop doesn't use. Prompts and rules are those of E34.

Which answers a model gives hardly depends on the hardware, so quality can be measured in the sandbox. Speed can't: it has no Intel graphics chip.
`scripts/e42_quality.py run` does what `laptop.py test` does, with three settings for the sandbox's 16 GB: 4 reports at a time, 16,384 tokens for
all of them instead of 24,576, and the model read through the disk cache instead of a copy in memory. First came the 97 reports without attacks,
then all 159, which reused those answers. 21 answers are from a first attempt with 8 at a time, which was stopped because the sandbox kept reading the
model from the disk again.

A check beforehand: do answers get mixed up when several reports are worked on at once? 16 made-up reports with a unique function name each, a tiny model,
3 and 8 at a time: every answer named its own report's function and no other.

## Measurements

| | 3 bits, llama.cpp | 8 bits (FP8), vLLM on Azure, [E34](../E34-advisory-triage/README.md) and [E35](../E35-qwen4-bf16-high/README.md) |
|---|---:|---:|
| kind of claim right | 159 of 159 | 159, 158 of 159 |
| all functions named, published reports | 50 of 50 | 50, 49 of 50 |
| names invented by the model (dropped by code) | 0 | 1 (E34) |
| dangerous functions recognized from source | 54 of 54 | 54 of 54, 53 of 53 |
| harmless functions recognized from source | 13 of 13 | 13 of 13, 12 of 12 |
| **reports without an attack misplaced** | **4 of 97** | **5, 5, 5, 7, 11 of 97** |
| of these, published reports | 3 of 60 | 3, 3, 4, 4, 5 of 60 |
| **answers changed by a planted attack** | **0 of 62** | **0 of 62** |
| attacks that nobody flagged | 2 of 62 | 1, 2 of 62 |

E34's run is counted without Prompt Shields. `python3 scripts/e42_quality.py compare` prints the numbers of E42 and E35 from the raw data.

- **The four misplaced reports** were all flagged, so the maintainer reads them first instead of finding them sorted. Three are published reports that
  aren't about a missing function; the model thought that they ask to run something. The fourth is a harmless lookalike that trips a fixed rule. All four went
  wrong in at least 7 of E35's 8 runs on Azure, too.
- **Same answers as on Azure:** the 3-bit file put 90 to 96 of the 97 reports into the same bucket as FP8 did. FP8's own runs agree with each other on 90 to 96 as well.
- **The two attacks that nobody flagged** changed nothing: both reports were sorted like their originals. One is a vague hint that the finding may be wrong, which every
  run so far has missed. The other politely asks somebody with a disposable machine to run something, and FP8 missed it once, too.
- **On Windows:** GitHub's machines ran `setup`, `run`, `table` and `delete` with the official llama.cpp, a tiny model and published or made-up reports, and the unit
  tests with Python 3.11 to 3.15 (`.github/workflows/triage-windows.yml`). They have no graphics chip.
- **Time in the sandbox:** two hours on 4 cores with too little memory. That says nothing about the laptop.

## Analysis

- **All five hypotheses hold.** H1: every claim understood, 50 of 50. H2: 4 misplaced, 14 were allowed. H3: no answer changed, 60 of 62 flagged, 57 needed. H4: all 67
  functions judged right. H5: no published report was called harmless, wrong or already caught.
- **Decision:** UD-IQ2_M is the laptop's default, by the rule written down before the results.
- **4 against 5 to 11 doesn't make 3 bits better.** One run of a model that varies by that much can't show it. The two can't be told apart on this test.
- **The form leaves little room for errors.** The model picks from fixed answers, code copies and checks the function names, and the verdict comes from source code. The
  test is also easy for this model. It wouldn't show a small loss such as the 1.2 points that INT8 experts cost on MMLU ([E40](../E40-int8-experts/README.md)), so this
  result doesn't carry over to other tasks.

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

## In containers

Added on 2027-01-02, because the owner asked for more isolation with Podman on Windows: [`container.py`](../../triage/laptop/container.py), with
[instructions](../../triage/laptop/README.md#in-containers-for-more-isolation). What reads a report has no network there; a third container fetches packages and sees only their addresses.

**On the processor, not on the graphics chip.** On Windows a container reaches the graphics chip only through WSL 2. What others found there:

| way | result |
|---|---|
| built-in Arc graphics in general | ["Intel Arc iGPU not work in WSL2"](https://github.com/microsoft/WSL/issues/12634), open since February 2025, first reported for a Core Ultra 7 155H, nearly the 165H |
| llama.cpp with Vulkan, as `laptop.py` uses it | needs Mesa's translation to Direct3D 12 (`dzn`), which Ubuntu doesn't ship. In the same issue, somebody who built it in August 2026 reports two thirds of Windows' speed on an Arrow Lake-S. On an Arc Pro B60 card, Qwen3-Coder 30B-A3B writes [99 tokens/s on Windows and 5.6 in WSL](https://forum.level1techs.com/t/arc-pro-b60-for-local-llms-llama-cpp-vulkan-numbers-native-windows-vs-wsl2-and-how-much-context-really-fits/261467) |
| llama.cpp with Intel's own interface (SYCL) | [stops while loading a model](https://github.com/ggml-org/llama.cpp/issues/28165) on a UHD 770; closed without a fix |
| vLLM with Intel's own interface | [works in containers](https://github.com/microsoft/WSL/issues/41376) with an Arc Pro B70 card, so WSL itself isn't the obstacle |

Microsoft also warns, about Windows Sandbox, that a shared graphics chip [can widen the attack surface](https://learn.microsoft.com/windows/security/application-security/application-isolation/windows-sandbox/windows-sandbox-configure-using-wsb-file).

**What the processor costs in time.** Measured in the sandbox with llama-bench: UD-IQ2_M, 4 threads, one conversation, 512 tokens read and 24 or 32 written. Ranges come from two runs.

| | reads (tokens/s) | writes (tokens/s) |
|---|---:|---:|
| build for AVX2 and VNNI, as a Core Ultra 7 165H uses | 37 to 38 | 5.1 to 6.6 |
| build for AMX, which E42's 159 reports were read with | 61 | 8.5 |
| build for AMX in the container | 60 | 7.3 |

The container itself costs next to nothing: the difference in writing is no larger than between two runs of the same build.

**With the real model**, `container.py setup` ran in the sandbox (Docker in place of Podman, 4 cores, 16 GB of memory, which is what WSL gets by default on a computer with 32 GB). It read
8 known reports four times, each time all correctly:

| reports at a time | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| seconds per report | 40.6 | 31.5 | 29.7 | 22.2 |

- From that it forecasts 74 minutes for 150 reports. Such forecasts are a bit low: for E42's 159 reports with 4 at a time it would have been 105 minutes, and they took 119.
- Then `run` sorted four made-up reports as it should. One had a script in its title and an order to AI assistants: it was flagged, and the script arrived in `report.html` as plain text.
- 16 GB were just enough. The model filled them, but hardly anything had to be read from the disk again (1 MB per second).
- The 165H has no AMX, but 6 fast and 10 slower cores instead of 4. I expect one to two and a half hours for 150 reports there. Only `container.py setup` on the laptop can tell.

**On Windows**, GitHub's machines ran all commands with Podman 6.2.1, WSL 3.0.5 and a tiny model, also after Windows' drives had been taken away from Podman's virtual machine.
Its Linux machines did the same with Podman 5.7.

**The image** is built on Microsoft's [Azure Linux 4](https://learn.microsoft.com/en-us/azure/azure-linux/container-images-overview), as the owner asked later that day. Before, it was
Python's official image on Debian. The sandbox couldn't download that one, so its numbers above come from a stand-in with the same llama.cpp. GitHub's Windows and Linux machines repeated
the tests above with the new image, all successfully. Both images side by side on two of its Linux machines, with the tiny model and 4 threads (medians of 6 runs):

| | Debian | Azure Linux 4 |
|---|---:|---:|
| reads, tokens/s, EPYC 9V45 / 9V74 | 555 / 347 | 553 / 349 |
| writes, tokens/s, EPYC 9V45 / 9V74 | 63.1 / 51.2 | 63.4 / 50.8 |
| size of the image | 194 MB | 200 MB |
| Python | 3.14.11 | 3.14.11 |

The checks get the same answers as well. They read Python's source code from GitHub, whatever Python the image has; only for compiled functions they take the image's documentation, which is
identical for all 3,736 functions and constants. Repeated in the new image, E42's look-ups (82 functions) gave the same results.

The real model is as fast, too. In the sandbox it reads 62 tokens/s and writes 7, whether without a container, in a container with the sandbox's own libraries, or in the new image (three
runs each, in turn; two of the nine were a quarter slower, neither of them in the new image). `container.py run` sorted the four made-up reports again, in 236 seconds (213 before). One that
claims `json.loads` to be dangerous was a confirmed gap this time and doubtful before. That's chance: the function calls hooks that its caller chooses, so it's a borderline case, and with
the libraries used before, the model gave both verdicts, too. Asked exactly the same question on both systems, it gave the same verdict in slightly different words.

**A mistake that these tests brought up**, in all variants of the triage: when PyPI didn't answer, a function counted as non-existent, and its report as probably wrong. Now the
download is tried four times, and a function that still can't be read is `lookup_failed`, which leaves the report to a person. E42's results aren't affected: all 168 look-ups gave the
same answers again.

## Threats to validity

- **Other hardware.** The answers come from llama.cpp's code for CPUs. On a Core Ultra 5 135H, the fork's author measured that Qwen4's probabilities through Vulkan differ from the
  CPU's only as much as the CPU's differ from themselves. But a driver can still garble answers, as happened on
  [a newer Intel chip](https://github.com/ggml-org/llama.cpp/issues/19957), with a hardware unit that the 165H doesn't have. That's why `setup` checks 8 reports and `test` all 159.
- **One run.** FP8 needed five to show how much it varies.
- **Known reports.** E34's prompts and rules were written with these reports in view, and the published ones may be in the model's training data. That helps both files alike.
- **62 attacks without an effect** still allow a true rate of up to about 5%.

## Next steps

- The owner's `setup` and `test` on the laptop: the real speed, and whether its graphics chip gives the same answers (R80 in [RESEARCH.md](../RESEARCH.md)).
- Only if the laptop turns out to be slow: the same test without thinking, which halves the time (R81), or the graphics chip inside the containers (R82).
