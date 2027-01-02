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
