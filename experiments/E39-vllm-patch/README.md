# E39: The faster search as a change to vLLM itself

| | |
| --- | --- |
| Status | done, but the speed test of the model has to be repeated before anything can be submitted: its complete output is lost ([below](#the-model)) |
| VMs | `vp-a` (northcentralus) and `i8-a` (swedencentral), both on fast hosts, `Standard_E16ds_v6`: 8 cores, 16 vCPUs, Xeon Platinum 8573C, 128 GiB, Regular |
| Dates | 2026-12-28 and 29 |
| Cost of the experiment | about $7.50 (5.7 hours of VM time) |
| Code | vLLM main at `32a5b8bc` (on `vp-a`) and `dfca3785` (on `i8-a`), both of 2026-12-28, built as its release images are (CMake `RelWithDebInfo`, Python 3.14.11, torch 2.14.0+cpu) |
| Patches, PR texts, how to submit | [`amx_search/vllm-patch/`](../../amx_search/vllm-patch/) |
| Raw data | [`raw/`](raw/) |

## Question

[amx_search/](../../amx_search/) makes Qwen4 read long texts up to 2.5 times as fast, as an add-on that vLLM loads. Can the same be done
in vLLM's own source, in its style, with its helpers and tests, and also for CPUs without AMX and for the other model that uses these
two functions, DeepSeek V4? (R65)

## What it has to achieve

Set in [RESEARCH.md](../RESEARCH.md) (R65) before the work began: the same picks as today, a prompt of 256,000 tokens read at least 1.4
times as fast, and one of 1M at least 2.5 times.

Added while the patches were written, each before its measurement: writing must not get slower, whatever the number and the lengths of the
requests; CPUs without AMX must gain, too; and all of vLLM's tests of these functions must pass, the new tests also with the old code.

## Method

1. **Build** (`bench/e39_setup.sh`): vLLM's CPU backend from source, and one library of kernels for each version: main, each patch alone,
   and both.
2. **Tests** (`bench/e39_tests.sh`): vLLM's two test files for these kernels with every library, the new tests also with main's
   kernels, vLLM's model test for Qwen4 on CPU with both patches, and vLLM's `pre-commit` checks.
3. **Kernels alone** (`bench/e39_kernels.py`): one call of each function as the model makes it, with random numbers of the right shape: 11
   cases for Qwen4 (reading at three depths, writing with 1 to 256 requests of equal and of mixed length) and 3 in DeepSeek V4's layout, on
   8 threads. Main, each patch alone, and both take turns in 3 rounds, with 4 counted calls per case and round for reading and 24 for writing. Then
   without AMX (`ONEDNN_MAX_CPU_ISA=AVX512_CORE_BF16`), 2 rounds. The first two calls of each case aren't counted. The picks of up to 64 rows per
   case are compared with main's.
4. **The model** (`bench/e39_serve.sh`): Qwen4-35B-A3B FP8 with `vllm serve` and `vllm bench serve`, random prompts one at a time: 4 of
   16,000 tokens, 2 of 128,000 and 1 of 256,000. Main, each patch alone, and both.
5. **Deep in a long text** (`bench/e39_depth.sh`): one step of 8,000 tokens after 0 to 1,032,000 earlier ones, which are random numbers in the
   cache, as in [E37](../E37-context-size/). Main and both, each step twice. Reading a whole text of 1M tokens is calculated from these steps.
6. **Accuracy:** GSM8K through `lm_eval` with 50 worked examples in the prompt, about 10,000 tokens, so that the search matters.
   250 questions, 64 at a time, main and both. Then main a second time, to see how many answers change by themselves.

Step 4 ran on `vp-a`, 5 and 6 on `i8-a`, 1 to 3 on both. `python3 bench/e39_report.py kernels|short|serve|depth experiments/E39-vllm-patch/raw` prints the
tables.

## Measurements

### Tests

| kernels | tests | result |
| --- | --- | --- |
| main | main's | 131 passed |
| patch 1 | + 4 new | 135 passed |
| patch 2 | + 2 new | 133 passed |
| both | + 6 new | 137 passed |
| main | + 6 new | 137 passed |
| both | model test for Qwen4 on CPU | 3 passed |

The first five were run on both VMs, so on both commits, with the same result. All hooks of vLLM's `pre-commit` that apply to the changed files passed (18),
and changed nothing.

### Kernels alone

Milliseconds per call, medians (`e39_report.py kernels` also prints the ranges and both patches together):

| case | search: main | patch 1 | patch 1 without AMX | choice of the 512: main | patch 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| reading 8,192 tokens, 16,000 tokens of context | 80.7 | 4.63 (17×) | 32.7 (2.5×) | 107 | 28.3 (3.8×) |
| reading 1,024 tokens, 131,000 of context | 91.9 | 5.37 (17×) | 41.4 (2.2×) | 30.8 | 8.61 (3.6×) |
| reading 128 tokens, 1M of context | 93.9 | 5.93 (16×) | 41.8 (2.2×) | 11.0 | 3.08 (3.6×) |
| writing, 1 request with 1M tokens | 0.76 | 0.62 (1.23×) | 0.94 (0.81×) | 0.67 | 0.12 (5.9×) |
| writing, 1 request with 16,000 | 0.016 | 0.015 (1.07×) | 0.021 (0.76×) | 0.085 | 0.010 (8.5×) |
| writing, 64 requests with 40,000 each | 1.87 | 1.56 (1.20×) | 2.35 (0.79×) | 1.23 | 0.34 (3.6×) |
| writing, 256 requests with 7,000 each | 1.35 | 1.25 (1.08×) | 1.81 (0.75×) | 2.28 | 0.54 (4.2×) |
| writing, 64 requests about the same 1M | 47.0 | 2.98 (16×) | 20.9 (2.2×) | 6.33 | 1.25 (5.1×) |
| writing, 64 requests of mixed length, up to 40,000 | 1.32 | 0.86 (1.53×) | 1.28 (1.03×) | 1.01 | 0.30 (3.4×) |
| writing, 256 requests of mixed length, up to 7,000 | 0.76 | 0.66 (1.15×) | 1.09 (0.69×) | 1.49 | 0.32 (4.7×) |
| writing, 8 requests of mixed length, up to 262,000 | 1.38 | 0.81 (1.71×) | 1.25 (1.11×) | 0.30 | 0.061 (4.9×) |
| DeepSeek V4's layout, reading | 717 | 9.94 (72×) | 81.6 (8.8×) | 3.14 | 3.25 (0.97×) |
| DeepSeek V4's layout, writing, 16 requests | 22.5 | 0.95 (24×) | 3.18 (7.1×) | 0.24 | 0.25 (0.97×) |
| DeepSeek V4's layout, writing, 1 request | 5.62 | 0.23 (25×) | 0.79 (7.1×) | 0.19 | 0.20 (0.93×) |

A step that writes makes 10 calls of each function, one per layer with sparse attention. Main takes the same time with and without AMX.

The picks were the same in 603 of 603 rows, with each patch alone and with both, with and without AMX. The scores differ by at most 0.3
millionths of the largest one in the row.

The choice of the 512 with other orders of the scores (1,024 rows of 32,768): ascending, where every score beats all before it, 203 ms with main and 7.0 with
patch 2; all equal, 7.7 and 4.7.

These numbers are from the second VM (`i8-a`). [`raw/first-vm/`](raw/first-vm/) has the first measurement, on `vp-a`. For reading, both VMs agree within
1 to 11%. For writing, the first one had only 4 counted calls per case and round, too few: the times settle after about the fourth call, and one round was
disturbed. There, patch 1 alone looked up to 13% slower than main; measured properly, it takes 7 to 41% less time.

### The model

Mean time to the first token of the answer in seconds, one request at a time, on `vp-a`:

| prompts | main | patch 1 | patch 2 | both |
| --- | ---: | ---: | ---: | ---: |
| 4 × 16,000 tokens | 31.5 | 29.9 (1.05×) | 30.0 (1.05×) | 28.2 (1.12×) |
| 2 × 128,000 tokens | 324.6 | 270.9 (1.20×) | lost | 238.2 (1.36×) |
| 1 × 256,000 tokens | 783.6 | 562.5 (1.39×) | not planned | **489.4 (1.60×)** |

Compared with patch 1 alone, both patches together are 1.06, 1.14 and 1.15 times as fast. Every further token took 100 to 108 ms, in no order. Each
combination ran once; only the prompts of 16,000 tokens ran twice with both patches, and took 28.2 and 28.7 s.

**Part of this test is lost.** At 02:15 UTC on 2026-12-29 Azure disabled the subscription and stopped the VM, most likely because the monthly credit was used
up. That wiped the local disk with the complete output, while patch 2 was reading its prompts of 128,000 tokens. The numbers above come from log lines that a
watch outside the VM had copied ([`raw/serve-watch.txt`](raw/serve-watch.txt)). vLLM wants to see the complete output with a pull request.

**Deep in a long text.** Seconds for one step of 8,000 tokens, with the parts that the patches change:

| earlier tokens | main | search | choice | both patches | search | choice | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 14.3 | 0.37 | 0.92 | 13.4 | 0.02 | 0.15 | 1.07× |
| 16,000 | 16.7 | 1.11 | 1.78 | 14.2 | 0.08 | 0.37 | 1.17× |
| 64,000 | 20.3 | 3.70 | 2.32 | 15.2 | 0.28 | 0.56 | 1.34× |
| 128,000 | 24.5 | 7.35 | 2.75 | 15.6 | 0.53 | 0.73 | 1.57× |
| 256,000 | 32.9 | 14.6 | 3.50 | 16.9 | 1.05 | 0.94 | 1.95× |
| 512,000 | 49.0 | 29.1 | 4.87 | 18.2 | 1.98 | 1.31 | 2.69× |
| 1,032,000 | 81.2 | 58.6 | 7.46 | 21.1 | 3.96 | 2.04 | **3.85×** |

What these steps add up to for a whole text, in minutes. For 16,000 to 256,000 tokens this calculation is within 4% of the times measured above, on the other VM:

| tokens | main | both patches | |
| ---: | ---: | ---: | ---: |
| 128,000 | 5.3 | 4.0 | 1.33× |
| 256,000 | 12.9 | 8.3 | 1.55× |
| 512,000 | 34.6 | 17.6 | 1.96× |
| 1,048,000 | 107 | **39.7** | **2.70×** |

**Accuracy.** GSM8K with 50 examples in the prompt: 227 of 250 right (90.8%) with main and with both patches. Each got 7 questions right that the other
missed, and 21 of the 250 answers differ. That isn't the patches' doing: a second run of main on the same VM changed 22 answers (223 right, 89.2%). FP8's
answers depend a little on which requests share a step ([E35](../E35-qwen4-bf16-high/)), and that changes from run to run.

## Analysis

**All criteria of R65 are met.** The picks are the same in all 603 compared rows, a prompt of 256,000 tokens is read 1.60 times as fast (needed: 1.4), and one of
1M tokens 2.7 times (needed: 2.5). The last number is calculated from single steps. Reading the whole text with both builds would have taken two and a half
hours more.

**Each patch pays on its own.** What patch 1 saves grows with the text, because every token is compared with everything before it: 0.35 s in a step of
8,000 tokens at the beginning of a text, 13.6 s after 256,000 tokens. What patch 2 saves grows more slowly, from 0.8 to 2.6 s.

**Writing doesn't get faster or slower** in a way that this test can show: 0.10 s per token with one request, with and without the patches. The search is a tiny part
of such a step.

**Two things make the search faster, and the run without AMX separates them.** Loading a page once for all tokens that read it gives 2.2
to 2.5 times the speed. Multiplying with AMX instead of AVX-512 gives another 7 times. Both pay most when several tokens read the same
page: when a prompt is read, or when many requests ask about one text. When every request writes with its own text, each page is packed for
a single token. With AMX the search is still a little faster than before, without it up to 0.5 ms per call slower.

**DeepSeek V4 gains the most, 72 times**, because main loads and converts each of its 64 queries again for every key. With Qwen4's 4
queries, main keeps them in registers.

**The choice of the 512 best was the larger part for short prompts.** With 16,000 tokens of context it took 107 ms per call, and the search
81.

**Requests of mixed length almost got slower.** The first version split the pages into one block per core. All my test cases had requests of
equal length, and in those it was fine. A review of the code showed the gap, and with mixed lengths the search was 38 to 82% slower than
main: the pages that only the longest texts reach all went to the last cores, which had little to do, while the first ones did most of the
work. Dealing the pages out in turn fixed it. The add-on still splits its work the old way. There it costs up to 0.5 ms per call, less than
its faster choice of the 512 saves.

**The build type matters.** My first build used CMake's `Release` (`-O3`), in which main's search takes 142 ms instead of 81. vLLM's
releases are built with `RelWithDebInfo`. Against the wrong build, the patch would have looked nearly twice as good.

**The first speed test of the model was wrong, too.** `vllm bench serve` makes random prompts from a seed. With one seed for all lengths, a prompt of 128,000
tokens begins with the same tokens as one of 16,000, and vLLM took that part from its cache. It showed because 256,000 tokens seemed to take hardly longer
than 128,000 (254 s after 212). Now every length has its own seed. The numbers above are from the second run.

**Results belong on the permanent disk after every step.** `e39_serve.sh` kept them on the local one until the end. It now saves after each run.

## Next steps

- Repeat the speed test when the subscription is active again (2 hours, about $2.70): the complete output for both PR texts, and patch 2 alone with 128,000 tokens.
- Submitting the patches is up to the owner of this repository: vLLM accepts code written with AI only from a person who understands it and stands behind it.
  [The guide](../../amx_search/vllm-patch/) explains both changes and the steps.
- The next larger piece of reading is the hyper-connection kernel, with 25% of a step (R71 in [RESEARCH.md](../RESEARCH.md)).
