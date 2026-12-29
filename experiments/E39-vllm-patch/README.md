# E39: The faster search as a change to vLLM itself

| | |
| --- | --- |
| Status | running |
| VM | `vp-a` (northcentralus, fast host), `Standard_E16ds_v6`: 8 cores, 16 vCPUs, Xeon Platinum 8573C, 128 GiB, Regular |
| Dates | 2026-12-28 and 29 |
| Code | vLLM main at `32a5b8bc` (2026-12-28), built as its release images are (CMake `RelWithDebInfo`, Python 3.14.11, torch 2.14.0+cpu) |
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
5. **Accuracy:** GSM8K through `lm_eval` with 50 worked examples in the prompt, about 10,000 tokens, so that the search matters.
   250 questions, 64 at a time, main and both.

`python3 bench/e39_report.py kernels|serve experiments/E39-vllm-patch/raw` prints the tables.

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

All hooks of vLLM's `pre-commit` that apply to the changed files passed (18), and changed nothing.

### Kernels alone

Milliseconds per call, medians (`e39_report.py kernels` prints the ranges, too):

| case | search: main | patch 1 | patch 1 without AMX | choice of the 512: main | patch 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| reading 8,192 tokens, 16,000 tokens of context | 80.9 | **4.79 (16.9×)** | 33.1 (2.4×) | 108 | **28.9 (3.7×)** |
| reading 1,024 tokens, 131,000 of context | 91.8 | **5.41 (17.0×)** | 41.8 (2.2×) | 30.6 | **8.78 (3.5×)** |
| reading 128 tokens, 1M of context | 93.8 | **6.26 (15.0×)** | 41.7 (2.3×) | 10.9 | **3.07 (3.6×)** |
| writing, 64 requests about the same 1M | 46.9 | **2.98 (15.7×)** | 21.1 (2.2×) | 5.71 | **1.37 (4.2×)** |
| writing, 1 request with 1M | 0.77 | 0.70 | 0.94 | 0.64 | 0.14 |
| writing, 1 request with 16,000 | 0.018 | 0.021 | 0.03 | 0.10 | 0.01 |
| writing, 64 requests with 40,000 each | 1.95 | 1.94 | 2.40 | 1.23 | 0.36 |
| writing, 256 requests with 7,000 each | 1.37 | 1.28 | 1.58 | 2.29 | 0.56 |
| writing, 64 requests of mixed length, up to 40,000 | 1.36 | 0.93 | 1.33 | 1.03 | 0.31 |
| writing, 256 requests of mixed length, up to 7,000 | 0.77 | 0.76 | 1.01 | 1.51 | 0.34 |
| writing, 8 requests of mixed length, up to 262,000 | 1.41 | 0.94 | 1.28 | 0.31 | 0.08 |
| DeepSeek V4's layout, reading | 722 | **9.48 (76×)** | 81.5 (8.8×) | 3.15 | 3.11 |
| DeepSeek V4's layout, writing, 16 requests | 22.6 | **0.94 (24×)** | 3.20 (7.0×) | 0.25 | 0.24 |
| DeepSeek V4's layout, writing, 1 request | 5.63 | **0.22 (26×)** | 0.80 (7.1×) | 0.19 | 0.19 |

A step that writes makes 10 calls of each function, one per layer with sparse attention. Main takes the same time with and without AMX.

The picks were the same in 603 of 603 rows, with patch 1 alone and with both, with and without AMX. The scores differ by at most 0.3
millionths of the largest one in the row.

### The model

@@SERVE@@

## Analysis

**Two things make the search faster, and the run without AMX separates them.** Loading a page once for all tokens that read it gives 2.2
to 2.4 times the speed. Multiplying with AMX instead of AVX-512 gives another 7 times. Both only pay when several tokens read the same
page: when a prompt is read, or when many requests ask about one text. When every request writes with its own text, each page is packed for
a single token, and the search takes about as long as before.

**DeepSeek V4 gains the most, 76 times**, because main loads and converts each of its 64 queries again for every key. With Qwen4's 4
queries, main keeps them in registers.

**The choice of the 512 best was the larger part for short prompts.** With 16,000 tokens of context it took 108 ms per call, and the search
81.

**Requests of mixed length almost got slower.** The first version split the pages into one block per core. All my test cases had requests of
equal length, and in those it was fine. A review of the code showed the gap, and with mixed lengths the search was 38 to 82% slower than
main: the pages that only the longest texts reach all went to the last cores, which had little to do, while the first ones did most of the
work. Dealing the pages out in turn fixed it. The add-on still splits its work the old way. There it costs up to 0.5 ms per call, less than
its faster choice of the 512 saves.

**The build type matters.** My first build used CMake's `Release` (`-O3`), in which main's search takes 142 ms instead of 81. vLLM's
releases are built with `RelWithDebInfo`. Against the wrong build, the patch would have looked nearly twice as good.

