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

