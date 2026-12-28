# E36: Batch size and tokens per second, prefill and decode apart

| | |
| --- | --- |
| Status | done |
| VM | `bs-a` (`Standard_E16ds_v6`: 8 cores, 16 vCPUs, 128 GiB; eastus2, Regular) |
| Stack | vLLM 0.36.0rc1.dev666 CPU, image pinned as in [E33](../E33-qwen4-moe-cpu/) |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` |
| Dates | 2026-12-28, 13:37 to 15:16 UTC |
| Cost of the experiment | about $2.20 |
| Raw data | [`raw/`](raw/) |

## In short

- **Batching matters a lot, above all for writing.** From 1 to 256 requests at once, decode goes from 10 to 191 tokens per second
  and a whole job (512 tokens in, 128 out) from 44 to 427. Prefill gains less than a factor of 2, from 338 to 630.
- **The reason:** this CPU computes much faster than it can load the weights from memory. With one token per step, vLLM's matrix
  multiplication reaches 1% of its best speed. So what counts is how many tokens share a step: a prompt brings hundreds at once,
  a request that writes brings only one.
- **Larger batches never made decode slower**, up to the 384 requests that fit into memory. But 384 are only 4% better than 256
  for the whole job, and decode can't pass about 250 tokens per second in this setup. Prefill is best at 16,000 to 33,000 tokens per
  step and loses 3% at 65,000. With 131,000 the engine ran out of memory and stopped.
- **Cost:** $0.86 per million tokens with 256 requests, $0.83 with 384. E33's best was $0.91.
- **With a 16-bit state, 608 requests fit** (`mamba_ssm_cache_dtype="bfloat16"`): 475 tokens per second for the whole job, $0.78 per
  million tokens, and throughput is still rising. The answers to 600 test questions stayed as good.

## Question

1. How do tokens per second depend on the batch size, for reading the prompt (prefill) and for writing the answer (decode)?
   Wanted: no batching (1), 64, 128, 256, and the largest batch that fits.
2. Why? Can this CPU calculate faster than it can load data from memory?
3. Is there a batch size beyond which throughput falls?

Earlier experiments don't answer this. E33 measured prefill and decode apart only at 16 and 64 requests. Its rows with "256
requests" weren't a batch of 256 either: the 32 GiB cache held about 235 of them, and the others waited until some were
finished. (E35's cache had 24 GiB and held about 175.)

## Two things called "batch"

- **Tokens per step.** The model computes many tokens in one pass. In prefill a single prompt of 512 tokens already brings
  512 tokens, so prefill is batched even with one request.
- **Requests at once.** In decode each request adds only one token per step, because the next one depends on it. Here only
  more requests make a larger batch.

## What the model has to load

Calculated from the model's configuration and vLLM's source:

| Per step | Size | Shared by the batch? |
| --- | --- | --- |
| Weights that every token needs | about 4 GB | yes: loaded once per step |
| Experts (256 per layer, 8 used per token) | 1 GB for one token, 32 GB if all are used | partly: 40% of them are needed with 16 tokens in a step, 87% with 64, 98% with 128 |
| State of the linear attention layers | 63 MB per request, read and written | **no**: each request has its own |
| KV cache of the sparse attention layers | 20 KB per earlier token | no |

A core with AMX does up to 1,024 BF16 operations per clock cycle. At 3 GHz, eight cores reach about 25 trillion per second,
while memory delivers about 100 GB/s (E13). So the CPU can do about 250 operations in the time that it takes to load one
byte. A weight that is loaded for one token gets two operations.

## Hypotheses

Written and committed before anything was measured.

- H1, the VM: memory delivers 90 to 110 GB/s. With one row of input, vLLM's own matrix multiplication is limited by loading
  the weights, and reaches less than 5% of its best speed. It needs 16 to 32 rows for half of its best speed, which is 5 to
  10 TFLOPS.
- H2, prefill: one prompt of 512 tokens runs at 350 to 400 tokens/s, more than half of the best speed. The best is about 640
  tokens/s, reached at 8,000 to 16,000 tokens per step. From there it is flat (within 5%), and at most 10% lower at 131,072
  tokens per step.
- H3, decode: about 10 tokens/s for one request, 125 for 64, 168 for 128, 205 to 215 for 256 and 225 to 240 for the largest
  batch that fits (about 385 requests). From one request to the largest batch that is a factor of more than 20, against less
  than 2 for prefill from one prompt to many.
- H4, no maximum in decode: throughput still rises at the largest batch that fits, but each doubling brings less. E33's
  numbers fit 0.132 s + 0.173 s × (share of the experts in use) + 0.0036 s × requests per step. The last term can't be
  shared, so decode can't pass 1 / 0.0036 = 280 tokens/s however large the batch is. Memory ends the growth, not speed.
- H5, whole jobs (512 tokens in, 128 out): about 350 tokens/s with 64 requests, 400 with 128, 450 with 256 that really run
  together, and at most 5% more with the largest batch.

Wrong if decode at 256 is less than 10% faster than at 128, if throughput falls between two sizes by more than 3%, or if
prefill gains more than a factor of 2 between one prompt and 32.

## Method

`bench/e36_chain.sh` runs without supervision, one thread per core:

1. **The VM** (`bench/e36_hw.c`): reading and copying speed of the memory with 1 to 16 threads, AMX multiplications on data in
   the cache, and AMX multiplications with weights from memory that are used for 1 to 512 rows of input.
2. **vLLM's matrix multiplication** (`bench/e36_matmul.py`): 4 GiB of BF16 weights, 1 to 2,048 rows.
3. **Whole jobs and decode** (`bench/e36_batch.py`, 54 GiB cache, at most 16,384 tokens per step): jobs with 1, 64, 128, 256
   and as many requests as fit, all submitted at once. Then 256 requests write together, some are stopped, and so on until one
   is left. Every engine step is timed. The PyTorch profiler shows the slowest operations at 256, 64, 16 and 1 requests.
4. **Prefill** (same script, 40 GiB cache, up to 131,072 tokens per step): 16 to 512 tokens of one prompt, then 2 to 256
   prompts of 512 tokens, computed in one step.

Prompts are pieces of real text (GSM8K questions and answers). Answers are cut at a fixed length, so their content doesn't
matter; E33 and E35 checked it with the same image and model.

### Added after the first results: a smaller state

Written on 2026-12-28 at 14:23 UTC, when the decode results were known and before this test ran. The profile showed that 1.3 of
the 5.2 ms per request and step go into reading and writing each request's own state, at the speed of the memory. vLLM can
store that state in 16 instead of 32 bits (`mamba_ssm_cache_dtype="bfloat16"`, idea R13). That tests the explanation, and more
requests fit into the same cache. `bench/e36_chain.sh` with `STEPS=state16` runs one whole job with as many requests as fit, then
the same decode test from 256 requests to 1.

- H6: the state's share falls from 1.3 to 0.6 or 0.7 ms per request and step. Decode gets 10 to 15% faster with 256 requests and
  stays the same (within 2%) with 1.
- H7: 600 to 700 requests fit. With them, decode reaches 260 to 275 tokens/s and the whole job 475 to 490, so there's still no
  maximum. If larger batches do hurt at some point, this is where it should show.

If the whole job gets at least 5% faster, E35's GSM8K and MMLU questions (`STEPS=quality16`) have to show that the answers stay as
good, before anybody uses this.

Added at 14:50 UTC, when the whole job had turned out 6.4% faster and before the quality test ran:

- H8: the answers stay as good. With the same questions and settings, FP8 with the 32-bit state got 97.5% of 200 GSM8K questions
  (without thinking) and 90.25% of 400 MMLU questions (with `low`) in E35. The 16-bit state passes if it loses at most 2 points on
  each and writes at most 5% more tokens. A 16-bit state is rounded after every token, so long answers are the ones at risk.

## Measurements

Tables: `python3 bench/e36_report.py experiments/E36-batch-size/raw`; chart: `bench/e36_chart.py`.

### Tokens per second

![Tokens per second by tokens computed in one step](tokens-per-step.svg)

| requests at once | prefill, 512 tokens each | decode | seconds per decode step | decode per request | whole job, 512 in and 128 out | $ per million tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 338 | 10.0 | 0.10 | 10.0 | 44 | 8.39 |
| 2 | 412 | 17 | 0.12 | 8.5 | | |
| 4 | 493 | 28 | 0.15 | 6.9 | | |
| 8 | 559 | 44 | 0.18 | 5.5 | | |
| 16 | 596 | 67 | 0.24 | 4.2 | | |
| 32 | 625 | 88 | 0.36 | 2.8 | | |
| 64 | **630** | 124 | 0.51 | 1.9 | 336 | 1.10 |
| 128 | 611 | 156 | 0.82 | 1.2 | 383 | 0.96 |
| 256 | out of memory | 191 | 1.34 | 0.75 | 427 | 0.86 |
| 384 | | **210** | 1.83 | 0.55 | **446** | **0.83** |

All rates in tokens per second. Prefill: all prompts computed in one step. Decode: only steps in which every request writes. The
decode rates of the whole jobs agree with these within 2%; the row with 384 comes from the whole job. 397 requests of up to
1,024 tokens fit into the 54 GiB cache (146 MB each), which left 7 GiB of the VM's memory free.

One prompt in shorter pieces: 16 tokens in a step run at 76 tokens/s, 32 at 105, 64 at 159, 128 at 209, 256 at 265.

### What the VM can do

One thread per core. Reading from memory: 17 GB/s with 1 thread, 66 with 4, **124 with 8**. Hyperthreads add nothing (118 with
16). Copying, with read and written bytes counted: 82 GB/s. AMX on data that is already in the cache, in a loop of my own: 10 trillion
operations per second, against about 25 on paper.

vLLM's own matrix multiplication with 4 GiB of BF16 weights, which don't fit into the caches:

| rows of input per load of the weights | 1 | 4 | 16 | 32 | 64 | 128 | 256 | 512 | 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| trillion operations per second | 0.09 | 0.24 | 1.6 | 2.6 | 3.3 | 4.8 | 6.2 | 7.2 | **8.6** |
| share of the best | 1% | 3% | 19% | 30% | 38% | 56% | 72% | 84% | 100% |
| weights loaded, GB/s | 85 | 59 | 101 | 81 | 52 | 38 | 24 | 14 | 4 |

16 rows take no longer than one: the time goes into loading. Half of the best speed needs about 100 rows.

### Where the time goes in decode

Milliseconds per step (PyTorch profiler, 5 steps each):

| | 1 request | 16 | 64 | 256 | per request at 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| experts | 17 | 117 | 267 | 553 | 2.2 |
| each request's state (linear attention) | 2 | 20 | 86 | 329 | 1.3 |
| other matrix layers | 57 | 61 | 82 | 247 | 1.0 |
| hyper-connections | 11 | 16 | 37 | 123 | 0.5 |
| sparse attention | 1 | 3 | 10 | 32 | 0.1 |
| rest | 12 | 19 | 26 | 46 | 0.2 |
| **all** | **100** | **237** | **508** | **1,331** | **5.2** |

### A 16-bit state

`mamba_ssm_cache_dtype="bfloat16"`, with the same 54 GiB cache:

| | 32-bit state | 16-bit state |
| --- | ---: | ---: |
| requests that fit | 397 | **612** |
| cache per request | 146 MB | 95 MB |
| decode with 1 request, tokens/s | 10.0 | 10.1 |
| decode with 64 requests | 124 | 125 |
| decode with 256 requests | 191 | 200 |
| decode with the largest batch | 210 (384 requests) | **243** (608 requests) |
| whole job with the largest batch | 446 | **475** |
| $ per million tokens | 0.83 | **0.78** |
| updating the state, ms per request and step (256 requests) | 1.28 | 1.14 |

The same questions as in E35, answered with the same settings except the state:

| | questions | 32-bit state (E35) | 16-bit state | only the 32-bit / only the 16-bit state right | p | tokens per answer, 32 / 16 bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K, no thinking | 200 | 97.5% | 97.0% | 3 / 2 | 1.00 | 183 / 186 |
| MMLU, `low` thinking | 400 | 90.25% | 91.25% | 7 / 11 | 0.48 | 95 / 95 |

Two runs with the 32-bit state differ just as much: between E33 and E35, 8 GSM8K and 23 MMLU answers changed, between E35 and the
16-bit state 6 and 22.

The update of the state timed alone (`bench/e36_state.py`), per request and step:

| | 32-bit state | 16-bit state |
| --- | ---: | ---: |
| state in the cache, so calculation only | 0.49 ms | 0.54 ms |
| state in memory | 1.03 ms (122 GB/s) | 0.93 ms (68 GB/s) |
| for comparison: multiplying the same memory by a constant | 0.93 ms (136 GB/s) | 0.79 ms (79 GB/s) |

## Cost per token

At $1.326 per hour ([COST_MODEL.md](../COST_MODEL.md)), 512 tokens in and 128 out:

| requests at once | $ per million input tokens | $ per million output tokens | $ per million tokens, whole job |
| ---: | ---: | ---: | ---: |
| 1 | 1.09 | 36.91 | 8.39 |
| 64 | 0.58 | 2.98 | 1.10 |
| 128 | 0.60 | 2.36 | 0.96 |
| 256 | | 1.93 | 0.86 |
| 384 | | 1.76 | 0.83 |
| 608, 16-bit state | | 1.52 | **0.78** |

E33's best was $0.91. Input and output are the pure phases; a whole job also has steps in which some requests still read and others
write.

## Analysis

**Why batches help: loading the weights takes longer than computing with them.** vLLM's matrix multiplication reaches 8.6 trillion
operations per second, and memory delivers 124 GB/s, so the CPU can do about 70 operations in the time that it takes to load one
byte (on paper about 200). A token needs one operation per byte of a BF16 weight, or two per byte of FP8. With one token per load
the CPU mostly waits. This isn't special to Intel: an H100 GPU has
[989 trillion](https://inferencex.semianalysis.com/chips/h100) BF16 operations per second and
[3.35 TB/s](https://www.nvidia.com/en-us/data-center/h100/), about 300 operations per byte.

**Prefill and decode lie on almost the same curve, at different places.** What counts is the number of tokens in a step. A prompt
brings 512 at once, so prefill is batched even with one request. A request that writes brings one, because each token depends on the
one before. With 64 tokens in a step prefill runs at 159 tokens/s and decode at 124; with 256 at 265 and 191. Decode needs 1.5 to
1.8 ms more per token, and 1.3 ms of that is each request's own state: 63 MB which have to be read and written back for every
token. In prefill one load of the state serves all 512 tokens of the prompt.

**Up to about 64 requests, decode runs at the speed of the memory.** With 16 and 64 requests the experts arrive
at 110 and 105 GB/s, and the state moves at 94 to 98 GB/s, close to what the memory can deliver. The other matrix layers take 57 ms per step with 1 request and 61 with 16, so
the first 16 are almost free, as in the matrix test. With 256 requests the experts arrive at only 58 GB/s: there, computing takes
most of the time, which is why the gain per doubling shrinks from 69% (1 to 2 requests) to 22% (128 to 256).

**A mixture of experts needs larger batches than an ordinary model.** Each token goes through 8 of 256 experts per layer, so the
tokens of a step are spread out: with 64 requests an expert in use sees about 2 tokens, with 256 about 8, with 16,384 prompt tokens
512. vLLM uses AMX for an expert only from 5 tokens on. With 64 requests that's the case for 6% of the experts in use, with 256 for
90%.

**Is there a batch size that hurts?**

- Prefill: yes, but only a little. It is flat from 16,384 tokens per step and falls by 3% at 65,536. With 131,072 tokens in one
  step the engine ran out of memory: 122 GiB were in use when Linux stopped it, although the cache had only 40 GiB. A larger limit
  per step than 32,768 tokens only costs memory.
- Decode: not up to the largest batch that fits into memory. But each further request adds 4 ms to every step, so decode can't pass
  about 250 tokens/s, however large the batch is. 384 requests reach more than 80% of that. The 4 ms are work that no batch can
  share (shares measured from 64 to 256 requests): the experts' calculations for its token (35%), its own state (30%), the other matrix layers (20%) and hyper-connections
  (11%).
- Memory sets the end: 146 MB per request. If more requests are sent than fit, the others wait for their turn, so the real batch
  stays smaller (in E33 and E35 I didn't notice that). If running requests outgrow the cache, vLLM throws some out and computes
  them again ([vLLM's documentation](https://docs.vllm.ai/en/v0.10.0/configuration/optimization.html)); that wasn't tested here.
- What does get worse is the wait for one answer. 128 tokens take 13 s to write alone, about 3 minutes with 256 requests and 4 with
  384.

**The 16-bit state helps because more requests fit, not because each one gets much faster.** Timed alone, updating a 32-bit state
is limited by memory: it moves 122 GB/s, and a plain multiplication of the same memory 136. A 16-bit state has half the bytes but
takes only 10% less time, because the calculation alone already needs half of it. So with the same number of requests, steps are at
most 5% shorter. But 608 requests at once make the whole job 6% faster than 384. Each further request then adds 3.5 ms per step,
which would limit decode to about 290 tokens/s.

**A formula for this VM.** All 13 steps of the decode test fit 0.10 s + 0.21 s × (share of the experts in use) + 0.0040 s × requests
within 7%, and the job with 384 requests, which wasn't used for the fit, within 1%.

**Against the hypotheses:**

- **H1 is half right.** One row reaches 1% of the best speed. But the memory is faster than I expected (124 GB/s), and half of the
  best speed needs about 100 rows, not 16 to 32.
- **H2 holds, except for the ends.** One prompt runs at 338 tokens/s instead of 350 to 400, and 131,072 tokens per step need too
  much memory. The best is 630, and the 3% that prefill loses at 65,536 are within the limits that I had set.
- **H3 is right for 1 and 64 requests and too optimistic above:** 156 instead of 168 with 128, 191 instead of 205 to 215 with 256,
  210 instead of 225 to 240 with 384. The factors hold: 21 for decode, 1.9 for prefill.
- **H4 holds**, with a lower limit than the 280 tokens/s I had estimated from E33.
- **H5 is 4 to 5% too optimistic:** 336, 383 and 427 tokens/s. The largest batch adds 4%, as expected.
- **H6 is wrong.** With 16 bits the state's share falls by 11% (1.28 to 1.14 ms), not by half, and decode with 256 requests gains 4%
  instead of 10 to 15%. I had assumed that only the loading takes time.
- **H7 is half right.** 612 requests fit, and there's still no maximum. But decode reaches 243 tokens/s instead of 260 to 275, and
  the whole job 475, the lower end of what I expected.
- **H8 holds:** 0.5 points less on GSM8K and 1 point more on MMLU, both within chance, with 2% and 0% more tokens.

## Threats to validity

- One VM, and one run for whole jobs and for steps of 32,768 tokens or more. Memory bandwidth depends on the other VMs on the same
  server, and E08 saw 9 to 25% between two VMs of the same size.
- 512 tokens in and 128 out. Longer prompts give prefill more weight, so the number of requests matters less; longer answers give
  decode more weight, so it matters more.
- "No batching" is vLLM with one request. For a single request llama.cpp writes 19 tokens/s with a 4-bit file, and vLLM
  16 with 3 draft tokens (both [E33](../E33-qwen4-moe-cpu/)).
- The quality test of the 16-bit state ran up to 256 requests at once, and its answers had 95 to 186 tokens on average. Much longer
  answers weren't tested; the state is rounded after every token, so errors could add up there.
- How many experts are in use is calculated as if every token picked them at random. Real choices are less even.
- The profiler's steps take as long as the steps without it (within about 1%).

## What to use, and next steps

- For bulk jobs on a 128 GiB VM, at 16,384 tokens per step (`max_num_batched_tokens`):

  | state | requests at once (`max_num_seqs`) | cache (`VLLM_CPU_KVCACHE_SPACE`) | $ per million tokens |
  | --- | ---: | ---: | ---: |
  | 16-bit | 608 | 54 GiB; leaves 6 GiB of memory free | 0.78 |
  | 16-bit | 450 | 40 GiB | about 0.80 (calculated) |
  | 32-bit, vLLM's default | 256 | 40 GiB (measured with 54) | 0.86 |

  Requests with more than 1,024 tokens need more cache, so fewer fit.
- The 608 requests on a size without a local disk ($1.058 per hour) would cost about $0.62 per million tokens (R53).
- The state's update could get faster (R61): even with the state in the cache, the calculation takes 0.5 ms per request and step.
