# E36: Batch size and tokens per second, prefill and decode apart

| | |
| --- | --- |
| Status | running |
| VM | `bs-a` (`Standard_E16ds_v6`: 8 cores, 16 vCPUs, 128 GiB; eastus2, Regular) |
| Stack | vLLM 0.36.0rc1.dev666 CPU, image pinned as in [E33](../E33-qwen4-moe-cpu/) |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` |
| Dates | 2026-12-28 |

## Question

1. How do tokens per second depend on the batch size, for reading the prompt (prefill) and for writing the answer (decode)?
   Wanted: no batching (1), 64, 128, 256, and the largest batch that fits.
2. Why? Can this CPU calculate faster than it can load data from memory?
3. Is there a batch size beyond which throughput falls?

Earlier experiments don't answer this. E33 measured prefill and decode apart only at 16 and 64 requests. Its rows with "256
requests" weren't a batch of 256 either: the 32 GiB cache held about 230 of them, and the others waited until some were
finished. (E35's cache had 24 GiB and held about 170.)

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
| State of the linear attention layers | 64 MB per request, read and written | **no**: each request has its own |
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

Written on 2026-12-28 at 14:25 UTC, when the decode results were known and before this test ran. The profile showed that 1.3 of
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
