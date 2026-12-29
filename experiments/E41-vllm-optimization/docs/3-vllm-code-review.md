# Review of vLLM's CPU code for Qwen4

This is a review of the code that ran in E36: vLLM at commit [`c389fd6fa`][commit]. vLLM's main branch hasn't changed the C++ code for CPUs since (checked on 28 December 2026).

I didn't only read it. I built it, ran vLLM's own operators on the same CPU generation as your VM, and tried changes. Numbers marked *sandbox* come from there.

## In short

**The fastest expert format is one setting away.** vLLM can convert the experts of your FP8 checkpoint to INT8 while it loads them. In my tests the experts then run **2 times as fast**, in prefill and in decode with 256 or more requests:

```python
LLM(..., quantization_config={"moe": "int8_per_channel_weight_only"})
```

Your backlog lists INT8 experts (R55) as blocked until vLLM changes. That's true for the fused operator that E36 used, but vLLM falls back to another path that supports them. I ran it in vLLM's engine with a small checkpoint in the same file layout, and the results are right. **Whether the real model's answers stay as good is untested**, and it's the open question.

**Four places in the code waste time or memory.** I changed the first three in a copy of vLLM. The results are the same, bit for bit, also in the engine.

| Place | Problem | Faster in my test |
| --- | --- | ---: |
| [Experts](#2-experts-the-input-is-collected-eight-times) | copies the input of each expert 8 times, and moves about 1 GB of intermediate results through memory per layer | 1.36× in prefill, 1.18× with 608 requests |
| [Hyper-connections](#3-hyper-connections-the-input-is-loaded-nine-times) | loads a 268 MB input 9 times | 1.38× in prefill |
| [State update](#4-state-update-jumping-instead-of-reading-in-order) | jumps through memory instead of reading it in order | 1.5× with a 16-bit state |
| [Memory plan](#5-memory-plan-two-nearly-empty-pages-per-request) | 27 of 81 MB per request hold less than 0.2 MB | not changed, only analyzed |

**Prefill has a profile now.** Experts take 41%, linear attention 30%, hyper-connections 22%, and sparse attention 6%.

**Together**, INT8 and the first three changes should bring your job from 475 to about 670 tokens per second. That's a prediction from tests on 2 cores. [Document 4](4-hypotheses.md) says how to check it.

## How I tested, and how far to trust it

The sandbox has 2 cores of an Emerald Rapids Xeon, like your VM, but only 7 GB of memory. The full model doesn't fit. I used three kinds of tests:

1. **Single operators** with the real sizes: 256 experts, 2,048 numbers per token, 128 × 128 states. vLLM's version and mine ran in turn in the same process.
2. **vLLM's engine with a small model**: 1 or 2 layers of the real width, random weights. I measured each operator inside a step and scaled it to 40 layers.
3. **A small checkpoint on disk** with the names and formats of the official one, to see whether conversions work and what they do to the results.

Does a quarter of your machine predict the whole? Each of its cores reads 15.5 GB/s from memory, as on your VM (124 GB/s for 8). Scaled up, the small model gives these numbers:

| | Predicted | Measured in E36 | Difference |
| --- | ---: | ---: | ---: |
| Prefill, 512 tokens per step | 360 tokens/s | 338 | +6% |
| Prefill, 4,096 | 547 | 559 | −2% |
| Prefill, 16,384 | 587 | 625 | −6% |
| Decode, 64 requests, 16-bit state | 0.55 s per step | 0.51 | +7% |
| Decode, 256 requests, 16-bit state | 1.21 | 1.28 | −5% |
| Decode, 608 requests, 16-bit state | 2.28 | 2.50 | −9% |

That's close enough to rank ideas. Three things can still differ on your VM:

- Random weights spread tokens evenly over the experts. Real text doesn't.
- Eight cores share the L3 cache and the memory. Two cores share less.
- Neighbors on the same server are different.

So treat every speedup here as a hypothesis with evidence, not as a result.

## How a step runs

| Part of a layer | Operator | Code |
| --- | --- | --- |
| Before each half layer | `hc_gated_residual_mix_cpu` | [`hyperconnection.cpp`][hc] |
| Linear attention, large projections | `onednn_mm` | [`layers/utils.py`][dispatch] chooses the library |
| Linear attention, the rest | `gdn_forward_cpu` | [`gdn.cpp`][gdn], kernels in [`fla.cpp`][fla-update] |
| Sparse attention | `cpu_attention_with_kv_cache` | up to 2,048 tokens it runs as ordinary attention |
| Router, 8 experts, shared expert | `qwen_moe_cpu` | [`qwen_moe.cpp`][qwen-moe], experts in [`moe_fp8.cpp`][moe-fp8] |

All of them are C++ operators that Python calls once per layer. The model is compiled into one graph, so Python costs little. In E36, everything outside the large operators took 46 of 1,331 ms per step.

## Where the time goes

Scaled to 40 layers from the small model, 16-bit state, 2 cores. Divide by 4 for your VM. The table for prefill is new; E36 has one for decode.

| | Prefill, 16,384 tokens | | Decode, 608 requests | |
| --- | ---: | ---: | ---: | ---: |
| Experts, router, shared expert | 45.8 s | 41% | 4.0 s | 44% |
| Linear attention | 33.0 s | 30% | 3.3 s | 37% |
| Hyper-connections | 24.8 s | 22% | 0.9 s | 10% |
| Sparse attention | 7.1 s | 6% | 0.5 s | 6% |
| Output layer, n-gram layer | 0.9 s | 1% | 0.4 s | 4% |

How close is each part of prefill to what the CPU can do? The large projections of the linear attention reach 1,700 GFLOPS on 2 cores. That's a realistic best. The others:

| Part of prefill | Reaches | Share of the best |
| --- | ---: | ---: |
| Large projections (oneDNN) | 1,700 GFLOPS | 100% |
| Experts | 820 to 890 | 50% |
| Hyper-connections | 420 to 460 | 25% |
| Linear attention without projections | 210 | 12% |

The last one isn't matrix multiplication for the most part, so the comparison is unfair to it. The other two are ordinary multiplications and should come closer.

## Findings

### 1. INT8 experts work, with one setting

**What the code does.** The FP8 path can't use FP8 directly, because the CPU has no such instructions. It [unpacks][unpack] each block of weights to BF16, multiplies, and throws the block away. INT8 weights go straight from memory into the AMX tiles, and an INT8 instruction does twice as many operations as a BF16 one.

**What I measured** (*sandbox*, routed experts of one layer, vLLM's unchanged kernels):

| Tokens in the step | 64 | 256 | 608 | 4,096 | 16,384 | Size of all experts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | 39 ms | 67 ms | 95 ms | 300 ms | 942 ms | 32 GB |
| **INT8** | 30 | **35** | **45** | **151** | **426** | 32 GB |
| MXFP4 | 35 | 58 | 78 | 266 | 907 | 17 GB |
| 4-bit integer | 22 | 62 | 78 | 265 | 899 | 18 GB |

With 64 to 256 requests, INT8 loads 23 GB/s of weights on 2 cores, and memory delivers 31. So at most a quarter is left to gain there with 8 bits per weight.

**How it's reached.** The fused operator [accepts only FP8 and MXFP4][qwen-moe-formats]. With INT8, vLLM uses the general expert layer, which has an [INT8 kernel][moe-int8]. The setting converts each layer as soon as it's loaded: one scale per row of weights, inputs converted to 8 bits for each token. I expect that to add about a minute to loading.

Don't be misled by the name: it says "weight only", but vLLM converts the inputs, too. A [comment in its source][int8-todo] calls the setting broken for that reason. For this CPU, it's exactly what makes it fast. A later version may change the meaning, so check the log for two lines: `Quantizing 40 layers of types: mlp.experts` and `CPUExpertsInt8 [w=int8, a=none]`. (`a=none` is also misleading. The [kernel][moe-int8-inputs] converts the inputs itself.)

**The risk.** Inputs share one scale per token. If a few of the 2,048 numbers are much larger than the others, the small ones are rounded coarsely. A test with random numbers shows how that depends on the input:

| Error of the experts' output | FP8 | INT8 made from FP8 | INT8 made from BF16 |
| --- | ---: | ---: | ---: |
| evenly distributed inputs | 4.7% | 5.3% | 2.6% |
| 4 of 2,048 inputs 30 times larger | 4.7% | 11.2% | 10.3% |

The same comparison with the small checkpoint, through vLLM's whole path. How much does the output layer differ from BF16?

| | FP8 | INT8 made from FP8 | INT8 made from BF16 | MXFP4 made from FP8 |
| --- | ---: | ---: | ---: | ---: |
| 4 prompts | 4 to 11% | 4 to 11% | 2% | 15 to 21% |

So the conversion works, and with random weights INT8 is as close to the original as FP8. Real models often have outliers, though. Only your question sets can tell whether they matter here. In E16, a fully converted 27B model lost 2.75 points on MMLU. Here only the experts would be converted.

### 2. Experts: the input is collected eight times

**What the code does.** The [first of two multiplications][moe-fp8] has 32 blocks of output columns. The loops go: 4 column blocks, then all experts of this thread, then the next 4 column blocks. The comment in SGLang's blog explains why: each weight block is unpacked only once.

The price: for each group of 4 columns, the thread [collects the tokens of every expert again][moe-gather] from a 64 MB input. That's 8 times. The results of the first multiplication, the activation and the second multiplication are three buffers of 268, 134 and 537 MB per layer (16,384 tokens). They're too large for the caches, so each goes to memory and back.

vLLM's authors know the first part: a [TODO][loop-todo] asks for the reverse loop order.

**What I changed.** One task per expert. It collects the expert's tokens once, multiplies, applies the activation, multiplies again, and only then moves on. Everything stays in the core's own cache except the final result, which is written past the cache. Threads take the next free expert instead of fixed shares.

**What I measured** (*sandbox*, whole operator, same results bit for bit):

| Tokens in the step | 64 | 256 | 608 | 4,096 | 16,384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8: collect once, otherwise as before | 1.06× | 1.07× | 1.15× | 1.21× | 1.18× |
| FP8: one task per expert | 1.08× | 1.08× | 1.18× | 1.41× | **1.36×** |
| INT8: one task per expert | 1.03× | 1.04× | 1.09× | 1.33× | 1.33× |

The change also helps MXFP4, which uses the same code.

### 3. Hyper-connections: the input is loaded nine times

**What the code does.** Before each half layer, [this operator][hc] mixes four parallel copies of each token (8,192 numbers). It runs [five sub-steps][hc-steps], each over all tokens: normalize, multiply down to 272 numbers, activate, multiply up to 8,192, combine. With 16,384 tokens, each buffer in between has 268 MB.

The [multiplication][gemm] visits, for each of 9 column blocks, all tokens. The comment says that a thread then reuses the weights from its cache. That's right for a few tokens. In prefill, it means that the 268 MB input is loaded nine times.

**What I changed.** One task per 64 tokens does all five sub-steps. The tokens stay in the core's cache, and two of the large buffers aren't written at all.

**What I measured** (*sandbox*, same results bit for bit): 1.38× with 16,384 tokens, 1.21× with 4,096, 1.04 to 1.06× with 256 to 608, and 6% slower with 64. So the old loops should stay for small batches.

It still reaches only a third of what the large projections do. Each task has to read 9 MB of weights from the L3 cache. There's more to gain here.

**The same code runs the shared expert**, [inside the fused operator][qwen-moe]. oneDNN does those two multiplications about twice as fast with 8,192 tokens. That's another 3% of prefill, and the INT8 setting brings it along, because that path uses oneDNN.

### 4. State update: jumping instead of reading in order

This is your R61, and the idea was right.

**What the code does.** Each head has a matrix of 128 × 128 numbers. For each token, the [kernel][fla-update] handles 32 columns at a time, from the first row to the last, twice: once to read, once to update. In memory, that's 64 bytes read, 192 skipped, and so on (16-bit state). The CPU's automatic loading works best for data in order.

**What I changed.** The kernel goes row by row and asks for data 2 KB ahead. Same operations, same order of additions.

**What I measured** (*sandbox*, vLLM's operator, times scaled to 8 cores, per request and step):

| | 16-bit state | 32-bit state |
| --- | ---: | ---: |
| E36 on your VM | 0.93 ms | 1.03 ms |
| vLLM in the sandbox | 0.93 ms | 0.98 ms |
| Row by row | 0.77 ms (1.21×) | 0.89 ms (1.09×) |
| Row by row, loading ahead | **0.63 ms (1.48×)** | 0.88 ms (1.12×) |

The 32-bit state gains little, because it already moves at full memory speed. Two improvements add up: E36's step to 16 bits halved the bytes, and this one lets the CPU benefit from it.

**One pass instead of two** saves more. Keep the update of the last token (two vectors) and apply it while reading for the next one. In a test outside vLLM, that brought another factor of 1.2. It needs a small extra buffer per head and care when a state is copied.

**ReplaySSM** goes further and writes the state only every 16th token. In the same test, it was *not* faster than one pass with a 16-bit state: what it saves in writes, it spends on 16 buffered updates. With a 32-bit state, it was 1.4× as fast as vLLM. It has two other advantages, though: 4 times less rounding error with 16 bits, and no full copy of the state per guessed token in speculative decoding. vLLM [refuses it on CPUs][no-replay] for now.

### 5. Memory plan: two nearly empty pages per request

**What the code does.** vLLM hands out the cache in blocks of one size. That size has to fit the largest user, so [everything else is padded][unify] to it. With a 16-bit state, a block has 13.5 MB, and a request of 640 tokens gets six:

| Blocks | For | Filled |
| ---: | --- | --- |
| 3 | state of the 30 linear attention layers | 11.0 of 13.5 MB each |
| 1 | KV cache of the sparse attention layers | 13.1 MB |
| 1 | recent inputs of the n-gram layer | 0.15 MB |
| 1 | recent keys for choosing tokens in sparse attention | a few KB (estimate) |

A third of the memory is nearly empty. vLLM has a [packed layout][packed] in which data of different sizes share a block, but this model doesn't use it on CPUs.

**One part needs no code.** You sent 608 requests, because vLLM reported room for 612. But that number is for requests of 1,024 tokens, your `max_model_len`, which take seven blocks. Yours have 640 tokens and take six, so about 714 fit. Just send more, or set `max_model_len=640`, and vLLM reports it. The gain is small, though: about 1% for the job.

### 6. Linear attention in prefill: worth a second look later

Without its projections, linear attention takes 12% of prefill. Two thirds of that are the actual rule, in two stages that hand over 400 MB per layer through memory. The KDA paper describes the same design and makes it 2 to 3 times faster on 64 cores. For you that's a gain of at most 5% of prefill, for the most difficult code in this review.

## What is fine as it is

- **The large projections** of both kinds of attention (oneDNN). 22% of prefill, close to the best speed for BF16.
- **Sparse attention.** About 6% of both phases at your lengths.
- **Python and the engine.** About 3% of a decode step in E36, less in prefill.
- **Memory allocation.** The image already uses a faster allocator and Intel's OpenMP. Without them, my tests ran noticeably slower.
- **The choice between AMX and AVX-512** at 5 tokens per expert. HiNa-MoE always uses AMX, but with 256 requests 90% of your experts are above 5 anyway (E36).

One detail about E36: its test of "vLLM's matrix multiplication" measured one of two libraries. The large projections [go to the other one][dispatch], oneDNN. The best speed is about the same (8.3 TFLOPS, scaled from my 2 cores), so your conclusions hold.

## What I tried and dropped

| Idea | Result |
| --- | --- |
| Unpack FP8 through a table lookup | 1.8 times faster in the cache, but 8% slower with 256 requests, where the weights come from memory. At most 5% faster in prefill. |
| Cut the multiplication into shorter pieces to avoid rows that push each other out of L1 | slower. The unlucky distance costs only 8%. |
| Large memory pages (`THP_MEM_ALLOC_ENABLE=1`) | no clear gain with the image's allocator, once much slower |
| 4-bit integer experts | slower than INT8 from 256 requests on, although they have half the bytes |
| ReplaySSM only for speed | see finding 4 |

## Files

`vllm-cpu-experiments.zip` contains:

- `patch/vllm-cpu-lab.patch`: the changes to four C++ files. It fits `c389fd6fa` and the main branch of 28 December. Each change is off unless you set its variable: `VLLM_LAB_MOE=3`, `VLLM_LAB_HC=64`, `VLLM_LAB_STATE=2048`. I wrote it to find out what's possible, not to be merged.
- `bench/`: all tests, including the small model that runs vLLM's real code without a download.
- `results/`: raw output.

[commit]: https://github.com/vllm-project/vllm/tree/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247
[hc]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/hyperconnection.cpp#L93
[hc-steps]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/hyperconnection.cpp#L140-L189
[gemm]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/packed_linear.h#L111-L161
[dispatch]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/vllm/model_executor/layers/utils.py#L747-L755
[gdn]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/gdn.cpp#L227
[fla-update]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/fla.cpp#L1759-L1789
[qwen-moe]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/qwen_moe.cpp#L224-L306
[qwen-moe-formats]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/qwen_moe.cpp#L255-L286
[moe-fp8]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/moe_fp8.cpp#L68-L127
[moe-gather]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/moe_fp8.cpp#L95-L102
[int8-todo]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/vllm/config/quantization.py#L324-L329
[moe-int8]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/moe_int8.cpp
[moe-int8-inputs]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/moe_int8.cpp#L482-L487
[loop-todo]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/common.h#L433-L434
[unpack]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/csrc/cpu/sgl-kernels/gemm_fp8.cpp#L85-L140
[no-replay]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/vllm/models/qwen4_exp/cpu/runtime.py#L59-L60
[unify]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/vllm/v1/core/kv_cache_planning.py#L216-L295
[packed]: https://github.com/vllm-project/vllm/blob/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247/vllm/v1/core/kv_cache_planning.py#L757-L772
