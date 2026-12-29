# Literature review: making LLM inference faster

As of 2026-12-28. Written for your experiment E36: Qwen4-35B-A3B-FP8 on vLLM, 8 Emerald Rapids cores with AMX, offline batch jobs.

## In short

- **For decode, one idea stands out: stop writing the state at every token.** Each request's linear attention state is read and written for every token, and no
  batch can share that work. ReplaySSM (October 2026) writes it only every 16th token. On GPUs that makes decode of a model like yours 1.2 to 1.3 times faster in large
  batches. vLLM has it for GPUs and refuses it on CPUs. I found no published CPU version. My own tests got a similar gain from a simpler change (see the code review).
- **For prefill, the papers on AMX agree: most code uses a small part of what the chip can do**, and the reason is how data moves through the caches, not the
  arithmetic. Better loop orders make single operators 1.3 to 3 times faster. For whole models, 1.1 to 1.3 times is what remains.
- **FP8 is an awkward format for this CPU.** There's no FP8 arithmetic in it, so each weight is unpacked first. INT8 avoids that and doubles the arithmetic speed. 4-bit
  experts halve the loading. Both need a quality check. vLLM can already convert your checkpoint to either while loading it.
- **Speculative decoding is made for few requests.** For a mixture of experts in large batches the evidence is mixed, and your E33 already shows a loss.
- **Nobody has published numbers for this model on a CPU in large batches.** E36 is the only data I know. The CPU code for it was merged on 17 December, without any performance numbers.

One paper that matters was **blocked**: InfAMAX. See [Pages I couldn't read](#pages-i-couldnt-read).

## How I read the sources

The sandbox couldn't reach arxiv.org directly. I read those papers through a tool that returns extracts and summaries, not the original text. Check a number in the paper before you base a
decision on it. Each source has a label:

- **full**: I read the whole text
- **extract**: read through that tool, details may be missing
- **search**: I saw only the abstract or parts of it in search results

Speedups always refer to something. "Kernel" means one operator, "model" means the whole computation. The difference is large, as you'll see.

## 1. The map

| Level | Question | Typical techniques | What it could mean for you |
| --- | --- | --- | --- |
| Kernels | How close to the hardware's limit is each operator? | cache blocking, packing, AMX, prefetching | prefill, hyper-connections, experts |
| Number formats | How many bytes per weight? | INT8, FP8, 4-bit | experts in decode, smaller VM |
| State and cache | How many bytes per request and token? | 16-bit state, ReplaySSM, KV cache compression | the ceiling of decode |
| Speculation | Can one step produce several tokens? | MTP, draft models, suffix matching | small batches, repetitive outputs |
| Scheduling | Which tokens share a step? | continuous batching, prefix sharing, chunked prefill | mostly done; prefix sharing is open |
| Model architecture | Can the model itself need less? | mixture of experts, linear and sparse attention, n-gram tables | already in Qwen4 |

## 2. Kernels on CPUs with AMX

### What the papers find

**InfAMAX** (January 2026, **search**, page blocked) gives the problem its best summary: AMX promises over 90 TFLOPS on the server they used, and real systems plateau at 5 to 40% of that. According to the
abstract and a snippet, the cause is that tiles are loaded in bursts, which overload the buffers between the caches and memory. [Page](https://www.computer.org/csdl/journal/ca/2026/01/11520197/2gtPQD4H8ys).

**TACPU** (October 2026, **extract**) looks at attention during prefill on a Xeon 6767P. The existing code reached 14.8% of the speed that the authors measured as the chip's peak; theirs reaches 28.9%. The gains come from blocking for the L3
cache (1.34×), handling several queries together (1.66×), and giving out work by its real cost instead of in equal shares (up to 1.71×). [arXiv 2610.38809](https://arxiv.org/abs/2610.38809).

**KDA on AMX** (December 2026, **extract**) is the closest relative of your case. It optimizes Kimi's linear attention, a sibling of the Gated DeltaNet in Qwen4, on 64 Granite Rapids cores:

| | Faster by |
| --- | ---: |
| Prefill, the kernel alone | 2.66 to 3.21× |
| Prefill, time to the first token | 1.11 to 1.18× |
| Decode, the kernel alone | 1.17 to 1.59× |
| Decode, a whole layer | 1.002 to 1.012× |

The authors blame designs copied from GPUs: an explicit matrix inversion, results that travel through memory between two stages, and too many points where threads wait for each other. Their main fix is that one core keeps the state of one head in its own
L2 cache. **vLLM's CPU kernel has all three patterns.** The test used one request at a time, so the decode numbers say little about large batches. No code is linked. [arXiv 2612.12960](https://arxiv.org/abs/2612.12960).

**HiNa-MoE** (October 2026, **extract**) is about routed experts. Its kernel is on average 1.68 times faster than KTransformers and 1.73 times faster than Intel's PyTorch extension, 2.18 times with INT8. It reaches up to 96% of the local memory
bandwidth and uses AMX for any number of rows, where others switch to AVX-512 below 5. [arXiv 2610.05123](https://arxiv.org/abs/2610.05123).

**KTransformers** (**full**: [design document](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/AMX.md), [LMSYS post](https://www.lmsys.org/blog/2025-10-22-KTransformers/)) states the rule that a good AMX kernel for experts follows: weights and outputs
cross the memory bus once, inputs once, everything else happens in the caches. It reports 21 TFLOPS in BF16 on a Xeon with AMX, about 4 times PyTorch's kernel. Threads that finish early take over work from others, because some experts are far more popular than others.

**SGLang's CPU backend** (**full**: [July 2025](https://www.lmsys.org/blog/2025-07-14-intel-xeon-optimization/), [November 2026](https://www.lmsys.org/blog/2026-11-27-sglang-intel/)) matters because vLLM's kernels for your model come from it. The first post explains two design decisions that you'll meet in the code:

- Converting FP8 to BF16 was so slow that they dropped the handling of very small numbers to halve the time.
- They visit the weights in an order that unpacks each block only once. That order is good for the weights and, as the code review shows, bad for the inputs.

With both, FP8 reached 80 to 90% of INT8's speed. INT8 experts reached 85% of the memory bandwidth.

### What gets lost outside the kernels

**Arm's post on vLLM** (July 2026, **full**) is a useful warning. They expected the matrix kernels to be the problem and found other things first: freeing and re-requesting large buffers (2.3 times faster after changing the memory allocator), and threads fighting over a shared
counter in OpenMP (74% of the time in attention, on many cores). [vLLM blog](https://vllm.ai/blog/2026-07-29-optimizing-vllm-on-arm-cpus).

**Red Hat and Intel in MLPerf v6.1** (2026) show what a tuned dense model does on current Xeons with vLLM: 1,507 tokens per second for Llama 3.1 8B offline on two Xeon 6972P, 7.85 per core (**extract**, [Red Hat](https://www.redhat.com/en/blog/red-hat-delivers-peak-performance-kubernetes-cpus-mlperf-inference-v61)). Red Hat names memory
bandwidth as the limit and recommends keeping one core free for the engine. Intel reports 56% more offline throughput than half a year before, on the same chip, from software alone (**search**, [Intel](https://www.intel.com/content/www/us/en/newsroom/news/data-center/intel-software-optimizations-boost-ai-inference-in-mlperf-v6-1.html)).

### What it means for you

- Your prefill runs at 15% of AMX's nominal speed and at 42% of the best that E36 measured for a matrix multiplication. That fits the literature, and it means there's room.
- Expect the pattern of the KDA paper: a kernel gets 2 to 3 times faster, the model 10 to 30%.
- Your machine has 8 cores, the papers use 64 or more. Problems with many threads (waiting, fighting over counters, NUMA) are smaller for you. Problems with caches and memory are the same.

## 3. Mixture of experts

The common theme: an expert needs enough tokens to be worth loading, and the batch has to provide them.

**Paged Experts in SGLang** (December 2026, **full**) keeps only some experts on the GPU. Its measurements help beyond that: a request keeps returning to the same experts. With 91 of 128 experts at hand, only 0.8% of the needed ones were missing, against 29% if the choice were
random. The authors warn that a batch needs the union of its requests' experts, and that results for one request don't carry over. [LMSYS post](https://www.lmsys.org/blog/2026-12-02-paged-experts/).

**MoE-Gen** (2025, **search**) lets attention and experts work with different batch sizes: it collects tokens until an expert has enough of them. [arXiv 2503.09716](https://arxiv.org/abs/2503.09716). **CoX-MoE** (2026, **search**) combines CPU and GPU. [arXiv 2605.17889](https://arxiv.org/abs/2605.17889).

**For you:** with 256 or more requests, nearly all experts are used in every step, so choosing which requests share a batch helps little. What's left is the cost per expert: loading 3 MB, unpacking, and few tokens (8 to 19) to spread it over.

## 4. Linear attention: the state

This is where the field moves fastest, because several large models of 2026 use linear attention (Qwen3.5 to Qwen4, Kimi, GLM-5.3, Nemotron).

**ReplaySSM** (October 2026, **extract**). The state changes by a small update per token: one key, one value. Instead of writing the whole state each time, keep a *checkpoint* and a list of the last updates. Reading uses both. After 16 tokens, all updates are applied together.

- State traffic falls by a factor of 1.7. (It would be 2 without the buffer and the write every 16th token.)
- Decode of Qwen3.5-4B at 256 requests: 1.68× for the kernel, **1.27× for the model**. Qwen3.5-122B, a mixture of experts: 1.46× and **1.20×**.
- One request alone: no gain.
- With speculative decoding: 1.85 to 2.10×, because going back after a wrong guess no longer needs a copy of the state for each guess.
- **It makes low precision safer.** A state that is rounded at every token collects errors. With ReplaySSM, it's rounded once per 16 tokens. The appendix also tests states stored in 4 bits. If they are read back, ordinary rounding breaks down on Gated DeltaNet
  after 64,000 tokens or more, and the authors recommend random rounding.
- All measurements are on GPUs.

[arXiv 2610.13778](https://arxiv.org/abs/2610.13778), [the authors' blog](https://tridao.me/blog/2026/replayssm/). vLLM's documentation reports 1.1 to 1.3× on a GB300 at 64 to 512 requests, and 3 to 7% less speed with one request.

**SketchSSM** (September 2026, **extract**) goes further and reads only an approximation of the state. Ten times less traffic, a kernel 5 times faster than the ordinary one and 3.4 times faster than ReplaySSM. The authors find the same accuracy as with full precision at rank 8. It's an approximation, though, so it needs your own
quality check. [arXiv 2609.33051](https://arxiv.org/abs/2609.33051), [code](https://github.com/SNU-ARC/SketchSSM).

**FlyWheel** (November 2026, **search**) ports ReplaySSM to TPUs and reports 1.8 to 2.3×. [arXiv 2611.01426](https://arxiv.org/abs/2611.01426). **SpecLA** (July 2026, **search**) adapts speculative decoding to linear attention. [arXiv 2607.16673](https://arxiv.org/abs/2607.16673).

**For you:** the state takes 25% of a decode step with 256 requests, and it's a large part that no batch can share. But E36 shows that with a 16-bit state the calculation takes about as long as the loading. So a CPU version must save passes over the data, not only
writes. I tried it in a small test: with a 16-bit state, ReplaySSM was no faster than one pass in the right order. It stays interesting for speculative decoding and for long answers, where rounding errors add up.

## 5. Number formats

| Source | Finding |
| --- | --- |
| SGLang CPU post, 2025 (**full**) | On AMX, FP8 experts reach 80 to 90% of INT8's speed. |
| Your E35 | BF16 experts are 21% faster than FP8 in prefill, and need twice the memory. |
| [FP8 matrix-vector products](https://arxiv.org/abs/2606.10493), June 2026 (**extract**) | Multiply first and apply the scale to the sum, not to each weight. By the authors' count, that needs about 5 cycles for 32 numbers instead of 12 for 16. Measured on AMD. |
| KTransformers (**full**, source code) | Unpacks FP8 through a table in two registers, one 32 × 32 tile at a time, and applies scales afterwards. |
| Arm post, 2026 (**full**) | INT8 for weights and inputs: up to 88% more throughput than BF16. 4-bit weights: up to 29% more on top. |
| [GLM-5.3-Flash with 4-bit experts](https://www.lmsys.org/blog/2026-12-16-glm53-mxfp4-h200/), December 2026 (**full**) | GSM8K 95.6% with MXFP4 and with FP8, 96.1% with BF16. 40% less memory. The same team runs the large projections of the linear attention in FP8: 7% more prefill (together with a change in communication), GSM8K unchanged. |
| [vLLM's Qwen4 post](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) (**full**) | On AMD GPUs, the recommended command converts the experts of your model to MXFP4 while loading. |
| [TileKV](https://arxiv.org/abs/2612.12029), December 2026 (**extract**) | For the KV cache on CPUs, converting on every read eats up the gain of a smaller format. |

**For you:** I tested the options with vLLM's kernels. Unpacking FP8 faster doesn't help. 4-bit experts are 1.2 times as fast in decode and need half the memory. INT8 experts are twice as fast in prefill, and in decode with 256 or more requests. What the literature can't tell you is how your model's answers change. That needs your question
sets.

## 6. Speculative decoding

The original papers ([Leviathan et al.](https://arxiv.org/abs/2211.17192), [Chen et al.](https://arxiv.org/abs/2302.01318), 2022 and 2023) assume that checking several tokens costs about as much as writing one. That holds as long as loading the weights takes most of the time.

**For mixtures of experts, the papers disagree**, all **search**:

- [MoESD](https://arxiv.org/abs/2505.19645) finds up to 2.3× at medium batch sizes. Its argument: with few tokens per expert, a mixture of experts stays memory-bound at larger batches than a dense model does, so extra tokens stay cheap longer.
- [Cascade](https://arxiv.org/abs/2506.20675) and [MoE-Spec](https://arxiv.org/abs/2602.16052) start from the opposite observation: extra tokens activate extra experts, and speculation can slow the model down. One switches it off when it doesn't pay, the other limits which experts guessed tokens may use.

Both are right in their range. The question is whether a step is limited by loading or by computing. Your E33 shows the border: a clear gain with 64 requests on GSM8K, a loss of 3 to 15% on 512/128 jobs with 64 to 256 requests.

**Without a draft model.** Suffix decoding looks for earlier text that ends like the current one and proposes what followed. It helps when outputs repeat: extraction, code edits, templates. vLLM's new version (November 2026, **full**) runs on GPUs. The post also says that without a rule that stops useless checks, it
loses speed from about 32 requests on. [vLLM blog](https://vllm.ai/blog/2026-11-30-suffix-decoding-mrv2), [original paper](https://arxiv.org/abs/2411.04975).

**For you:** not now. It becomes interesting again when experts and state are cheaper, because vLLM's CPU code saves a full copy of the state (63 MB in 32 bits) per guessed token today.

## 7. Batching, scheduling, memory

The ideas that every engine uses now, cited from general knowledge, not read again for this review: continuous batching (Orca, OSDI 2022), KV cache in pages ([vLLM](https://arxiv.org/abs/2309.06180), 2023), prompts in chunks between decode steps ([Sarathi-Serve](https://arxiv.org/abs/2403.02310), 2024), and separate
machines for prefill and decode ([DistServe](https://arxiv.org/abs/2401.09670), 2024). The last two solve latency problems. An offline job doesn't have them.

**For offline jobs**, BlendServe (ASPLOS 2026, **search**) orders requests so that shared prefixes are reused and each batch mixes requests that need arithmetic with requests that need memory.

**For KV caches on CPUs**, TileKV (**extract**) builds on vLLM's CPU backend and shares reads of a common prefix between requests. Gains are 1.9 to 4.1× when most of the prompt is already cached, and much less otherwise. In your runs, attention with a KV cache takes 2% of a decode step.

**For the memory plan**, vLLM's post on draft models (December 2026, **full**) describes how each kind of cache now can have its own page size. That matters for you, because your requests take 81 MB each and need about 47. [vLLM blog](https://vllm.ai/blog/2026-12-01-inferact-redhat-speculative-decoding).

**For you:** batching is in good shape. What's open: less waste per request, a cache for shared instructions (your R57), and a smaller VM.

## 8. The model itself

Qwen4 already contains most ideas that make models cheaper to run: a mixture of experts, [Gated DeltaNet](https://arxiv.org/abs/2412.06464), sparse attention, a 20 GB [n-gram table](https://arxiv.org/abs/2601.07372) that is looked up instead of computed, and a head for guessing tokens.

One part goes the other way. The four parallel streams, a form of [hyper-connections](https://arxiv.org/abs/2409.19606), improve quality but add two projections with unusual shapes before every half layer. That's 12% of the arithmetic, spread over 81 small calls. Two reports on GPUs had to rework exactly this part: vLLM's launch post,
which overlaps its steps, and AMD's work on [the larger sibling](https://www.lmsys.org/blog/2026-12-08-qwen38-flash-next-mi355x/) (both **full**), which found that each result was computed several times over. In your prefill, they reach a quarter of the speed that the best multiplications show (see the code review).

## 9. What the literature doesn't answer

1. **ReplaySSM on a CPU.** My small test says: little, with a 16-bit state. Nobody has published a real one.
2. **Prefill of such a hybrid model on few cores.** The KDA paper covers one kernel, at 64 cores and one request.
3. **Hyper-connections on CPUs.** Nothing found.
4. **Which experts real batch jobs use.** Papers measure single requests or assume an even spread.
5. **Cost.** Nearly all papers report speed on fixed hardware. Whether a job fits a cheaper VM is rarely a question.

These are the places where your experiments would be new.

## Pages I couldn't read

| Page | What happened | Worth getting? |
| --- | --- | --- |
| **InfAMAX: Bridging the Compute-Memory Gap in Intel AMX for Efficient LLM Inference**, IEEE Computer Architecture Letters 25(1), 198–201, 2026, [DOI 10.1109/LCA.2026.3693303](https://doi.org/10.1109/LCA.2026.3693303) | The [publisher's page](https://www.computer.org/csdl/journal/ca/2026/01/11520197/2gtPQD4H8ys) came back without the text. [ResearchGate](https://www.researchgate.net/publication/404887452_InfAMAX_Bridging_the_Compute-Memory_Gap_in_Intel_AMX_for_Efficient_LLM_Inference) only offers to ask the authors. | **Yes.** Four pages about exactly your problem: how to load tiles without overloading the memory buffers. |
| arxiv.org, huggingface.co | Blocked for programs in the sandbox. I read them through a tool that returns extracts. | The PDFs of [ReplaySSM](https://arxiv.org/pdf/2610.13778), [KDA on AMX](https://arxiv.org/pdf/2612.12960) and [HiNa-MoE](https://arxiv.org/pdf/2610.05123) would let me check formulas and tables word by word. Helpful, not urgent. |
| BlendServe (ASPLOS 2026) | Only seen in search results; I stopped at my limit for web pages. | Only if your jobs share long instructions. |

If you download any of these, attach them here and I'll add them.

## If you read only four things

1. [ReplaySSM, the blog version](https://tridao.me/blog/2026/replayssm/): the idea with the largest effect on your decode.
2. [KTransformers' document on AMX](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/AMX.md): how a good expert kernel is built, in ten minutes.
3. [KDA on AMX](https://arxiv.org/abs/2612.12960): the closest published work to your prefill.
4. [Arm's post on vLLM](https://vllm.ai/blog/2026-07-29-optimizing-vllm-on-arm-cpus): why you should profile before you optimize.
