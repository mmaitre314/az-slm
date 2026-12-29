# Crash course: what makes LLM inference fast or slow

Written for a computer scientist who knows caches, compilers and complexity, but hasn't tuned an LLM before. Every idea is worked
through with numbers from your own experiment E36: Qwen4-35B-A3B-FP8 on vLLM, on 8 Emerald Rapids cores with AMX and 128 GiB of memory.

Reading time is about an hour. If you only have ten minutes, read sections 1, 3 and 4.

| Section | What you can do afterwards |
| --- | --- |
| 1. The one idea | say what limits any LLM step |
| 2. What the model computes | count operations and bytes for each part of Qwen4 |
| 3. Two limits: arithmetic and memory | predict the speed of a matrix multiplication from its batch size |
| 4. Predict a step, then compare | find the parts of vLLM that are far from their limit |
| 5. The CPU | explain why AMX reaches 10 of its 25 TFLOPS |
| 6. Fast matrix multiplication | spot a bad loop order in source code |
| 7. Mixture of experts | explain why this model needs large batches |
| 8. Memory per request | explain why decode has a ceiling |
| 9. Batching and scheduling | choose batch settings |
| 10. Number formats | say when fewer bits help, and when they hurt |
| 11. Speculative decoding | say why it stops paying off in large batches |
| 12. Measuring | set up an experiment that can prove you wrong |
| 13. From speed to cost | turn tokens per second into dollars |

## 1. The one idea

An LLM step is a long chain of matrix multiplications. On the left are the tokens of this step, one row each. On the right are the
weights, billions of them. The chain is the same for every token, and nothing in it depends on the data except which experts are used.

Two resources can run out while the CPU works through the chain:

- **arithmetic**, in operations per second (FLOPS)
- **memory traffic**, in bytes per second, because the weights don't fit into the caches

The weights have to be loaded once per step, however many tokens the step has. So the number of tokens that share a step decides which
of the two runs out first. With one token, the CPU loads a weight, does two operations with it and waits for the next one. With 500
tokens, it does 1,000 operations per weight, and loading no longer matters.

Every optimization in the literature does one of five things:

1. **More work per byte loaded**: larger batches, speculative decoding.
2. **Fewer bytes**: smaller number formats, smaller state, fewer passes over the same data.
3. **Fewer operations**: caching results, skipping parts of the model.
4. **Getting closer to what the hardware can do**: better loops, better use of caches and AMX.
5. **Less waiting**: overlapping loading with computing, and scheduling with computing.

To know which one helps, first find out which limit you are at and how far away from it you are. The rest of this course is about that.

## 2. What the model computes

A token enters as a vector of 2,048 numbers and goes through 40 layers. Each layer has two halves. The first mixes information *between*
tokens (attention or something like it). The second works on each token alone (here, a mixture of experts). At the end, the
output layer, `lm_head`, turns the vector into scores for 248,320 possible next tokens.

Qwen4-35B-A3B has five kinds of parts:

| Part | What it does | Weights used per token | Operations per token | Bytes per step |
| --- | --- | ---: | ---: | ---: |
| Routed experts | 8 of 256 small networks per layer, chosen for each token | 1,007 M | 2.01 G | up to 32.2 GB (FP8) |
| Linear attention, projections (30 layers) | computes queries, keys, values and gates, and the output | 1,011 M | 2.02 G | 2.0 GB |
| Sparse attention, projections (10 layers) | the same for the layers with a KV cache | 286 M | 0.57 G | 0.6 GB |
| Hyper-connections | mixes four parallel copies of the token vector, 81 times per step | 350 M | 0.70 G | 0.7 GB |
| Shared expert and router | one expert that every token uses, and the choice of the other eight | 147 M | 0.29 G | 0.3 GB |
| `lm_head` | scores for the next token | 509 M | 1.02 G | 1.0 GB |

The table follows from the configuration file and two rules:

- **Two operations per weight and token**: one multiplication, one addition.
- **Bytes per step = weights × bytes per weight**, once per step, however many tokens there are. Here experts are stored in 8 bits, the
  rest in 16.

A prompt token costs about 5.8 billion operations (it skips `lm_head`; the linear attention itself adds 0.17 billion). A written token
costs about 6.6 billion.

The model also keeps something for each request between steps: a cache of keys and values in the sparse attention layers, and a
fixed-size state in the linear attention layers. Section 8 is about those.

### Prefill and decode

Serving a request has two phases that behave like two different programs:

- **Prefill** reads the prompt. All its tokens are known, so they go through the model together: 512 tokens, one step.
- **Decode** writes the answer. Each token depends on the one before, so each request adds one token per step.

In E36, one request alone ran at 338 tokens per second in prefill and 10 in decode. The hardware and the arithmetic per token are the same.
Only the number of tokens per step differs.

## 3. Two limits: arithmetic and memory

Two numbers describe the machine. E36 measured both:

- **8.6 TFLOPS**: the best speed of vLLM's matrix multiplication
- **124 GB/s**: reading from memory with 8 threads

Their ratio, 8.6 T ÷ 124 G ≈ 70 operations per byte, is the **machine balance**. In the time it takes to load one byte, the CPU can do about
70 operations.

Now take a multiplication with *m* rows of input (tokens). Each weight gives 2*m* operations. A BF16 weight has 2 bytes, so the
multiplication does *m* operations per byte. An FP8 weight has 1 byte, so it does 2*m*. This number is called **arithmetic intensity**.

- Intensity below 70: loading the weights takes longer than computing with them. The step is **memory-bound**.
- Intensity above 70: it is **compute-bound**.

For BF16 the border is at about 70 rows, for FP8 at about 35.

This is the **roofline model**: the best possible speed is the smaller of 8.6 TFLOPS and 124 GB/s × intensity. It assumes that the CPU
loads and computes at the same time. If the code loads first and computes afterwards, the two times add up:

```text
time = bytes ÷ 124 GB/s + operations ÷ 8.6 TFLOPS
```

Here are both versions next to what E36 measured for vLLM's multiplication:

| Rows of input | 1 | 16 | 32 | 64 | 128 | 256 | 512 | 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Roofline, TFLOPS | 0.12 | 2.0 | 4.0 | 7.9 | 8.6 | 8.6 | 8.6 | 8.6 |
| Loading, then computing | 0.12 | 1.6 | 2.7 | 4.1 | 5.6 | 6.8 | 7.6 | 8.4 |
| **Measured** | 0.09 | 1.6 | 2.6 | 3.3 | 4.8 | 6.2 | 7.2 | 8.6 |

The sum fits well. Two lessons:

- A two-parameter model predicts the speed over a range of 1 to 100. You can do this kind of estimate on paper before you run anything.
- vLLM hardly overlaps loading and computing. Around 70 rows, code that did would be up to twice as fast. That is where "get closer to the
  hardware" has the most to give.

## 4. Predict a step, then compare

The most useful habit in performance work: calculate the shortest possible time for each part, then divide it by the measured time. Parts
far below 100% are where the code, not the hardware, is the problem.

One decode step with 256 requests:

| Part | Load | Compute | Sum | Measured in E36 | Sum ÷ measured |
| --- | ---: | ---: | ---: | ---: | ---: |
| Experts, with router and shared expert | 262 ms | 68 ms | 330 ms | 553 ms | 60% |
| State of the linear attention (read and write) | 260 ms | small | 260 ms | 329 ms | 79% |
| Other matrix layers | 29 ms | 107 ms | 136 ms | 247 ms | 55% |
| Hyper-connections | 6 ms | 21 ms | 26 ms | 123 ms | **21%** |
| Rest | | | | 46 ms | |
| **All** | | | **753 ms** | **1,331 ms** | **57%** |

How to read it:

- **State, 79%.** This part already runs near memory speed. Better code gains little. Only moving fewer bytes helps (section 8).
- **Experts, 60%.** Partly limited by memory, partly by the work of unpacking FP8 (section 10).
- **Hyper-connections, 21%.** Small, but far from the limit. When a part is that far off, there's usually a specific reason in the code. The
  code review names it.

For prefill with 16,384 tokens per step, loading takes 0.3 s and computing 10.9 s at 8.6 TFLOPS. E36 measured 26.2 s. So 58% of the time goes into
something other than arithmetic at full speed. E36 couldn't say what, because the engine ran out of memory before it got to the profile. In a job with
512 tokens in and 128 out, prefill is 61% of the time, so this was the largest open question. The code review has a first profile.

**Amdahl's law** then tells you what a fix is worth. If a part takes the share *s* of the time and gets *f* times faster, the whole gets
1 ÷ (1 − s + s ÷ f) times faster. Hyper-connections are 9% of the decode step: made three times faster, they shorten it by 6%. Experts are
42%: made only 1.3 times faster, they shorten it by 10%.

## 5. The CPU

Your VM has 8 cores of a Xeon Platinum 8573C (Emerald Rapids).

**Caches.** Each core has 48 KB of L1 and 2 MB of L2 for itself. The L3 is shared with other customers' VMs on the same processor, so its size
in `lscpu` isn't what you get. Rough distances: L1 delivers two 64-byte lines per clock cycle, L2 about half a line to one, memory about 1/12
of a line per core when all cores load at once.

**Hyperthreads.** 16 vCPUs are 8 cores. The two threads of a core share one AMX unit and one set of caches, so a second thread adds nothing
here. You already bind one thread per core. Good.

**AVX-512** works on 64 bytes at a time. For BF16 there's an instruction that multiplies and adds 32 pairs of numbers.

**AMX** works on *tiles*: eight registers of 16 rows × 64 bytes. One instruction (`TDPBF16PS`) multiplies a tile of 16 × 32 BF16 numbers with
another one and adds the result to a tile of 16 × 16 FP32 sums. That's 16,384 operations. The unit can start one every 16 cycles, so a core does 1,024
operations per cycle, 16 times what one AVX-512 unit does. At 3 GHz, 8 cores reach 25 TFLOPS on paper.

**Why you see 10 at best.** Each such instruction needs a fresh input tile and a fresh weight tile, 1 KB each. To start one every 16 cycles, the core
would have to load 128 bytes per cycle, which only L1 can deliver. A tile that is used twice halves that. The standard inner loop therefore
keeps two input tiles, two weight tiles and four result tiles, so each loaded tile is used twice. That's 64 bytes per cycle, which is about what
L2 delivers in the best case. In practice, 40 to 60% of the number on paper is good. The literature reports 5 to 40% for whole models.

**INT8** doubles the arithmetic: the same tile holds 64 numbers per row instead of 32, so one instruction does 32,768 operations.

**Pages.** Programs use virtual addresses. The CPU keeps recent translations in a table with about 2,000 entries (the TLB). With normal 4 KB
pages, that covers 8 MB. Code that jumps around in a buffer of hundreds of MB misses the table at almost every access, and in a VM each miss is
expensive, because both the guest's and the host's page tables have to be walked. With 2 MB pages ("huge pages"), the same table covers 4 GB. That sounds like an easy win. In my tests on this model it brought no clear gain, which is a good example
for the rule in section 12: measure first.

## 6. Fast matrix multiplication

Everyone's first version has three loops and runs at 1% of the possible speed. A fast version does three things:

1. **Blocking.** It cuts the matrices into pieces, so that the piece in use stays in a cache until it has been used many times.
2. **Packing.** It copies each piece into one contiguous buffer, in the order in which the inner loop reads it.
3. **A micro-kernel.** A few hand-made instructions multiply small blocks. For AMX that's 32 × 32 results with the tiles from section 5.

vLLM takes the micro-kernel from Intel's oneDNN library. It is called **brgemm** in the code and is close to optimal for one block. What vLLM decides
itself is everything around it: in which order the blocks are visited, and what gets copied. That is where the problems are.

**How to judge a loop order.** Ask for each of the three matrices: how often is this loaded from memory, and how often would be enough?

Here's a real case, the first projection inside the hyper-connections (`packed_linear.h`). It multiplies an input of 16,384 tokens × 8,192 numbers
(268 MB) with a small weight matrix of 8,192 × 272 (4.5 MB). The loops are:

```text
for each block of 32 output columns        (9 of them)
    for each block of 32 tokens            (512 of them)
        multiply: 32 tokens x 8,192 inputs with 8,192 x 32 weights
```

The comment in the code says that a thread reuses each weight block from cache. That's true, and it's right for a few tokens. But with 16,384
tokens, the input is the large matrix, and this order loads it from memory **nine times**. The weights would fit into the caches; the input doesn't.
Turn the loops around, and the input is loaded once:

```text
for each piece of 1,024 inputs             (weights for it: 557 KB, fits into L2)
    for each block of 32 tokens            (64 KB of input)
        for each block of 32 output columns
            multiply and add
```

You'll find this pattern, large data loaded again and again, several times in the code review.

**Order matters, too.** The CPU notices when a program reads memory in order, and loads the next lines before they're needed. If the program reads 64 bytes and skips 192, this
works badly. vLLM's update of the state does that. Reading the same data row by row, and asking for it a little ahead, made it 1.5 times as fast in my test, with
exactly the same calculations.

## 7. Mixture of experts

A layer has 256 experts, and each token uses 8 of them. That makes the model cheap in arithmetic: 3 billion of its 35 billion parameters per
token. But it changes the batching rule. What counts isn't the number of tokens in the step, but the number of tokens *per expert*:

```text
tokens per expert = tokens in the step × 8 ÷ 256 = tokens ÷ 32
```

| Tokens in the step | 1 | 64 | 256 | 608 | 16,384 (prefill) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Share of the experts in use | 3% | 87% | 100% | 100% | 100% |
| Tokens per expert | – | 2 | 8 | 19 | 512 |

(The share is 1 − (1 − 8/256)ⁿ if tokens choose their experts independently. Real text is less even: some experts are popular.)

FP8 weights need about 35 tokens per load to leave the memory-bound region. Decode reaches that only with about 1,100 requests, more than your
memory holds. So **in decode, the experts always cost about 32 GB of loading per step**, 260 ms at full memory speed. This is the constant part that
large batches spread over more requests. It also explains why the format of the experts matters so much: half the bytes means half of that
constant.

In prefill, each expert sees 512 tokens. Loading is irrelevant there; arithmetic and loop quality count.

## 8. Memory per request

### Attention and the KV cache

Classic attention compares each new token with all earlier ones. To avoid recomputing them, the model stores two vectors (key and value) per
earlier token, the **KV cache**. It grows with the length of the text. In Qwen4, only 10 of 40 layers do this, with small keys and values, so
it's 20 KB per token: 13 MB for a request of 640 tokens.

### Linear attention and its state

The other 30 layers use **Gated DeltaNet**. They replace the growing cache by a matrix of fixed size, here 32 heads × 128 × 128 numbers per layer.
Think of it as an associative memory: writing stores a pair (key, value), reading asks for the value that belongs to a query. For every new token, each
head does:

```text
S     = g · S                  forget a little (g is slightly below 1)
error = v − kᵀS                compare the new value with what the memory already says about this key
S     = S + β · k · error      correct the memory (β between 0 and 1)
out   = qᵀS                    read the answer for the query
```

The state has a fixed size, 63 MB per request in FP32, which is great for long texts. But **every token reads and writes all of it**. That's 126 MB of memory
traffic per token, and no batch can share it, because each request has its own.

### Why decode has a ceiling

The time of a decode step has three parts:

```text
step time = a + b × (share of experts in use) + c × requests
```

E36 measured a = 0.10 s, b = 0.21 s and c = 4.0 ms (3.5 ms with a 16-bit state). The first two are shared by the batch. The third isn't. With more and more
requests, tokens per second approach 1 ÷ c = 250 (290). You're at 243, so larger batches have little left to give. **From here on, only a
smaller c makes decode faster**: the experts' arithmetic per token, the state, the other layers and the hyper-connections.

### How to shrink the state's traffic

- **Smaller numbers.** BF16 instead of FP32 halves the bytes. In E36 that saved only 11% of the time, because the calculation then became the limit.
- **Fewer passes.** vLLM walks through each matrix twice per token: once for `kᵀS`, once for the update and `qᵀS`. Both products can be computed in one
  pass, if the update is applied the next time around.
- **Writing less often.** Keep the last 16 updates (two vectors each) in a small buffer, and read the state without writing it. Every 16th token,
  apply all updates at once. This is the idea of **ReplaySSM**. vLLM has it for GPUs, but not for CPUs. In my test on your CPU type, one pass in the right order was as
  fast, and it's simpler.

## 9. Batching and scheduling

- **Continuous batching.** Requests join and leave the batch at every step. vLLM does this by default. Nothing to do.
- **Tokens per step** (`max_num_batched_tokens`). It limits how many prompt tokens go into one step. For you, 16,384 to 32,768 is best. Less
  wastes loads, more needs memory for intermediate results.
- **Requests at once** (`max_num_seqs`) is limited by memory: `requests = cache size ÷ bytes per request`. Bytes per request aren't only the state
  and the KV cache. vLLM gives out memory in blocks of one size, and some stay nearly empty. In your runs, a request took 81 MB and needed about 47.
- **Latency.** A larger batch makes each request slower: 128 tokens take 13 s alone and 5 minutes in a batch of 608. For a batch job that's
  irrelevant. For a chat it isn't. (Little's law connects the two: requests in the system = throughput × time per request.)
- **Mixed steps.** While some requests still read their prompt, others already write. Those steps contain 16,384 prompt tokens and a few written
  ones, and take 26 s. With offline jobs that's fine.

Offline batch work is the easiest case in LLM serving: no deadlines, all inputs known. The usual advice about latency, streaming and
splitting prefill from decode doesn't apply to you.

## 10. Number formats

| Format | Bits | How AMX uses it | Notes |
| --- | ---: | --- | --- |
| BF16 | 16 | directly | upper half of an FP32 number |
| FP8 (E4M3), a scale per 128 × 128 block | 8 | must be unpacked to BF16 first | your checkpoint's experts |
| INT8, a scale per row | 8 | directly, with twice the operations per second | inputs must be converted to 8 bits, too |
| MXFP4, a scale per 32 numbers | 4 (4.25 with scales) | must be unpacked to BF16 first | half the bytes of FP8 |

When do fewer bits help?

- **Memory-bound** (experts in decode): time follows the bytes. FP8 → MXFP4 halves the loading.
- **Compute-bound** (prefill): bytes don't matter. A smaller format helps only if the arithmetic gets cheaper (INT8), and it *hurts* if the CPU has to unpack
  it. E35 measured exactly that: BF16 experts were 21% faster than FP8 in prefill.
- **Capacity**: smaller weights leave more room for requests, or fit into a cheaper VM.

INT8 is the interesting case for you. It has as many bytes as FP8, but needs no unpacking. With 256 requests, one layer of FP8 experts took 67 ms in my test and INT8 35 ms. Loading alone
takes 26 ms there. So the FP8 version was mostly busy unpacking, not waiting for memory.

Every change of format needs a quality check on the same questions before and after, as you did in E35 and E36. Compare question by question, not only the
totals: 8 changed answers in both directions are noise, 8 in one direction aren't.

## 11. Speculative decoding

Idea: a cheap method guesses the next *k* tokens. The model then checks all of them in one step, like a tiny prefill, and keeps the ones it agrees with. The
result is the same text. Qwen4 comes with a small extra layer (MTP) that makes such guesses.

```text
speedup = tokens gained per step ÷ (time of a step with k + 1 tokens per request ÷ time of a normal step)
```

- **Few requests**: the step is memory-bound, and extra tokens are almost free. A step with 4 tokens per request takes hardly longer. Large gain.
- **Many requests**: each extra token costs real arithmetic, and wrong guesses are wasted. For this model it's worse: more tokens hit more experts, and
  vLLM saves the whole 63 MB state after each guessed token, so that it can go back.

E33 shows both sides: 32% less time on GSM8K with 64 requests, but 3 to 15% slower on 512/128 jobs with 64 to 256 requests.

## 12. Measuring

A routine that works:

1. **Wall time of a real job.** That's the number you want to improve.
2. **Split it into prefill and decode**, and measure each alone. You did this in E36.
3. **Profile each phase** by operator. Do it for prefill, too.
4. **Compare with the limit** (section 4). Pick the part where share × distance is largest.
5. **Test that part alone**, once with data in the cache and once from memory. If both are slow, the calculation is the problem. If only the
   second one is, it's the memory access. E36's test of the state update is a good example.
6. **Change one thing**, and write down beforehand what you expect and what would prove you wrong.
7. **Go back to step 1.** An operator that is twice as fast is worth nothing if the job doesn't get faster.

Traps that cost me or others time:

- **Different VMs of the same size differ** by up to 25% (your E08 and E18). Compare variants on one VM, alternating A B A B.
- **First runs are slow**: memory pages are touched for the first time, kernels are compiled. Throw them away.
- **Requests that don't fit wait silently.** "256 requests" may be 235. Log how many really run.
- **Synthetic weights spread tokens evenly over the experts.** Real text doesn't.
- **A benchmark of one operator may take another code path than the model.** vLLM picks one of two libraries by the size of the weights.
- **The environment counts.** My first comparisons ran without the memory allocator that vLLM's image uses, and some gains looked larger than they are.
- **Percentages of different things.** "The kernel is 1.6 times faster" often means 1 to 10% for the whole model. Read papers with that in mind.

## 13. From speed to cost

```text
$ per million tokens = $ per hour ÷ (tokens per second × 3600) × 1,000,000
```

475 tokens per second at $1.326 per hour are $0.78 per million. So there are two levers of the same strength: tokens per second, and the price of the machine. Your model
needs about 60 GB for weights and tables plus the requests' memory. If all of it fits into 64 GiB, the same CPU costs $0.836 instead of $1.326 per hour. That alone is
worth as much as a 59% faster engine.

For one job, prefill and decode add up: 512 ÷ 625 + 128 ÷ 243 = 0.82 + 0.53 = 1.35 s of machine time per request. Prefill 20% faster saves 0.14 s, decode 20%
faster 0.09 s.

## 14. Check yourself

<details><summary>1. A BF16 layer runs with 8 tokens per step. Would AMX instead of AVX-512 help?</summary>

Hardly. 8 operations per byte is far below 70, so loading the weights takes about nine times as long as the arithmetic at full AMX speed.
</details>

<details><summary>2. Someone offers an INT8 version of the experts that's as accurate as FP8. Where would it help you?</summary>

In prefill: twice the arithmetic per cycle, and no unpacking. In decode, too, although it has as many bytes as FP8: the unpacking disappears, and what's left is loading. In my test, INT8 experts
were about twice as fast in both.
</details>

<details><summary>3. Decode runs at 243 tokens per second with 608 requests. The VM gets twice the memory. How much faster can decode become?</summary>

At most 290 ÷ 243 = 1.2 times, because each request costs 3.5 ms that nobody shares. The formula gives about 266 tokens per second for 1,216 requests.
</details>

<details><summary>4. A paper reports a 5-fold faster state update. What does that do to your decode step?</summary>

The state takes 329 of 1,331 ms with 256 requests. Five times faster saves 263 ms, so the step gets 1.25 times faster. With E36's job, where decode is 39% of the time, the
job gets about 8% shorter.
</details>

<details><summary>5. Why is prefill with one prompt only half as fast as with 32 prompts, although 512 tokens are far more than 70?</summary>

Because an expert sees only 512 ÷ 32 = 16 of them. The experts stay memory-bound until about 1,100 tokens are in the step.
</details>

<details><summary>6. An operator reads a 268 MB buffer and writes another one of the same size. What is the shortest possible time?</summary>

268 MB read, 268 MB written, and normally 268 MB more, because the CPU loads a cache line before it overwrites it. That's 805 MB ÷ 124 GB/s ≈ 6.5 ms. Stores that bypass the cache
avoid the third part.
</details>

## Glossary

| Term | Meaning |
| --- | --- |
| **AMX** | matrix unit in Intel server CPUs; works on tiles of 16 × 64 bytes |
| **brgemm** | oneDNN's small matrix multiplication, used as the inner kernel |
| **decode, prefill** | writing the answer token by token; reading the prompt |
| **E4M3** | the FP8 format with 4 exponent and 3 mantissa bits |
| **GDN** | Gated DeltaNet, the linear attention in 30 of 40 layers |
| **hyper-connections (HC)** | four parallel copies of the token vector, mixed before each half layer |
| **KV cache** | stored keys and values of earlier tokens |
| **MoE, routed expert** | mixture of experts; a small network that only some tokens use |
| **MTP** | multi-token prediction, a small layer that guesses the next tokens |
| **QSA** | Qwen Sparse Attention, attention that looks only at a selection of earlier tokens |
| **roofline** | the smaller of the arithmetic limit and the memory limit |
| **SSM** | state-space model; used loosely for models with a fixed-size state |
| **TLB** | the CPU's table of recent address translations |

## What to read next

1. **Roofline**: Williams, Waterman, Patterson, [Roofline: an insightful visual performance model](https://doi.org/10.1145/1498765.1498785) (2009). Ten pages, still the best start.
2. **Matrix multiplication**: Goto, van de Geijn, [Anatomy of high-performance matrix multiplication](https://doi.org/10.1145/1356052.1356053) (2008). Explains blocking and packing.
3. **LLM costs on paper**: Pope et al., [Efficiently scaling transformer inference](https://arxiv.org/abs/2211.05102) (2022).
4. **Batching**: Kwon et al., [the vLLM paper](https://arxiv.org/abs/2309.06180) (2023).
5. **Your model's bottleneck**: [ReplaySSM](https://arxiv.org/abs/2610.13778) (2026).

The literature review covers the recent work, and the code review applies all of this to vLLM's source.
