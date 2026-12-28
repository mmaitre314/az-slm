# E37: Context size: what fits, what it costs, and does the model still find things

| | |
| --- | --- |
| Status | done |
| VMs | `cx-a` (eastus2) and `cx-b` (westus3), both `Standard_E16ds_v6`: 8 cores, 16 vCPUs, 128 GiB, Regular |
| Stack | vLLM 0.36.0rc1.dev666 CPU, image pinned as in [E33](../E33-qwen4-moe-cpu/) |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` |
| Dates | 2026-12-28, 18:49 to 20:32 UTC |
| Cost of the experiment | about $3.75 (2.8 hours of VM time) |
| Raw data | [`raw/`](raw/) |

## In short

- **The whole window can be used, but only by one or two requests at once.** The VM has room for 2.7 million tokens in total. That's
  39,680 for each of 64 requests, 17,920 for 128, 7,040 for 256 and 1,280 for 608, prompt and answer together. Requests about the same
  text share it: 64 questions about one text of 1M tokens ran together.
- **Reading slows down with length, and larger batches don't help.** The first 16,000 tokens go in at 546 tokens per second, the
  last of 1M at 105. A text of 64,000 tokens takes 2 minutes ($0.05), 262,000 tokens take 12 ($0.28), and 1M takes 1 hour and 41
  minutes ($2.23).
- **Most of that time is one search that vLLM does without AMX.** Rewritten for AMX (`bench/e37_scan.c`), it picks the same places
  in the text, and 1M tokens take 40 minutes ($0.87).
- **Writing gets 16 to 31% slower when long contexts fill the memory.** 64 requests write 127 tokens per second with 1,000 tokens
  each, and 99 with 39,640. One request writes 10.8, and 8.6 with a context of 1M tokens.
- **The full 262,144 tokens of output fit, but they take 7 to 9 hours.** Ten requests fit into memory at once and need 16 to 21
  hours for that many tokens each. With 64 at once, each can write 5,000 to 6,500 tokens in an hour (calculated from the measured
  speeds).
- **The model finds single facts in a text of any length:** 48 of 48 up to 524,000 tokens and 46 of 48 at 1M. Combining two facts
  works 21 to 23 times out of 24 up to 524,000 tokens and 15 times at 1M. Lists of four things were incomplete in 30 of 80 cases,
  in short texts as well as long ones.
- **The longer the prompts, the less batches save.** With an answer of 500 tokens, as many requests as fit are 17× cheaper than
  one at a time for prompts of 740 tokens, 1.5× for 39,000 and not at all for 1M.

## Question

The model card promises a window of 1,048,576 tokens and recommends up to 262,144 tokens of output. How much of that can be used on
this VM?

1. How long can the context be with 1, 64, 128, 256 requests at once, and with as many as possible?
2. How do reading (prefill) and writing (decode) slow down as the context grows?
3. Does the model still find facts in a text of up to 1M tokens? The model card has no results for long texts.
4. How much of the 262,144 tokens of output is practical?

All earlier experiments stayed below 17,000 tokens.

## What fits: calculated before the test, and confirmed by it

The window is shared: prompt, thinking and answer together can't pass 1,048,576 tokens. Three things need memory:

- **21,120 bytes per token of context.** Only 10 of the 40 layers keep something for every token: 2,048 bytes of keys and values, and
  64 bytes of index (one compressed key for every 4 tokens). The other 30 layers have a state of fixed size.
- **A fixed amount per request**, mostly that state: 5 cache blocks, 68 MB with a 16-bit state or 122 MB with the default 32-bit one.
- **Rounding:** the cache is handed out in blocks of 640 tokens (16-bit state) or 1,152 tokens (32-bit).

This formula gives the numbers that vLLM logged in E36 (612.7 requests of 1,024 tokens) and in an earlier run (82.0 requests of 16,384
tokens). The model takes about 60 of the 128 GiB, so 54 GiB can be cache. That is room for 2.7 million tokens in total:

| Requests at once | Longest context for each, 16-bit state | 32-bit state |
| --- | --- | --- |
| 1 or 2 | 1,048,576 (all of it) | 1,048,576 |
| 4 | 682,880 | 679,680 |
| 10 | 270,720 | 268,416 |
| 32 | 82,560 | 79,488 |
| 64 | 39,680 | 36,864 |
| 128 | 17,920 | 14,976 |
| 256 | 7,040 | 4,608 |
| 384 | 3,840 | 1,152 |
| 608 | 1,280 | – |

As a rule: 2.74 million divided by the number of requests, minus 3,200 tokens (minus 5,760 with the 32-bit state), rounded down to
whole blocks. Longer contexts than that don't fail: the requests that don't fit wait for the others.

![Longest context by number of requests](what-fits.svg)

A long window also costs memory by itself. vLLM reserves 16 bytes per token of the window for each request that it may run at once
(`max_num_seqs`), used or not: the token numbers and three position numbers per token. A window of 1M tokens takes 1.1 GB with 64
requests and 10.7 GB with 640, which wouldn't fit next to a 54 GiB cache. So the window must be set to what the batch needs.
(Found in vLLM's code after the first version of this page, before anything was measured. H1 first said that the window costs
nothing.)

## Why a long context should be slower

For every token that it computes, each of the 10 sparse attention layers compares 4 queries with the whole index, picks the best 512
blocks, and looks only at those 2,048 tokens. So the attention itself has a fixed cost, but the search grows with the context: at 1M
tokens it goes through 262,144 keys per layer, 671 MB for one token.

vLLM's code for this search (`csrc/cpu/sgl-kernels/paged_mqa_logits.cpp`) handles one token after the other and doesn't use AMX.
When 16,000 tokens of a prompt are computed together, it goes through the same keys 16,000 times. `bench/e37_scan.c` compares a
few keys with many tokens at once, with AMX. On another machine (the sandbox in which this was written, 4 cores) both find the
same blocks, and the new one takes 1/11 to 1/22 of the time when a long text is read.

## Hypotheses

Written and committed before anything was measured on a VM.

- H1, memory: the table above is right within 2%, and vLLM will report 2.6 requests of 1,048,576 tokens. With 64 requests and a window
  of 1M tokens, the VM has about 1 GB less free memory than in E36.
- H2, reading: from about 400 tokens/s in the first 16,000 tokens down to 90 to 140 at 1M. A text of 1M tokens takes 80 to 120
  minutes, 256,000 tokens 13 to 17, and 64,000 about 3.
- H3, writing, one request: less than 15% slower at 1M tokens than at 1,000 (E36: 10 tokens/s).
- H4, writing with a full cache: at most 15% slower than E36's short requests at the same number of requests. So the total speed is
  decided by how many requests fit: about 17 tokens/s for 2 requests of 1M, 45 to 52 for 10 of 262,000, 105 to 120 for 64 of 39,000,
  135 to 160 for 128 of 17,900 and 170 to 200 for 256 of 7,000.
- H5, finding things: at least 95% of single facts at every length, and at least 85% when two facts must be combined. Listing all four
  places where something is mentioned gets worse with length: fewer than 75% complete lists at 1M.
- H6, the faster search: it picks the same blocks (at least 99.9%), reads at least twice as fast at 1M, and brings the whole text
  of 1M tokens below 55 minutes. With many requests that share one long text, writing also gets faster. With separate texts it
  doesn't, because then every key is used only once and memory is the limit.

Wrong if reading at 1M is below 70 or above 200 tokens/s, if a full cache slows writing by more than 25%, if fewer than 90% of the
single facts are found at any length, or if the number of requests that run together differs from the table.

## Method

Two VMs of the same size, so that both parts run at the same time. `bench/e37_chain.sh` runs without supervision, one thread per core.

1. **Search alone** (`bench/e37_scan.c`, `cx-a`): vLLM's way against the new one, without the model.
2. **Dummy contexts** (`bench/e37_context.py`, steps `read` and `write`, `cx-a`): filling the cache with real text would take
   hours, so a small vLLM connector (`bench/e37_worker.py`) writes random numbers into it instead. 54 GiB cache, 16-bit state. Up
   to 64 requests run with a window of 1M tokens, 64 to 608 requests with a window of 17,920.
   - `read`: one step of 8,000 prompt tokens after 0 to 1,032,000 earlier tokens.
   - `write`: 1 to 608 requests write together, each with its own context, up to the full cache.
   - Every step runs with vLLM's search and with the new one. The time of the search, the choice of the best 512 and the sparse
     attention is measured inside each step.
3. **Real text** (step `text`, `cx-b`): Wikipedia articles (WikiText-103), 1,047,168 tokens, read in five stages: 16,128, 64,512,
   261,504, 524,160 and 1,047,168 tokens. The text contains planted records with invented names. After each stage the model answers 100
   questions about the part read so far, all at once, with `low` thinking:
   - 48 single facts ("What is the access code of the depot in ...?"), spread evenly over the text
   - 24 that need two records, half a text apart (the extension of the person who inspected a depot)
   - 16 "list all" questions with four records each, one in every quarter of the text
   - 12 about depots that aren't in the text; the right answer is NONE
4. In the real text, the first step of each stage and one near the end run both searches and count how often they pick the same blocks.

Before the model is loaded, the new search is compared with vLLM's on random numbers (`python3 bench/e37_worker.py` in the container).

### Added after the first results

- 19:20 UTC, when the first VM wrote more slowly than E36's: short contexts on the same VM for comparison, several real prompts read
  together (step `prompts`), and 64 requests with real against random contexts (step `control`).
- 19:36 UTC, after looking at the wrong answers up to 524,160 tokens: only the first paragraph of an answer counts. Some answers
  go on with an explanation, and the numbers in it had counted as wrong answers. Both scores are shown below.
- 19:50 UTC, when the first VM turned out to run at a lower clock than the second: all writing cases again on `cx-b`.

## Measurements

Tables: `python3 bench/e37_report.py experiments/E37-context-size/raw`; charts: `bench/e37_chart.py`.

The two VMs have the same size and CPU but not the same speed: under the same load `cx-b` ran at 3.4 to 3.6 GHz and `cx-a` at 2.3 to
3.0. Below, "faster VM" is `cx-b` and "slower VM" is `cx-a`.

### What fits

vLLM reported 4,289 blocks of 640 tokens with 54 GiB and the 16-bit state, which is room for 2.61 requests of 1,048,576 tokens, and
1,765 blocks of 1,152 with 40 GiB and the 32-bit state. In every case that fills the cache, all requests ran together: 5 × 523,000,
10 × 270,680, 32 × 82,520, 64 × 39,640, 128 × 17,880, 256 × 7,000 and 608 × 1,240 tokens. The VMs had 6 to 8 GiB of memory left.

### Reading

![Tokens per second while a text of 1M tokens is read](reading.svg)

Speed after so many earlier tokens, in tokens per second:

| earlier tokens | faster VM, vLLM | $ per million | faster VM, AMX search | $ per million | slower VM, vLLM | slower VM, AMX search |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0.67 | 577 | 0.64 | 427 | 432 |
| 16,000 | 508 | 0.73 | 563 | 0.65 | 385 | 424 |
| 64,000 | 423 | 0.87 | 540 | 0.68 | 318 | 380 |
| 128,000 | | | | | 259 | 359 |
| 256,000 | 255 | 1.44 | 481 | 0.77 | 198 | 353 |
| 512,000 | 171 | 2.16 | 437 | 0.84 | 137 | 312 |
| 1,024,000 | **105** | 3.51 | **373** | 0.99 | 83 | 273 |

The faster VM read real text in steps of 16,128 tokens, the slower one 8,000 tokens after a context of random numbers. Six steps of the
real text ran both searches; the time for comparing them is taken out.

A whole text, minutes and cost:

| text | faster VM, vLLM | $ | $ per million | faster VM, AMX search | $ | $ per million | slower VM, vLLM / AMX search |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,128 | 0.5 | 0.01 | 0.68 | 0.5 | 0.01 | 0.65 | 0.6 / 0.6 |
| 64,512 | 2.2 | 0.05 | 0.76 | 1.9 | 0.04 | 0.67 | 2.9 / 2.6 |
| 261,504 | 12.4 | 0.28 | 1.05 | 8.5 | 0.19 | 0.72 | 16 / 12 |
| 524,160 | 34 | 0.74 | 1.42 | 18 | 0.40 | 0.76 | 42 / 24 |
| 1,047,168 | **101** | **2.23** | 2.13 | **40** | **0.87** | 0.83 | 129 / 55 |

The real text was read with the AMX search, in 44 minutes including the comparisons. The minutes for vLLM's search are calculated from
the six steps that ran both.

Several real prompts read together, tokens per second:

| prompts | tokens each | faster VM, vLLM | AMX search | slower VM, vLLM | AMX search |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1,240 | 761 | 772 | 542 | 562 |
| 7 | 7,000 | 568 | 592 | 435 | 454 |
| 2 | 17,880 | 525 | 561 | 413 | 437 |
| 1 | 39,640 | 510 | 550 | 395 | 434 |

### Writing

All requests write at the same time, with vLLM's own search:

| requests | tokens each | faster VM, tokens per second | per request | against 1,000 tokens each | $ per million | slower VM, tokens per second | against 1,000 tokens each |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,000 | 10.8 | 10.81 |  | 34.06 | 8.6 |  |
| 1 | 4,000 | 10.6 | 10.56 | -2% | 34.88 | 9.2 | +8% |
| 1 | 16,000 | 10.5 | 10.48 | -3% | 35.15 | 8.2 | -4% |
| 1 | 128,000 | 10.1 | 10.10 | -7% | 36.47 | 8.1 | -5% |
| 1 | 512,000 | 9.4 | 9.36 | -13% | 39.35 | 7.5 | -13% |
| 1 | 1,048,000 | 8.6 | 8.59 | -21% | 42.88 | 6.7 | -22% |
| 2 | 1,000 | 18.3 | 9.15 |  | 20.12 | 15.5 |  |
| 2 | 1,048,000 | 13.4 | 6.72 | -27% | 27.39 | 9.7 | -38% |
| 5 | 1,000 | 35.8 | 7.16 |  | 10.29 | 28.0 |  |
| 5 | 523,000 | 24.5 | 4.91 | -31% | 15.02 | 18.6 | -34% |
| 10 | 1,000 | 54.7 | 5.47 |  | 6.73 | 42.4 |  |
| 10 | 270,680 | 40.4 | 4.04 | -26% | 9.11 | 30.1 | -29% |
| 32 | 1,000 | 84.3 | 2.63 |  | 4.37 | 70.1 |  |
| 32 | 82,520 | 65.7 | 2.05 | -22% | 5.60 | 54.3 | -22% |
| 64 | 1,000 | 127 | 1.98 |  | 2.90 | 100 |  |
| 64 | 4,000 | 113 | 1.76 | -11% | 3.27 | 88.4 | -12% |
| 64 | 16,000 | 103 | 1.61 | -19% | 3.57 | 87.2 | -13% |
| 64 | 39,640 | 99.4 | 1.55 | -22% | 3.71 | 80.4 | -20% |
| 128 | 1,000 | 165 | 1.29 |  | 2.23 | 131 |  |
| 128 | 17,880 | 131 | 1.03 | -21% | 2.80 | 104 | -20% |
| 256 | 1,000 | 212 | 0.83 |  | 1.73 | 171 |  |
| 256 | 7,000 | 178 | 0.69 | -16% | 2.07 | 140 | -18% |
| 608 | 1,240 | 277 | 0.46 |  | 1.33 | 215 |  |

With separate texts, the AMX search doesn't make writing faster: its total speed differs by -3 to +2% (faster VM). Short contexts,
where no search runs at all, differ by -6 to +1% from one measurement to the next, so read these numbers as exact to about 5%.

### Does the model still find things?

100 questions after each stage, right answers:

| text up to | access codes | crates | two records | complete lists | items found in the lists | not in the text | tokens per answer, with thinking | cut off |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,128 | 24/24 | 24/24 | 23/24 | 12/16 | 95% | 12/12 | 57 | 0 |
| 64,512 | 24/24 | 24/24 | 22/24 | 9/16 | 89% | 12/12 | 90 | 0 |
| 261,504 | 24/24 | 24/24 | 23/24 | 9/16 | 89% | 11/12 | 146 | 1 |
| 524,160 | 24/24 | 24/24 | 21/24 | 10/16 | 91% | 12/12 | 201 | 1 |
| 1,047,168 | 23/24 | 23/24 | **15/24** | 10/16 | 91% | 10/12 | 312 | 10 |

- An answer, with its thinking, could have 1,024 tokens. At 1M, 10 answers reached that limit without a result, among them 7 of
  the 9 failed questions about two records. With more room the model might have done better.
- The model never invented a number for a depot that isn't in the text: 57 times NONE, 3 times cut off.
- The two single facts missed at 1M belong to the same record. All others were found, wherever they stood.
- By the first way of scoring, which also counted the numbers in an explanation, the questions about two records had 23, 22, 19,
  14 and 10 right answers.

### Many questions about one text

vLLM keeps the text in its cache, and requests that start with the same text share it. Every question reused the whole text
(1,047,168 cached tokens at the last stage). 100 questions, 50 at a time, with the AMX search:

| text up to | seconds | $ per 1,000 questions, without reading the text |
| ---: | ---: | ---: |
| 16,128 | 76 | 0.28 |
| 64,512 | 156 | 0.57 |
| 261,504 | 285 | 1.05 |
| 524,160 | 387 | 1.43 |
| 1,047,168 | 542 | 2.00 |

Requests that write together about the same 1,047,168 tokens (faster VM, 32-bit state):

| requests | vLLM, tokens per second | AMX search | |
| ---: | ---: | ---: | ---: |
| 1 | 7.8 | 7.8 | 1.0× |
| 16 | 39 | 63 | 1.7× |
| 64 | 64 | 131 | 2.1× |

### The search

In six steps of the real text both searches ran on the same data. In 161,258 to 161,270 of 161,280 cases they picked the same 512
blocks; in the others, one block of the 512 was different. The new search took 1/9 of the time in the first step and 1/14 to 1/15
from 64,000 tokens on, and choosing the best 512 took 1/1.6 to 1/2.5.

### The two VMs

| | faster VM, `cx-b` | slower VM, `cx-a` | difference |
| --- | ---: | ---: | ---: |
| clock while vLLM works | 3.4 to 3.6 GHz | 2.3 to 3.0 GHz | |
| AMX with everything in the CPU's cache | 14.9 TFLOPS | 10.0 | +49% |
| memory, reading | 133 GB/s | 129 | +3% |
| vLLM, first 16,384 tokens of a prompt | 541 tokens/s | 420 | +29% |
| vLLM, 64 requests writing, 1,000 tokens each | 127 tokens/s | 100 | +26% |
| vLLM, 608 requests writing, 1,240 tokens each | 277 tokens/s | 215 | +29% |

E36's VM reached 10.0 TFLOPS and 124 GB/s. The clock of `cx-b` was recorded every 20 s (`e37-clock.jsonl`; a few values were
lower, down to 2.7 GHz), that of `cx-a` read by hand during one run. The other programs on the VMs, such as Defender, took 2 to 3%
of a core.

[E38](../E38-vm-speed/) found the reason: it's the physical host, and a VM can be moved to a faster one.

## Cost per token

At $1.326 per hour ([COST_MODEL.md](../COST_MODEL.md)), vLLM as it is. Reading costs $0.68 per million tokens for texts of 16,000
tokens, $0.76 for 64,000, $1.05 for 262,000, $1.42 for 524,000 and $2.13 for 1M; with the AMX search $0.65 to $0.83.

Writing costs $1.33 per million output tokens with 608 requests of 1,240 tokens, $2.07 with 256 of 7,000, $3.71 with 64 of 39,640,
$9.11 with 10 of 270,680 and $27.39 with 2 of 1M (faster VM, from the table above).

A whole job with one answer of 500 tokens per prompt, calculated from these speeds:

| prompt | requests at once | $ per 1,000 requests, one at a time | $ per 1,000 requests, together | times cheaper | share of reading | slower VM: $, together |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 740 tokens | 608 | 17.47 | **1.01** | 17× | 34% | 1.34 |
| 6,500 | 256 | 21.76 | 5.31 | 4.1× | 81% | 6.90 |
| 17,380 | 128 | 29.34 | 13.15 | 2.2× | 89% | 17.21 |
| 39,140 | 64 | 45.51 | 29.66 | 1.5× | 94% | 39.28 |
| 82,020 | 32 | 81.55 | 66.39 | 1.2× | 96% | 88.64 |
| 270,180 | 10 | 302.66 | 288.44 | 1.05× | 98% | 386.68 |
| 522,500 | 5 | 754.31 | 742.09 | 1.02× | 99% | 971.58 |
| 1,047,500 | 2 | 2,247.98 | 2,240.24 | 1.00× | 99% | 2,862.06 |

## Analysis

**Reading slows down because of one search.** For every token, each of the 10 sparse attention layers looks through the index of
the whole text for the 512 best blocks. With 16,128 tokens in a step, that search took 1.1 s of 30 at the start and 111 s of 154
at 1M. Choosing the best 512 took another 1.5 and 12 s. Everything else stays almost constant: the attention itself grows only
from 6.5 to 9.1 s, because it always looks at 2,048 tokens, and the rest of the step takes 20 to 21 s at any depth. Since each
token is compared with everything before it, the time for a whole text grows with the square of its length, once the search
dominates (from about 250,000 tokens on).

**The search doesn't have to be that slow.** vLLM takes one token after the other, goes through all keys each time, and doesn't
use AMX. `e37_scan.c` loads a few keys once and compares them with all tokens of the step, 8 at a time. That takes 1/14 of the
time and picks the same blocks, so 1M tokens take 40 minutes instead of 101. At 1M, search and choice are still 30% of a step,
instead of 80%.

**Larger batches don't make reading long prompts faster.** In E36, batches helped reading because a prompt of 512 tokens fills
only a small part of a step. A long prompt fills steps of 16,384 tokens by itself. Sixteen prompts of 1,240 tokens or one of
39,640 make steps of the same size; the longer one is slower only because of the search and the sparse attention.

**Writing slows down for two reasons.** With contexts of more than 2,048 tokens, each request needs a search and loads the tokens
that the search picked.

- *The search* reads the index of all contexts in every step. The index of a full cache is 1.1 to 1.7 GB, whether 2 requests share
  the cache or 256, so it takes 24 to 36 ms per step (faster VM). That's a lot for 2 requests, whose steps take 109 ms without it,
  and little for 256, whose steps take 1,205 ms.
- *The attention* loads 2,048 tokens for each request, 42 MB per step, which takes 1.1 to 2.7 ms per request. For 64 requests with
  a full cache that's 88 ms of 644. It starts as soon as a context passes 2,048 tokens and levels off after that: 63 ms with 4,000
  tokens each, 85 with 16,000 and 88 with 39,640. So 64 requests write 11% slower with 4,000 tokens each, and 22% slower with
  39,640.

**How many requests fit decides the speed.** From 256 requests with 7,000 tokens each to 64 with 39,640, the total speed falls by
44%, from 178 to 99 tokens per second. With only 1,000 tokens each, it falls by almost as much, 40%, from 212 to 127. So most of
the loss comes from the smaller batch (E36), not from the longer contexts.

**What limits long outputs is time.** Calculated from the speeds above, for a prompt of 1,000 tokens and an answer that fills the
rest of the context, up to 262,144 tokens:

| requests at once | tokens each | hours (slower VM) | $ per answer | $ per million | tokens each in the first hour |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 262,144 | 7.2 (9.0) | 9.53 | 36.36 | 37,700 |
| 2 | 262,144 | 8.3 (10.1) | 5.51 | 21.02 | 32,800 |
| 10 | 262,144 | 15.6 (20.6) | 2.07 | 7.89 | 19,400 |
| 32 | 81,520 | 9.8 (11.8) | 0.41 | 4.99 | 9,300 |
| 64 | 38,640 | 6.6 (8.0) | 0.14 | 3.53 | 6,500 |
| 128 | 16,880 | 4.1 (5.2) | 0.04 | 2.51 | 4,500 |
| 256 | 6,000 | 2.2 (2.8) | 0.01 | 1.90 | 2,900 |

Ten is the most that can write 262,144 tokens at the same time. With more, the context is the limit.

**The model still finds things, but it has to work harder.** Single facts were found almost always. The answers get longer with
the text, from 57 to 312 tokens, because the model goes through what it remembers in its thinking. At 1M that is no longer enough
for a question that needs two records half a text apart. Lists don't get worse with length: they are incomplete at every length,
and what's missing is usually one item of four. So the length isn't the reason; with `low` thinking the model doesn't check
whether it has found everything.

**Against the hypotheses:**

- **H1 holds.** vLLM reported room for 2.61 requests of 1,048,576 tokens, and every case that was calculated to fit ran together.
  With 64 requests, the window of 1M tokens left 6 GiB of memory free, one of 65,536 tokens 7.
- **H2 holds on the faster VM and is a little too optimistic for the slower one:** 105 and 83 tokens per second at 1M, instead of
  90 to 140. 1M tokens take 101 and 129 minutes (expected: 80 to 120), 256,000 take 12 and 16 (13 to 17), 64,000 take 2 and 3 (3).
- **H3 is wrong.** One request writes 21% slower at 1M tokens than at 1,000 (slower VM: 22%), not less than 15%. At 128,000 tokens
  it's 7%, at 512,000 13%. The search takes 14 ms of a step, choosing the best 512 blocks another 6.
- **H4 is wrong for 2 to 10 requests and too optimistic for more.** Against short contexts on the same VM, a full cache slows
  writing by 26 to 31% with 2 to 10 requests (slower VM: 29 to 38%) and by 16 to 22% with 32 to 256 (18 to 22%). I had expected at
  most 15%, and called more than 25% a refutation. The totals on the faster VM: 13 tokens per second for 2 requests of 1M
  (expected: 17), 40 for 10 (45 to 52), 99 for 64 (105 to 120), 131 for 128 (135 to 160) and 178 for 256 (170 to 200).
- **H5 is half right.** Single facts: 100% up to 524,160 tokens and 96% at 1M. Two records: 88 to 96% up to 524,160, but 63% at 1M
  instead of at least 85%. Fewer than 75% of the lists were complete at 1M, as expected (63%), but that has nothing to do with the
  length: it was 56 to 75% before.
- **H6 holds.** The new search picks the same blocks (more than 99.9999%), reads 3.3 to 3.6 times as fast at 1M, and needs 40
  minutes for the whole text on the faster VM and 55 on the slower one, just at the limit that I had set. When 64 requests share a
  text of 1M tokens, it makes writing 2.1 times as fast; with separate texts it changes nothing. But the reason that I gave for
  that is wrong: while the requests write, the search reads the index at 38 to 49 GB/s, about a third of what the memory can
  deliver. The AMX search is even a little slower there (28 to 43 GB/s), probably because there is only one token to compare with
  each key, and it's built for eight.

## Threats to validity

- Two VMs, one run each, and one was a quarter faster than the other. So a third VM may well be 20% faster or slower than these
  numbers.
- The writing tests used contexts of random numbers and random tokens, because filling the cache with real text takes hours. With
  real contexts and the most likely token each time, 64 requests wrote 11% faster (step `control`). The speed of reading is less
  affected: the slower VM needed the same time per token for the rest of a step with real prompts.
- Each writing case is 8 steps long. No output of 262,144 tokens was written; those hours are calculated.
- The minutes for a whole text with vLLM's own search are calculated from six steps in which it ran next to the new one.
- The planted facts are easier than real questions: their form is always the same, and their names appear nowhere else. There was
  one text, one run, and 12 to 24 questions of each kind per stage, so differences of two or three answers mean nothing.
- The questions were answered with the AMX search and the 32-bit state. The picks of vLLM's search are the same, so its answers
  should be as good, but that wasn't run. How good answers are after very long outputs, above all with the 16-bit state, isn't
  known.

## What to use, and next steps

On this VM, with `mamba_ssm_cache_dtype="bfloat16"`, `VLLM_CPU_KVCACHE_SPACE=54` and `max_num_batched_tokens=16384`:

| prompt and answer together, up to | window (`max_model_len`) | requests at once (`max_num_seqs`) |
| ---: | ---: | ---: |
| 1,280 tokens | 1,280 | 608 |
| 7,040 | 7,040 | 256 |
| 17,920 | 17,920 | 128 |
| 39,680 | 39,680 | 64 |
| 82,560 | 82,560 | 32 |
| 270,720 | 270,720 | 10 |
| 1,048,576 | 1,048,576 | 2 |
| many questions about one text of up to 1M tokens | 1,048,576 | 64, with `enable_prefix_caching=True` (tested with a 40 GiB cache and the 32-bit state) |

- **Set the window to what the job needs.** It costs 16 bytes per token for each request that may run at once: 1M tokens with 640
  requests take 10.7 GB, used or not.
- **Split a long text if the question allows it.** In pieces of 64,000 tokens, reading costs $0.76 per million tokens instead of
  $2.13, and pieces can be answered in parallel.
- **Ask all questions about a long text together,** while it is in the cache. Reading it is the expensive part.
- **Read first, then write.** While a long text is read, each step takes 30 to 150 s, and vLLM gives every other request one token
  per step (by its design; not measured here).
- **For texts of more than about 16,000 tokens, use the faster search:** [amx_search/](../../amx_search/) loads it into the unchanged
  vLLM image, also with `vllm serve`.
- **Don't trust a list to be complete.** 30 of 80 missed an item or had a wrong one, at any length.
- **Check a new VM before loading a model.** Some hosts are a quarter slower at the same price, and moving the VM helps
  ([E38](../E38-vm-speed/)).

Next: whether starting several VMs and keeping the fastest one pays (R64, done in E38), offering the faster search to vLLM (R65), storing a
text that has been read on the local disk (R66), a faster attention for writing (R67), and harder questions with more room for
thinking (R68).
