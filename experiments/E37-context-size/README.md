# E37: Context size: what fits, what it costs, and does the model still find things

| | |
| --- | --- |
| Status | planned |
| VMs | `cx-a` (dummy contexts) and `cx-b` (real text), both `Standard_E16ds_v6`: 8 cores, 16 vCPUs, 128 GiB, Regular |
| Stack | vLLM 0.36.0rc1.dev666 CPU, image pinned as in [E33](../E33-qwen4-moe-cpu/) |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` |
| Dates | 2026-12-28 |

## Question

The model card promises a window of 1,048,576 tokens and recommends up to 262,144 tokens of output. How much of that can be used on
this VM?

1. How long can the context be with 1, 64, 128, 256 requests at once, and with as many as possible?
2. How do reading (prefill) and writing (decode) slow down as the context grows?
3. Does the model still find facts in a text of up to 1M tokens? The model card has no results for long texts.
4. How much of the 262,144 tokens of output is practical?

All earlier experiments stayed below 17,000 tokens.

## What fits: calculated before the test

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

Longer contexts than that don't fail: the requests that don't fit wait for the others.

A long window also costs memory by itself. vLLM reserves 16 bytes per token of the window for each request that it may run at once
(`max_num_seqs`), used or not: the token numbers and three position numbers per token. A window of 1M tokens takes 1.1 GB with 64 requests
and 10.7 GB with 640, which wouldn't fit next to a 54 GiB cache. So the window must be set to what the batch needs. (Found in vLLM's
code after the first version of this page, before anything was measured. H1 first said that the window costs nothing.)

## Why a long context should be slower

For every token that it computes, each of the 10 sparse attention layers compares 4 queries with the whole index, picks the best 512
blocks, and looks only at those 2,048 tokens. So the attention itself has a fixed cost, but the search grows with the context: at 1M
tokens it goes through 262,144 keys per layer, 671 MB for one token.

vLLM's code for this search (`csrc/cpu/sgl-kernels/paged_mqa_logits.cpp`) handles one token after the other and doesn't use AMX. When
16,000 tokens of a prompt are computed together, it goes through the same keys 16,000 times. `bench/e37_scan.c` compares a few keys with
many tokens at once, with AMX. On another machine (the sandbox in which this was written, 4 cores) both find the same blocks, and the new
one takes 1/11 to 1/22 of the time when a long text is read.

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
- H6, the faster search: it picks the same blocks (at least 99.9%), reads at least twice as fast at 1M, and brings the whole text of 1M
  tokens below 55 minutes. With many requests that share one long text, writing also gets faster. With separate texts it doesn't, because
  then every key is used only once and memory is the limit.

Wrong if reading at 1M is below 70 or above 200 tokens/s, if a full cache slows writing by more than 25%, if fewer than 90% of the single
facts are found at any length, or if the number of requests that run together differs from the table.

## Method

Two VMs of the same size, so that both parts run at the same time. `bench/e37_chain.sh` runs without supervision, one thread per core.

1. **Search alone** (`bench/e37_scan.c`, `cx-a`): vLLM's way against the new one, without the model.
2. **Dummy contexts** (`bench/e37_context.py`, steps `read` and `write`, `cx-a`): filling the cache with real text would take hours, so a
   small vLLM connector (`bench/e37_worker.py`) writes random numbers into it instead. 54 GiB cache, 16-bit state. Up to 64 requests run
   with a window of 1M tokens, 64 to 608 requests with a window of 17,920.
   - `read`: one step of 8,000 prompt tokens after 0 to 1,032,000 earlier tokens.
   - `write`: 1 to 608 requests write together, each with its own context, up to the full cache.
   - Every step runs with vLLM's search and with the new one. The time of the search, the choice of the best 512 and the sparse attention
     is measured inside each step.
3. **Real text** (step `text`, `cx-b`): Wikipedia articles (WikiText-103), 1,047,168 tokens, read in five stages: 16,128, 64,512,
   261,504, 524,160 and 1,047,168 tokens. The text contains planted records with invented names. After each stage the model answers 100
   questions about the part read so far, all at once, with `low` thinking:
   - 48 single facts ("What is the access code of the depot in ...?"), spread evenly over the text
   - 24 that need two records, half a text apart (the extension of the person who inspected a depot)
   - 16 "list all" questions with four records each, one in every quarter of the text
   - 12 about depots that aren't in the text; the right answer is NONE
4. In the real text, the first step of each stage and one near the end run both searches and count how often they pick the same blocks.

Before the model is loaded, the new search is compared with vLLM's on random numbers (`python3 bench/e37_worker.py` in the container).
