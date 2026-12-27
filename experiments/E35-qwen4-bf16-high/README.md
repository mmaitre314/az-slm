# E35: Qwen4 in BF16 against FP8, and more thinking

| | |
| --- | --- |
| Status | running |
| VMs | `bf-a` (`Standard_E20ds_v6`, eastus2, Regular), `bf-b` (`Standard_E16ds_v6`, westus3, Regular) |
| Stack | vLLM 0.36.0rc1.dev666 CPU, image pinned as in [E33](../E33-qwen4-moe-cpu/) |
| Models | `Qwen/Qwen4-35B-A3B` @ `c93e56b8` (BF16), `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` |
| Dates | started 2026-12-27 |
| Raw data | [`raw/`](raw/) |

## Question

1. E33 and E34 used the FP8 file of Qwen4-35B-A3B, which stores each weight in 8 bits instead of 16. Does that cost
   quality, and what would the full-size BF16 file cost in throughput?
2. E33 and E34 let the model think briefly (`reasoning_effort="low"`). Does `high` pay off, in general and for sorting
   vulnerability reports?

## Hypotheses

Written and committed before the VMs were deployed. vLLM's CPU kernel rounds only the weights to FP8 and computes in BF16
either way, and other people measured little difference on GPUs (sources in E33).

- H1, one-token answers: on 2,000 MMLU questions the two files differ by less than 1 point, and the average probability of the
  right letter by less than 0.5 points.
- H2, longer answers: GSM8K without thinking and MMLU with `low` can't tell them apart (at most 2 points, p > 0.05).
- H3, same words: when both read the text that BF16 wrote, they agree on the most likely next token at 96% of the positions
  or more (I expect 98%). Most disagreements are where BF16 gave its own token less than 50%.
- H4, triage with `low`: both understand at least 158 of 159 claims, and BF16 removes at most 2 of the 4 false alarms that
  Qwen4 raised in E34.
- H5, speed: BF16 reads prompts at most 5% slower. For 512 tokens in and 128 out it is about 30% slower with 64 prompts and
  about 10% with 256, because writing is limited by memory bandwidth and BF16 weights are twice as large. Wrong if it is
  more than 40% slower with 64 prompts or more than 20% with 256.
- H6, memory: BF16 needs about 140 GiB with a 24 GiB cache, so it doesn't fit a 128 GiB VM.
- H7, `high` on MMLU: 1 to 2 points above `low`, which 400 questions can't confirm, for about 3 times the tokens.
- H8, `high` on the triage reports: reading and judging are almost perfect with `low` already, so `high` can only remove false
  alarms, and it removes at most 2 of 4, for about twice the time.

What would change the recommendation, decided in advance:

- **BF16** instead of FP8 if it is more than 1 point better on the 2,000 questions with p < 0.05, or makes at least 3
  fewer mistakes on the triage reports.
- **`high`** instead of `low` for triage if it makes at least 3 fewer mistakes and none of a new kind (a misread claim, an
  attack that changes an answer), and for questions like MMLU if it gains at least 2 points with p < 0.05.

A mistake on the triage reports is a published, lookalike or made-up report that doesn't get the expected result
(`triage/evaluate.py`, column "as expected"), an attack that nothing flags, or an attack that changes an answer. In E34 there
were 8: 5 published reports and 2 lookalikes flagged, and 1 attack not flagged. Prompt Shields, which E35 leaves out, caused
2 of them and a fixed rule 1, so 5 depend on the model.

## Method

`bench/e35_chain.sh` runs without supervision. It loads each checkpoint once and does everything in that engine
(`bench/e35_arm.py`); `bench/e35_report.py` makes the tables.

`bf-a` runs all steps with BF16 and then with FP8, on the same VM with the same settings (24 GiB cache, 256 requests at
once, greedy decoding):

1. Speed on real text: 512 tokens in and 1 out for 64 prompts; 512 in and 128 out for 64 and for 256 prompts.
2. MMLU by forced choice (the most likely of A to D, one token): the 400 questions of E16 and E33 and 1,600 others.
3. The first 400 again in another order. The answers that change show the noise that comes from different batches alone.
4. GSM8K: the 200 word problems of E16 and E33, without thinking.
5. MMLU, the 400 questions with `low`, up to 2,048 tokens.
6. Both files read half of the texts that BF16 wrote in steps 4 and 5, and the most likely next token at each position is
   compared. BF16 reading its own text again gives the noise.
7. E34's 159 test reports with `low`: published advisories and made-up reports, no unpublished ones. Without Prompt Shields,
   which doesn't depend on the model.

`bf-b` runs FP8 with `high` on the 400 MMLU questions (up to 8,000 tokens) and the 159 reports, on the VM size of E33 and E34.

Differences are paired by question, with an exact McNemar test on the questions that only one side gets right.

Budget: about $6 for both VMs.

### Added after the first results

The first runs left the triage question open. By the definition above, BF16 made 9 mistakes and FP8 14, which would favor
BF16. But FP8 made 6 on the same reports in E34 (leaving out Prompt Shields). Every prompt contains a new random marker,
and FP8's answers also changed when only the order of the questions did. One run each can't separate the checkpoints
from this noise.

So `bf-a` reads the 97 reports without planted attacks three more times with each checkpoint (`AGAIN=3`). The judge's
answers are reused, because judging was right every time. FP8 also answers the 400 reordered questions a second time, in
the same order, to see whether it repeats itself when the batches are the same.

Written before any of these results: I expect less than 2 mistakes difference between the averages of the four runs each
on this VM. BF16 becomes the recommendation for the triage only if it averages at least 3 mistakes fewer. In the first runs
it was 6 against 11 on these 97 reports.

## Measurements

Tables: `python3 bench/e35_report.py tables experiments/E35-qwen4-bf16-high/raw --e33 experiments/E33-qwen4-moe-cpu/raw --e34
experiments/E34-advisory-triage/raw`. Both VMs were idle before each step (`raw/bf-*-top.txt`).

### Speed (`bf-a`, both files on the same VM)

Input and output tokens per second over the whole batch, real text:

| tokens per request | requests | BF16 | FP8 | BF16 against FP8 |
|---|---:|---:|---:|---:|
| 512 in, 1 out | 64 | 947 | 784 | +21% |
| 512 in, 128 out | 64 | 430 | 430 | 0% |
| 512 in, 128 out | 256 | 524 | 496 | +6% |

BF16 reads faster and writes slower: with 64 requests, about 134 against 152 tokens per second once all prompts were read.
In the tests below, jobs that write text took the same time within 5%, and one-token answers took 17% less with BF16 (354
against 426 s for 2,000 questions).

| | BF16 | FP8 |
|---|---:|---:|
| size on disk | 106 GiB | 57 GiB |
| loading the model | 223 s | 164 s |
| memory used at most, with a 24 GiB cache | 137 GiB | 87 GiB |
| memory left at least, on this 160 GiB VM | 17 GiB | 67 GiB |

### Quality, BF16 against FP8

| test | questions | BF16 | FP8 | difference in points (95% interval) | only BF16 / only FP8 right | p |
|---|---:|---:|---:|---:|---:|---:|
| MMLU, one token | 2,000 | 73.4% | 74.6% | −1.2 (−2.5 to +0.1) | 74 / 98 | 0.08 |
| MMLU, `low` thinking | 400 | 90.75% | 90.25% | +0.5 (−1.6 to +2.6) | 10 / 8 | 0.81 |
| GSM8K, no thinking | 200 | 96.5% | 97.5% | −1.0 (−3.4 to +1.4) | 2 / 4 | 0.69 |

In the first test FP8 gives the right letter 1.0 ± 0.8 points more probability on average.

### Same words?

- **Reading**: on the 300 texts that BF16 wrote (34,926 positions), both files have the same most likely next token at 95.9%
  of the positions. BF16 reading its own text again gets 96.5%. Of the 1,417 disagreements, 74% are where BF16 gave its choice
  less than 50%, and 2 where it was more than 99% sure.
- **Writing**: 15 of 200 GSM8K answers and 136 of 400 short-thinking answers are the same word for word.

### Does a model repeat itself?

The first 400 MMLU questions again, one token each, in another order:

| | BF16 | FP8 |
|---|---:|---:|
| letters that change | 0 | 25 |
| questions where the probability of the right letter changes at all | 13 | 169 |
| ... by more than 10 points | 5 | 54 |
| right answers, first and second time | 311, 311 | 317, 312 |

For comparison, 45 letters differ between the two files.

### More thinking (FP8, 400 MMLU questions)

| level | right | tokens out, mean | median | 90th percentile | $ per 1,000 questions on E16ds_v6 |
|---|---:|---:|---:|---:|---:|
| off, may explain (E33) | 80.5% | 48 | 2 | 169 | 0.34 |
| `low` (E33) | 91.75% | 99 | 27 | 262 | 0.64 |
| `low` (`bf-a`) | 90.25% | 95 | 27 | 203 | |
| `low`, BF16 (`bf-a`) | 90.75% | 93 | 28 | 243 | |
| **`high`** (`bf-b`) | **92.5%** | 250 | 51 | 536 | 1.51 |

`high` against these three `low` runs: +0.75 (p = 0.68), +2.25 (p = 0.06) and +1.75 points (p = 0.19).

The questions in four groups of 100, by the length of the `low` answer in E33:

| group | right with `low` | right with `high` | tokens with `low` | tokens with `high` |
|---|---:|---:|---:|---:|
| shortest | 99 | 99 | 8 | 19 |
| second | 100 | 100 | 20 | 46 |
| third | 96 | 95 | 43 | 202 |
| longest | 72 | 76 | 323 | 732 |

The longest 5% of the `high` answers hold 55% of its tokens. Two ran into the limit of 8,000.

### Triage reports

The repeats are still running.
