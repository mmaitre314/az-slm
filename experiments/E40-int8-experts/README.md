# E40: INT8 experts for Qwen4

| | |
| --- | --- |
| Status | running |
| VMs | two `Standard_E16ds_v6` (8 cores, 16 vCPUs, 128 GiB), Regular |
| Stack | vLLM 0.36.0rc1.dev666 CPU, image pinned as in [E33](../E33-qwen4-moe-cpu/) |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` |
| Raw data | [`raw/`](raw/) |

## Question

vLLM can turn the experts of the FP8 checkpoint into INT8 while it loads them:

```python
LLM(..., quantization_config={"moe": "int8_per_channel_weight_only"})
```

That's the tip this experiment tests. It came with tests on a small checkpoint of the same layout: the experts ran 2 times as fast, in prefill and in
decode with 256 or more requests, and the results were right.

1. How much faster and cheaper does that make whole jobs with the real model?
2. Do its answers stay as good? This is the open question.

## What the setting does

Read in vLLM's source; the files in question are the same in the pinned image and in main of 2026-12-28.

- Each expert's weights are unpacked from FP8 and rounded to INT8 with one scale per row. They need one byte per weight, as before.
- **The inputs are rounded, too**, although the name says "weight only": the CPU kernel for INT8 experts turns the inputs of every expert layer into INT8,
  with one scale per token. That is why it's fast (AMX multiplies twice as many INT8 numbers per clock cycle as BF16 numbers), and it is the
  part that could cost quality: if one of a token's 2,048 input values is very large, the others lose precision.
- The operator that E33 to E37 used (`qwen_moe_cpu`: router, experts and shared expert in one call) takes FP8 or MXFP4 experts only. With INT8 vLLM falls
  back to separate steps for the three. That's what the backlog entry R55 had missed.

## Hypotheses

Written and committed before anything was measured.

- H1, it works with the pinned image and the real checkpoint, needs no more memory (within 2 GiB), and loading takes at most 2 minutes longer.
- H2, the experts: 1.7 to 2.3 times as fast in prefill with 16,384 tokens per step and in decode with 256 requests. With 64 requests at most 1.3 times,
  because there loading the weights from memory takes most of the time (E36), and they are as large as before. With 1 request no gain.
- H3, whole jobs: the experts take 42% of a decode step with 256 requests (E36), so decode gets 20 to 25% faster. I expect about the same for prefill. The job
  with 608 requests at once (512 tokens in, 128 out) gets 15 to 25% faster, which would be $0.62 to $0.68 per million tokens instead of $0.78.
- H4, quality: at most 1 point worse on 5,000 MMLU questions (one letter) and on the 1,319 GSM8K problems (long answers without thinking). With `low`
  thinking and on the triage reports no difference that one run can show; FP8 itself misplaced 5 to 11 of the 97 reports in five runs (E35).
- H5, same words: reading the same texts, INT8 and FP8 agree on the most likely next token at 95% of the positions or more. E35 measured 95.9%
  between BF16 and FP8, and 96.5% for BF16 against itself.

What would change the recommendation, decided in advance. INT8 experts become the default for bulk jobs if

- the whole job gets at least 10% cheaper, and
- INT8 loses less than 1 point on both large tests, and neither 95% interval goes below −2 points, and
- it misplaces at most 11 of the 97 triage reports, and no more attacks change an answer than with FP8.

If it loses more than 1 point with p < 0.05 on either large test, it isn't recommended. Anything between is reported as undecided.

## Method

`bench/e40_chain.sh` runs without supervision on two VMs. Both versions use the settings recommended since E36: one thread per core and a
16-bit state (`mamba_ssm_cache_dtype="bfloat16"`).

- **Speed** (one VM, FP8 first, then INT8; E36's harness, `bench/e36_batch.py`): prefill with 16 to 16,384 tokens in one step, a whole job with as many requests as
  fit into a 54 GiB cache, and decode with 256 requests down to 1. The PyTorch profiler shows how long each operation takes. The speed of the host
  is measured before and after each version, because hosts differ (E38).
- **Quality** (the other VM, FP8 first, then INT8; E35's harness, `bench/e35_arm.py`): 5,000 MMLU questions by letter (E35's 2,000 and 3,000 others), all 1,319
  test problems of GSM8K without thinking, 400 MMLU questions with `low` thinking, and E34's 159 triage reports with `low`. Both versions then
  read 300 texts that FP8 wrote, and their most likely next tokens are compared. The first 400 letters again in another order show the noise.

Differences are paired by question, with an exact McNemar test on the questions that only one side gets right.

Budget: about $5 for both VMs.

## Measurements

Tables: `python3 bench/e40_report.py tables experiments/E40-int8-experts/raw`.

### Speed

Both versions ran on the same VM (swedencentral), a fast host in the sense of [E38](../E38-vm-speed/). Its speed was the same before and after each version:
AMX on all cores at 3.4 GHz, memory 131 GB/s.

| | FP8 | INT8 | |
| --- | ---: | ---: | ---: |
| **whole job**, 608 requests at once, 512 tokens in and 128 out, tokens/s | 582 | **702** | **+21%** |
| $ per million tokens | 0.63 | **0.52** | −17% |
| prefill, 1 × 16 tokens in a step, tokens/s | 88 | 88 | +1% |
| 1 × 128 | 251 | 267 | +6% |
| 1 × 512 | 417 | 465 | +12% |
| 4 × 512 | 673 | 800 | +19% |
| 32 × 512 | 780 | **973** | +25% |
| decode with 1 request, tokens/s | 11.1 | 10.8 | −2% |
| 16 requests | 74.5 | 77.1 | +4% |
| 64 | 147 | 161 | +9% |
| 128 | 189 | 200 | +6% |
| 256 | 231 | 250 | +8% |
| 608 (from the whole job) | 304 | **337** | +11% |
| loading the model, seconds | 129 | 202 | +73 |
| memory left at the tightest moment, GiB | 6 | 5 | |

### Where the time goes

Milliseconds per step, from the PyTorch profiler. The expert block is the router, the choice of 8 experts per token, the experts and the shared expert. With
FP8 it's one operator; with INT8 I added up the operators that replace it.

| | expert block, FP8 | INT8 | | the rest of the step, FP8 | INT8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| prefill, 16,384 tokens | 4,084 | 2,142 | **1.9×** | 6,974 | 7,193 |
| prefill, 512 tokens | 633 | 504 | 1.3× | 602 | 600 |
| decode, 256 requests | 460 | 373 | 1.2× | 650 | 659 |
| decode, 64 requests | 242 | 209 | 1.2× | 200 | 198 |
| decode, 16 requests | 110 | 102 | 1.1× | 105 | 106 |
| decode, 1 request | 15 | 18 | 0.9× | 76 | 76 |

@@QUALITY@@

## Cost per token

E16ds_v6 on demand, $1.326/h with disk ([COST_MODEL.md](../COST_MODEL.md)), the VM busy all the time.

| $ per million tokens | FP8 | INT8 | |
| --- | ---: | ---: | ---: |
| whole job, 512 in and 128 out, 608 at once | 0.63 | **0.52** | −17% |
| tokens read (32 × 512 in a step) | 0.47 | 0.38 | −20% |
| tokens written, 608 requests | 1.21 | 1.09 | −10% |
| tokens written, 256 requests | 1.60 | 1.47 | −8% |

E36 measured $0.78 for FP8 on a slow host. This VM is on a fast one, so compare only within the table.

## Analysis

**It works, as the tip says (H1 confirmed).** The pinned image converts the real checkpoint while it loads. That takes 73 seconds more, and at the
tightest moment 5 GiB of memory were left instead of 6.

**Reading gets much faster, writing only a little (H2 and H3 half right).** With 16,384 tokens in a step, the expert block is 1.9 times as fast, as
expected. With 256 requests that write, it's only 1.2 times as fast; I had expected 1.7 to 2.3. The whole job is still 21% faster, because most of its
time goes into reading: of the 114 seconds saved, about 89 come from the prompts and 25 from the answers.

**Memory is what limits writing.** Every step has to load nearly all of the 32 GB of expert weights, whether 256 requests share them or one more, and INT8
weights are as large as FP8 weights. INT8 gets through them at 93 GB/s, FP8 at 70, and the VM's memory delivers at most 131. So even an infinitely fast
multiplication would only bring 1.9 times. When a prompt is read, each expert gets about 512 tokens per step instead of 8, and loading the weights
hardly matters. A small checkpoint may fit into the CPU's cache, where loading costs little. That's my guess why the tip saw 2 times for writing, too.

