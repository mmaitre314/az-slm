# E40: INT8 experts for Qwen4

| | |
| --- | --- |
| Status | speed: done. Quality: decided, but not complete, because INT8's single answers are lost ([below](#quality)) |
| VMs | `i8-a` (swedencentral, speed) and `i8-b` (westus3, quality), `Standard_E16ds_v6`: 8 cores, 16 vCPUs, 128 GiB, Regular |
| Date | 2026-12-29 |
| Cost of the experiment | about $4.20 (3.1 hours of VM time) |
| Stack | vLLM 0.36.0rc1.dev666 CPU, image pinned as in [E33](../E33-qwen4-moe-cpu/) |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` |
| Raw data | [`raw/`](raw/) |

## Question

vLLM can turn the experts of the FP8 checkpoint into INT8 while it loads them:

```python
LLM(..., quantization_config={"moe": "int8_per_channel_weight_only"})
```

That's the tip this experiment tests. It came from [E41](../E41-vllm-optimization/), with tests on a small checkpoint of the same layout: the experts ran
2 times as fast, in prefill and in decode with 256 or more requests, and the results were right.

1. How much faster and cheaper does that make whole jobs with the real model?
2. Do its answers stay as good? This is the open question.

## What the setting does

Read in vLLM's source; the files in question are the same in the pinned image and in main of 2026-12-28.

- Each expert's weights are unpacked from FP8 and rounded to INT8 with one scale per row. They need one byte per weight, as before.
- **The inputs are rounded, too**, although the name says "weight only": the CPU kernel for INT8 experts turns the inputs of every expert layer into INT8,
  with one scale per token. That is why it's fast (AMX multiplies twice as many INT8 numbers per clock cycle as BF16 numbers). I expected it to be the
  part that costs quality: if one of a token's 2,048 input values is very large, the others lose precision. Published measurements say that it hardly
  matters ([below](#would-int8-be-better-if-made-from-the-original-file)).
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
FP8 it's one operator; with INT8 I added up the operators that replace it. The profile with 16,384 tokens also contains a step with 512, which is
subtracted here.

| | expert block, FP8 | INT8 | | the rest of the step, FP8 | INT8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| prefill, 16,384 tokens | 7,534 | 3,780 | **2.0×** | 13,346 | 13,785 |
| prefill, 512 tokens | 633 | 504 | 1.3× | 602 | 600 |
| decode, 256 requests | 460 | 373 | 1.2× | 650 | 659 |
| decode, 64 requests | 242 | 209 | 1.2× | 200 | 198 |
| decode, 16 requests | 110 | 102 | 1.1× | 105 | 106 |
| decode, 1 request | 15 | 18 | 0.9× | 76 | 76 |

### Quality

| test | questions | FP8 | INT8 | difference | tokens/s, FP8 → INT8 |
| --- | ---: | ---: | ---: | ---: | --- |
| MMLU, answer with one letter at once | 5,000 | 74.46% | 73.24% | **−1.22 points** | 763 → 930 (+22%) |
| 400 of these again in another order | 400 | 77.75% | 75.50% | −2.25 | 752 → 899 (+20%) |
| GSM8K, written solution without thinking | 1,319 | 96.21% | 95.91% | −0.30 | 297 → 329 (+11%) |
| MMLU with `low` thinking | 400 | 91.25% | 90.75% | −0.50 | 196 → 208 (+6%) |
| triage reports misplaced, of 97 | 159 reports | not fetched yet | lost | | |
| the same most likely next token | 38,796 positions | | lost | | |

**A part of this is lost.** At 02:15 UTC Azure disabled the subscription and stopped the VM, because the monthly credit was used up. INT8 was reading
the triage reports then, and its single answers were only on the local disk, which was wiped. The totals above come from a copy of the log
([`raw/quality-watch.txt`](raw/quality-watch.txt)). FP8's answers are complete on the VM's permanent disk.

The planned test compares the answers question by question, so it can't be made now. The totals still allow this much:

- **Letters: the loss is very probably real.** INT8 got 61 questions fewer right. That is significant (p < 0.05, exact McNemar test) unless more than 937 of the 5,000
  questions, 18.7%, are right with one version and wrong with the other. Between BF16 and FP8 it was 8.6% (E35, 2,000 of the same questions). With 9 to 15%, p would be
  0.005 to 0.03.
- **GSM8K and `low`: no difference that these tests can show.** With 4 questions of 1,319 and 2 of 400, the test can't become significant, whichever questions they are.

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

**Reading gets much faster, writing only a little (H2 and H3 half right).** With 16,384 tokens in a step, the expert block is 2.0 times as fast, as
expected. With 256 requests that write, it's only 1.2 times as fast; I had expected 1.7 to 2.3. The whole job is still 21% faster, because most of its
time goes into reading: of the 114 seconds saved, about 89 come from the prompts and 25 from the answers.

**Memory is what limits writing.** Every step has to load nearly all of the 32 GB of expert weights, whether 256 requests share them or one more, and INT8
weights are as large as FP8 weights. INT8 gets through them at 93 GB/s, FP8 at 70, and the VM's memory delivers at most 131. So even an infinitely fast
multiplication would only bring 1.9 times. When a prompt is read, each expert gets about 512 tokens per step instead of 8, and loading the weights
hardly matters.

**Why the tip saw 2 times for writing, too.** My first guess, a small checkpoint that fits into the CPU's cache, was wrong: E41 measured with all 256 experts in
full size. Its time for INT8 agrees with this VM: 35 ms per layer on 2 cores would be 350 ms per step here, and I measured 373. Its time for FP8
doesn't: 67 ms would be 670, and I measured 460 (553 in E36). So FP8 ran slower there than in the released vLLM. That chat has since found that it had
built vLLM with other compiler settings than the releases, and is measuring again.

**Answers of one letter get worse, long ones hardly (H4 only half right).** I expected at most 1 point less on both large tests. With one letter as the whole
answer it's 1.22 points less, on GSM8K 0.3. A possible reason: a letter has to be right at the first try, while a written solution or a short thought can
make up for a small error. The triage reports and H5 are open.

**The loss is no bigger than the one from FP8 to the original BF16 file.** On 2,000 of these questions, BF16 got 73.4% right and FP8 74.6% (E35, p = 0.08), and
nobody would call the original the worse model. So part of the 1.22 points may be luck of FP8's rounding on this test. Comparing INT8 with BF16 question
by question will tell, once the lost answers are repeated.

**The decision, by the rule set in advance: INT8 does not become the default.** The whole job is 17% cheaper, more than the 10% asked for, but the loss on the letters is
above the limit of 1 point. The rule's other end, "not recommended", needs p < 0.05 on the lost answers. It's likely to be met.

What to use:

- **Jobs that choose a label or a letter at once: FP8.** That includes the triage, whose reports INT8 has yet to prove itself on.
- **Bulk jobs that write text or think first: INT8 is worth a test on your own data**, for 17% less cost. Of 1,719 such questions it got 6 fewer right, which is
  within chance. A loss of about a point could still be there.

## Would INT8 be better if made from the original file?

A question from the owner, added on 2026-12-29. **Short answer: it should be closer to the original, but a better score doesn't have to follow.** This comes from
reading and calculating. Nothing here has run on a VM, because Azure is paused.

This experiment started from the FP8 file. So the experts' weights were rounded twice, by Qwen from BF16 to FP8 and by vLLM from FP8 to INT8. The same setting also
takes the original, `Qwen/Qwen4-35B-A3B`, which is in BF16 (not FP16). Then they are rounded once.

**It should bring INT8 closer to the original, even closer than FP8 is.** E41 tested that with random weights
([rounding](../E41-vllm-optimization/results/rounding.txt), [small checkpoint](../E41-vllm-optimization/results/real-files.txt)):

| difference from BF16 | FP8 | INT8 from FP8 | INT8 from the original |
| --- | ---: | ---: | ---: |
| output of the experts | 4.65% | 5.29% | **2.57%** |
| the same, if a few of the inputs are 30 times as large | 4.65% | 11.24% | 10.28% |
| last layer of a small checkpoint in vLLM, 4 prompts | 3.5–11.0% | 3.5–11.1% | **1.8–2.2%** |

The second row is the case in which the better file hardly helps: with a few very large inputs, rounding the inputs causes most of the error, and that stays.

**The real model doesn't seem to be such a case.** Others have published INT8 versions made from the original and compared them with it. I haven't checked their numbers.

- [Beling86](https://huggingface.co/Beling86/Qwen4-35B-A3B-W8A8-INT8) picks the same most likely token as the original at 93.77% of the positions with rounded inputs, and
  at 93.83% without.
- [Avesed](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT8-W8A8) got 0.062 with and 0.060 without (KL divergence), and writes that "any small perturbation" of this model costs about 0.06.
- [Rabinovich](https://huggingface.co/Rabinovich/Qwen4-35B-A3B-W8A8-INT8) is closest to what vLLM would do (all 40 layers, plain rounding). With thinking it got 95.45% on GSM8K against 95.68% for the
  original, and 80.41% against 80.10% on average over 11 tests.

**A better score doesn't have to follow.** The original itself got fewer letters right than FP8 here (above), and INT8's 73.24% of 5,000 is already about the original's level. A version
that is closer to the original may well stay at 73 to 74%.

**The test** is prepared as the version `int8bf` in `bench/e40_chain.sh`. It asks the same questions as the others, and `bench/e40_report.py` compares every version with the original's answers from E35, too.

- H6: INT8 from the original gives the same letter as the original more often than INT8 from FP8 does, and more often than FP8's 88.4% (2,000 questions).
- H7: on the 5,000 letters it gets at least as many right as INT8 from FP8.
- If H7 holds, it becomes the INT8 version to use. It becomes the default for bulk jobs only if it meets the limits set [above](#hypotheses).

Its n-gram table comes in BF16, too, which takes 37 GiB instead of 18.6. That fits for the quality tests (32 GiB of cache, about 8 GiB to spare), but not for whole jobs with 54 GiB of cache.
Those would take the table from the FP8 file (R58 in [RESEARCH.md](../RESEARCH.md)). Avesed's file already is such a mixture, 61 GB, but its weights were tuned, not just
rounded, and I haven't seen it tested on a CPU. The speed should be the same as for INT8 from FP8: same kernel, weights of the same size.

## Next steps

- When the owner restarts Azure: repeat INT8's quality run together with INT8 from the original (`PARTS=quality VARIANTS="int8 int8bf"`, 2.6 hours, about $3.50; INT8 from FP8 alone: 75
  minutes, $1.70). Together with FP8's saved answers that settles the paired test, the triage reports and H5 to H7. `e35_chain.sh` now saves every 2 minutes,
  so that a stopped VM can't cost a whole run again.
- 4-bit experts for few requests with long contexts (R70 in [RESEARCH.md](../RESEARCH.md)).
- With INT8 experts, the hyper-connection kernel is the largest part of reading, 31% of a step (R71). E41 has a first version of a faster one.
