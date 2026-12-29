# Hypotheses to explore

These are written before anything ran on your VM, in the form that your experiments use: a claim, a reason, a test, and a result that would prove the claim wrong. The numbers R55, R61 and so on continue your backlog.

## In short

Three steps, in this order:

1. **Convert the experts to INT8.** It's one setting and needs no code. It should be the largest gain. The question is whether the answers stay as good.
2. **Try three code changes in vLLM.** The patch is ready.
3. **Move to the same VM without a local disk** (your R53).

| | Tokens per second, whole job | $ per million, E16ds_v6 | $ per million, E16s_v6 |
| --- | ---: | ---: | ---: |
| Today (E36: 608 requests, 16-bit state) | 475 | 0.78 | 0.64 |
| INT8 experts | 595 | 0.62 | 0.51 |
| Three code changes, experts still in FP8 | 570 | 0.65 | 0.53 |
| **INT8 and the code changes** | **670** | **0.55** | **0.45** |

Only the first row was measured on your VM. The others are predictions from a small model on 2 cores ([how I tested](3-vllm-code-review.md#how-i-tested-and-how-far-to-trust-it)). That model came within 9% of the steps that E36 measured, so a result 10% below these wouldn't surprise me.

The last column uses $1.088 per hour, your price for E16s_v6 with a larger system disk. E36's $0.62 for today's setup leaves that disk out.

## What each change should bring

| | Alone: prefill | decode, 608 requests | whole job | On top of INT8: prefill | decode | whole job |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R55: INT8 experts | +27% | +23% | **+25%** | | | |
| R61: state update in order | 0 | +7% | +3% | 0 | +10% | **+4%** |
| R64: hyper-connections, 64 tokens at a time | +7% | +1% | +4% | +9% | +1% | **+6%** |
| R63: one task per expert | +14% | +7% | +11% | +3% | +2% | +3% |

R63 is worth a lot for FP8 and little for INT8. So wait for R55's result before you put work into it.

## The main hypotheses

### R55: INT8 experts with one setting (P0, no code)

**Claim.** With 608 requests, the whole job reaches at least 560 tokens per second (I expect 595). Prefill gets at least 1.2 times as fast, decode at least 1.15 times. GSM8K and MMLU lose at most 2 points, and answers get at most 5% longer.

**Why.** The CPU has instructions for INT8 but none for FP8. FP8 weights must be unpacked first, and an INT8 instruction does twice the work of a BF16 one. In my tests, the experts ran twice as fast.

**Test.** Session 1 below. The most sensitive quality test is E35's: 2,000 MMLU questions with one token each. It shows differences from about 1.5 points on.

**Wrong if** the job gains less than 12%, or the answers get worse than the limits above.

**If quality fails**, there are two ways on:

- Convert from the BF16 checkpoint instead of the FP8 one. That avoids rounding twice. In my small model, it was closer to BF16 than FP8 is. It needs about 19 GiB more memory, unless the n-gram table stays in FP8 (your R58 describes how).
- Stay with FP8 and use the code changes. That should still give about 570 tokens per second.

### R62: a profile of prefill on your VM (P0, no code)

**Claim.** With 16,384 tokens in a step, experts take 36 to 46% of the time, linear attention 25 to 35%, hyper-connections 17 to 27%, and sparse attention 4 to 9%.

**Why it matters.** E36 ran out of memory before its profiler started, so there's no profile of prefill on your VM. My estimates for R63 and R64 depend on these shares.

**Test.** The new step `prefill_profile` in the patch for `bench/e36_batch.py`. It takes 2 minutes and runs along with R55.

**Wrong if** any share is outside its range. Then sort R63 and R64 again.

### R61: update the state in order (P1, code)

**Claim.** The update alone falls from 0.93 to at most 0.65 ms per request and step with a 16-bit state (`bench/e36_state.py`). Decode with 608 requests gets at least 5% faster (I expect 7%, and 10% with INT8).

**Why.** The kernel jumps through each matrix in columns. In rows, the CPU can load ahead. This is your own idea; I built the first half of it.

**Test.** `VLLM_LAB_STATE=2048` against unset.

**Wrong if** decode gains less than 3%.

### R64: hyper-connections, 64 tokens at a time (P1, code)

**Claim.** Prefill gets at least 5% faster (I expect 7%, and 9% with INT8). Decode with 256 or more requests doesn't get slower.

**Why.** The operator loads an input of 268 MB nine times. In small groups, the tokens stay in the core's cache.

**Test.** `VLLM_LAB_HC=64` against unset.

**Wrong if** prefill gains less than 3%.

**If it's right**, a real version should keep the old loops below about 200 tokens. There the new ones are up to 6% slower.

### R63: one task per expert (P1, code)

**Claim.** With FP8 experts, prefill gets at least 10% faster (I expect 14%) and decode with 608 requests at least 5%. With INT8, both gain about 3%.

**Why.** Today, each expert's input is collected 8 times, and about 1 GB of intermediate results per layer goes through memory.

**Test.** `VLLM_LAB_MOE=3` against unset.

**Wrong if** prefill with FP8 gains less than 5%.

### R53: the same on E16s_v6 (P1, no code, already in your backlog)

**Claim.** The best setting from above runs within 5% of its speed on E16ds_v6, for 18% less money.

## Later, or if something above fails

Gains are for the whole job, on top of everything above. Except for R65, they are rough.

| | Idea | Could bring | Why later |
| --- | --- | ---: | --- |
| R65 (P2) | **704 requests instead of 608** (`--top 704`). They fit into the same cache, because yours are shorter than vLLM assumes. | +1% | no code, but tiny |
| R66 (P2) | **INT8 for the large projections** of both kinds of attention, too. They take 22% of prefill and run in BF16. A team did the same with FP8 for GLM-5.3 and saw no loss on GSM8K. | +10 to 15% | another risk for quality, so only after R55. vLLM's setting converts experts only. It needs a converted checkpoint or new code. |
| R67 (P2) | **Hyper-connections, second round.** With the patch, they reach a third of the best speed. Untested idea: keep the weights of one stream (1.1 MB) in the core's cache and pass more tokens along them. | +5 to 7% | needs R64 first |
| R68 (P2) | **State in one pass.** Keep the last token's update and apply it while reading for the next one. Worked in a test outside vLLM. | +1 to 2% | must be right when a state is copied, moved or freed |
| R69 (P3) | **Packed cache.** 81 → about 54 MB per request | +2%, more on a small VM | the cache planning is shared by many models |
| R70 (P3) | **Linear attention in prefill**: one core takes one head through both stages in its own cache, as in the KDA paper. | +4% at most | the most difficult code |
| R71 (P3) | **Speculative decoding again.** E33 saw a loss with large batches. With cheaper experts and states, extra tokens cost less. | unclear | after R55 and R61. ReplaySSM would help here, because it doesn't copy the state for each guess. |
| R72 (P3) | **4-bit experts on a VM with 64 GiB** (D16s_v6, $0.836 per hour) | $0.54 per million, $0.46 with the patch | no cheaper than INT8 on E16s_v6, and a larger rounding error |

I tried a few more ideas and dropped them. They are at the end of the [code review](3-vllm-code-review.md#what-i-tried-and-dropped).

## How to run it

### Session 1: settings only (R55 and R62, about 1.2 VM-hours, $1.60)

Apply `patch/az-slm-e36-batch.patch` to your repository. It adds `--engine`, `--top` and `prefill_profile` to `bench/e36_batch.py`. Then copy `e36_chain.sh` and replace its steps with these:

```bash
INT8='"quantization_config": {"moe": "int8_per_channel_weight_only"}'
arm base 54 40 /bench/e36_batch.py $M --steps "prefill_profile top" --seqs 1024 --state bfloat16 --tag base
arm int8 54 50 /bench/e36_batch.py $M --steps "prefill_profile top ladder" --seqs 1024 --state bfloat16 --tag int8 --engine "{$INT8}"
cp /opt/azslm/triage/model.py $B/triage_model.py
arm int8-quality 32 60 /bench/e35_arm.py $M --tag int8 --steps "sanity letter gsm8k low" --engine "{\"mamba_ssm_cache_dtype\": \"bfloat16\", $INT8}"
```

The baseline has to run on the same VM. E08 saw 9 to 25% between two VMs of the same size.

Check first that the log mentions `CPUExpertsInt8`. If it doesn't, vLLM used another path, and the numbers mean something else.

### Session 2: the patched vLLM (R61, R63, R64, about 2 VM-hours, $2.70)

1. **Build the image** with `patch/vllm-cpu-lab.patch`. The commands are in the README of the zip file. I haven't built the image, only the C++ library.
2. **Run `bench/run_ops.sh` in it.** It compares single operators, needs no model and takes a few minutes. If the gains don't show up here with 8 cores, stop.
3. **Run the model twice**, with all switches off and on: `prefill_profile`, `top` and `ladder`. The switches are environment variables of the container (`-e VLLM_LAB_STATE=2048`). They act on different operators, so the profiler shows the effect of each in one run.
4. **Compare the answers.** Greedy answers of the same batch must be identical with and without the switches. In my tests they were.

### Session 3: the cheaper VM (R53, about 0.7 VM-hours, $0.80)

## If the code changes work

They would help others, too: every Qwen model with Gated DeltaNet uses the state update, from Qwen3-Next to Qwen4. Small pull requests have the best chance. I'd start with R61. It's about 45 lines in one function, and the results stay the same. My patch is a prototype, though. A pull request would need clean code without the switches, and tests for other sizes and CPUs.

`backlog-rows.md` in the zip file has all entries as rows for your `RESEARCH.md`.
