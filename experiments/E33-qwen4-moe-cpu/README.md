# E33: Qwen4-35B-A3B (MoE, ~3B active) on vLLM CPU

| | |
| --- | --- |
| Status | **done** (2026-12-23). Chain 09:26–12:05 UTC, follow-up steps 12:52–13:52, serving test after that |
| VM | `q4-a` (`Standard_E16ds_v6`, eastus2, Regular; Xeon Platinum 8573C, 8 cores / 16 vCPU, 128 GiB, local NVMe) |
| Stack | vLLM official nightly CPU image, pinned by digest (`raw/vllm-image.txt`). Qwen4's CPU backend (AMX kernels for the FP8 experts and the sparse attention) was merged after v0.36.0rc1 (2026-12-18), so no release has it yet. llama.cpp master as the second stack |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` (60.2 GB); references `Avesed/Qwen3.8-27B-INT8-W8A8` and `Qwen/Qwen3.5-4B` @ `851bf6e8`; `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M (revisions in `raw/model-revisions.txt`) |
| Raw data | `raw/`, packed on the VM by `bench/dm_pack.sh`; `serve-probe.jsonl` from the serving test. Answer texts were deleted with the VM |
| Spend | ~$6.7 (5.0 h at $1.326/h), ~$1 of it idle: a watcher gave up before the chain ended |

RESEARCH.md R52. No model-repository code runs: `*.py` files are not downloaded, `trust_remote_code` is off,
and the tokenizer is the checkpoint's plain `tokenizer-compat/`.

## Question

Does Qwen4-35B-A3B beat Qwen3.8-27B W8A8 (E18: $2.39 per million tokens) on our cheapest suitable CPU VM,
at equal or better quality, for generation and for decisions?

## Hypotheses

_Written before the results were known._ The model does ~9× less arithmetic per token than the dense 27B,
but MoE kernels work on few tokens per expert, and decode has to read most of the 32 GB of expert weights
every step.

- **H1 (throughput)**: at 64 prompts, prefill ≥ 3× and mixed 512/128 ≥ 2.5× the 27B W8A8's (263 and
  154 tok/s in E18). R52's floor: mixed ≥ 250 tok/s; falsified below 180.
- **H2 (cost)**: ≤ $1.00 per million tokens blended (512/128) on E16ds_v6.
- **H3 (batching)**: more tokens per expert help. Mixed throughput at 256 prompts ≥ 1.4× that at 64, and
  `max_num_batched_tokens` 16,384 instead of 4,096 raises prefill by ≥ 15%.
- **H4 (real text)**: real text routes to fewer distinct experts than random token ids, so it is as fast or
  up to 20% faster.
- **H5 (quality, thinking off)**: within ±3 points of Qwen3.8-27B W8A8 on E16's GSM8K 200 (92.5%) and MMLU
  400 (87.25%), paired by question.
- **H6 (speculative decoding)**: the MTP layer with 1 draft token cuts GSM8K wall time by ≥ 15% at 64
  sequences (the 27B: +16% throughput, E17), and 3 draft tokens do no better.
- **H7 (decisions)**: as E30's training-free readout, ≥ 500 prompt tok/s and ≥ 93.0% on BANKING77-8
  (Qwen3.5-9B's score), i.e. ≤ $0.09 per 1k decisions.
- **H8 (llama.cpp)**: Q4_K_M is ≥ 3× slower than vLLM FP8 on batched 512/128 work.

## Method

`bench/e33_chain.sh`, one background job on the VM, steps in this order; each step loads one engine, logs its
memory low-water mark (`mem.jsonl`) and saves its results:

1. `sweep`: E18's random-token workloads (prefill 512/1, decode 32/256, mixed 512/128) at 16 and 64 prompts,
   mixed at 128, then 512-token windows of real text (GSM8K questions and answers) at 64–256 prompts
   (`bench/vllm_sweep.py --plan`). Prefix caching off, KV cache 24 GiB, one thread per physical core.
2. `sweep16k`: the same with `max_num_batched_tokens` 16,384.
3. `quality`: E16's GSM8K 200 and MMLU 400, greedy, thinking off, 64 sequences (`bench/quality_tasks.py`).
4. `mtp1`, `mtp3`: GSM8K again with speculative decoding.
5. `readout`, `readout256`: E30's decision readout (`bench/dm_readout.py`) on BANKING77-8 and six jev-bench sets.
6. `ref27`, `ref4b`: Qwen3.8-27B W8A8 and Qwen3.5-4B on the same VM and image, because identical sizes differ
   by up to 25% (E08) and the vLLM version changed since E18.
7. `llamacpp`: GSM8K answers one at a time vs 16 together on the AMX and no-AMX builds (E04's bug), then
   `llama-batched-bench` 512/128.

Added after the first results: `mmlufix`, `mmlu27` (MMLU scored so that an answer with an explanation isn't
penalised, for both models), `mmlulow` (Qwen4 with `reasoning_effort="low"`), `mtpsweep` (speculative decoding on
the cost workload), and `bench/serve_probe.sh` (the model as an API for a coding agent). Tables:
`python3 bench/e33_report.py experiments/E33-qwen4-moe-cpu/raw --price 1.326 --quality-ref experiments/E16-task-quality/raw/quality-tasks.jsonl`.

## Measurements

`top` before every step: 98–100% idle. The 27B reference reproduces E18 on this VM and vLLM version (prefill 263,
mixed 154 tok/s), so the instance and the newer vLLM don't favour either model.

### Throughput (E16ds_v6, $1.326/h all-in)

Input + output tokens over the wall time of the whole batch. "16k": `max_num_batched_tokens` 16,384 instead of 4,096.

| model | workload (in/out) | prompts | requests | total tok/s | output tok/s | $ per M tokens | $ per 1k requests |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B FP8 | prefill 512/1 | random | 64 | 587 | | 0.63 | 0.32 |
| Qwen4-35B-A3B FP8 | prefill 512/1, 16k | text | 64 | 641 | | 0.57 | 0.29 |
| Qwen4-35B-A3B FP8 | decode 32/256 | random | 16 | 64 | 57 | 5.76 | 1.66 |
| Qwen4-35B-A3B FP8 | decode 32/256 | random | 64 | 131 | 117 | 2.80 | 0.81 |
| Qwen4-35B-A3B FP8 | mixed 512/128 | random | 16 | 224 | 45 | 1.64 | 1.05 |
| Qwen4-35B-A3B FP8 | mixed 512/128 | random | 64 | 345 | 69 | 1.07 | 0.68 |
| Qwen4-35B-A3B FP8 | mixed 512/128 | text | 64 | 346 | 69 | 1.06 | 0.68 |
| Qwen4-35B-A3B FP8 | mixed 512/128 | text | 128 | 384 | 77 | 0.96 | 0.61 |
| Qwen4-35B-A3B FP8 | mixed 512/128 | text | 256* | 389 | 78 | 0.95 | 0.61 |
| **Qwen4-35B-A3B FP8** | **mixed 512/128, 16k** | text | **256*** | **406** | 81 | **0.91** | **0.58** |
| Qwen4-35B-A3B FP8, 3 draft tokens | mixed 512/128, 16k | text | 64 / 128 / 256 | 339 / 347 / 344 | 68–70 | 1.06–1.09 | 0.68–0.70 |
| Qwen3.8-27B W8A8 | prefill 512/1 | random | 64 | 263 | | 1.40 | 0.72 |
| Qwen3.8-27B W8A8 | mixed 512/128 | random | 64 | 154 | 31 | 2.39 | 1.53 |

\* Not one batch of 256 (noticed in [E36](../E36-batch-size/)): the 32 GiB cache held about 235 requests, and the others waited
until some were finished. E36 measures real batches from 1 to 384 requests, prefill and decode apart.

### Quality (same questions, paired; exact McNemar test)

| benchmark | Qwen4 FP8 | Qwen3.8-27B W8A8 | difference |
|---|---:|---:|---|
| GSM8K 200, thinking off | **96.5%** (97.0 and 97.5 with 1 and 3 draft tokens) | 92.5% (E16) | +4.0 (+12/−4, p = 0.077) |
| MMLU 400, thinking off, forced choice (likeliest of A–D) | 78.0% | **87.75%** | −9.75 (+18/−57, p < 0.001) |
| MMLU 400, thinking off, up to 768 tokens to answer | 80.5% | **87.25%** | −6.75 (+22/−49, p = 0.002) |
| MMLU 400, Qwen4 with `reasoning_effort="low"` (99 output tokens on average) | **91.75%** | 87.25% (no thinking) | +4.5 (+32/−14, p = 0.011) |

E16's original scoring (one letter, 8-token limit) gave Qwen4 75.0%: it cut off 55 answers that began with an
explanation. The light-thinking run was first scored 66.75% by mistake, because vLLM drops the end-of-thinking
marker and the reply ends up glued to the reasoning ("… so C.C"); `raw/mmlu-low-rescored.json` reads the final
letter of each output (3 of 400 have none).

### Speculative decoding (the model's own MTP layer), GSM8K 200 at 64 sequences

| draft tokens | wall (s) | output tok/s | acceptance | tokens per step |
|---:|---:|---:|---:|---:|
| 0 | 431 | 90 | – | 1 |
| 1 | 342 (−21%) | 106 | 93% | 1.93 |
| 3 | **292 (−32%)** | 122 | 83% | 3.49 |

### Decision readout (E30's items and prompt)

| model | BANKING77-8 | ECE → after T | arc | boolq | go_emotions | mmlu | sms_spam | sst5 | jev mean | tok/item | tok/s | decisions/s | $ per 1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B FP8 | 91.5 | 0.044 → 0.016 | 94.5 | 86.0 | 22.5 | 78.5 | 95.5 | 56.5 | 72.2 | 132 | 592 | 4.47 | 0.082 |
| same, 256 sequences, 16k | 91.4 | 0.047 → 0.011 | | | | | | | | 132 | 641 | 4.84 | 0.076 |
| Qwen3.5-4B (E30, same VM size) | 91.5 | 0.036 → 0.011 | 91.5 | 89.0 | 26.0 | 73.0 | 93.0 | 51.0 | 70.6 | 121 | 841 | 6.92 | 0.053 |
| Qwen3.5-9B (E30) | 93.0 | 0.027 → 0.018 | 96.0 | 90.5 | 22.5 | 80.5 | 94.0 | 53.5 | 72.8 | 121 | 427 | 3.52 | 0.105 |

Qwen3.5-4B on this VM: 849 tok/s on the first 1,000 items (E30: 841).

### llama.cpp (`0dc1839`, ggml-org Q4_K_M, 512/128)

| build | 1 sequence: prefill / decode | 16: total | 32: total | $ per M at 32 | GSM8K, 16 questions: one at a time / together |
|---|---|---:|---:|---:|---|
| AMX | 106 / 19.2 tok/s | 97 tok/s | 99 tok/s | 3.73 | 15 / 15 correct |
| no AMX | 79 / 15.2 tok/s | 72 tok/s | 73 tok/s | 5.07 | 15 / 16 correct |

### Memory

60 GB of weights stay resident. Peak anonymous memory: 82 GiB with a 24 GiB KV cache, 91–94 GiB with 32 GiB;
never less than 29 GiB available. So it needs a 128 GiB VM. (vLLM can leave the 20 GB n-gram table on disk only on
CUDA and XPU.)

### As an API for a coding agent (`bench/serve_probe.sh`)

`vllm serve` on the same VM, localhost only, 131,072-token window, prefix caching on, Qwen4 tool-call and reasoning
parsers; source code as text. "Draft" is speculative decoding with that many draft tokens.

| test | 3 draft tokens | no speculation |
|---|---|---|
| one request, 1,052 tokens in, 400 out | first token 2.8 s, then **16.5 tok/s** | 2.6 s, then 9.8 tok/s |
| conversation, turn 1: 16,085 tokens, nothing cached | first token after **41 s** (~390 tok/s) | 38 s |
| turns 2–4: +1,100 new tokens each, 16,128–18,432 cached | first token after **3.6–3.8 s**, 14 tok/s | 3.3–3.4 s, 9.4 tok/s |
| turn 5: one 1,152-token block fewer cached | 7.4 s | 6.7 s |
| four agents at once, ~4,400 tokens in and 200 out each | 72 s for all; 5–9 tok/s each | 73 s; 4–6 tok/s each |
| `/v1/responses` with one function tool, six tasks | 6 of 6 valid calls, 2.5–4.6 s each | 6 of 6, 4.1–7.3 s each |
| six round trips with a tool result | 5 correct answers, 1 further sensible call (its fake result didn't fit the command) | 1 of 1 correct |

So one agent writes 13–17 tok/s, and the conversation cache works for this hybrid model on CPU, in blocks of 1,152
tokens. An issue that makes an agent read 40,000–167,000 new tokens and write 17,000–121,000 (measured for a Codex
worker in another project) would take roughly 20 minutes to 2.5 hours alone on the VM, $0.5–3.4.

## Cost per token

All-in E16ds_v6 price ($1.308 VM + $0.018), VM busy 100%, as in E18. Best measured: **$0.91 per million tokens**
blended, 2.6× below the 27B W8A8's $2.39; at the same 64 requests $1.06–1.07, 2.2× below. Input only: $0.57–0.63/M
(27B: $1.40). The model needs the memory but not the local disk: on E16s_v6 ($1.058/h, $1.088 all-in with a P10 disk,
the same CPU) the same rate would cost **~$0.75/M** (estimate; not run). For the 27B the equivalent step is a 64 GiB
D16s_v6, est. ~$1.51/M (RESEARCH.md R26, not run either).

Per question on this VM: MMLU answered directly costs $0.24 per 1k with the 27B; with Qwen4 $0.11 (forced choice),
$0.34 (free to explain) and $0.64 (light thinking). GSM8K with Qwen4: $0.79 per 1k, $0.54 with 3 draft tokens.

## Analysis

1. **H1 rejected, but the gain is large: 2.2× the 27B's throughput at equal load,** not ≥ 2.5–3×. The model does ~9×
   less arithmetic per token, so the kernels run at a much lower share of peak. Likely reasons (not profiled): FP8
   experts are expanded to BF16, which has half of INT8's peak on AMX, and each of the 256 experts sees few tokens
   per step.
2. **H2 holds from 128 requests on** ($0.91–0.96/M); at 64 it's $1.06.
3. **H3 rejected.** 256 requests give 1.13× the throughput of 64, and a 4× larger token budget per step 8% more
   prefill. 128 requests are enough. (Corrected by [E36](../E36-batch-size/): with a real batch, 256 requests give 1.27× the
   throughput of 64 and cost 10% less per token than 128. They need a 40 GiB cache.)
4. **H4 holds:** real text and random tokens run at the same speed (within 1%), so E17/E18's random-token numbers
   are representative for this model too.
5. **H5 rejected in both directions.** Without thinking, Qwen4 is better at arithmetic word problems (+4, p = 0.08)
   and clearly worse at knowledge questions (−7 to −10). About 100 tokens of thinking per question turn that into
   +4.5, at 2.7× the 27B's cost per question. So Qwen4 suits jobs that generate text or can afford a short
   reasoning step; for one-token knowledge answers the 27B stays better and cheaper for its accuracy.
6. **H6 half right.** Speculative decoding saves 21% (1 draft token) to 32% (3) when answers are long relative to
   prompts, with unchanged accuracy, but costs 3–15% on the 512/128 mix at 64–256 requests. Turn it on for
   generation-heavy jobs, off for bulk 512/128.
7. **H7 rejected.** As a decision readout Qwen4 only equals Qwen3.5-4B on BANKING77-8 (91.5%; +124/−123 of 3,080
   items) and is 1.6 points better on the jev mean, at 1.5× the cost on this VM and 2.7–2.9× the 4B's on D16ls_v6 ($0.029,
   E31), where Qwen4 doesn't fit.
8. **H8 holds at best settings (4.1×), not at 16 requests (2.3×).** llama.cpp runs Qwen4 5× cheaper than it ran the
   27B ($19.3/M, E13) but still at 4× vLLM's cost. E04's corruption did not appear with 16 parallel requests on the
   AMX build.

## Threats to validity

- One VM and one run per cell. The 27B's identical numbers in October and now suggest small run-to-run noise.
- A nightly vLLM build: speeds and support can change before v0.36's successor is released. Pin the digest.
- The plain tokenizer template may give other control-token ids than the reference tokenizer; the text is the same.
- GSM8K and MMLU are public and may be in both models' training data. 200 and 400 questions: ±3–4 points each, but the
  comparisons are paired. The 27B was not run with thinking, so "light thinking beats the 27B" compares different
  budgets.
- llama.cpp ran a 4-bit quantization against vLLM's 8-bit one.
- Only the FP8 checkpoint ran here. [E35](../E35-qwen4-bf16-high/) compared it with the full-size BF16 one later: equally
  good answers at the same speed, but BF16 needs 137 GiB of memory and so a larger VM. Coding wasn't tested, and that is
  where others found the one visible drop of the FP8 file, on GPUs (72.7 against 75.2;
  [QDA](https://huggingface.co/qda-lab/QDA-Qwen4-35B-A3B-W4A16)).

## Next steps

- Repeat the best setting on E16s_v6 (RESEARCH.md R53).
- Serve it to a real coding agent (R54), using the serving results above.
- INT8 experts: done in [E40](../E40-int8-experts/). vLLM can convert this checkpoint while it loads it; whole jobs get 17% cheaper, at 1.2 points less on MMLU by letter.
