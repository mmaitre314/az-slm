# E33: Qwen4-35B-A3B (MoE, ~3B active) on vLLM CPU

| | |
| --- | --- |
| Status | running (2026-12-23) |
| VM | `q4-a` (`Standard_E16ds_v6`, eastus2, Regular; Xeon Platinum 8573C, 8 cores / 16 vCPU, 128 GiB, local NVMe) |
| Stack | vLLM official nightly CPU image, pinned by digest (`raw/vllm-image.txt`). Qwen4's CPU backend (AMX kernels for the FP8 experts and the sparse attention) was merged after v0.36.0rc1 (2026-12-18), so no release has it yet. llama.cpp master as the second stack |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` (60.2 GB); references `Avesed/Qwen3.8-27B-INT8-W8A8` and `Qwen/Qwen3.5-4B` @ `851bf6e8`; `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M (revisions in `raw/model-revisions.txt`) |
| Raw data | `raw/` |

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

## Measurements

## Cost per token

## Analysis

## Threats to validity

## Next steps
