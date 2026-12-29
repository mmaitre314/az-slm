# E15: Cross-stack cost and quality summary

| | |
| --- | --- |
| Status | done for rounds 1–2 (2026-10-04 18:00 UTC); extended by the RESEARCH.md queue |
| Owner | orchestrator |
| Sources | E03, E05, E06, E09, E10, E12, E13, E16, E17, E18; decision jobs: E28–E32; Qwen4: E33, E35 to E40 |

> **Update 2026-12-23 ([E33](../E33-qwen4-moe-cpu/README.md)): Qwen4-35B-A3B-FP8 is now the cheapest generator, $0.91 per
> million tokens** (512/128, 128–256 requests at once) against $2.39 for Qwen3.8-27B W8A8 on the same VM. Without
> thinking it's better at GSM8K (96.5% vs 92.5%) and worse at MMLU (80.5% vs 87.25%); with light thinking it reaches
> 91.75% on MMLU at 2.7× the 27B's cost per question. It needs a vLLM nightly CPU image and a 128 GiB VM.
>
> **Update 2026-12-27 ([E35](../E35-qwen4-bf16-high/README.md)): FP8 is good enough.** The full-size BF16 file answers equally
> well at $0.88 per million tokens, but needs a 160 GiB VM. `high` thinking costs 2.4× as much per question as `low`
> and gained 0.75 to 2.25 points on MMLU, too little to be sure of with 400 questions.
>
> **Update 2026-12-28 ([E36](../E36-batch-size/README.md)): batch size decides the cost.** One request at a time costs $8.39 per
> million tokens, 64 at once $1.10, 256 $0.86 and 384 $0.83. With a 16-bit state
> (`mamba_ssm_cache_dtype="bfloat16"`), 608 fit, for **$0.78**, and the answers stay as good. No batch that fits into memory makes decode slower.
>
> **Update 2026-12-28 ([E37](../E37-context-size/README.md)): long texts cost more per token, and batches don't help there.** The VM has
> room for 2.7 million tokens in total: 2 requests of 1M, 64 of 39,680 or 256 of 7,040. Reading costs $0.68 per million tokens for texts of
> 16,000 tokens, $1.05 for 262,000 and $2.13 for 1M ($0.83 with a search rewritten for AMX). The model found 46 to 48 of 48 single facts at
> every length up to 1M tokens. Questions that need two facts got 21 to 23 of 24 right up to 524,000 tokens and 15 at 1M.
> With [amx_search/](../../amx_search/) that search also works in `vllm serve`.
>
> **Update 2026-12-28 ([E38](../E38-vm-speed/README.md)): the same VM size is 26 to 29% faster on some physical hosts,** at the same price.
> 8 of 24 placements were on such a host, all 4 in northcentralus and swedencentral among them. Check a VM before loading a model, and
> move it if it's slow. Most v6 costs here come from eastus2 and westus2, where fast hosts were rare, so they are probably on the high side.
>
> **Update 2026-12-29 ([E40](../E40-int8-experts/README.md)): INT8 experts make Qwen4 17% cheaper, but FP8 stays the default.** One setting converts the
> experts while the model loads: $0.52 instead of $0.63 per million tokens on the same (fast) VM. On 5,000 MMLU questions answered with one letter INT8 got
> 73.2% right instead of 74.5%; on GSM8K 95.9% instead of 96.2%, which is within chance. It's an option for bulk jobs that write text.

## Question

What is the cheapest way to run Qwen3.8-27B batch jobs (latency irrelevant) on Azure Intel AMX
VMs, at acceptable quality, and what does it cost per million tokens?

## Reference workload and assumptions

512 input + 128 output tokens per request, the VM busy 100% of the time, list prices
([COST_MODEL.md](../COST_MODEL.md)): E16ds_v7 $1.681/h all-in on demand ($0.325/h Spot),
E16ds_v6 $1.326/h ($0.260/h Spot). The subscription can't use Spot (MSDN offer); Spot columns
are what the same throughput would cost on an EA or pay-as-you-go subscription.

## Best configuration per stack

| stack | configuration | VM | blended $/M, 512/128, on demand | Spot | quality evidence | source |
| --- | --- | --- | ---: | ---: | --- | --- |
| **vLLM nightly CPU, Qwen4-35B-A3B** | **FP8 (official), 608 requests at once with a 16-bit state, 8 threads** (32-bit state: 384 requests, 0.83) | **E16ds_v6** | **0.78**, on a fast host 0.63 (E40) | **0.15** | vs the 27B W8A8: GSM8K +4.0, MMLU −6.75 (no thinking) or +4.5 (light thinking) | E36, quality E33 |
| vLLM nightly CPU, Qwen4-35B-A3B | BF16 (official), about 175 requests at once, 10 threads (FP8 in the same test: 0.93) | E20ds_v6 | 0.88 | 0.17 | = FP8 on GSM8K and MMLU | E35 |
| vLLM 0.31.0 CPU | W8A8 (community), 64 prompts, 8 threads | E16ds_v6 | 2.39 | 0.47 | = BF16 on GSM8K; −2.75 points on MMLU (p = 0.035) | E18, E16 |
| vLLM 0.31.0 CPU | W8A8, 64 prompts, 8 threads | E16ds_v7 (slow instance) | 3.47 | 0.67 | same | E17 |
| vLLM 0.31.0 CPU | W8A8, 16 prompts | E16ds_v7 | 4.56 | 0.88 | same | E09 |
| vLLM 0.31.0 CPU | BF16, 16 prompts | E16ds_v7 | 7.45 | 1.44 | reference | E09 |
| vLLM 0.31.0 CPU | W4A16 (community), 64 prompts | E16ds_v6 | 9.60 | 1.88 | = BF16 on GSM8K; −3.0 on MMLU | E18, E16 |
| llama.cpp `11fe021` | Q4_K_M, 32 sequences, no-AMX build | E16ds_v6 | 19.3 | 3.8 | KLD 0.0135, 93.6% top-1 (E06) | E13 |
| llama.cpp `11fe021` | Q4_K_M, 32 sequences, no-AMX build | E16ds_v7 | 23.9 | 4.6 | same | E05 |
| OpenVINO GenAI 2026.4.1 | INT4 IR, 4 requests measured; 8+ estimated | E16ds_v7 | 34.1 (est. 19–34 at 8+) | 6.6 (est. 3.6–6.6) | 3 prompts correct | E10 |
| llama.cpp, one sequence | Q4_0, AMX build | E16ds_v7 | 35.4 | 6.8 | KLD 0.0252 | E03 |

Batched llama.cpp rows were measured with 128-token prompts and reuse that prefill rate for 512
(E05). vLLM rows are single runs with random-token prompts. Every row is one VM instance, and
identical sizes differ by 9–25% (E08, E18).

## Findings

1. **The serving stack matters most.** vLLM's oneDNN path reaches ~18–25% of AMX peak in prefill
   (E09). llama.cpp's AMX kernel reaches ~3% (E07) and corrupts multi-sequence output for this
   architecture (E04). OpenVINO GenAI prefills one request at a time through the hybrid model's 48
   recurrent `Loop` ops (E10). vLLM is ≥ 8× cheaper than either at its best batch size.
2. **Batch size is the next lever.** From 16 to 64 prompts, vLLM W8A8's blended cost drops 32–36%
   (E17, E18), mostly from decode (output tok/s ×2). The curve flattens: +34% from 16 to 32, +16% from 32 to 64.
3. **INT8, not INT4, and one thread per core.** On vLLM CPU, W4A16 is 4–6× slower than W8A8, and
   16 threads (SMT) halve throughput (E17).
4. **Quality**: W8A8 equals BF16 on GSM8K (92.5%) and loses 2.75 points on MMLU (90.0 → 87.25%,
   paired p = 0.035). W4A16 is the same as W8A8 (E16).
5. **v6 vs v7**: about equal per hour of compute (E13, E18), so the cheaper E16ds_v6 wins per token.
   Instance-to-instance variance (13–25%) is as large as the generation gap.
6. **Speculative decoding (MTP head)**: 96% acceptance on real text with 1 draft token, but only
   +16% throughput at 64 sequences because decode is compute-bound at that batch size (E17). It gives 1.5×
   for a single sequence in llama.cpp (E12).
7. **Spot** would cut every number by ~81% (E01) but isn't available on this subscription; GPUs
   and HBM CPUs have zero quota ([RESEARCH.md](../RESEARCH.md)).

## Recommendation

**First try Qwen4-35B-A3B-FP8 (E33)** for jobs that write text or can afford ~100 tokens of thinking: 2.2–2.6× cheaper
per token than the 27B. Use 128+ requests, `max_num_batched_tokens` 16,384, and its own MTP layer (3 draft tokens) only
when outputs are longer than prompts. Keep the 27B for knowledge questions answered in one token.

For offline batch jobs with Qwen3.8-27B on Azure CPUs:

- **vLLM CPU (0.31.0 image) with INT8 W8A8 weights on an E16ds_v6**: submit large batches (64+
  requests in flight), bind one OpenMP thread per physical core (`VLLM_CPU_OMP_THREADS_BIND`),
  and size the KV cache for the batch (24 GiB for 64 × 768 tokens). Expected **~$2.4 per million
  tokens** on demand for 512-in/128-out requests (~$0.47 at Spot prices). For decode-heavy jobs, add
  `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` (+16% at 64 sequences).
- **Check quality on the actual task** (a few hundred labelled items, BF16 vs W8A8). If ~3 points
  of knowledge-style accuracy matter, use BF16 at roughly 1.6× the cost (~$3.8/M at 64 prompts on
  v6, extrapolated from the BF16/W8A8 ratio in E09 and E16).
- Run a 5-minute reference benchmark on each new VM: instances vary by up to 25%.

The comparison with managed per-token APIs, CPU-friendlier models (smaller dense, MoE), diffusion
LMs and other stacks (SGLang) is in [RESEARCH.md](../RESEARCH.md) and its queue.

## Decision jobs (E28–E32)

Closed questions (pick one of N options, yes/no, a level), answered as a probability distribution from
one prefill with no generation. Measured on BANKING77-8 (8 options per customer message, 3,080 items)
and six jev-bench sets; costs per 1k decisions on D16ls_v6 ($0.744/h all-in, the same CPU as E16ds_v6 at
0.56× the price; [E31](../E31-decision-cost-cascade/README.md)):

| option | stack | BANKING77-8 | $ per 1k decisions | $ per M input |
| --- | --- | ---: | ---: | ---: |
| **Qwen3.5-4B, training-free list readout** | vLLM 0.31.0 CPU, BF16 | 91.5% | **0.029** | 0.24 |
| same, escalating the 13% below 0.9 confidence to JevK5 v0.3 | vLLM | 93.0% | 0.036 | – |
| Kev-0.8B (trained decision model; weak outside routing) | llama.cpp `/v1/systemone` | 95.9% | ≈ 0.036 (est.) | ≈ 0.51 |
| Qwen3.5-4B escalating its least confident 23% to Qwen3.8-27B W8A8 | vLLM | 94.8% (308) | 0.071 | – |
| Jev 1.13 API, list price (accuracy not measured) | managed | – | 0.003–0.005 | 0.042 |

The same stack lessons apply: vLLM prefills 7–9× faster than llama.cpp's decision server (which does
not batch), and the 4B is the smallest untrained model that answers reliably. No CPU option beats
Jev's list price on this subscription; Kev's head on vLLM plus a 3-year reservation might (RESEARCH.md R45).

## Open questions

- Scaling beyond 64 prompts (128) and real-text 512/128 workloads with prefix caching.
- SGLang's CPU backend (E14), CPU-friendlier models, and managed-API prices: see RESEARCH.md.
