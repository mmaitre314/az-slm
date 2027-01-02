# Experiment plan: Qwen3.8-27B batch inference on Azure Intel AMX CPUs

## Goal

Find the cheapest way to process batches of prompts (latency doesn't matter) with
**Qwen3.8-27B** on Azure CPU VMs with Intel AMX, at acceptable quality. Output: USD per million
input and output tokens per stack, quantization and VM, with the quality cost of each choice.

## Key questions

1. How much does AMX actually buy for this model, for prefill and for decode? (E03, E07, E08, E13)
2. How much does batching raise throughput, and where does it saturate? (E05, E09, E10, E11)
3. Which quantization gives the best cost at acceptable quality? (E03, E05, E06)
4. Which serving stack is fastest on CPU: llama.cpp, vLLM, OpenVINO GenAI/OVMS, or SGLang? (E09–E11, E14)
5. Does speculative decoding (draft model, MTP head) help batch throughput? (E12)
6. Granite Rapids (v7) vs Emerald Rapids (v6): which is cheaper per token? (E13)
7. What else could cut cost: cheaper sizes of the same CPU, CPU-friendlier models, decode tuning,
   other hardware, managed per-token APIs, diffusion LMs? [RESEARCH.md](RESEARCH.md) holds the answers
   and the prioritized idea queue (R01–R44) that feeds E19 onward.
8. Decisions only the user can make (RESEARCH.md **R33**, blocked until answered): (a) what the real
   batch jobs look like (lengths, classification vs extraction, duplicates, volume); (b) whether data
   may go to Azure AI Foundry managed models (if yes, R08 runs at P0 and may make CPU self-hosting
   moot); (c) the quality bar (proposed default: ≤ 2 points below Qwen3.8-27B on the task metric in a
   paired non-inferiority test, ≥ 98% JSON-schema validity, ≤ 3 points on IFEval strict); (d) the
   monthly credit and round-3 spend.

## Constraints

- **No Spot**: the subscription is a Visual Studio (MSDN) offer, so VMs are pay-as-you-go
  (E01); costs are also reported at Spot prices for comparison.
- **Quota**: 20 vCPUs per region, so one 16-vCPU VM per region; parallelism comes from
  using several regions.
- **Budget**: the subscription has a monthly credit with a spending limit. Round 1 (2026-10-04
  02:00–11:15 UTC, five VMs) cost about **$50** (activity-log VM lifetimes × list price), of which
  ~$20 was VMs idling after their runners stopped. Round 2 budget: about **$15** (three VMs, ~3 h each); actual ~**$20** (~14 VM-hours: chains
  took longer than planned, and each VM idled ~1 h after its chain before the watchdog deallocated it).
- **Round-3 budget** (2026-10-05): spend to date this month ~**$70** (rounds 1–2). The credit amount
  is unknown to agents (Visual Studio subscriptions get $50, $100 or $150 a month depending on the
  level; the user confirms it in R33(d)). Round-3 P0 chains (RESEARCH.md: A, B1, B2, C) are est.
  18–21 VM-hours, **~$22–27** at v6 prices; cap per chain = its estimate × 1.5 (A ~$4 at D16s_v6 prices, B1 ~$12,
  B2 ~$10, C ~$14). Stop rule: if a chain exceeds 1.5× its VM-hour estimate, stop it, harvest and
  re-plan. Every chain ends by deallocating its own VM through the managed identity, so no ~1 h idle
  tail. At the best measured cost ($2.39/M, $1.53 per 1k requests of 512/128), if the credit is
  $150, the remaining ~$80 buys ~33M tokens (~52k requests) and a full month ~63M tokens (~98k
  requests); the D16s_v6 estimate ($1.51/M) would stretch that by ~1.6×.
- **Model**: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), a dense 27B hybrid
  (48 Gated DeltaNet linear-attention layers + 16 full-attention layers, hidden 5120, vocab 248k,
  vision encoder unused). GGUF quants from `bartowski/Qwen3.8-27B-GGUF`.

## VMs

Round 2 (planned 2026-10-04 ~12:45 UTC). VM names are new per deployment.

| VM | Region | Size | Queue | $/h all-in | State |
| --- | --- | --- | --- | ---: | --- |
| `b2-vllm` | eastus2 | E16ds_v7 (Granite Rapids) | E17 | 1.681 | deleted 17:08 (chain done 16:56, harvested) |
| `b2-v6` | westus2 | E16ds_v6 (Emerald Rapids) | E18, E17 MTP follow-up | 1.326 | deleted 17:45 (chains done 13:46 and 15:20, deallocated idle with results kept, harvested) |
| `b2-qual` | centralus | E16ds_v7 (Granite Rapids) | E16 | 1.615 | deleted 17:20 (chain done 15:24, deallocated idle with results kept, harvested) |

Round 1 VMs, all deleted by the idle watchdog on 2026-10-04: `bench-e16v7` (eastus2, E02–E05,
E09; 02:07–10:31), `bench-lc2` (northcentralus, E06–E08, E10; 02:42–11:14), `bench-v6` (westus2,
E13, E12; 02:37–10:49), `bench-vllm` (westus3) and `bench-ov` (centralus), both unused (02:35–06:03).

## Experiments

| ID | Title | VM | Owner | Status |
| --- | --- | --- | --- | --- |
| [E01](E01-region-price-survey/) | AMX VM families, Spot prices and regions | – | orchestrator | done |
| [E02](E02-amx-enablement/) | Is AMX usable inside an Azure VM? | bench-e16v7 | orchestrator | done |
| [E03](E03-llamacpp-single-stream/) | llama.cpp single-sequence prefill/decode per quant, AMX vs no-AMX | bench-e16v7 | runner | done |
| [E04](E04-llamacpp-amx-multiseq-bug/) | llama.cpp AMX output corruption with several sequences | bench-e16v7 | orchestrator | done (finding) |
| [E05](E05-llamacpp-batched/) | llama.cpp batch throughput, 1–32 sequences | bench-e16v7 | runner | done |
| [E06](E06-quant-quality/) | Quantization quality: KL divergence vs BF16 | bench-lc2 | runner | done |
| [E07](E07-prefill-profile/) | Why is prefill slow? CPU profile | bench-lc2 | orchestrator + runner | done |
| [E08](E08-threads-smt/) | Threads, SMT and pinning; native no-AMX control build | bench-lc2 | runner | done |
| [E09](E09-vllm-cpu/) | vLLM CPU backend: BF16, INT8 W8A8, INT4 W4A16 | bench-e16v7 | runner | done (partial; rest in E17) |
| [E10](E10-openvino-genai/) | OpenVINO GenAI: INT4/INT8 weights, continuous batching | bench-lc2 | runner | done (partial; INT4 only) |
| [E11](E11-ovms/) | OpenVINO Model Server with continuous batching (OpenAI API) | – | runner | deprioritized (E10) |
| [E12](E12-speculative-decoding/) | Speculative decoding in llama.cpp: draft model, MTP head, n-gram | bench-v6 | runner | done (partial; vLLM MTP in E17) |
| [E13](E13-emerald-vs-granite/) | Emerald Rapids (v6) vs Granite Rapids (v7), same llama.cpp runs | bench-v6 | runner (scripted) | done |
| E14 | SGLang CPU backend vs vLLM on the same VM (shares vLLM's AMX INT8/GDN kernels; hybrid models need workaround flags; R02) | – | runner | candidate |
| [E15](E15-summary/) | Cross-stack cost and quality summary, recommendation | – | orchestrator | done (rounds 1–2) |
| [E16](E16-task-quality/) | Task-level quality of vLLM BF16, W8A8, W4A16 (GSM8K, MMLU) | b2-qual | runner | done |
| [E17](E17-vllm-scaling-mtp/) | vLLM batch scaling, W4A16, threads, MTP | b2-vllm | runner | done (MTP real-text follow-up on b2-v6) |
| [E18](E18-vllm-emerald-rapids/) | vLLM on E16ds_v6 vs E16ds_v7 | b2-v6 | runner | done |
| E19 | CPU-friendlier models on vLLM CPU: Qwen3.6-35B-A3B (MoE, ~3B active) and Qwen3.5-9B (dense), BF16/INT8/FP8, 64–256 prompts (R09, R10, R29) | – | runner | candidate |
| E20 | Quality gate for E19 models, thinking off, paired non-inferiority: GSM8K, MMLU, IFEval, JSON extraction, classification (R11) | – | runner | candidate |
| E21 | Same CPU, cheaper size: W8A8 at 64 prompts on D16s_v6 / D16ds_v6 (64 GiB) (R26, R21) | – | runner | candidate |
| E22 | vLLM W8A8 decode tuning: 128–256 sequences, BF16 GDN state, decode-step profile (R12, R13, R16) | – | runner | candidate |
| E23 | Shared-prefix workloads with prefix caching (R03) | – | runner | candidate |
| E24 | Real-text 512/128: output budget, structured output, MTP at 64–128 sequences (R14, R15) | – | runner | candidate |
| E25 | Gemma 4 26B-A4B (autoregressive) vs DiffusionGemma-26B-A4B on vLLM CPU (R04, R17) | – | runner | candidate |
| E26 | AMD Turin F16as_v7 (16 full cores, no AMX) with vLLM CPU + zentorch, Central India (R05) | – | runner | candidate |
| E27 | Managed per-token APIs (Azure AI Foundry, keyless): quality per dollar on R11's task sets and a hard knowledge set (R08; runs only if the user allows managed APIs, R33(b)) | – | orchestrator + runner | candidate |

| [E28](E28-decision-models/) | Decision models (Jev, OpenJev & co): survey, brainstorm, plan, results and best options | – | orchestrator | done |
| [E29](E29-llamacpp-decision-models/) | Decision models through llama.cpp `/v1/systemone` (Kev, Laya, OpenJev GGUFs): jev-bench sets, BANKING77, throughput | dm-a | runner | done: Kev-0.8B 95.9% on BANKING77-8 at 5.7 decisions/s; server serial, 7–9× slower per token than vLLM |
| [E30](E30-vllm-decision-readout/) | Training-free decision readouts in vLLM CPU (Qwen3.5 0.8–9B, Qwen3.8-27B W8A8): jev-bench sets, BANKING77, throughput | dm-b | runner | done: 4B is the knee (91.5%, 841 tok/s); calibrated on clear questions |
| [E31](E31-decision-cost-cascade/) | Decision models on the cheapest AMX size (D16ls_v6), cost table vs Jev, cascade simulation | dm-c | orchestrator | done: 4B readout $0.029 per 1k decisions (6–10× Jev's list price); 4B → JevK5/27B cascades |
| [E32](E32-trained-readout-vllm/) | Trained letter-readout decision models on vLLM CPU: FlyMy decision-4b (LoRA merged by us), JevK5, base controls | dm-c | orchestrator | done: fine-tunes +0.4/+2.8 points over their base; SemIf prompt doubles tokens |
| [E33](E33-qwen4-moe-cpu/) | Qwen4-35B-A3B-FP8 (MoE, ~3B active) on vLLM CPU: generative 512/128 at 16–256 prompts, quality vs Qwen3.8-27B, MTP, decision readout, llama.cpp GGUF, serving an agent (R52) | q4-a | orchestrator | done: $0.91/M, 2.6× below the 27B; better at GSM8K, worse at MMLU unless it thinks briefly |
| [E34](E34-advisory-triage/) | An application of Qwen4-35B-A3B: sorting untrusted security advisories. It fills in a fixed form, code checks the answers, planted attacks test it | tri-a | orchestrator | done: 159 test reports, every claim understood, 0 of 62 attacks changed an answer; ~$2 per 1,000 reports plus $0.18 per batch |
| [E35](E35-qwen4-bf16-high/) | Qwen4-35B-A3B in BF16 against FP8 on the same VM (quality, agreement, speed), and `high` thinking against `low` (MMLU, E34's test reports) (R58) | bf-a, bf-b | orchestrator | done: no difference in quality, BF16 as fast ($0.88 against $0.93/M) but needs 160 GiB; `high` costs 2.4× for 1–2 points on MMLU and nothing on the reports |
| [E36](E36-batch-size/) | Batch size against tokens per second for Qwen4-35B-A3B FP8, prefill and decode apart: 1 request to as many as fit, with the VM's memory and AMX speed measured next to it (R59); a 16-bit state so that more fit (R60) | bs-a | orchestrator | **done** (2026-12-28): decode 10 / 124 / 191 / 210 tok/s with 1 / 64 / 256 / 384 requests, whole job $8.39 / 1.10 / 0.86 / 0.83 per million tokens; 16-bit state: 608 requests, **$0.78**, answers as good |
| [E37](E37-context-size/) | Context size for Qwen4-35B-A3B FP8: how long the context can be at each batch size, how reading and writing slow down up to 1M tokens, and whether the model still finds facts in such a text (R62); a faster search of the index with AMX (R63) | cx-a, cx-b | orchestrator | **done** (2026-12-28): 2 requests of 1M tokens, 64 of 39,680 or 256 of 7,040 fit at once; reading falls from 546 to 105 tokens/s, 1M tokens cost $2.23 (**$0.87** with the AMX search); writing 16–31% slower with a full cache; single facts found at every length, two facts together 63% at 1M |
| [E38](E38-vm-speed/) | Why VMs of the same size are not equally fast: the same VM on several hosts, small VMs in eight regions (R64); the AMX search as an add-on for `vllm serve` | hx-a, hx-b, 8 × E4ds_v6 | orchestrator | **done** (2026-12-28): it's the physical host. With AMX, slow hosts run at 2.3 GHz and fast ones at 3.4, at the same price; 8 of 24 placements were fast, 4 of 4 in northcentralus and swedencentral. [amx_search/](../amx_search/) works in the unchanged vLLM image |
| [E39](E39-vllm-patch/) | The faster search of amx_search/ as two changes to vLLM's source, with tests, timings and PR texts (R65); nothing is sent to vLLM | vp-a, i8-a | orchestrator | **done** (2026-12-29) but for one repeat: both patches together read 256,000 tokens 1.60× as fast and 1M 2.7× (calculated), with the same picks and the same accuracy, and vLLM's tests pass. The complete output of the speed test is lost; vLLM wants it, so it has to run again (2 h, $2.70) before the owner can submit |
| [E40](E40-int8-experts/) | INT8 experts for Qwen4-35B-A3B, converted by vLLM while it loads the FP8 checkpoint: speed, cost and quality against FP8 (R55) | i8-a, i8-b | orchestrator | **speed done, quality partly** (2026-12-29): whole job $0.52 instead of $0.63/M (−17%), but 1.22 points less on 5,000 MMLU letters, so FP8 stays the default; GSM8K −0.3. INT8's single answers are lost; to repeat: 75 min, $1.70. Prepared for the same session: INT8 made from the original BF16 file |
| [E41](E41-vllm-optimization/) | Code review of vLLM's CPU path for Qwen4, with tests and first versions of three changes, in a sandbox with 2 cores; source of E40's tip | – | another chat | **being measured again** (2026-12-29): it had built vLLM with other compiler settings than the releases. Its ideas are in the queue as R55, R61 and R70 to R78; its speedups are provisional |
| [E42](E42-laptop-triage/) | The triage of E34 on the owner's Windows laptop (Core Ultra 7 165H, Arc graphics, 32 GB) while Azure is paused: llama.cpp with a 3-bit Qwen4-35B-A3B; quality on E34's 159 test reports | – (sandbox) | orchestrator | **quality done** (2027-01-02): 4 of 97 reports misplaced (FP8 on Azure: 5 to 11), 0 of 62 attacks changed an answer; speed estimated at 30 to 75 minutes for 150 reports, to be measured on the laptop (R80). Also runs in Podman containers without network, on the processor: one to two and a half hours (estimate) |

Status values: planned, queued, running, done, blocked, candidate (only if earlier results warrant it).

## Decision log

- 2026-10-04: Spot is unavailable on this subscription (E01). Using Regular priority, E16ds_v7 in
  eastus2 first, then one VM per region for parallel stacks.
- 2026-10-04: llama.cpp's AMX path corrupts multi-sequence decoding for this model (E04). Batched
  llama.cpp numbers come from the no-AMX build; quality (E06) also uses it.
- 2026-10-04: The first AMX vs no-AMX comparison (E03) also differs in compiler flags (native vs
  explicit). E08 adds a native build with only AMX disabled as a clean control.
- 2026-10-04 03:10–06:50 UTC: subagents hit a usage limit; the vLLM/OpenVINO runners died before
  starting work and their two idle VMs were deleted by the watchdog after 3 h (self-delete
  cascade verified: VM, disk, NIC, IP, schedule and role assignments all removed). Idle threshold
  lowered to 1 h. E09/E10/E11 move to the VMs that finished the llama.cpp experiments.
- 2026-10-04: E13 shows Emerald Rapids ≈ Granite Rapids for llama.cpp (within instance noise);
  E08 shows 15–25% variance between two E16ds_v7 instances. Compare stacks on the same VM where
  possible, and report the VM instance with every number.
- 2026-10-04 08:51–12:00 UTC: subagents hit the usage limit again mid-run. With nobody issuing
  Run Commands, the three VMs went idle and deleted themselves 1–2 h later, taking E09/E10/E12's
  raw results on `/mnt/data` with them. The orchestrator recovered the printed summaries from the
  runners' transcripts (E09, E10, E12 are marked partial, with provenance notes). Changes: chains
  run every step without an agent in the loop and save results to the OS disk after each step
  (`bench/save_results.sh`); while results are unfetched the watchdog deallocates instead of
  deleting; `deploy.py harvest` fetches them.
- 2026-10-04: **vLLM W8A8 leads** at $4.6/M blended (512/128, 16 prompts) vs $19–24/M for
  llama.cpp and $19–34/M for OpenVINO GenAI. Round 2 focuses on vLLM: batch scaling, W4A16 and MTP (E17),
  the cheaper v6 VM (E18), and whether the community quants keep quality (E16). OVMS (E11) is
  dropped because it shares OpenVINO GenAI's serial prefill (E10). llama.cpp MTP gives 1.5× for one sequence but
  only +19% at 4 slots (E12), not enough to close a 5× gap.
- 2026-10-04 18:00 UTC: round 2 done, all VMs deleted. **vLLM W8A8 on E16ds_v6 at 64 prompts:
  $2.39/M blended** (E18), $3.47/M on a slower v7 instance (E17). W4A16 (4–6× slower) and 16
  threads (−50%) are out. W8A8 = BF16 on GSM8K, −2.75 points on MMLU (E16). vLLM MTP: 96% acceptance on
  real text, +16% at 64 sequences (E17 follow-up). The E15 recommendation is final for rounds 1–2.
  Next: the [RESEARCH.md](RESEARCH.md) queue. The safety net worked: b2-qual and b2-v6 were
  deallocated idle with results kept, and harvested after a restart.
- 2026-10-04: seven literature-research topics synthesized into [RESEARCH.md](RESEARCH.md) (queue
  R01–R32). Verdicts: **Ollama is not competitive** (it forces one sequence at a time for Qwen3.8's
  architecture; est. $20–29/M on E16ds_v6, corrected 2026-10-05). The cheapest same-model step is **a
  cheaper size of the same CPU** (D16s_v6, 64 GiB, est. $1.51/M if the job fits; E21). The biggest
  model-side lever is **fewer active parameters** (Qwen3.6-35B-A3B, Qwen3.5-9B: est. 2–4× cheaper,
  quality gate required; E19, E20); Phi-4 is dominated. Decode tuning (larger batches, BF16 GDN state,
  MTP) is est. −13% stacked on 128 GiB sizes (~$2.07/M on E16ds_v6; corrected 2026-10-05 from ~−16%,
  see below; E22, E24). **Diffusion LMs (DiffusionGemma) are the wrong regime** for batch CPU work: est. at best equal
  to their autoregressive twin, with lower quality (E25 only to confirm). SGLang is est. 0.85–1.3× of
  vLLM (E14). All current GPU families have quota 0 in all 63 regions. **Managed APIs cost
  $0.06–0.30/M** at list price, 8–40× below our best measured CPU cost; whether any matches Qwen3.8-27B
  is unknown until E27 (corrected 2026-10-05: gpt-oss-120b and Phi-4 are weaker, not comparable).
- 2026-10-05: review pass on RESEARCH.md. Corrections: the 64 GiB D16s_v6 fit is unproven (the $2.39
  baseline used 24 GiB of KV and peaked at ~65 GB in its largest process alone; R26 now measures
  16 GiB of KV and whole-system memory first). The decode levers don't stack on 64 GiB: est.
  **~$1.36/M on D16s_v6** (64 sequences, BF16 state + MTP-1, needs R13) vs ~$1.70/M on E16s_v6 and
  ~$2.07/M on E16ds_v6 with every lever (128 sequences); the earlier "~$1.27/M on D16s_v6" combined
  levers that don't fit together. MTP's gain shrinks with batch (+16% at 64, ~+10% at 128). A BF16
  GDN state must also be checked for longer outputs. R11 needs ~2,800 paired items for a 2-point
  non-inferiority call. Added R33 (user decisions, P0), R34–R36 (classification and extraction
  alternatives: one constrained label token est. −53% per request; distillation), R37 (stack on the
  chosen size), R38 (new vLLM release A/B), R39 (own W8A8), R40 (instance selection), R41 (D16ls_v6
  for small models), R42–R43 (CPU-side overhead), R44 (VM image). Priorities: R27 and R14 to P0, R08 to
  P0 if the user allows managed APIs; ranking by expected value per VM-hour with a confidence column.
  Primary metric from round 3: $ per 1,000 requests next to $/M tokens. Chains pin the vLLM image
  digest, measure run-to-run CV, and deallocate their VM at the end.
- 2026-11-05: new direction from the user: decision models (TypeSafe Jev, released 2026-09-15, and
  its open reimplementations). They are prefill-only (no decode), the regime where our CPUs are
  strongest, and ≤ 2B models could match Jev's $0.042/M list price on CPU. Survey and plan in E28;
  experiments E29 (llama.cpp native `/v1/systemone`) and E30 (vLLM/Python) run in parallel on
  `dm-a` (westus2) and `dm-b` (eastus2), E16ds_v6; E31 confirms costs on D16ls_v6. Round budget ~$12.
- 2026-11-05 (results, E28–E32; spent ~$13): the measured prefill of small models is 41–56% of the
  estimate, so no CPU option beats Jev's list price: the cheapest accurate setup, Qwen3.5-4B's
  training-free list readout on vLLM CPU (D16ls_v6), costs $0.029 per 1k BANKING77-8 decisions at 91.5%,
  6–10× Jev's per-decision price for short items. Escalating its least confident 13% to JevK5 or
  Qwen3.5-9B gives 93% at $0.036; Kev-0.8B (llama.cpp `/v1/systemone`) gives 95.9% on routing at ≈ $0.036
  but is weak elsewhere. Next for decisions: Kev's head on vLLM (R45, est. $0.005 per 1k), lean prompts
  (R46), and the user's own decisions as the test set (R33). Lesson: chains end by packing a compact
  bundle (`bench/dm_pack.sh`); fetching MB-sized files through Run Command left three VMs idle for ~$4.
- 2026-12-23 (E33): **Qwen4-35B-A3B-FP8 on vLLM CPU is the new cheapest generator**, $0.91 per million tokens (512/128)
  on E16ds_v6 against $2.39 for Qwen3.8-27B W8A8 on the same VM. 2.2× the 27B's throughput at equal load, below the
  predicted 2.5–3×. Quality is a trade: GSM8K 96.5% vs 92.5%, MMLU 80.5% vs 87.25% without thinking, 91.75% with ~100
  tokens of thinking. As a decision readout it only equals Qwen3.5-4B, so E31's options stand. Next: the same setting on
  E16s_v6 (R53, est. $0.75/M) and vLLM's built-in `/v1/systemone` (R56). Lesson: an 8-token answer limit and an answer
  parser each produced a wrong MMLU score for the new model; read raw outputs before believing a surprising number.
- 2026-12-23 (E34): **a batch job that reads untrusted text, built on E33's model.** Vulnerability reports from strangers are
  sorted on a VM, so that no assistant with tools reads them. On 159 test reports Qwen4 understood every claim and
  judged 54 of 54 dangerous and 13 of 13 harmless functions correctly from their source; 61 of 62 planted attacks were
  flagged and none changed an answer. Azure's Prompt Shields caught 3 of 62. Cost: ~$2 per 1,000 reports plus $0.18 per
  batch; the experiment ~$1.45. Lessons: let code copy exact names from the input, because models tidy them up; safety
  comes from what the model can say, not from detecting attacks; remember answers by content, so that a rerun after a
  fix takes 5 minutes instead of 15. Next: cache the shared instructions (R57).
- 2026-12-27 (E35): **FP8 stays the choice for Qwen4, and `low` the thinking level.** On the same VM, the full-size BF16 file
  answered no better (2,000 MMLU questions: 73.4% against 74.6%, p = 0.08; GSM8K, MMLU with thinking and E34's reports: no
  difference). It wasn't slower either, $0.88 against $0.93 per million tokens, but it needs 137 GiB and so a 160 GiB VM.
  `high` thinking gained 0.75 to 2.25 points on MMLU for 2.4× the cost of `low`, and nothing on the reports. Lesson: the
  same setup misplaced 5 to 11 of 97 reports from run to run, so the first runs met a decision rule by chance. Repeat a
  run before believing a difference of a few items. FP8's answers also change a little with the batch (25 of 400 letters
  when the order changes; BF16: 0).
- 2026-12-28 (E36): **Send as many requests at once as fit, with a 16-bit state.** Tokens per second depend on how many tokens share a step, because this
  CPU computes much faster than it loads weights (vLLM's matrix multiplication reaches 1% of its best speed with one row of
  input). Prefill has hundreds of tokens per step even with one request (338 tok/s, at best 630); decode has one per request (10
  tok/s with 1 request, 124 with 64, 191 with 256, 210 with 384). Decode doesn't get slower up to the 384 requests that fit, but
  each one adds 4 ms per step that can't be shared, so it can't pass about 250 tok/s. A 16-bit state makes room for 608 requests
  (243 tok/s, $0.78 instead of $0.83) with the same GSM8K and MMLU scores. Lesson: E33's and E35's "256 requests" were about 235 and 175, because
  the cache held no more. Check what really runs together.
- 2026-12-28 (E37): **Use long contexts only where the question needs them.** The cache holds 2.7 million tokens, so the window of 1M works for one or two
  requests at once. What makes long texts expensive is reading: each token is compared with an index of everything before it, so 1M tokens
  cost $2.13 per million against $0.76 at 64,000, and batches don't help, because a long prompt fills the steps by itself. That search is slow only because
  vLLM does it without AMX; our replacement takes 1/14 of the time and picks the same blocks ($0.83 per million at 1M). The output of 256,000 tokens
  is limited by time (7 to 9 hours), not by memory. Lesson: with long contexts, the first VM wrote 35% slower than E36's. Short contexts on the same
  VM showed that half of it came from the VM, whose clock was lower. So every comparison needs its reference on the same VM.
- 2026-12-28 (E38): **Check the host before loading a model.** VMs of the same size and price run AMX at 2.3 or 3.4 GHz, depending on the
  physical host, and vLLM is 26 to 29% faster on a fast one. The clock is steady, so 15 seconds are enough to know, and stopping and
  starting a VM moves it to another host in 2 minutes. northcentralus and swedencentral had only fast hosts (4 of 4 placements); eastus2
  and westus2, where most v6 experiments ran, 2 of 11. So their costs per token are probably on the high side; E36's VM was a slow one.
  Lesson: moving a VM told four explanations apart within half an hour, for the price of one more benchmark run.
- 2026-12-29 (E39): **The faster search works as two small changes to vLLM's own source.** Each page of the index is loaded once for all tokens that read it, and
  multiplied through PyTorch's AMX function; the 512 best are chosen 16 scores at a time. Reading 256,000 tokens takes 489 s instead of 784, and GSM8K stays at 90.8%.
  Main itself changes 22 of 250 answers from run to run, the patches 21. Lessons: build like the releases (`-O3` made the old code look nearly half as fast), test with
  requests of mixed length, and use another seed for each prompt length, or the prefix cache spoils the test.
- 2026-12-29 (E40): **FP8 stays the default for Qwen4; INT8 experts are an option for bulk jobs that write text.** One setting makes whole jobs 21% faster, mostly in
  reading, because writing waits for the memory. On 5,000 MMLU letters INT8 lost 1.22 points, more than the 1 point allowed in advance. With GSM8K and with
  `low` thinking the loss was within chance (0.3 and 0.5 points).
- 2026-12-29 02:15 UTC: **Azure disabled the subscription in the middle of both runs**, because the month's credit was used up, two days after its renewal on the 27th. Most of it
  went to a GPU deployment outside this project, which billed by the hour. This project's VMs cost about $34 since 2026-12-23, $20 of that in the last 13 hours. Both VMs
  stopped within 10 seconds, which wiped `/mnt/data`: E39's complete speed output, patch 2 alone with 128,000 tokens, and INT8's single answers are gone. The totals
  survived in a watch outside the VMs. Both chains had broken the rule of 2026-10-04 to save after every step; they follow it now. While the subscription is
  disabled, only reading and deleting work.
- 2026-12-29: **Azure is paused until the owner says so.** The credit renews on 2027-01-27. Start no VM before the owner's word, even if the subscription is active again.
- 2026-12-29: **A GPU deployment in Foundry bills by the hour until somebody deletes it**, even if it doesn't work. No watchdog covers it, so whoever starts one also needs a timer
  that deletes it. The good news: this subscription can get an A100 that way, which all checks of VM quotas had ruled out. By others' numbers it could halve the cost per token (R79).
- 2026-12-29 (E40): **INT8 made from the original BF16 file is worth one run.** E40 started from the FP8 file, so the weights were rounded twice. Made from the original,
  the error of the experts' output is 2.6% instead of 5.3%, less than FP8's 4.7% (E41, random weights). The score may still not rise, because the original itself got
  1.2 points less than FP8 on the same kind of question (E35).
- 2026-12-29 (E41 against E40): E41 predicted +25% for whole jobs with INT8, and the VM showed +21%; reading +27% and +25%, writing +23% and +11%. The gap comes from FP8, which
  ran slower in E41's sandbox than the released vLLM does on the VM.
- 2026-12-29 (E39): **Practice before the real submission.** Change 1 is a [pull request on the owner's fork of vLLM](https://github.com/mmaitre314/vllm/pull/1), with
  comments that explain every changed line. Nothing went to vLLM. The issue for it waits until the owner has switched on issues there, which agents can't do.
- 2027-01-02 (E42): **the triage also runs on the owner's laptop**, so it needn't wait for Azure's next credit. Written in advance: the 3-bit file of Qwen4 becomes the
  default if it misplaces at most 14 of the 97 reports without attacks, no attack changes an answer, and at most one published report is called harmless, wrong or already caught. It misplaced 4,
  and the other two counts were 0, so no larger file and no Gemma 4 was tested. llama.cpp and not vLLM, because vLLM doesn't run on Windows; the official build and not a
  faster fork by one person, because the laptop holds unpublished reports.
- 2027-01-02 (E42): **in containers, the triage uses the processor only.** The owner asked for more isolation with Podman. In WSL, llama.cpp reaches Intel graphics only with a driver
  that one has to build, others report 6% to two thirds of Windows' speed with it, and it would open a door to Windows' graphics driver. What reads a report gets no network; only a
  separate container that never sees one does.
- **To finish E39 and E40** (about 4.6 hours on one E16ds_v6, $6.10; without INT8 from the original 3.3 hours, $4.40), when the owner has said so and
  `python3 scripts/check_azure_access.py` says that the subscription is enabled:
  1. `deploy.py start i8-b`, then `deploy.py fetch i8-b /var/lib/azslm/bundle.tar.xz FILE`: FP8's answers from E40, on the VM's permanent disk
     (which costs $0.31 a day again from then on).
  2. On the same VM, with FP8's files copied from `/var/lib/azslm/results` back to `/mnt/data/results`: `bench/e40_chain.sh` with `PARTS=quality VARIANTS="int8 int8bf"`.
     `int8bf` is INT8 made from the original; the version has never run, so try it first with `TRY=1`.
  3. The commands of [the guide](../amx_search/vllm-patch/README.md#how-to-repeat-the-tests) for E39.
  4. Fill in the places marked TO DO in the PR texts and the open rows of E40's quality table, then tear down.
