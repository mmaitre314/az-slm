# SLM batch inference on Azure CPU VMs

Benchmarks of language models on Azure CPU VMs. The current question: what is the cheapest way to
run offline batch inference of a capable open model on Azure VMs with Intel AMX, at acceptable quality? The
reference is [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B); since December 2026
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is cheaper. Latency doesn't matter. The answer is reported as USD per
million input and output tokens for each serving stack, quantization and VM size (so far
`Standard_E16ds_v7`, Granite Rapids, and `Standard_E16ds_v6`, Emerald Rapids). The repo is a
playground: small standard-library Python and bash scripts, driven mostly by AI agents under the
rules in [AGENTS.md](AGENTS.md).

## Results so far

Best configuration per stack (Qwen3.8-27B unless named) for the reference workload: 512 input + 128 output tokens per request,
VM busy 100% of the time (setup, model download and load excluded), Linux list prices from the
Azure Retail Prices API (2026-10-04) plus $0.018/h for the OS disk and public IP: E16ds_v7
$1.681/h on demand ($0.325/h Spot), E16ds_v6 $1.326/h ($0.260/h Spot), E20ds_v6 $1.653/h ($0.320/h Spot)
([COST_MODEL.md](experiments/COST_MODEL.md)). Costs are blended USD per million tokens.

| Stack | Configuration | VM | On demand | Spot-equivalent | Quality evidence | Source |
| --- | --- | --- | ---: | ---: | --- | --- |
| **vLLM nightly CPU, Qwen4-35B-A3B** | **FP8 (official), 608 requests at once with a 16-bit state, 8 threads** (vLLM's default 32-bit state: 384 requests, 0.83) | **E16ds_v6** | **0.78**, on a fast host 0.63 ([E40](experiments/E40-int8-experts/)) | **0.15** | vs the 27B below: GSM8K +4.0; MMLU −6.75, or +4.5 with light thinking | [E36](experiments/E36-batch-size/), quality: [E33](experiments/E33-qwen4-moe-cpu/) |
| vLLM nightly CPU, Qwen4-35B-A3B | BF16 (official), about 175 requests at once, 10 threads (FP8 in the same test: 0.93) | E20ds_v6 | 0.88 | 0.17 | = FP8 on GSM8K and MMLU; needs 160 GiB instead of 128 | [E35](experiments/E35-qwen4-bf16-high/) |
| vLLM 0.31.0 CPU | INT8 W8A8 (community quant), 64 prompts, 8 threads | E16ds_v6 | 2.39 | 0.47 | = BF16 on GSM8K; −2.75 points on MMLU | [E18](experiments/E18-vllm-emerald-rapids/), [E16](experiments/E16-task-quality/) |
| vLLM 0.31.0 CPU | INT8 W8A8, 64 prompts | E16ds_v7 | 3.47 | 0.67 | same | [E17](experiments/E17-vllm-scaling-mtp/) |
| vLLM 0.31.0 CPU | BF16, 16 prompts | E16ds_v7 | 7.45 | 1.44 | reference | [E09](experiments/E09-vllm-cpu/) (partial) |
| vLLM 0.31.0 CPU | INT4 W4A16, 64 prompts | E16ds_v6 | 9.60 | 1.88 | same as W8A8 | [E18](experiments/E18-vllm-emerald-rapids/) |
| llama.cpp `11fe021` | Q4_K_M, 32 sequences, no-AMX build | E16ds_v6 | 19.3 | 3.8 | KLD 0.0135, 93.6% top-1 ([E06](experiments/E06-quant-quality/)) | [E13](experiments/E13-emerald-vs-granite/) |
| OpenVINO GenAI 2026.4.1 | INT4 IR, 4 requests measured; 8+ estimated | E16ds_v7 | 34.1 (est. 19–34 at 8+) | 6.6 (est. 3.6–6.6) | 3 prompts correct | [E10](experiments/E10-openvino-genai/) (partial) |
| llama.cpp `11fe021`, one sequence | Q4_0, AMX build | E16ds_v7 | 35.4 | 6.8 | KLD 0.0252 | [E03](experiments/E03-llamacpp-single-stream/) |

Read these numbers with care:

- This subscription can't deploy Spot VMs (E01). The Spot column is what the same throughput would
  cost on a subscription that can, at 2026-10-04 Spot prices (they change, and evictions aren't modeled).
- vLLM rows are single runs with random-token prompts. Every row is one VM instance, and identical
  sizes differ by 9–25% (E08, E18): part of the v6/v7 gap is the instance.
- Batched llama.cpp rows were measured with 128-token prompts; the 512+128 cost reuses that prefill
  rate. They use a build with AMX compiled out, because llama.cpp's AMX path corrupts output when
  several sequences are decoded together for this model ([E04](experiments/E04-llamacpp-amx-multiseq-bug/)).
- E09, E10 and E12 are partial: their VMs deleted themselves before the raw files were fetched,
  and the numbers were recovered from the runners' transcripts.

**Recommendation** ([E15](experiments/E15-summary/)): Qwen4-35B-A3B-FP8 for jobs that write text or
can think briefly ([E33](experiments/E33-qwen4-moe-cpu/)). The full-size BF16 file gives equally
good answers at the same cost per token, but needs a larger VM, and more thinking than `low` rarely
pays ([E35](experiments/E35-qwen4-bf16-high/)). Send as many requests at once as fit into memory: 256
give 10 times the tokens per second of a single one, and no batch that fits is too large
([E36](experiments/E36-batch-size/)). Long texts work up to the full window of 1M tokens, but only two of
them fit at once, reading slows down with length ($2.23 for a text of 1M tokens, 1 hour and 41 minutes), and
batches don't make it cheaper ([E37](experiments/E37-context-size/)); [amx_search/](amx_search/) reads such a text 2.5 times as
fast, and [two changes to vLLM's source](amx_search/vllm-patch/) do the same without an add-on
([E39](experiments/E39-vllm-patch/)). INT8 experts, one setting in vLLM, make whole jobs 17% cheaper, but
lost 1.2 points on MMLU by letter, so FP8 stays the default ([E40](experiments/E40-int8-experts/)). The same
VM size is a quarter faster on some physical hosts, so check a new VM for 15 seconds before loading a
model ([E38](experiments/E38-vm-speed/)). For Qwen3.8-27B: vLLM CPU with INT8 W8A8 weights on
an E16ds_v6, 64+ requests in flight, one thread per physical core: ~$2.4 per million tokens on
demand. Check quality on the actual task first; the 27B's BF16 file costs ~1.6× more. W4A16 is 4–6×
slower and 16 threads halve throughput on this stack ([E17](experiments/E17-vllm-scaling-mtp/)). The
model's MTP head (speculative decoding) is accepted 96% of the time on real text but adds only +16%
at 64 sequences. Next ideas (other stacks, CPU-friendlier models, diffusion LMs, managed-API
baselines) are queued in [RESEARCH.md](experiments/RESEARCH.md); current status is in
[PLAN.md](experiments/PLAN.md).

### Decision jobs

Closed questions (choose one of N options, yes/no) answered by one prefill, with probabilities and no
generation ([E28](experiments/E28-decision-models/) to [E32](experiments/E32-trained-readout-vllm/)).
On the cheapest 8-core AMX size (D16ls_v6, $0.744/h), Qwen3.5-4B's training-free readout on vLLM CPU
costs **$0.029 per 1k decisions** at 91.5% on an 8-option BANKING77 task; escalating its least
confident 13% to a fine-tuned 4B (JevK5) gives 93% at $0.036. Kev-0.8B through llama.cpp's
`/v1/systemone` reaches 95.9% on that routing task at ≈ $0.036 but is weak elsewhere. Jev's API list
price is still 6–10× lower per decision for these short items ([E31](experiments/E31-decision-cost-cascade/)).

### An application: sorting security advisories

[`triage/`](triage/) sorts vulnerability reports written by strangers, so that no AI assistant with tools has to read them.
Qwen4-35B-A3B fills in a fixed form for each report on a VM without network access for the model; code checks what it
says against the published packages. On 159 test reports it understood every claim, none of 62 planted attacks changed
an answer, and 1,000 reports cost about $2 plus $0.18 per batch ([E34](experiments/E34-advisory-triage/)).
[`triage/laptop/`](triage/laptop/README.md) does the same without Azure, on a Windows laptop with an Intel graphics chip. Its 3-bit file of the same
model sorted the test reports as well as the 8-bit one ([E42](experiments/E42-laptop-triage/)). With Podman it can also run in sealed containers.

## How it works

Nothing connects to the VMs over SSH. Everything goes through Azure Resource Manager (ARM):

1. **ARM over HTTPS.** Scripts call `https://management.azure.com` with no `Authorization` header.
   The Claude environment's egress proxy attaches a Bearer token for that host.
   [`scripts/arm.py`](scripts/arm.py) is the client: `api-version` handling, long-running
   operation polling, Resource Graph queries, and redaction of identifiers in output.
2. **One VM per deployment.** `scripts/deploy.py deploy` compiles
   [`infra/main.bicep`](infra/main.bicep) with the Bicep CLI, validates it, prints a what-if and
   deploys: Ubuntu 24.04, `Standard_E16ds_v7` in `eastus2` by default, in a shared per-region VNet
   whose NSG has no inbound rules. Azure requires an SSH key, so `deploy.py` generates a throwaway
   one and never stores the private half.
3. **cloud-init** ([`infra/cloud-init.yaml`](infra/cloud-init.yaml)) mounts the local NVMe disks at
   `/mnt/data` (RAID 0 when there are several), installs the Hugging Face CLI, builds llama.cpp
   natively (AMX kernels included) at `/opt/llama.cpp/build`, and installs the idle watchdog. VMs
   download models from Hugging Face themselves through their public IP.
4. **Run Command.** `deploy.py run` sends a `bench/` script to the VM and runs it as root. Run
   Command keeps only the last 4 KiB of output and times out after 90 minutes, so long work runs
   with `--background <job>` as a systemd unit (log in `/mnt/data/jobs/<job>.log`), polled with
   `deploy.py job`.
5. **Results.** Benchmarks append JSON lines under `/mnt/data/results`. `/mnt/data` is wiped when
   the VM is deallocated, so [`bench/save_results.sh`](bench/save_results.sh) copies results to
   `/var/lib/azslm/results` on the OS disk after every step, and `deploy.py harvest` fetches and
   unpacks them locally.

## Prerequisites

| Requirement | Detail |
| --- | --- |
| Environment variables | `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`. Scripts exit if any is unset. |
| ARM access | Owner on `$AZURE_RESOURCE_GROUP`. The scripts never log in or request tokens; they rely on the egress proxy that injects one for `management.azure.com`. |
| Python | Python 3, standard library only (3.11 in the sandbox). |
| Tools | Bicep CLI on `PATH` (`/usr/local/bin/bicep` in the sandbox) and `openssl` (throwaway SSH key). |
| Subscription limits | Visual Studio (MSDN) offer: Spot VMs fail with a misleading `SkuNotAvailable` error, so always pass `-p priority=Regular` (the template default is `Spot`). Regional vCPU quota is 20 total and 20 per VM family, so one 16-vCPU VM per region. A spending limit caps total cost. |

Details, including the sandbox network allow list, are in [AGENTS.md](AGENTS.md).

## Quick start

Use a new VM name for every run: the SSH key and cloud-init data can't change on an existing VM.

```bash
python3 scripts/check_azure_access.py          # env vars, RG access, Owner permissions; no identifiers printed

bicep lint infra/main.bicep
python3 scripts/deploy.py deploy infra/main.bicep --name bench1 -p vmName=bench1 -p priority=Regular --what-if-only
python3 scripts/deploy.py deploy infra/main.bicep --name bench1 -p vmName=bench1 -p priority=Regular

python3 scripts/deploy.py run bench1 bench/check_amx.sh   # AMX probe; "setup-done" shows when cloud-init finished
python3 scripts/deploy.py push bench1                     # copy bench/ to /opt/azslm/bench on the VM
python3 scripts/deploy.py run bench1 bench/download.sh -e REPO=bartowski/Qwen3.8-27B-GGUF -e INCLUDE='*Q4_K_M*'
python3 scripts/deploy.py run bench1 bench/llama_bench.sh --background llama -e QUANTS=Q4_K_M -e BUILDS=build
python3 scripts/deploy.py job bench1 llama                # job state and log tail

python3 scripts/deploy.py run bench1 -c 'bash /opt/azslm/bench/save_results.sh llama-bench.jsonl'
python3 scripts/deploy.py harvest bench1 experiments/EXX-<slug>/raw --release
python3 scripts/deploy.py teardown --run bench1
```

Other subcommands: `deploy.py fetch <vm> <remote> <local>` copies one small file (compress it first),
`deploy.py status` lists the VMs in the resource group, and `deploy.py start <vm>` restarts a
deallocated VM. `python3 scripts/summarize_bench.py <dir> --price <all-in $/h, e.g. 1.681> [--spot-price <all-in $/h, e.g. 0.325>]`
turns harvested JSONL into markdown cost tables (all-in = VM list price + $0.018/h, see
[COST_MODEL.md](experiments/COST_MODEL.md)).

## Cost safety

VMs cost money while they exist, so several layers clean up after them:

- **Idle watchdog.** A systemd timer on the VM checks every 5 minutes. Activity is a 15-minute load
  average of 1.0 or more, a `deploy.py` Run Command (each one touches `/var/lib/azslm/heartbeat`),
  or a boot. After `idleHours` (default 1) without activity, the VM deletes itself (`idleAction`
  `delete`, the default) or deallocates (`deallocate`). It uses its managed identity with a custom
  role limited to reading, deallocating and deleting its own VM, OS disk, NIC and public IP.
- **Keep marker.** While `/var/lib/azslm/keep` exists, the watchdog deallocates instead of deleting,
  so saved results survive. `save_results.sh` creates it and `harvest --release` removes it.
- **Pause.** Touch `/var/lib/azslm/watchdog-disabled` on the VM to stop the watchdog from acting.
- **Daily fallback.** An Azure auto-shutdown schedule deallocates the VM daily, `fallbackHours`
  (default 12) after the deployment hour, or at `dailyShutdownTime` (HHmm, UTC) if set.
- **Teardown.** `deploy.py teardown --run <vm>` deletes the resources tagged `azslm-run=<vm>` and
  the role assignments on them. The shared network is tagged `azslm-shared=network` and stays;
  `--all` deletes every resource in the resource group. A deallocated VM still holds vCPU quota
  and pays for its disk and IP: `deploy.py status` flags it.

Round 1 (2026-10-04, five VMs) cost about $50, estimated from activity-log VM lifetimes × list
price, of which ~$20 was VMs sitting idle after their agents stopped. Later rounds' budgets and
spend are in [PLAN.md](experiments/PLAN.md).

## Repository layout

| Path | Contents |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Rules for agents and contributors: workflow, secrets, Azure auth and permissions, VMs, network access |
| [`CLAUDE.md`](CLAUDE.md) | Imports `AGENTS.md` for Claude Code |
| [`.claude/agents/`](.claude/agents/) | Subagent role files: experiment-runner, experiment-reporter, progress-tracker |
| [`scripts/arm.py`](scripts/arm.py) | Standard-library ARM client |
| [`scripts/check_azure_access.py`](scripts/check_azure_access.py) | Re-validates env vars, resource group access and Owner permissions |
| [`scripts/deploy.py`](scripts/deploy.py) | `deploy`, `run`, `push`, `job`, `fetch`, `harvest`, `start`, `stop`, `status`, `teardown` |
| [`scripts/triage.py`](scripts/triage.py) | Runs the advisory triage on a VM: `setup`, `test`, `real`, `stop`, `log`, `table` |
| [`scripts/spot_amx.py`](scripts/spot_amx.py) | Ranks regions by Spot price for AMX VM sizes; writes `results/spot_amx_<date>.csv` |
| [`scripts/summarize_bench.py`](scripts/summarize_bench.py) | Markdown tables with USD per million tokens from benchmark JSONL |
| [`infra/main.bicep`](infra/main.bicep) | One benchmark VM: region, size, priority, watchdog and shutdown parameters |
| [`infra/modules/`](infra/modules/) | `network.bicep` (shared VNet and NSG per region), `spot-vm.bicep` (VM, identity, self-shutdown role, daily schedule) |
| [`infra/cloud-init.yaml`](infra/cloud-init.yaml) | NVMe mount, idle watchdog, llama.cpp build |
| [`infra/triage.bicep`](infra/triage.bicep) | Shared pieces of the advisory triage: private storage, Prompt Shields, an identity for the VM |
| [`bench/`](bench/) | Scripts that run on the VM (see below) |
| [`triage/`](triage/) | The advisory triage: steps, prompts, tests, and the maintainer's script to hand reports over |
| [`amx_search/`](amx_search/) | An add-on for vLLM's CPU image that makes Qwen4 read long texts up to 2.5 times as fast; [`vllm-patch/`](amx_search/vllm-patch/): the same as two changes to vLLM's source, with PR texts |
| [`scripts/e38_hosts.py`](scripts/e38_hosts.py) | Checks how fast a VM's physical host is, and moves the VM until it's on a fast one |
| [`data/amx_families.json`](data/amx_families.json) | AMX support of 170 ARM VM families, classified from Microsoft Learn (E01) |
| [`results/spot_amx_2026-10-04.csv`](results/spot_amx_2026-10-04.csv) | Spot and pay-as-you-go prices, quotas and eviction rates per region and AMX size (E01) |
| [`experiments/`](experiments/) | One directory per experiment, plus the plan, research queue, cost model and template |

`bench/` groups:

| Group | Scripts |
| --- | --- |
| Setup and checks | `check_amx.sh`, `download.sh`, `list_models.sh`, `build_noamx.sh`, `build_native_noamx.sh`, `sanity.sh` |
| llama.cpp | `llama_bench.sh`, `llama_batched.sh`, `llama_threads.sh`, `profile_prefill.sh`, `quality.sh` |
| vLLM CPU (Docker) | `vllm_setup.sh`, `vllm_bench.sh`, `vllm_correct.sh`/`.py`, `vllm_queue.sh`, `vllm_sweep.sh`/`.py` |
| OpenVINO GenAI and OVMS | `openvino_*.sh`/`.py`, `ovms_serve.sh`, `ovms_bench.sh`, `ovms_client.py` |
| Speculative decoding (E12) | `spec_*.sh`, `spec_*.py` |
| Task quality (E16) | `quality_tasks.py`, `e16_convert.py` |
| Unattended chains | `e16_chain.sh`, `vllm_chain.sh`, `mtp_real_chain.sh`, `save_results.sh` |

Scripts that call other `bench/` scripts expect them at `/opt/azslm/bench`, so run
`deploy.py push <vm>` first. Each script's header lists its environment variables.

## Experiments

Each experiment is a directory `experiments/EXX-<slug>/` with a write-up based on
[TEMPLATE.md](experiments/TEMPLATE.md) (question, hypotheses, method, measurements, cost per token,
analysis, threats to validity) and small raw data files. [experiments/README.md](experiments/README.md)
describes the process, [PLAN.md](experiments/PLAN.md) is the backlog and status board,
[RESEARCH.md](experiments/RESEARCH.md) holds the capacity checks (no quota for VMs with a GPU or HBM on
this subscription) and the queue of ideas and candidate experiments, and
[COST_MODEL.md](experiments/COST_MODEL.md) defines prices, formulas and assumptions.

Snapshot of PLAN.md on 2026-10-04 18:00 UTC (current status is in [PLAN.md](experiments/PLAN.md)):

| ID | Title | Status |
| --- | --- | --- |
| [E01](experiments/E01-region-price-survey/) | AMX VM families, Spot prices and regions | done |
| [E02](experiments/E02-amx-enablement/) | Is AMX usable inside an Azure VM? | done |
| [E03](experiments/E03-llamacpp-single-stream/) | llama.cpp single-sequence prefill/decode per quant, AMX vs no-AMX | done |
| [E04](experiments/E04-llamacpp-amx-multiseq-bug/) | llama.cpp AMX output corruption with several sequences | done (finding) |
| [E05](experiments/E05-llamacpp-batched/) | llama.cpp batch throughput, 1–32 sequences | done |
| [E06](experiments/E06-quant-quality/) | Quantization quality: KL divergence vs BF16 | done |
| [E07](experiments/E07-prefill-profile/) | Why is prefill slow? CPU profile | done |
| [E08](experiments/E08-threads-smt/) | Threads, SMT and pinning; native no-AMX control build | done |
| [E09](experiments/E09-vllm-cpu/) | vLLM CPU backend: BF16, INT8 W8A8, INT4 W4A16 | done (partial; rest in E17) |
| [E10](experiments/E10-openvino-genai/) | OpenVINO GenAI: INT4/INT8 weights, continuous batching | done (partial; INT4 only) |
| [E11](experiments/E11-ovms/) | OpenVINO Model Server with continuous batching | deprioritized (E10) |
| [E12](experiments/E12-speculative-decoding/) | Speculative decoding in llama.cpp: draft model, MTP head, n-gram | done (partial; vLLM MTP in E17) |
| [E13](experiments/E13-emerald-vs-granite/) | Emerald Rapids (v6) vs Granite Rapids (v7), same llama.cpp runs | done |
| E14 | SGLang CPU backend (Intel AMX kernels) | candidate |
| [E15](experiments/E15-summary/) | Cross-stack cost and quality summary, recommendation | done (rounds 1–2) |
| [E16](experiments/E16-task-quality/) | Task-level quality of vLLM BF16, W8A8, W4A16 (GSM8K, MMLU) | done |
| [E17](experiments/E17-vllm-scaling-mtp/) | vLLM batch scaling, W4A16, threads, MTP | done |
| [E18](experiments/E18-vllm-emerald-rapids/) | vLLM on E16ds_v6 vs E16ds_v7 | done |

## Working with agents

[AGENTS.md](AGENTS.md) holds the rules for any agent or contributor; [CLAUDE.md](CLAUDE.md) only
imports it. Experiments are split across four roles ([experiments/README.md](experiments/README.md)):

| Role | Model | Owns |
| --- | --- | --- |
| Orchestrator | the most capable model (interactive session) | PLAN.md, hypotheses, experiment design, anomalies, conclusions, reviews |
| [experiment-runner](.claude/agents/experiment-runner.md) | Sonnet | `bench/` scripts, deploying VMs, starting background jobs, raw measurements |
| [experiment-reporter](.claude/agents/experiment-reporter.md) | Sonnet | harvesting results, measurement and cost sections, a draft analysis |
| [progress-tracker](.claude/agents/progress-tracker.md) | Haiku | polling jobs, the status column in PLAN.md, flagging failures and idle VMs |

The lifecycle is plan, run, track, report, conclude, clean up. One lesson shaped it: subagents share
a 5-hour usage limit, and on 2026-10-04 it stopped the runners twice. With no Run Commands arriving,
the VMs went idle and deleted themselves, and the raw results of E09, E10 and E12 were lost with
them. Since then each experiment runs as one self-contained background chain that needs no agent to
proceed, saves results to the OS disk after every step, and gets its results committed as soon as
they are harvested.

## Rules

- Never commit identifying or secret values: subscription and tenant IDs, the resource group name,
  user names, emails, principal IDs, public IPs, FQDNs, SSH keys, passwords or tokens. ARM resource
  IDs embed the subscription ID, so redact them. Check `git diff --cached` before every commit.
  `deploy.py` and `check_azure_access.py` print through `arm.redact()`, which masks the subscription
  and tenant IDs, and the resource group only inside resource IDs. Files fetched by `deploy.py
  fetch`/`harvest` are not redacted: grep them for the three environment values before committing.
- Check output, not just speed: a correctness check comes before any throughput number (E04).
- Record versions (llama.cpp commit, vLLM and OpenVINO versions, image digests, model revisions) and
  state every cost assumption.

The full rules are in [AGENTS.md](AGENTS.md) and [experiments/README.md](experiments/README.md).

## License

MIT. See [LICENSE](LICENSE).
