<!-- Title:  [Perf][CPU] Score each page of sparse-attention index keys once per group of rows -->

### Motivation

Qwen4's sparse attention scores the index keys of the whole context for every token (`paged_mqa_logits_cpu`), and picks 512 blocks from
the result. On CPU this dominates long prompts: with 1M tokens of context it takes 111 s of a 154 s step (16,128 prompt tokens,
Qwen4-35B-A3B-FP8, 8 cores).

The kernel handles one row at a time and loads every visible key for it, although all rows of a prompt read the same pages. It also uses
AVX-512 dot products where AMX is available.

### Modifications

`csrc/cpu/sgl-kernels/paged_mqa_logits.cpp`:

- Pack a page of keys once (`pack_vnni`) and multiply it with all consecutive rows that read it, up to 64 queries per call, through
  PyTorch's `brgemm`, which uses AMX or AVX-512 BF16.
- Deal the pages out to the threads in turn, because rows see different numbers of them (prompts, requests of different length).

The op's interface, its checks of page and request indices, and all of its modes (FP8 and BF16 keys, with and without weights and key
scales) stay as they are.

Tests: prompt rows of two requests with a common first page against a dense matmul, for BF16 and FP8; the existing DeepSeek-V4 parity test
also with 64 heads. Both also pass on main.

### Result

@@RESULT1@@

---

### Details

**Trade-offs**

- On a CPU without AMX (measured with `ONEDNN_MAX_CPU_ISA=AVX512_CORE_BF16`), prompts gain 2.2 to 2.5×, but a decode step in which every
  request has its own context gets slower by up to 0.5 ms per call (64 requests with 40,000 tokens: 1.9 → 2.4 ms), because packing a page
  for a single row doesn't pay there. That's about 1% of a decode step.
- Each thread keeps one packed page and one block of dot products (40 KiB each with Qwen4's pages of 160 keys).
- Scores differ from main in the last bits (at most 3e-7 of the row's largest), because the products are added up in another order.

**Not covered**

DeepSeek-V4 was only tested with its unit tests and with random data in its layout, not with the model.

**Related work**

I found no open or merged PR that changes this kernel's loops. It was introduced in #57294. #76116 (sparse attention without AMX) and #76748
(checks of page-table entries) touch the same area; this PR keeps the existing checks.

**Reproduce**

@@REPRO@@

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR. The change, the tests and the benchmarks are by Claude.

- [ ] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [ ] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [ ] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [ ] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>

**BEFORE SUBMITTING, PLEASE READ <https://docs.vllm.ai/en/latest/contributing>** (anything written below this line will be removed by GitHub Actions)
