<!-- Title:  [Perf][CPU] Vectorize the choice of the top 512 blocks for Qwen4 sparse attention -->

### Motivation

For every token, Qwen4's sparse attention picks the 512 blocks with the highest scores out of one per 4 tokens of context
(`topk_transform_512_cpu` without `out_page_indices`). The kernel compares one score at a time with the top of a heap. With 16,000 tokens
of context that takes longer than computing the scores: 107 against 81 ms per call (Qwen4-35B-A3B-FP8, 8 cores).

### Modifications

`csrc/cpu/sgl-kernels/topk.cpp`:

- Raw-index mode gets its own kernel, `topk_raw_indices_cpu_kernel_impl`. It compares 16 scores at a time with the 512th best so far and
  keeps those above it, which is rare once a few thousand scores have been seen. A second pass collects the positions in ascending order.
- The heap kernel now only serves DeepSeek-V4's page mode and loses its branches for raw-index mode. Its behavior doesn't change.

The rules stay the same: only finite scores count, the lowest positions win ties, positions are ascending and padded with -1.

Test: rows of 20,001 scores with many ties, random and ascending (the worst case: every score beats all before it), against a stable sort.
It also passes on main.

### Result

@@RESULT2@@

---

### Details

**Trade-offs**

- The two modes no longer share a kernel. They differ in their rules for ties and for non-finite scores and in the order of their output,
  and the shared version needed a branch for each.
- With ascending scores the cutoff has to be raised once every 1,536 scores (`std::nth_element` over 2,048 of them).

**Related work**

I found no open or merged PR that changes this function. #69338 and #65929 change other functions in the same file (`biased_topk_cpu`,
`hash_topk_cpu`).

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
