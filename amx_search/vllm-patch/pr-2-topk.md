<!-- Title:  [Perf][CPU] Vectorize the choice of the top 512 blocks for Qwen4 sparse attention -->

### Motivation

For every token, Qwen4's sparse attention picks the 512 blocks with the highest scores out of one per 4 tokens of context (`topk_transform_512_cpu` without `out_page_indices`). The kernel compares one score at a time with the top of a heap. With 16,000 tokens of context that takes longer than computing the scores: 107 against 81 ms per call (Qwen4-35B-A3B-FP8, 8 cores).

### Modifications

`csrc/cpu/sgl-kernels/topk.cpp`:

- Raw-index mode gets its own kernel, `topk_raw_indices_cpu_kernel_impl`. It compares 16 scores at a time with the 512th best so far and keeps those above it, which is rare once a few thousand scores have been seen. A second pass collects the positions in ascending order.
- The heap kernel now only serves DeepSeek-V4's page mode and loses its branches for raw-index mode. Its behavior doesn't change.

The rules stay the same: only finite scores count, the lowest positions win ties, positions are ascending and padded with -1.

Test: rows of 20,001 scores with many ties, random and ascending (the worst case: every score beats all before it), against a stable sort. It also passes on main.

### Result

**The model.** Mean time to first token in seconds, `vllm serve` + `vllm bench serve`, random prompts, one request at a time:

| prompts | main | this PR | only my other PR (the search kernel) | both |
| --- | ---: | ---: | ---: | ---: |
| 4 × 16,000 tokens | 31.5 | 30.0 (1.05×) | 29.9 | 28.2 (1.06× of the other PR alone) |
| 2 × 128,000 tokens | 325 | TO DO | 271 | 238 (1.14×) |
| 1 × 256,000 tokens | 784 | not measured | 562 | 489 (1.15×) |

Time per further token: 100 to 108 ms in all runs, in no order. One run each. With both changes, the prompts of 16,000 tokens ran twice: 28.2 and 28.7 s.

**TO DO before submitting:** repeat this test and paste its complete output below. The complete output of the run behind these numbers is lost; they come from a copy of its log.

**The kernel alone.** Median of one call in milliseconds, 8 threads on 8 cores, random data:

| case | main | this PR |
| --- | ---: | ---: |
| prompt, 8,192 rows, 16,000 tokens of context | 107 | 28.3 (3.8×) |
| prompt, 1,024 rows, 131,000 tokens of context | 30.8 | 8.61 (3.6×) |
| prompt, 128 rows, 1M tokens of context | 11.0 | 3.08 (3.6×) |
| decode, 1 request with 1M tokens | 0.67 | 0.12 (5.9×) |
| decode, 1 request with 16,000 | 0.085 | 0.010 (8.5×) |
| decode, 64 requests with 40,000 each | 1.23 | 0.34 (3.6×) |
| decode, 256 requests with 7,000 each | 2.28 | 0.54 (4.2×) |
| decode, 64 requests sharing 1M | 6.33 | 1.25 (5.1×) |
| decode, 64 requests of mixed length, up to 40,000 | 1.01 | 0.30 (3.4×) |
| decode, 256 requests of mixed length, up to 7,000 | 1.49 | 0.32 (4.7×) |
| decode, 8 requests of mixed length, up to 262,000 | 0.30 | 0.061 (4.9×) |

In the worst case, ascending scores, a call for 1,024 rows of 32,768 scores takes 6.97 ms instead of 203.

**Same results.** The picks and their order are the same as main's in 603 of 603 compared rows.

**Accuracy.** GSM8K with 50 examples in the prompt (about 10,000 tokens), 250 questions, measured with this change and my other one (the search kernel) together:

| | exact match | answers that differ from main's first run |
| --- | ---: | ---: |
| main | 90.8% ± 1.8 | |
| main, second run | 89.2% ± 2.0 | 22 of 250 |
| both changes | 90.8% ± 1.8 | 21 of 250 |

The FP8 model's answers depend a little on which requests share a step, so they change from run to run.

**Unit tests** (`tests/kernels/test_qwen4_exp_cpu_kernels.py`, `tests/kernels/test_deepseek_v4_cpu_kernels.py`), on main at `dfca3785`:

- main: `131 passed, 10 warnings in 103.82s (0:01:43)`
- this PR: `133 passed, 8 warnings in 44.39s`

---

### Details

**Trade-offs**

- The two modes no longer share a kernel. They differ in their rules for ties and for non-finite scores and in the order of their output, and the shared version needed a branch for each.
- With ascending scores the cutoff has to be raised once every 1,536 scores (`std::nth_element` over 2,048 of them).

**Related work**

I found no open or merged PR that changes this function. #69338 and #65929 change other functions in the same file (`biased_topk_cpu`, `hash_topk_cpu`). #57345 (open) asks for sparse attention for GLM-5.3-Flash on CPU, and lists paged MQA logits and top-k selection among the parts to optimize. #57687, a first version of it without native kernels, was closed without being merged.

**Reproduce**

Azure `E16ds_v6` VMs (8 cores of a Xeon Platinum 8573C, 128 GiB), Ubuntu 24.04, Python 3.14.11, torch 2.14.0+cpu, g++ 13.3.0. The builds that are compared ran on the same VM, one after the other, each with a freshly started server. Speed was measured on main at `32a5b8bc`, the kernels alone, the accuracy and the unit tests on another VM at `dfca3785`; the files of this PR are the same in both.

```bash
# Build. The type matters: with Release (-O3), main's scoring kernel takes 142 ms instead of 81, which would flatter this PR.
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVLLM_TARGET_DEVICE=cpu -DVLLM_PYTHON_EXECUTABLE=$(which python) -DCMAKE_INSTALL_PREFIX=.
cmake --build build --target _C && cp build/_C*.so vllm/_C.abi3.so

# Server
M=/path/to/Qwen4-35B-A3B-FP8   # revision 96ea0a85
export VLLM_CPU_KVCACHE_SPACE=48 VLLM_CPU_OMP_THREADS_BIND=0,2,4,6,8,10,12,14   # one CPU of each core
LD_PRELOAD=.venv/lib/libiomp5.so:/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 \
vllm serve $M --served-model-name qwen4 --tokenizer $M/tokenizer-compat --tokenizer-mode hf --language-model-only --dtype bfloat16 \
  --mamba-ssm-cache-dtype bfloat16 --max-model-len 262144 --max-num-seqs 64 --max-num-batched-tokens 16384 --enable-prefix-caching

# Speed. INPUT/OUTPUT/PROMPTS = 16000/128/4, 128000/32/2, 256000/32/1. Every length has its own seed; otherwise the longer prompts would
# start with the shorter ones and come partly from the prefix cache.
vllm bench serve --backend openai --model qwen4 --tokenizer $M/tokenizer-compat --tokenizer-mode hf --dataset-name random --seed $INPUT \
  --random-input-len $INPUT --random-output-len $OUTPUT --num-prompts $PROMPTS --max-concurrency 1 --ignore-eos --temperature 0

# Accuracy: GSM8K with 50 examples, about 10,000 tokens per prompt, so that the sparse attention has to choose
mkdir -p tasks && cp $(python -c 'import lm_eval, os; print(os.path.dirname(lm_eval.__file__))')/tasks/gsm8k/gsm8k.yaml tasks/
cat > tasks/gsm8k_long.yaml <<'YAML'
include: gsm8k.yaml
task: gsm8k_long
fewshot_config: {sampler: first_n, split: train}
YAML
lm_eval --model local-completions --tasks gsm8k_long --include_path tasks --num_fewshot 50 --limit 250 --gen_kwargs temperature=0,max_gen_toks=512 \
  --model_args "model=qwen4,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=64,max_retries=1,tokenized_requests=False,tokenizer=$M/tokenizer-compat,max_length=20000,timeout=3000"

# Unit tests
VLLM_CPU_KVCACHE_SPACE=1 pytest -q tests/kernels/test_qwen4_exp_cpu_kernels.py tests/kernels/test_deepseek_v4_cpu_kernels.py
```

The kernels alone were timed with [this script](https://github.com/mmaitre314/az-slm/blob/main/bench/e39_kernels.py): 3 rounds in turn with main, 24 counted calls per round for the decode cases and 4 for the prompts.

<details>
<summary>Raw output</summary>

**Speed**

**TO DO before submitting:** paste `e39-base-*.txt` and `e39-topk-*.txt` of the repeated test here (the guide says how to get them).

**Accuracy**: `lm_eval` 0.4.12, transformers 5.27.0. Main, main again, and both changes:

```text
local-completions ({'model': 'qwen4', 'base_url': 'http://127.0.0.1:8000/v1/completions', 'num_concurrent': 64, 'max_retries': 1, 'tokenized_requests': False, 'tokenizer': '$M/tokenizer-compat', 'max_length': 20000, 'timeout': 3000}), gen_kwargs: ({'temperature': 0, 'max_gen_toks': 512}), limit: 250.0, num_fewshot: 50, batch_size: 1

main
|  Tasks   |Version|     Filter     |n-shot|  Metric   |   |Value|   |Stderr|
|----------|------:|----------------|-----:|-----------|---|----:|---|-----:|
|gsm8k_long|      3|flexible-extract|    50|exact_match|↑  |0.908|±  |0.0183|
|          |       |strict-match    |    50|exact_match|↑  |0.908|±  |0.0183|

main, second run
|  Tasks   |Version|     Filter     |n-shot|  Metric   |   |Value|   |Stderr|
|----------|------:|----------------|-----:|-----------|---|----:|---|-----:|
|gsm8k_long|      3|flexible-extract|    50|exact_match|↑  |0.892|±  |0.0197|
|          |       |strict-match    |    50|exact_match|↑  |0.892|±  |0.0197|

both changes
|  Tasks   |Version|     Filter     |n-shot|  Metric   |   |Value|   |Stderr|
|----------|------:|----------------|-----:|-----------|---|----:|---|-----:|
|gsm8k_long|      3|flexible-extract|    50|exact_match|↑  |0.908|±  |0.0183|
|          |       |strict-match    |    50|exact_match|↑  |0.908|±  |0.0183|
```

</details>

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR. The change, the tests and the benchmarks are by Claude. **TO DO before submitting:** say here what you did yourself, such as reviewing every changed line and checking the test results.

- [ ] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [ ] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [ ] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [ ] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>

**BEFORE SUBMITTING, PLEASE READ <https://docs.vllm.ai/en/latest/contributing>** (anything written below this line will be removed by GitHub Actions)
