<!-- Title:  [Perf][CPU] Score each page of sparse-attention index keys once per group of rows -->

### Motivation

Qwen4's sparse attention scores the index keys of the whole context for every token (`paged_mqa_logits_cpu`), and picks 512 blocks from the result. On CPU, this takes a growing share of the time as prompts get longer: with 1M tokens of context, 111 s of a 154 s step (16,128 prompt tokens, Qwen4-35B-A3B-FP8, 8 cores).

The kernel handles one row at a time and loads every visible key for it, although all rows of a prompt read the same pages. It also uses AVX-512 dot products where AMX is available.

### Modifications

`csrc/cpu/sgl-kernels/paged_mqa_logits.cpp`:

- Pack a page of keys once (`pack_vnni`) and multiply it with all consecutive rows that read it, up to 64 queries per call, through PyTorch's `brgemm`, which uses AMX or AVX-512 BF16.
- Deal the pages out to the threads in turn, because rows see different numbers of them (prompts, requests of different length).

The op's interface, its checks of page and request indices, and all of its modes (FP8 and BF16 keys, with and without weights and key scales) stay as they are.

Tests: prompt rows of two requests with a common first page against a dense matmul, for BF16 and FP8; the existing DeepSeek-V4 parity test also with 64 heads. Both also pass on main.

### Result

**The model.** Mean time to first token in seconds, `vllm serve` + `vllm bench serve`, random prompts, one request at a time:

| prompts | main | this PR | with my other PR (the choice of the top 512) as well |
| --- | ---: | ---: | ---: |
| 4 × 16,000 tokens | 31.5 | 29.9 (1.05×) | 28.2 (1.12×) |
| 2 × 128,000 tokens | 325 | 271 (1.20×) | 238 (1.36×) |
| 1 × 256,000 tokens | 784 | 562 (1.39×) | 489 (1.60×) |

Time per further token: 100 to 108 ms in all runs, in no order. One run each. With both changes, the prompts of 16,000 tokens ran twice: 28.2 and 28.7 s.

**TO DO before submitting:** repeat this test and paste its complete output below. The complete output of the run behind these numbers is lost; they come from a copy of its log.

**The kernel alone.** Median of one call in milliseconds, 8 threads on 8 cores, random data. For Qwen4: 4 queries of 128 numbers per row, pages of 160 keys. Main takes the same time with and without AMX.

| case | main | this PR | this PR without AMX |
| --- | ---: | ---: | ---: |
| prompt, 8,192 rows, 16,000 tokens of context | 80.7 | 4.63 (17×) | 32.7 (2.5×) |
| prompt, 1,024 rows, 131,000 tokens of context | 91.9 | 5.37 (17×) | 41.4 (2.2×) |
| prompt, 128 rows, 1M tokens of context | 93.9 | 5.93 (16×) | 41.8 (2.2×) |
| decode, 1 request with 1M tokens | 0.76 | 0.62 (1.23×) | 0.94 (0.81×) |
| decode, 1 request with 16,000 | 0.016 | 0.015 (1.07×) | 0.021 (0.76×) |
| decode, 64 requests with 40,000 each | 1.87 | 1.56 (1.20×) | 2.35 (0.79×) |
| decode, 256 requests with 7,000 each | 1.35 | 1.25 (1.08×) | 1.81 (0.75×) |
| decode, 64 requests sharing 1M | 47.0 | 2.98 (16×) | 20.9 (2.2×) |
| decode, 64 requests of mixed length, up to 40,000 | 1.32 | 0.86 (1.53×) | 1.28 (1.03×) |
| decode, 256 requests of mixed length, up to 7,000 | 0.76 | 0.66 (1.15×) | 1.09 (0.69×) |
| decode, 8 requests of mixed length, up to 262,000 | 1.38 | 0.81 (1.71×) | 1.25 (1.11×) |
| DeepSeek-V4 layout, prompt, 128 rows, 32,768 keys | 717 | 9.94 (72×) | 81.6 (8.8×) |
| DeepSeek-V4 layout, decode, 16 requests | 22.5 | 0.95 (24×) | 3.18 (7.1×) |
| DeepSeek-V4 layout, decode, 1 request | 5.62 | 0.23 (25×) | 0.79 (7.1×) |

**Same results.** The 512 picks are the same as main's in 603 of 603 compared rows, with and without AMX.

**Accuracy.** GSM8K with 50 examples in the prompt (about 10,000 tokens), 250 questions, measured with this change and my other one (the choice of the top 512) together:

| | exact match | answers that differ from main's first run |
| --- | ---: | ---: |
| main | 90.8% ± 1.8 | |
| main, second run | 89.2% ± 2.0 | 22 of 250 |
| both changes | 90.8% ± 1.8 | 21 of 250 |

The FP8 model's answers depend a little on which requests share a step, so they change from run to run.

**Unit tests** (`tests/kernels/test_qwen4_exp_cpu_kernels.py`, `tests/kernels/test_deepseek_v4_cpu_kernels.py`), on main at `dfca3785`:

- main: `131 passed, 10 warnings in 103.82s (0:01:43)`
- this PR: `135 passed, 8 warnings in 44.68s`

---

### Details

**Trade-offs**

- On a CPU without AMX (measured with `ONEDNN_MAX_CPU_ISA=AVX512_CORE_BF16`), prompts gain 2.2 to 2.5×, but a decode step in which every request has its own context gets slower by up to 0.5 ms per call (64 requests with 40,000 tokens: 1.9 → 2.4 ms), because packing a page for a single row doesn't pay there. That's about 1% of a decode step.
- Each thread keeps one packed page and one block of dot products (40 KiB each with Qwen4's pages of 160 keys).
- Scores differ from main in the last bits (at most 3e-7 of the row's largest), because the products are added up in another order.

**Not covered**

DeepSeek-V4 was only tested with its unit tests and with random data in its layout, not with the model.

**Related work**

I found no open or merged PR that changes this kernel's loops. It was introduced in #57294. #76116 (sparse attention without AMX) and #76748 (checks of page-table entries) touch the same area; this PR keeps the existing checks. #57345 (open) asks for sparse attention for GLM-5.3-Flash on CPU, and lists paged MQA logits and top-k selection among the parts to optimize. #57687, a first version of it without native kernels, was closed without being merged.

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

**TO DO before submitting:** paste `e39-base-*.txt` and `e39-search-*.txt` of the repeated test here (the guide says how to get them).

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
