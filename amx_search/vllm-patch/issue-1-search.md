<!-- Title:  [Performance]: Sparse attention on CPU loads the index keys again for every token -->

### Proposal to improve performance

For every token, Qwen4's sparse attention scores the index keys of the whole context (`paged_mqa_logits_cpu` in `csrc/cpu/sgl-kernels/paged_mqa_logits.cpp`) and picks 512 blocks from the result. On CPU, this takes a growing share of the time as prompts get longer: with 1M tokens of context, 111 s of a 154 s step (16,128 prompt tokens, Qwen4-35B-A3B-FP8, 8 cores).

There are two reasons:

1. The function goes through the tokens one by one and loads all keys again for each of them, although the tokens of a prompt read the same keys.
2. It uses AVX-512 dot products where AMX is available.

I suggest going through the pages of keys instead: pack a page once, and multiply it with all consecutive tokens that read it, through PyTorch's `brgemm`. The function's interface stays the same, and the two helpers, `pack_vnni` and `brgemm`, are already used by the other kernels in this folder.

### Report of performance regression

_No response_

### Misc discussion on performance

First measurements of the function alone, one call in milliseconds, 8 threads on 8 cores, random data:

| case | main | with the change | with the change, without AMX |
| --- | ---: | ---: | ---: |
| prompt, 16,000 tokens of context | 80.7 | 4.63 | 32.7 |
| prompt, 1M tokens of context | 93.9 | 5.93 | 41.8 |
| decode, 64 requests with 40,000 tokens each | 1.87 | 1.56 | 2.35 |

In the model, the time to the first token falls from 325 to 271 s for a prompt of 128,000 tokens, and from 784 to 562 s for 256,000.

Question: without AMX, a decode step in which every request has its own context gets slower (last row), by up to 0.5 ms per call or about 1% of a step. Is that acceptable, or should the old loop stay for this case?

### Your current environment (if you think it is necessary)

```text
Azure E16ds_v6 (8 cores of a Xeon Platinum 8573C, 128 GiB), Ubuntu 24.04
Python 3.14.11, torch 2.14.0+cpu, g++ 13.3.0
vLLM main at dfca3785 (the function alone) and 32a5b8bc (in the model)
```

### Before submitting a new issue...

- [ ] Make sure you already searched for relevant issues, and asked the chatbot living at the bottom right corner of the [documentation page](https://docs.vllm.ai/en/latest/), which can answer lots of frequently asked questions.
