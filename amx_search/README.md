# A faster search for Qwen4's long texts in vLLM

Qwen4 looks for the most important 2,048 tokens of the whole text for every token it reads. vLLM's CPU backend does that search without
AMX, and on long texts it takes most of the time. This add-on replaces it. vLLM itself has no switch for this, but it can load the
add-on into the unchanged image.

| tokens in the text | vLLM as it is | with the add-on | faster |
| ---: | ---: | ---: | ---: |
| 16,000 | 0.5 minutes | 0.5 | 1.05× |
| 64,000 | 2.2 | 1.9 | 1.14× |
| 131,000 | 5.2 | 4.0 | 1.28× |
| 262,000 | 12.4 | 8.5 | 1.5× |
| 1,047,000 | 101 | 40 | 2.5× |

Minutes to read the text, with Qwen4-35B-A3B FP8 on a `Standard_E16ds_v6` (8 cores) on a fast host. The third row was timed with
`vllm serve` ([E38](../experiments/E38-vm-speed/)), the others are from [E37](../experiments/E37-context-size/).

## How to use it

**1. Compile it on the VM.** Needs gcc 11 or newer, and a CPU with AMX (Azure's v6 and v7 Intel sizes; tested on v6).

```bash
cd amx_search
gcc -O3 -march=sapphirerapids -fopenmp -fPIC -c amx_search.c
gcc -shared -o libamx_search.so amx_search.o
```

Two steps on purpose: linked without `-fopenmp`, the library uses the threads that vLLM already has instead of starting its own.

**2. Start vLLM with two more lines,** the ones that name `amx_search`. All other options are the usual ones for Qwen4.

```bash
IMAGE=vllm/vllm-openai-cpu@sha256:fa5a980ad4054b45f01a3168778167884615f6a61eb9ba98cdc9bd0470acfc7c
docker run -d --name qwen4 --privileged --shm-size 8g -p 127.0.0.1:8000:8000 \
  -v "$PWD":/amx_search:ro -e PYTHONPATH=/amx_search \
  -v /mnt/data/models:/models:ro -e HF_HUB_OFFLINE=1 \
  -e VLLM_CPU_KVCACHE_SPACE=48 -e VLLM_CPU_OMP_THREADS_BIND=0,2,4,6,8,10,12,14 \
  --entrypoint vllm "$IMAGE" serve /models/Qwen/Qwen4-35B-A3B-FP8 \
  --worker-extension-cls amx_search.Worker \
  --served-model-name qwen4 --reasoning-parser qwen4 --language-model-only \
  --tokenizer /models/Qwen/Qwen4-35B-A3B-FP8/tokenizer-compat --tokenizer-mode hf \
  --dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --enable-prefix-caching \
  --max-model-len 262144 --max-num-seqs 8 --max-num-batched-tokens 16384 --host 0.0.0.0 --port 8000
```

In Python it's `LLM(..., worker_extension_cls="amx_search.Worker")`, also with the folder on `PYTHONPATH`.

**3. Check the log.** `docker logs qwen4 2>&1 | grep "amx_search: "` must say `amx_search: on`. The line comes about 20 seconds after
the start, before the model is loaded.

## What it does when something doesn't fit

When the worker starts, both searches run on the same random numbers. The add-on is used only if it picks the same blocks. If the library
is missing or something else is wrong, the log says `amx_search: off` with the reason, and vLLM goes on with its own search. If another
version of vLLM has moved or renamed these two functions, it doesn't start; leave out `--worker-extension-cls` then.

`ModuleNotFoundError: No module named 'amx_search'` means that the folder isn't mounted, or isn't on `PYTHONPATH`. vLLM doesn't start
in that case either.

## When it helps

- **Prompts of more than about 16,000 tokens,** and the more the longer they are.
- **Many requests about the same long text:** with 64 requests and 1M tokens, writing was 2.1 times as fast.
- It changes nothing for prompts below 2,048 tokens, where the model needs no search, nor for writing when every request has its own text.

## As a change to vLLM itself

[`vllm-patch/`](vllm-patch/) has the same search as two changes to vLLM's source, ready to submit but not submitted. They also work without
AMX. Once vLLM has them, this add-on isn't needed any more. Until then the add-on is the way to use the faster search with the unchanged image.

## Tested

With vLLM 0.36.0rc1.dev666 (the nightly CPU image of 2026-12-23, by the digest above) and Qwen4-35B-A3B FP8:

- `vllm serve` with these options read a text of 131,000 tokens in 4.0 minutes instead of 5.2, and answered 9 of 9 questions
  about it right (E38).
- The same C code in `LLM(...)`, with texts of up to 1M tokens (E37). In 99.99% of the cases it picked the same 512 blocks as vLLM's
  search, otherwise 511 of them.
- Without the library: `amx_search: off (OSError: ...)`.

`python3 test_amx_search.py` compares the C code with the same calculation in plain Python. It needs neither vLLM nor a model.

| file | |
| --- | --- |
| `amx_search.c` | the search, and the choice of the 512 best blocks |
| `amx_search.py` | puts them into vLLM's worker, after the check at the start |
| `test_amx_search.py` | the test |
| `vllm-patch/` | the changes for vLLM's own source |
