# vLLM CPU experiments for Qwen4

Tests and prototype changes behind `3-vllm-code-review.md` and `4-hypotheses.md`. Everything is for vLLM `c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247`, the version of your experiment E36.

| File or folder | Content |
| --- | --- |
| `patch/vllm-cpu-lab.patch` | changes to four C++ files in vLLM. Without the switches below, vLLM behaves as before. |
| `patch/az-slm-e36-batch.patch` | your `bench/e36_batch.py` with `--engine`, `--top` and the step `prefill_profile`, against your commit `d93d6c3` |
| `backlog-rows.md` | the hypotheses as rows for `experiments/RESEARCH.md` |
| `bench/` | the tests |
| `results/` | raw output from the sandbox: 2 cores of an Emerald Rapids Xeon, 7 GB of memory |

## Switches in the vLLM patch

They are environment variables, all off by default.

| Variable | Effect |
| --- | --- |
| `VLLM_LAB_MOE=3` | experts (FP8, MXFP4, INT8): one task per expert, results written past the cache. `1` and `2` are partial versions. |
| `VLLM_LAB_RUN=16` | at most this many blocks of 32 tokens per task (default 16) |
| `VLLM_LAB_HC=64` | hyper-connections: one task per 64 tokens. Slower than the old code below about 200 tokens. |
| `VLLM_LAB_STATE=2048` | state update row by row, loading 2,048 bytes ahead. `1`: row by row only |

With all of them on, vLLM's results stayed the same, bit for bit, in the tests here. The changes haven't seen real weights, other models or other CPUs. They show what's possible and aren't ready to be merged.

## Build

```bash
git clone https://github.com/vllm-project/vllm && cd vllm
git checkout c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247
git apply ../patch/vllm-cpu-lab.patch
docker build -f docker/Dockerfile.cpu --target vllm-openai --tag vllm-cpu-lab .
```

This is vLLM's normal way to build for CPUs. I haven't run it. In the sandbox, I built only the C++ library (`cmake -G Ninja -DVLLM_TARGET_DEVICE=cpu -DVLLM_PYTHON_EXECUTABLE=...`, then `ninja _C`) with GCC 13.

## Run

Inside the image, where the memory allocator and the OpenMP library are already set. Give the container one CPU per core (`--cpuset-cpus`), as your `e36_chain.sh` does:

```bash
bench/run_ops.sh /path/to/vllm/_C.abi3.so results-vm     # single operators
bench/run_engine.sh runs                                 # whole steps with a small model
RUNS=runs OPS=results-vm python3 bench/project.py        # scaled to 40 layers and to E36's job
```

On 2 cores, the first takes 8 minutes and the second 25. `project.py` assumes that the runs used 2 cores (`VLLM_CPU_OMP_THREADS_BIND=0-1`).

| Test | What it does |
| --- | --- |
| `tiny_qwen4.py` | runs vLLM's real code for this model with 1 or 2 layers of the real width and random weights. No download. Good for a first profile of any change. |
| `real_files.py` | writes a small checkpoint with the names and formats of the official one, loads it as BF16, FP8, INT8 or MXFP4 and compares the results |
| `ops.py`, `int8_ab.py`, `state_op.py` | vLLM's operators against the changed ones, in turn in one process |
| `formats.py`, `format_error.py` | speed and rounding error of the experts in different formats |
| `project.py`, `validate.py`, `scale40.py` | every prediction in the documents, and the comparison with E36 |
| `gdn_state.cpp` | four ways to update the state, among them one pass and ReplaySSM |
| `gemm_block.cpp`, `fp8_unpack.cpp` | small tests of AMX and of unpacking FP8 |

Compile the C++ tests with `g++ -O3 -march=sapphirerapids -std=c++20 -fopenmp`. `gemm_block.cpp` also needs PyTorch's headers and `libtorch_cpu`.

The vLLM patch changes files that vLLM adapted from SGLang (Apache 2.0) and stays under the same license.
