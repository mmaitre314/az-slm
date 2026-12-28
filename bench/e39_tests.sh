#!/bin/bash
# E39: vLLM's own tests of the kernels that the patches change, with one of the builds.   e39_tests.sh NAME [pytest arguments]
set -uo pipefail
name=$1; shift
export HOME=/root VLLM_TARGET_DEVICE=cpu VLLM_CPU_KVCACHE_SPACE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
cd /mnt/data/vllm && source .venv/bin/activate
cp /mnt/data/lib/$name.so vllm/_C.abi3.so
files="tests/kernels/test_qwen4_exp_cpu_kernels.py tests/kernels/test_deepseek_v4_cpu_kernels.py"
[ $# -eq 0 ] && set -- $files
LD_PRELOAD=$PWD/.venv/lib/libiomp5.so:/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 timeout ${LIMIT:-600} python -m pytest -q --durations=5 -p no:cacheprovider "$@" > /mnt/data/results/tests-$name.log 2>&1
echo "$name (_C $(sha256sum vllm/_C.abi3.so | cut -c1-12), tree $(git diff --stat | tail -1)): $(grep -E '(passed|failed|error).* in [0-9.]+s' /mnt/data/results/tests-$name.log | tail -n 1)"
grep -E "^(FAILED|ERROR)" /mnt/data/results/tests-$name.log | cut -c1-250 | head
