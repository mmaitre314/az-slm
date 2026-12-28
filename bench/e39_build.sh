#!/bin/bash
# E39: build vLLM's CPU kernels with patches.   e39_build.sh NAME PATCH...   -> /mnt/data/lib/NAME.so, and the source tree keeps the patches
set -euo pipefail
name=$1; shift
export HOME=/root CCACHE_DIR=/mnt/data/ccache PATH=/root/.local/bin:$PATH
cd /mnt/data/vllm
source .venv/bin/activate
git checkout -q main -- csrc tests && git reset -q && git checkout -q -- .
for p in "$@"; do git apply --whitespace=error "$p"; done
git diff --stat
start=$SECONDS
cmake --build /mnt/data/build --target _C -j 16 > /mnt/data/results/build-$name.log 2>&1 || { grep -E "error|Error" -A6 /mnt/data/results/build-$name.log | head -40; exit 1; }
grep -E "warning" /mnt/data/results/build-$name.log | grep -E "paged_mqa|topk.cpp" | head -5 || true
cp "$(find /mnt/data/build -maxdepth 1 -name '_C*.so' | head -1)" /mnt/data/lib/$name.so
echo "$name.so $(sha256sum /mnt/data/lib/$name.so | cut -c1-12), built in $((SECONDS - start)) s"
