#!/bin/bash
# E39: vLLM's CPU backend from source at a fixed commit, for testing a change to its C++ kernels. About 15 minutes on an E16ds_v6.
#   deploy.py run VM bench/e39_setup.sh --background setup [-e COMMIT=...]
# Afterwards: /mnt/data/vllm (source, editable install in .venv), /mnt/data/build (CMake), /mnt/data/lib/base.so (kernels without the change)
set -uo pipefail
COMMIT=${COMMIT:-32a5b8bc8b30fc18d3874560309a08ce29b8eaa0}  # main of 2026-12-28
REPO=Qwen/Qwen4-35B-A3B-FP8
REV=96ea0a8503cae69ab63ba4710bce595e50d2998e
W=/mnt/data
R=$W/results
while [ ! -f /var/lib/azslm/setup-done ]; do sleep 3; done
mkdir -p $R $W/lib $W/models
log() { echo "$(date -u +%T) $*" | tee -a $R/e39-setup.log; }
step() { local name=$1; shift; "$@" > $R/$name.log 2>&1 && log "$name done" || { log "$name FAILED: $(tail -n 3 $R/$name.log | cut -c1-300 | tr '\n' ' ')"; exit 1; }; }
export HOME=/root UV_CACHE_DIR=$W/uv UV_PYTHON_INSTALL_DIR=$W/python CCACHE_DIR=$W/ccache PATH=/root/.local/bin:$PATH DEBIAN_FRONTEND=noninteractive

log start
step apt bash -c 'apt-get install -y -q libnuma-dev ccache ninja-build libtcmalloc-minimal4 g++'
[ -x /root/.local/bin/uv ] || step uv bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
(HF_XET_HIGH_PERFORMANCE=1 /opt/azslm/venv/bin/hf download $REPO --revision $REV --exclude '*.py' --local-dir $W/models/$REPO > $R/hf.log 2>&1 && log "model done" || log "model FAILED") &

if [ ! -d $W/vllm/.git ]; then
  git init -q $W/vllm && cd $W/vllm && git remote add origin https://github.com/vllm-project/vllm
  step fetch git fetch -q --depth=200 origin $COMMIT
  git checkout -q -B main $COMMIT
fi
cd $W/vllm
[ -d .venv ] || step venv uv venv --python 3.14 --seed
source .venv/bin/activate
step build-deps uv pip install -r requirements/build/cpu.txt --torch-backend cpu --index-strategy unsafe-best-match
step deps uv pip install -r requirements/cpu.txt --torch-backend cpu --index-strategy unsafe-best-match
# the packages of vLLM's tests, the way docker/Dockerfile.cpu installs them: join the lines with hashes, and don't replace the CPU build of triton
awk '/\\$/ {sub(/\\$/, ""); printf "%s", $0; next} {print}' requirements/test/cpu.txt | sed '/^triton==/d' > $W/test-cpu.txt
CFLAGS=-std=gnu17 step test-deps uv pip install -r $W/test-cpu.txt --torch-backend cpu
step more-deps uv pip install pre-commit "lm-eval[api]" datasets
VLLM_USE_PRECOMPILED=1 step editable uv pip install -e . --torch-backend cpu --no-build-isolation --index-strategy unsafe-best-match

# the build type of vLLM's releases (setup.py); with Release, main's search is 1.8 times as slow
step configure cmake -G Ninja -S . -B $W/build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVLLM_TARGET_DEVICE=cpu -DVLLM_PYTHON_EXECUTABLE=$W/vllm/.venv/bin/python \
  -DCMAKE_INSTALL_PREFIX=$W/vllm -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache
step build cmake --build $W/build --target _C -j 16
cp "$(find $W/build -maxdepth 1 -name '_C*.so' | head -1)" $W/lib/base.so && log "base.so $(sha256sum $W/lib/base.so | cut -c1-12)"
wait
log "setup finished: $(python --version), $(g++ --version | head -1)"
