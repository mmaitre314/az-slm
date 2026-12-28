#!/bin/bash
# E39: the unpatched kernels with the build type of vLLM's official builds (setup.py: RelWithDebInfo). Later e39_build.sh calls build there, too.
set -euo pipefail
export HOME=/root CCACHE_DIR=/mnt/data/ccache PATH=/root/.local/bin:$PATH FETCHCONTENT_SOURCE_DIR_ONEDNN=/mnt/data/build-o3/_deps/onednn-src
cd /mnt/data/vllm
source .venv/bin/activate
[ -d /mnt/data/build-o3 ] || mv /mnt/data/build /mnt/data/build-o3
git checkout -q -- .
cmake -G Ninja -S . -B /mnt/data/build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVLLM_TARGET_DEVICE=cpu -DVLLM_PYTHON_EXECUTABLE=/mnt/data/vllm/.venv/bin/python \
  -DCMAKE_INSTALL_PREFIX=/mnt/data/vllm -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache > /mnt/data/results/configure-rel.log 2>&1
cmake --build /mnt/data/build --target _C -j 16 > /mnt/data/results/build-rel.log 2>&1
mv /mnt/data/lib/base.so /mnt/data/lib/base-o3.so; mv /mnt/data/lib/new1.so /mnt/data/lib/new1-o3.so
cp "$(find /mnt/data/build -maxdepth 1 -name '_C*.so' | head -1)" /mnt/data/lib/base.so
echo "base.so $(sha256sum /mnt/data/lib/base.so | cut -c1-12), build type $(grep CMAKE_BUILD_TYPE:STRING /mnt/data/build/CMakeCache.txt)"
