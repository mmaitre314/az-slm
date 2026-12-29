#!/bin/bash
# E39: how fast is a long text read at its start, in the middle and at 1M tokens? With different builds of the kernels, on vLLM built by e39_setup.sh.
#   deploy.py run VM bench/e39_depth.sh --background depth -e ARMS="base both"        (25 minutes)
# E37's harness: one step of 8,000 prompt tokens after 0 to 1,032,000 earlier ones, which are random numbers in the cache. It measures every depth
# twice; here both times with the build's own kernels, because E37's library isn't there.
set -uo pipefail
R=/mnt/data/results; M=/mnt/data/models/Qwen/Qwen4-35B-A3B-FP8; D=/mnt/data/datasets/wikitext
export HOME=/root HF_HOME=/mnt/data/hf VLLM_TARGET_DEVICE=cpu VLLM_NO_USAGE_STATS=1 VLLM_CPU_KVCACHE_SPACE=${KV:-40} VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 E37_LIB=/none
export VLLM_CPU_OMP_THREADS_BIND=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -u | cut -d, -f1 | paste -sd,)  # one CPU of each core
log() { echo "$(date -u +%T) $*" | tee -a $R/e39-depth.log; }
[ -d $D ] || /opt/azslm/venv/bin/hf download Salesforce/wikitext --repo-type dataset --revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --include 'wikitext-103-raw-v1/train-00000-*' --local-dir $D > $R/hf-text.log 2>&1
cd /mnt/data/vllm && source .venv/bin/activate
for arm in ${ARMS:-base both}; do
  cp /mnt/data/lib/$arm.so vllm/_C.abi3.so
  mkdir -p $R/depth-$arm /mnt/data/profiles-$arm; rm -f $R/depth-$arm/*
  log "$arm: start, _C $(sha256sum vllm/_C.abi3.so | cut -c1-12)"
  PYTHONPATH=/opt/azslm/bench LD_PRELOAD=$PWD/.venv/lib/libiomp5.so:/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 timeout 2400 python /opt/azslm/bench/e37_context.py $M \
    --steps read --window 1048576 --seqs 64 --state bfloat16 --out $R/depth-$arm --profiles /mnt/data/profiles-$arm > $R/depth-$arm.log 2>&1
  log "$arm: rc=$?, $(grep -c '"kind":"read"' $R/depth-$arm/e37-speed.jsonl) measurements"
done
log end
