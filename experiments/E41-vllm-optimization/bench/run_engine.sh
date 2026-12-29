#!/bin/bash
# Whole steps in vLLM's engine with a small model of the real width and random weights. Nothing is downloaded. About 25 minutes on 2 cores, 7 GB of memory.
#   run_engine.sh OUTPUT_FOLDER       then: RUNS=OUTPUT_FOLDER python3 project.py
# a: vLLM as it is   b: variants   c: INT8 experts   d: INT8 experts and variants. Without the patch, a and c still work.
mkdir -p "$1"; M=$(realpath "$1"); P=${PYTHON:-python3}; cd "$(dirname "$0")"; export VLLM_ENABLE_V1_MULTIPROCESSING=0
B='{"distributed_executor_backend":"uni","mamba_ssm_cache_dtype":"bfloat16"'; Q=',"quantization_config":{"moe":"int8_per_channel_weight_only"}'
V="VLLM_LAB_MOE=3 VLLM_LAB_RUN=16 VLLM_LAB_HC=64 VLLM_LAB_STATE=2048"
go() { local n=$1 e=$2 x=$3; shift 3; env $x $P tiny_qwen4.py $M/$n "$@" --profile --engine "$e" > $M/$n.log 2>&1; echo "$n: $(grep RESULT $M/$n.log | tr '\n' ' ')" | tee -a $M/engine.txt; }
export VLLM_CPU_KVCACHE_SPACE=1
for r in 1 2 3; do
  go pa$r "$B}" X=1 --layers 2 --experts 64 --prefill 16384 --decode ""; go pb$r "$B}" "$V" --layers 2 --experts 64 --prefill 16384 --decode ""
  go pc$r "$B$Q}" X=1 --layers 2 --experts 64 --prefill 16384 --decode ""; go pd$r "$B$Q}" "$V" --layers 2 --experts 64 --prefill 16384 --decode ""
done
export VLLM_CPU_KVCACHE_SPACE=2
for r in 1 2; do
  go ga$r "$B}" X=1 --layers 1 --prefill 512 --decode 256,608 --budget 4096; go gb$r "$B}" "$V" --layers 1 --prefill 512 --decode 256,608 --budget 4096
  go gc$r "$B$Q}" X=1 --bf16 --layers 1 --prefill 512 --decode 256,608 --budget 4096; go gd$r "$B$Q}" "$V" --bf16 --layers 1 --prefill 512 --decode 256,608 --budget 4096
done
