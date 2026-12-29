#!/bin/bash
# Operators alone: vLLM's kernels against the variants, in turn in one process. About 8 minutes on 2 cores, 5 GB of memory.
#   run_ops.sh PATH/TO/_C.abi3.so OUTPUT_FOLDER      (the library built with patch/vllm-cpu-lab.patch)
# Inside vLLM's CPU image the memory allocator and OpenMP library are already set (LD_PRELOAD). Outside, set them the same way: they change the results.
mkdir -p "$2"; LIB=$(realpath "$1"); O=$(realpath "$2"); P=${PYTHON:-python3}; cd "$(dirname "$0")"
export THREADS=${THREADS:-$(lscpu -p=CORE | grep -v "^#" | sort -u | wc -l)}; T=$THREADS  # one per core
$P state_op.py $LIB > $O/state.txt
AB=";VLLM_LAB_MOE=1;VLLM_LAB_MOE=3,VLLM_LAB_RUN=8;VLLM_LAB_MOE=3,VLLM_LAB_RUN=16" BUDGET=30 $P ops.py $LIB moe 64,256,608,4096,16384 $T > $O/experts-fp8.txt
AB=";VLLM_LAB_HC=64" BUDGET=25 $P ops.py $LIB hc 64,256,608,4096,16384 $T > $O/hyper-connections.txt
$P formats.py $LIB 64,256,608,4096,16384 > $O/formats-vllm.txt
VLLM_LAB_MOE=3 VLLM_LAB_RUN=16 $P formats.py $LIB 64,256,608,4096,16384 > $O/formats-variant.txt
$P int8_ab.py $LIB > $O/experts-int8.txt
$P format_error.py $LIB > $O/rounding.txt
