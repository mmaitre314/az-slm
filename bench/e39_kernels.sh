#!/bin/bash
# E39: time the search in several builds, in turn.   e39_kernels.sh ROUNDS NAME...   (NAME.so in /mnt/data/lib; ISA=AVX512_CORE_BF16 to go without AMX;
# SCRIPT=e39_worst.py for the worst case of the choice)
set -uo pipefail
rounds=$1; shift
cd /mnt/data
source vllm/.venv/bin/activate
cores=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -u | cut -d, -f1 | paste -sd,)  # one CPU of each core, as vLLM does
export OMP_NUM_THREADS=$(echo "$cores" | tr , '\n' | wc -l) KMP_AFFINITY=granularity=fine,compact
export LD_PRELOAD=/mnt/data/vllm/.venv/lib/libiomp5.so:/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
[ -n "${ISA:-}" ] && export ONEDNN_MAX_CPU_ISA=$ISA
for r in $(seq 1 $rounds); do
  for name in "$@"; do
    taskset -c "$cores" python /opt/azslm/bench/${SCRIPT:-e39_kernels.py} /mnt/data/lib/$name.so /mnt/data/kept-$name.pt ${REPEATS:-5} | sed "s/^{/{\"build\": \"$name\", \"isa\": \"${ISA:-amx}\", \"round\": $r, /"
  done
done
