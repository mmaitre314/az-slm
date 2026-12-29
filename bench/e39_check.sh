#!/bin/bash
# E39: build the patches (each alone and both), run vLLM's tests on every build, and time the kernels.   deploy.py run VM bench/e39_check.sh --background check
set -uo pipefail
R=/mnt/data/results; B=/opt/azslm/bench; P=/mnt/data/patch
exec > >(tee -a $R/e39-check.log) 2>&1
echo "$(date -u +%T) start"
cd /mnt/data/vllm && git checkout -q -- . && bash $B/e39_tests.sh base          # main as it is
cp $R/tests-base.log $R/tests-main.log
for arm in "topk 2-topk" "search 1-search" "both 1-search 2-topk"; do
  set -- $arm; name=$1; shift
  bash $B/e39_build.sh $name $(printf "$P/%s.patch " "$@") && bash $B/e39_tests.sh $name
done
bash $B/e39_tests.sh base   # the new tests with the old kernels: they have to pass, too
echo "$(date -u +%T) timing"
bash $B/e39_kernels.sh 3 base search topk both > $R/kernels-amx.jsonl 2> $R/kernels-amx.err
for n in search topk both; do /mnt/data/vllm/.venv/bin/python $B/e39_same.py /mnt/data/kept-base.pt /mnt/data/kept-$n.pt > $R/same-$n.jsonl; done
echo "$(date -u +%T) timing without AMX"
ISA=AVX512_CORE_BF16 bash $B/e39_kernels.sh 2 base search both > $R/kernels-avx512.jsonl 2> $R/kernels-avx512.err
/mnt/data/vllm/.venv/bin/python $B/e39_same.py /mnt/data/kept-base.pt /mnt/data/kept-both.pt > $R/same-avx512.jsonl
SCRIPT=e39_worst.py bash $B/e39_kernels.sh 2 base topk > $R/worst.jsonl 2> $R/worst.err
echo "$(date -u +%T) end"
