#!/bin/bash
# E39: build the patches (each alone and both), run vLLM's tests on every build, and time the kernels.   deploy.py run VM bench/e39_check.sh --background check
set -uo pipefail
R=/mnt/data/results; B=/opt/azslm/bench; P=/mnt/data/patch
while systemctl is-active -q azslm-job-rel; do sleep 2; done
exec > >(tee -a $R/e39-check.log) 2>&1
echo "$(date -u +%T) start"
cd /mnt/data/vllm && git checkout -q -- . && bash $B/e39_tests.sh base          # main as it is
for arm in "topk 2-topk" "search 1-search" "both 1-search 2-topk"; do
  set -- $arm; name=$1; shift
  bash $B/e39_build.sh $name $(printf "$P/%s.patch " "$@") && bash $B/e39_tests.sh $name
done
cp $R/tests-base.log $R/tests-main.log
bash $B/e39_tests.sh base   # the new tests with the old kernels: they have to pass, too
echo "$(date -u +%T) timing"
REPEATS=5 bash $B/e39_kernels.sh 3 base search both > $R/kernels-amx.jsonl 2> $R/kernels-amx.err
for n in search both; do /mnt/data/vllm/.venv/bin/python $B/e39_same.py /mnt/data/kept-base.pt /mnt/data/kept-$n.pt > $R/same-$n.jsonl; done
ISA=AVX512_CORE_BF16 REPEATS=5 bash $B/e39_kernels.sh 2 base both > $R/kernels-avx512.jsonl 2> $R/kernels-avx512.err
/mnt/data/vllm/.venv/bin/python $B/e39_same.py /mnt/data/kept-base.pt /mnt/data/kept-both.pt > $R/same-avx512.jsonl
echo "$(date -u +%T) end"
