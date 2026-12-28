#!/bin/bash
# Does amx_search/ work with `vllm serve`? Qwen4 reads a text of about 130,000 tokens without it and with it, and answers nine questions.
#   deploy.py push VM bench /opt/azslm/bench && deploy.py push VM amx_search /opt/azslm/amx_search
#   deploy.py run VM bench/e38_serve.sh --background serve            (E16ds_v6, about 20 minutes)
set -uo pipefail
IMAGE=vllm/vllm-openai-cpu@sha256:fa5a980ad4054b45f01a3168778167884615f6a61eb9ba98cdc9bd0470acfc7c
REPO=Qwen/Qwen4-35B-A3B-FP8
REV=96ea0a8503cae69ab63ba4710bce595e50d2998e
B=/opt/azslm/bench
A=/opt/azslm/amx_search
R=/mnt/data/results
M=/mnt/data/models
CORES=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -u | cut -d, -f1 | paste -sd,)  # one CPU of each core
log() { echo "$(date -u +%T) $*" | tee -a $R/e38-serve.log; }

while [ ! -f /var/lib/azslm/setup-done ]; do sleep 3; done
mkdir -p $R $M /mnt/data/vllm-cache
python3 $B/e38_host.py before-serve >> $R/e38-host.jsonl
log "setup start"
IMAGE=$IMAGE REPOS=" " bash $B/vllm_setup.sh > $R/setup.log 2>&1 & image_job=$!
HF_XET_HIGH_PERFORMANCE=1 /opt/azslm/venv/bin/hf download $REPO --revision $REV --exclude '*.py' --local-dir $M/$REPO > $R/hf.log 2>&1 & model_job=$!
for j in $image_job $model_job; do wait $j || { log "setup FAILED: $(tail -qn 1 $R/setup.log $R/hf.log | cut -c1-200)"; exit 1; }; done
log "setup done"

# What this version of vLLM does with a worker extension
docker run --rm --network none --entrypoint bash $IMAGE -c 'cd $(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))" 2>/dev/null)
  grep -rn "worker_extension\|worker-extension" --include=*.py . | cut -c1-220 | head -40' > $R/e38-vllm-source.txt 2>&1

(cd $A && gcc -O3 -march=sapphirerapids -fopenmp -fPIC -c amx_search.c && gcc -shared -o libamx_search.so amx_search.o) && log "library compiled" || log "compiling FAILED"
start() {  # what has to be the same with and without the add-on
  docker run --name e38 --privileged --shm-size 8g -p 127.0.0.1:8000:8000 -v $M:/models:ro -v $A:/amx_search:ro -v /mnt/data/vllm-cache:/root/.cache/vllm \
    -e PYTHONPATH=/amx_search -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_CPU_KVCACHE_SPACE=48 -e VLLM_CPU_OMP_THREADS_BIND="$CORES" "$@"
}
hook='import amx_search; amx_search.Worker().init_worker_extension()'
log "without a model: $(start --rm --cpuset-cpus "$CORES" --entrypoint python3 $IMAGE -c "$hook" 2>/dev/null | grep amx_search)"
log "library missing: $(start --rm --cpuset-cpus "$CORES" -e AMX_SEARCH_LIB=/nowhere.so --entrypoint python3 $IMAGE -c "$hook" 2>/dev/null | grep amx_search | cut -c1-160)"

for arm in ${ARMS:-off on}; do
  extra=(); [ $arm = on ] && extra=(--worker-extension-cls amx_search.Worker)
  docker rm -f e38 >/dev/null 2>&1
  log "server $arm: start"
  start -d --entrypoint vllm $IMAGE serve /models/$REPO --served-model-name qwen4 --tokenizer /models/$REPO/tokenizer-compat --tokenizer-mode hf \
    --language-model-only --dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --max-model-len 262144 --max-num-seqs 8 --max-num-batched-tokens 16384 \
    --enable-prefix-caching --enable-prompt-tokens-details --reasoning-parser qwen4 --host 0.0.0.0 --port 8000 "${extra[@]}" > /dev/null
  for i in $(seq 1 160); do
    curl -sf -m 5 http://127.0.0.1:8000/health > /dev/null && break
    [ -z "$(docker ps -q -f name=e38)" ] && break
    sleep 3
  done
  if curl -sf -m 5 http://127.0.0.1:8000/health > /dev/null; then
    log "server $arm: ready, $(docker logs e38 2>&1 | grep -o 'amx_search: .*' | head -1)"
    python3 $B/e38_client.py $arm ${RECORDS:-4000} >> $R/e38-serve.jsonl 2>> $R/e38-serve.log
    log "server $arm: done, $(grep -c "\"label\": \"$arm\"" $R/e38-serve.jsonl) answers, $(awk '/^MemAvailable/ {printf "%.0f", $2 / 1048576}' /proc/meminfo) GiB of memory free"
  else
    log "server $arm: FAILED: $(docker logs e38 2>&1 | grep -iE 'error|exception' | tail -n 3 | cut -c1-300)"
  fi
  docker logs e38 > $R/e38-server-$arm.log 2>&1
done
docker rm -f e38 > /dev/null 2>&1
python3 $B/e38_host.py after-serve >> $R/e38-host.jsonl
log "all done"
bash $B/save_results.sh 'e38-*' > /dev/null
