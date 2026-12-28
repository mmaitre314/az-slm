#!/bin/bash
# E36 chain: how do Qwen4's tokens per second depend on the batch size, for prefill and for decode? No agent in the loop.
#   deploy.py push VM bench; deploy.py run VM bench/e36_chain.sh --background e36     (E16ds_v6, about 50 minutes)
#
# Env: STEPS, default all, in this order:
#   hw       the VM itself: memory bandwidth, AMX arithmetic, and both together (e36_hw.c); then vLLM's own matrix
#            multiplication for more and more rows (e36_matmul.py)
#   decode   e36_batch.py "jobs ladder": whole jobs at 1, 64, 128, 256 and as many requests as fit, then decode alone at 256 to 1
#   prefill  e36_batch.py "prefill": 16 to 131,072 prompt tokens computed in one step
#   Not in the default:
#   state16  "top ladder" with each request's state in 16 instead of 32 bits, so that nearly twice as many requests fit
#   state     vLLM's update of that state timed alone, in the cache and from memory
#   quality16 E35's GSM8K and MMLU questions with the 16-bit state (needs triage/ in /opt/azslm/triage)
#   e40-fp8, e40-int8  prefill, the largest whole job and decode with FP8 and with INT8 experts, both with the 16-bit state (E40)
#   KV_DECODE, KV_PREFILL (GiB of cache; 54 leaves about 7 GiB of a 128 GiB VM free)
set -uo pipefail
STEPS=${STEPS:-"hw decode prefill"}
KV_DECODE=${KV_DECODE:-54}
KV_PREFILL=${KV_PREFILL:-40}
IMAGE=vllm/vllm-openai-cpu@sha256:fa5a980ad4054b45f01a3168778167884615f6a61eb9ba98cdc9bd0470acfc7c
REPO=Qwen/Qwen4-35B-A3B-FP8
REV=96ea0a8503cae69ab63ba4710bce595e50d2998e
B=/opt/azslm/bench
R=/mnt/data/results
M=/mnt/data/models/$REPO
D=/mnt/data/datasets
P=/mnt/data/profiles
HF=/opt/azslm/venv/bin/hf
LOG=$R/chain.log
CORES=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -u | cut -d, -f1 | paste -sd,)  # one CPU of each core
OTHERS=$(lscpu -p=CPU | grep -v '^#' | grep -vxF "$(tr ',' '\n' <<< "$CORES")" | paste -sd,)  # their hyperthreads
mkdir -p $R $D $P /mnt/data/vllm-cache
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
save() { bash $B/save_results.sh chain.log mem.jsonl vllm-image.txt model-revisions.txt vm-info.txt 'e36-*' 'e35-*' >/dev/null 2>&1; }
want() { [[ " $STEPS " == *" $1 "* ]]; }
container() { docker run --rm --name e36 --privileged --network none --shm-size 8g -v /mnt/data:/mnt/data -v $B:/bench:ro -v /mnt/data/vllm-cache:/root/.cache/vllm "$@"; }

while [ ! -f /var/lib/azslm/setup-done ]; do sleep 3; done
{ echo "vmSize $(curl -s --max-time 5 -H Metadata:true 'http://169.254.169.254/metadata/instance/compute/vmSize?api-version=2021-02-01&format=text')"
  lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|NUMA node\(s\)|L1d|L2|L3"; free -g | head -2; echo "cores $CORES, hyperthreads $OTHERS"; } > $R/vm-info.txt 2>&1

if [ ! -f /mnt/data/e36-ready ]; then
  log "setup start"
  IMAGE=$IMAGE REPOS=" " bash $B/vllm_setup.sh > $R/e36-setup.log 2>&1 & image_job=$!
  HF_XET_HIGH_PERFORMANCE=1 $HF download $REPO --revision $REV --exclude '*.py' --local-dir $M > $R/hf.log 2>&1 & model_job=$!
  $HF download openai/gsm8k --repo-type dataset --include 'main/test-*.parquet' --local-dir $D/gsm8k > $R/hf-data.log 2>&1 & data_job=$!
  $HF download cais/mmlu --repo-type dataset --include 'all/test-*.parquet' --local-dir $D/mmlu > $R/hf-mmlu.log 2>&1 & mmlu_job=$!  # the converter wants both
  for j in $image_job $model_job $data_job $mmlu_job; do wait $j || { log "setup FAILED: $(tail -qn 1 $R/e36-setup.log $R/hf*.log | cut -c1-200)"; save; exit 1; }; done
  container --entrypoint python3 $IMAGE /bench/e16_convert.py $D >> $R/e36-setup.log 2>&1
  [ -s $D/gsm8k_test.jsonl ] || { log "no text for the prompts"; save; exit 1; }
  echo "$REPO $REV" > $R/model-revisions.txt
  touch /mnt/data/e36-ready
  log "setup done: $(du -sh $M | cut -f1), Python files in the checkpoint: $(find $M -name '*.py' | wc -l)"
fi
save

if want hw; then
  log "hw start"
  gcc -O3 -march=native -fopenmp -o /mnt/data/e36_hw $B/e36_hw.c || log "hw: compiling FAILED"
  /mnt/data/e36_hw 4 "$CORES" > $R/e36-hw-cores.jsonl 2>> $R/e36-hw.log
  /mnt/data/e36_hw 4 "$CORES,$OTHERS" > $R/e36-hw-all.jsonl 2>> $R/e36-hw.log
  container --cpuset-cpus "$CORES" -e OMP_NUM_THREADS=$(tr ',' '\n' <<< "$CORES" | wc -l) --entrypoint python3 $IMAGE /bench/e36_matmul.py > $R/e36-matmul.jsonl 2>> $R/e36-hw.log
  log "hw done: $(cat $R/e36-hw-cores.jsonl $R/e36-hw-all.jsonl $R/e36-matmul.jsonl | wc -l) measurements"
  save
fi

if want state; then
  log "state start"
  container --cpuset-cpus "$CORES" -e OMP_NUM_THREADS=$(tr ',' '\n' <<< "$CORES" | wc -l) --entrypoint python3 $IMAGE /bench/e36_state.py > $R/e36-state.jsonl 2>> $R/e36-hw.log
  log "state done: $(wc -l < $R/e36-state.jsonl) measurements"
  save
fi

arm() {  # NAME, GiB of cache, minutes, command inside the container
  local name=$1 kv=$2 minutes=$3 rc
  shift 3
  log "ARM $name start"
  docker rm -f e36 >/dev/null 2>&1
  { echo "== $name $(date -u +%T)"; top -bn1 -o %CPU | sed -n 1,10p; } >> $R/e36-top.txt
  ( lo=999999999; hi=0; n=0
    while sleep 2; do
      read -r m a < <(awk '/^MemAvailable/ {m=$2} /^AnonPages/ {a=$2} END {print m, a}' /proc/meminfo)
      [ "$m" -lt $lo ] && lo=$m; [ "$a" -gt $hi ] && hi=$a
      echo "{\"arm\": \"$name\", \"cache_gib\": $kv, \"min_available_gib\": $((lo/1048576)), \"max_anon_gib\": $((hi/1048576))}" > /tmp/mem-last.json
      n=$((n + 1)); [ $((n % 60)) = 0 ] && save
    done ) & local watch=$!
  timeout -k 30 $((minutes*60)) docker run --rm --name e36 --privileged --network none --shm-size 8g -v /mnt/data:/mnt/data -v $B:/bench:ro \
    -v /mnt/data/vllm-cache:/root/.cache/vllm -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_HOST_IP=127.0.0.1 \
    -e VLLM_CPU_KVCACHE_SPACE=$kv -e VLLM_CPU_OMP_THREADS_BIND="$CORES" \
    --entrypoint python3 $IMAGE "$@" 2>&1 | tr '\r' '\n' > "$R/e36-$name.log"
  rc=${PIPESTATUS[0]}
  kill $watch 2>/dev/null; wait $watch 2>/dev/null; cat /tmp/mem-last.json >> $R/mem.jsonl
  docker rm -f e36 >/dev/null 2>&1
  for f in $P/*.txt; do [ -f "$f" ] && cp "$f" "$R/e36-profile-$(basename "$f" | sed 's/_.*//').txt"; done
  log "ARM $name rc=$rc $(cat /tmp/mem-last.json)"
  grep -E '^SUMMARY|^ALL STEPS|STEPS? .*FAILED|KV cache size' "$R/e36-$name.log" | cut -c1-330 | sed 's/^/  /' >> "$LOG"
  [ "$rc" -ne 0 ] && grep -iE "error|exception|killed|not support" "$R/e36-$name.log" | tail -n 8 | cut -c1-300 | sed 's/^/  ! /' >> "$LOG"
  save
}
want decode && arm decode $KV_DECODE 60 /bench/e36_batch.py $M --steps "jobs ladder" --budget 16384 --seqs 512
want prefill && arm prefill $KV_PREFILL 40 /bench/e36_batch.py $M --steps prefill --budget 131072 --seqs 272
want state16 && arm state16 $KV_DECODE 60 /bench/e36_batch.py $M --steps "top ladder" --budget 16384 --seqs 1024 --state bfloat16 --tag state16
for v in fp8 int8; do
  want e40-$v || continue
  engine="{}"; [ $v = int8 ] && engine='{"quantization_config": {"moe": "int8_per_channel_weight_only"}}'
  /opt/azslm/venv/bin/python $B/e38_host.py "before $v" 2>/dev/null | jq -c "del(.host)" >> $R/e40-host.jsonl
  arm e40-$v $KV_DECODE 60 /bench/e36_batch.py $M --steps "prefill top ladder" --budget 16384 --seqs 1024 --state bfloat16 --tag $v --engine "$engine"
  /opt/azslm/venv/bin/python $B/e38_host.py "after $v" 2>/dev/null | jq -c "del(.host)" >> $R/e40-host.jsonl
done
if want quality16; then
  cp /opt/azslm/triage/model.py $B/triage_model.py
  arm quality16 32 60 /bench/e35_arm.py $M --tag state16 --steps "sanity gsm8k low" --engine '{"mamba_ssm_cache_dtype": "bfloat16"}'
fi

( cd $R && tar -cf - $(ls chain.log mem.jsonl vllm-image.txt model-revisions.txt vm-info.txt e36-*.jsonl e36-*.txt e35-items-*.jsonl e35-sum-*.jsonl 2>/dev/null) | xz -9e ) > /var/lib/azslm/bundle.tar.xz
log "chain done; $(stat -c 'bundle %s bytes' /var/lib/azslm/bundle.tar.xz)"
save
