#!/bin/bash
# E37 chain: what does a long context cost Qwen4 on this CPU, and does the model still find things in it? No agent in the loop.
#   deploy.py push VM bench /opt/azslm/bench
#   deploy.py run VM bench/e37_chain.sh --background e37 -e STEPS="scan long wide"      (E16ds_v6, about 45 minutes)
#   deploy.py run VM2 bench/e37_chain.sh --background e37 -e STEPS=text                 (E16ds_v6, about 100 minutes)
#
# Env: STEPS, in this order:
#   scan   the search of the index alone, vLLM's way and with AMX (e37_scan.c); the VM's memory and AMX speed (e36_hw.c)
#   long   e37_context.py "read write": random contexts, up to 1M tokens each, up to 64 requests, up to a full cache
#   wide   e37_context.py "write": 64 to 608 requests with up to 17,900 tokens each
#   text   e37_context.py "text": a real text of 1M tokens and 500 questions about it
#   prompts  e37_context.py "write prompts": 1 to 32 requests with short contexts, for comparison; then several real prompts at once (15 minutes)
#   control  e37_context.py "control": 64 requests write, real against random contexts (15 minutes)
#   writes   e37_context.py "write" with the cases of `long`, without its reading part (7 minutes)
#   KV, KV_TEXT (GiB of cache; 54 leaves about 6 GiB of a 128 GiB VM free)
set -uo pipefail
STEPS=${STEPS:-"scan long wide"}
KV=${KV:-54}
KV_TEXT=${KV_TEXT:-40}
IMAGE=vllm/vllm-openai-cpu@sha256:fa5a980ad4054b45f01a3168778167884615f6a61eb9ba98cdc9bd0470acfc7c
REPO=Qwen/Qwen4-35B-A3B-FP8
REV=96ea0a8503cae69ab63ba4710bce595e50d2998e
TEXT_REV=b08601e04326c79dfdd32d625aee71d232d685c3
B=/opt/azslm/bench
R=/mnt/data/results
M=/mnt/data/models/$REPO
D=/mnt/data/datasets
P=/mnt/data/profiles
HF=/opt/azslm/venv/bin/hf
LOG=$R/chain.log
CORES=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -u | cut -d, -f1 | paste -sd,)  # one CPU of each core
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
save() { bash $B/save_results.sh chain.log mem.jsonl vllm-image.txt model-revisions.txt vm-info.txt 'e37-*' >/dev/null 2>&1; }
want() { [[ " $STEPS " == *" $1 "* ]]; }

while [ ! -f /var/lib/azslm/setup-done ]; do sleep 3; done
mkdir -p $R $D $P /mnt/data/vllm-cache  # not earlier: the disk is mounted during the setup
{ echo "vmSize $(curl -s --max-time 5 -H Metadata:true 'http://169.254.169.254/metadata/instance/compute/vmSize?api-version=2021-02-01&format=text')"
  lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|NUMA node\(s\)|L1d|L2|L3"; free -g | head -2; echo "cores $CORES"; } > $R/vm-info.txt 2>&1

# The library leaves its OpenMP functions open, so that inside vLLM it uses vLLM's own threads
gcc -O3 -march=native -fopenmp -fPIC -DLIBRARY -c -o /mnt/data/e37_scan.o $B/e37_scan.c && gcc -shared -o /mnt/data/e37_scan.so /mnt/data/e37_scan.o || log "compiling the library FAILED"

if [ ! -f /mnt/data/e37-ready ]; then
  log "setup start"
  IMAGE=$IMAGE REPOS=" " bash $B/vllm_setup.sh > $R/e37-setup.log 2>&1 & image_job=$!
  HF_XET_HIGH_PERFORMANCE=1 $HF download $REPO --revision $REV --exclude '*.py' --local-dir $M > $R/hf.log 2>&1 & model_job=$!
  $HF download Salesforce/wikitext --repo-type dataset --revision $TEXT_REV --include 'wikitext-103-raw-v1/train-00000-*' --local-dir $D/wikitext > $R/hf-text.log 2>&1 & text_job=$!
  for j in $image_job $model_job $text_job; do wait $j || { log "setup FAILED: $(tail -qn 1 $R/e37-setup.log $R/hf*.log | cut -c1-200)"; save; exit 1; }; done
  echo "$REPO $REV" > $R/model-revisions.txt
  touch /mnt/data/e37-ready
  log "setup done: $(du -sh $M | cut -f1), Python files in the checkpoint: $(find $M -name '*.py' | wc -l)"
fi
save

if want scan; then
  log "scan start"
  gcc -O3 -march=native -fopenmp -o /mnt/data/e37_scan $B/e37_scan.c -lm && /mnt/data/e37_scan "$CORES" > $R/e37-scan.jsonl 2> $R/e37-scan.log
  gcc -O3 -march=native -fopenmp -o /mnt/data/e36_hw $B/e36_hw.c && /mnt/data/e36_hw 4 "$CORES" > $R/e37-hw.jsonl 2>> $R/e37-scan.log
  log "scan done: $(cat $R/e37-scan.jsonl $R/e37-hw.jsonl | wc -l) measurements"
  save
fi

run() { docker run --rm --name e37 --privileged --network none --shm-size 8g -v /mnt/data:/mnt/data -v $B:/bench:ro -v /mnt/data/vllm-cache:/root/.cache/vllm \
    -e PYTHONPATH=/bench -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_HOST_IP=127.0.0.1 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 "$@"; }
if run --cpuset-cpus "$CORES" --entrypoint python3 $IMAGE /bench/e37_worker.py > $R/e37-selftest.log 2>&1; then log "selftest ok"; else log "selftest FAILED"; fi
grep SELFTEST $R/e37-selftest.log | cut -c1-300 | sed 's/^/  /' >> "$LOG"

arm() {  # NAME, GiB of cache, minutes, command inside the container
  local name=$1 kv=$2 minutes=$3 rc
  shift 3
  log "ARM $name start"
  docker rm -f e37 >/dev/null 2>&1
  { echo "== $name $(date -u +%T)"; top -bn1 -o %CPU | sed -n 1,10p; } >> $R/e37-top.txt
  ( lo=999999999; hi=0; n=0
    while sleep 2; do
      [ $((n % 10)) = 0 ] && awk -F: -v a="$name" -v c=",$CORES," '/^processor/ {p=$2+0} /MHz/ && index(c, "," p ",") {s+=$2; k++} END {printf "{\"arm\": \"%s\", \"mhz\": %.0f}\n", a, s/k}' /proc/cpuinfo >> $R/e37-clock.jsonl
      read -r m a < <(awk '/^MemAvailable/ {m=$2} /^AnonPages/ {a=$2} END {print m, a}' /proc/meminfo)
      [ "$m" -lt $lo ] && lo=$m; [ "$a" -gt $hi ] && hi=$a
      echo "{\"arm\": \"$name\", \"cache_gib\": $kv, \"min_available_gib\": $((lo/1048576)), \"max_anon_gib\": $((hi/1048576))}" > /tmp/mem-last.json
      n=$((n + 1)); [ $((n % 60)) = 0 ] && save
    done ) & local watch=$!
  timeout -k 30 $((minutes*60)) bash -c "$(declare -f run); B=$B; run -e VLLM_CPU_KVCACHE_SPACE=$kv -e VLLM_CPU_OMP_THREADS_BIND='$CORES' --entrypoint python3 $IMAGE $*" 2>&1 | tr '\r' '\n' > "$R/e37-$name.log"
  rc=${PIPESTATUS[0]}
  kill $watch 2>/dev/null; wait $watch 2>/dev/null; cat /tmp/mem-last.json >> $R/mem.jsonl
  docker rm -f e37 >/dev/null 2>&1
  for f in $P/*.txt; do [ -f "$f" ] && cp "$f" "$R/e37-profile-$(basename "$f" | sed 's/_.*//').txt"; done
  log "ARM $name rc=$rc $(cat /tmp/mem-last.json)"
  grep -E '^SUMMARY|^ALL STEPS|STEPS? .*FAILED|^write .*(FAILED|no full)|KV cache size|Maximum concurrency' "$R/e37-$name.log" | cut -c1-600 | sed 's/^/  /' >> "$LOG"
  [ "$rc" -ne 0 ] && grep -iE "error|exception|killed|not support" "$R/e37-$name.log" | tail -n 8 | cut -c1-300 | sed 's/^/  ! /' >> "$LOG"
  save
}
want long && arm long $KV 60 /bench/e37_context.py $M --steps "'read write'" --cases long --window 1048576 --seqs 64 --state bfloat16
want wide && arm wide $KV 25 /bench/e37_context.py $M --steps write --cases wide --window 17920 --seqs 640 --state bfloat16
want prompts && arm prompts $KV 30 /bench/e37_context.py $M --steps "'write prompts'" --cases short --window 65536 --seqs 64 --state bfloat16
want control && arm control $KV 30 /bench/e37_context.py $M --steps control --window 65536 --seqs 64 --state bfloat16
want writes && arm writes $KV 25 /bench/e37_context.py $M --steps write --cases long --window 1048576 --seqs 64 --state bfloat16
want text && arm text $KV_TEXT 130 /bench/e37_context.py $M --steps text --window 1048576 --seqs 64

( cd $R && tar -cf - $(ls chain.log mem.jsonl vllm-image.txt model-revisions.txt vm-info.txt e37-*.jsonl e37-*.txt e37-selftest.log 2>/dev/null) | xz -9e ) > /var/lib/azslm/bundle.tar.xz
log "chain done; $(stat -c 'bundle %s bytes' /var/lib/azslm/bundle.tar.xz)"
save
