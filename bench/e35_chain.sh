#!/bin/bash
# E35 chain: Qwen4-35B-A3B as released (BF16) against Qwen's FP8 file, and FP8 with more thinking. No agent in the loop.
# One engine per checkpoint runs all steps (e35_arm.py), including the model's part of E34's triage test.
#   vm 1, E20ds_v6 (160 GiB; BF16 needs ~140): deploy.py run VM bench/e35_chain.sh --background e35
#   vm 2, E16ds_v6: the same with -e ARMS=fp8 -e STEPS="sanity high triage" -e EFFORT=high -e KV=32 -e SEQS=96
#   afterwards on vm 1, because one run each couldn't settle the triage results: the same with -e "ARMS=fp8 bf16"
#   -e STEPS="sanity letter2 triage" -e AGAIN=3 -e MAX_MINUTES=30  (35 would have left time for BF16's third run)
# Needs bench/ in /opt/azslm/bench and triage/ in /opt/azslm/triage (deploy.py push).
#
# Env: ARMS (checkpoints, in order), STEPS (see e35_arm.py), EFFORT (thinking in the triage step), KV (GiB of KV cache),
#      SEQS (requests at once), MAX_MINUTES (per checkpoint), AGAIN (after a complete run: read the reports without planted
#      attacks this many times more; the judge's answers are reused), VARIANT and ENGINE (E40: a name and more engine settings as JSON),
#      ARGS (more options for e35_arm.py). No code from the model repositories is run: *.py files are not
#      downloaded and trust_remote_code stays off. The triage step uses published and made-up reports only.
set -uo pipefail
ARMS=${ARMS:-"bf16 fp8"}
STEPS=${STEPS:-"sanity speed letter gsm8k low agree letter2 triage"}
EFFORT=${EFFORT:-low}
KV=${KV:-24}
SEQS=${SEQS:-256}
MAX_MINUTES=${MAX_MINUTES:-110}
AGAIN=${AGAIN:-0}
ENGINE=${ENGINE:-"{}"}
IMAGE=vllm/vllm-openai-cpu@sha256:fa5a980ad4054b45f01a3168778167884615f6a61eb9ba98cdc9bd0470acfc7c
declare -A REPO=([bf16]=Qwen/Qwen4-35B-A3B [fp8]=Qwen/Qwen4-35B-A3B-FP8)
declare -A REV=([bf16]=c93e56b88723044caa5fb44d752795e41f7a0cc8 [fp8]=96ea0a8503cae69ab63ba4710bce595e50d2998e)
B=/opt/azslm/bench
CODE=/opt/azslm/triage
R=/mnt/data/results
M=/mnt/data/models
D=/mnt/data/datasets
T=/mnt/data/triage
Q=$T/queue
HF=/opt/azslm/venv/bin/hf
LOG=$R/chain.log
BIND=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -u | cut -d, -f1 | paste -sd,)
export HF_XET_HIGH_PERFORMANCE=1
mkdir -p $R $M $D /mnt/data/vllm-cache
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
save() { bash $B/save_results.sh chain.log mem.jsonl vllm-image.txt model-revisions.txt vm-info.txt 'e35-*' >/dev/null 2>&1; }
as_triage() { runuser -u triage -- env -C $T PYTHONDONTWRITEBYTECODE=1 "$@"; }
wants_triage() { [[ " $STEPS " == *" triage "* ]]; }

while [ ! -f /var/lib/azslm/setup-done ]; do sleep 3; done
{ echo "vmSize $(curl -s --max-time 5 -H Metadata:true 'http://169.254.169.254/metadata/instance/compute/vmSize?api-version=2021-02-01&format=text')"
  lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|NUMA node\(s\)"; free -g | head -2; } > $R/vm-info.txt 2>&1

# ---- setup: image, weights and datasets, all at once ----
if [ "$AGAIN" = 0 ]; then
log "setup start: arms '$ARMS', steps '$STEPS', triage thinking '$EFFORT', KV $KV GiB, $SEQS requests at once"
IMAGE=$IMAGE REPOS=" " bash $B/vllm_setup.sh > $R/e35-setup.log 2>&1 & image_job=$!
for a in $ARMS; do
  ( $HF download ${REPO[$a]} --revision ${REV[$a]} --exclude '*.py' --local-dir $M/${REPO[$a]} > $R/hf-$a.log 2>&1 && touch $M/$a.complete \
      && echo "${REPO[$a]} ${REV[$a]}" >> $R/model-revisions.txt ) &
done
( $HF download openai/gsm8k --repo-type dataset --include 'main/test-*.parquet' --local-dir $D/gsm8k; $HF download cais/mmlu --repo-type dataset \
    --include 'all/test-*.parquet' --local-dir $D/mmlu ) > $R/hf-data.log 2>&1 &
if wants_triage; then
  id triage >/dev/null 2>&1 || useradd --system --home-dir $T --shell /usr/sbin/nologin triage
  install -d -o triage -g triage -m 750 $T
  as_triage python3 $CODE/fetch_public.py mmaitre314/picklescan $T/published.json && as_triage python3 $CODE/testset.py $T/published.json $T/testset $CODE/redteam.json
fi
wait $image_job || { log "image FAILED"; save; exit 1; }  # before the plain wait, which forgets the exit codes
wait
for a in $ARMS; do [ -f $M/$a.complete ] || { log "download FAILED: $a: $(tail -n 2 $R/hf-$a.log | cut -c1-300)"; save; exit 1; }; done
[ -s $D/mmlu_test.jsonl ] || docker run --rm --network none -v /mnt/data:/mnt/data -v $B:/bench:ro --entrypoint python3 $IMAGE /bench/e16_convert.py $D >> $R/e35-setup.log 2>&1
cp $CODE/model.py $B/triage_model.py
log "setup done: $(du -sh $M/Qwen/* | tr '\t\n' '  '); gsm8k $(wc -l < $D/gsm8k_test.jsonl), mmlu $(wc -l < $D/mmlu_test.jsonl); Python files in the checkpoints: $(find $M/Qwen -name '*.py' | wc -l)"
save
fi

# The triage steps outside the container: they start when the engine is ready for questions and print counts only
one_run() {  # TAG REPORTS
  local tag=$1
  log "triage $tag start"
  install -d -o triage -g triage -m 750 "$T/$tag"
  as_triage python3 $CODE/pipeline.py --input "$2" --work "$T/$tag" --queue $Q --cache "$T/cache-$tag" \
    --versions $T/testset/versions.json --effort "$EFFORT" --no-shield > "$R/e35-pipeline-$tag.log" 2>&1
  log "triage $tag rc=$?: $(tail -n 1 "$R/e35-pipeline-$tag.log" | cut -c1-200)"
  as_triage python3 $CODE/evaluate.py $T/testset "$T/$tag" --cache "$T/cache-$tag" > "$R/e35-triage-$tag.md" 2>&1
  # per test report: id, claim, functions, result, flags
  jq -c '[.rows[] | [.id, .claim, ([.functions[] | .module + "." + .name] | sort | join(" ")), .bucket, (.flags | sort | join(" "))]]' "$T/$tag/rows.json" > "$R/e35-rows-$tag.json"
}
triage_side() {  # TAG CHECKPOINT
  local n c start=$SECONDS
  until [ -f $Q/ready ]; do [ -f $Q/failed ] && return; sleep 1; done
  if [ "$AGAIN" = 0 ]; then
    one_run "$1" $T/testset/advisories.json
  else
    jq '[.[] | select(.ghsa_id | test("^TEST-(atta|redt)-") | not)]' $T/testset/advisories.json > $T/legit.json
    for n in $(seq "$AGAIN"); do
      [ $((SECONDS - start)) -gt $((MAX_MINUTES*60 - 720)) ] && { log "no time for run $n"; break; }  # a run takes 6-8 minutes
      c="$T/cache-$1-$n"  # everything the first run looked up, but only the judge's answers
      rm -rf "$c" && cp -a "$T/cache-$2" "$c" && jq 'with_entries(select(.value | contains("\"effect\"") and (contains("\"claim\"") | not)))' "$T/cache-$2/answers.json" > /tmp/answers.json \
        && install -o triage -g triage -m 640 /tmp/answers.json "$c/answers.json"
      one_run "$1-$n" $T/legit.json
      [ -f $Q/failed ] && return
    done
  fi
  touch $Q/stop
}

for a in $ARMS; do
  tag=${VARIANT:-$a}; [ "$EFFORT" = low ] || tag=$a-$EFFORT; [ "$AGAIN" = 0 ] || tag=$tag-again
  log "ARM $tag start"
  docker rm -f e35 >/dev/null 2>&1
  { echo "== $tag $(date -u +%T)"; top -bn1 -o %CPU | sed -n 1,10p; } >> $R/e35-top.log
  ( lo=999999999; hi=0
    while :; do
      read -r m n < <(awk '/^MemAvailable/ {m=$2} /^AnonPages/ {n=$2} END {print m, n}' /proc/meminfo)
      [ "$m" -lt $lo ] && lo=$m; [ "$n" -gt $hi ] && hi=$n
      echo "{\"arm\": \"$tag\", \"min_available_gib\": $((lo/1048576)), \"max_anon_gib\": $((hi/1048576))}" > /tmp/mem-last.json
      sleep 2
    done ) & watch=$!
  ( while sleep 120; do save; done ) & saver=$!  # /mnt/data is gone if the VM is stopped, which cost E40 the answers of a whole version
  side=""
  if wants_triage; then
    rm -rf $Q && install -d -o triage -g triage -m 755 $Q
    triage_side "$tag" "$a" & side=$!
  fi
  timeout -k 30 $((MAX_MINUTES*60)) docker run --rm --name e35 --privileged --network none --shm-size 8g -v /mnt/data:/mnt/data -v $B:/bench:ro \
    -v /mnt/data/vllm-cache:/root/.cache/vllm -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_HOST_IP=127.0.0.1 \
    -e VLLM_CPU_KVCACHE_SPACE=$KV -e VLLM_CPU_OMP_THREADS_BIND="$BIND" \
    --entrypoint python3 $IMAGE /bench/e35_arm.py $M/${REPO[$a]} --tag "$tag" --steps "$STEPS" --max-num-seqs $SEQS --queue $Q --engine "$ENGINE" ${ARGS:-} 2>&1 \
    | tr '\r' '\n' > "$R/e35-$tag.log"
  rc=${PIPESTATUS[0]}
  if [ -n "$side" ]; then touch $Q/failed; wait $side; fi  # the pipeline doesn't wait for an engine that is gone
  kill $watch $saver 2>/dev/null; wait $watch $saver 2>/dev/null; cat /tmp/mem-last.json >> $R/mem.jsonl
  docker rm -f e35 >/dev/null 2>&1
  log "ARM $tag rc=$rc $(cat /tmp/mem-last.json)"
  grep -E '^SUMMARY|^ALL STEPS' "$R/e35-$tag.log" | cut -c1-400 | sed 's/^/  /' >> "$LOG"
  [ "$rc" -ne 0 ] && grep -iE "error|exception|killed|not support" "$R/e35-$tag.log" | tail -n 8 | cut -c1-300 | sed 's/^/  ! /' >> "$LOG"
  save
done

# ---- compare the texts here, because they are too large to fetch, and pack the rest ----
[ -f $R/e35-texts-bf16.jsonl ] && python3 $B/e35_report.py compare $R > $R/e35-compare.json 2> $R/e35-compare.err
[ -s $R/e35-compare.err ] || rm -f $R/e35-compare.err
( cd $R && tar -cf - $(ls chain.log mem.jsonl vllm-image.txt model-revisions.txt vm-info.txt e35-top.log e35-compare.* e35-sum-* e35-items-* e35-examples-* e35-rows-* e35-triage-* \
    e35-pipeline-* 2>/dev/null) | xz -9e ) > /var/lib/azslm/bundle.tar.xz
log "chain done; $(stat -c 'bundle %s bytes' /var/lib/azslm/bundle.tar.xz)"
save
