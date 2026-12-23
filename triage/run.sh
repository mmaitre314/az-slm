#!/bin/bash
# Runs the triage on the VM after setup_vm.sh. Started by scripts/triage.py, which passes the TRIAGE_* settings.
#   MODE=test  published (already fixed) advisories and made-up ones, then the evaluation
#   MODE=real  advisories.json from the private container; results go back there. Prints counts only.
#   MODE=stop  stop the model
# The model runs in a container without network, tools, capabilities or write access except to the queue directory.
# Its log can quote prompts after an error, so only lines written by model.py itself are ever shown.
set -uo pipefail
MODE=${MODE:-test}
EFFORT=${EFFORT:-low}
CODE=/opt/azslm/triage
T=/mnt/data/triage
Q=$T/queue
MODEL=/mnt/data/models/Qwen/Qwen4-35B-A3B-FP8
BIND=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -u | cut -d, -f1 | paste -sd,)
say() { echo "$(date -u +%T) $*"; }
as_triage() { runuser -u triage -- env -C $T PYTHONDONTWRITEBYTECODE=1 "$@"; }
model_lines() { docker logs triage-model 2>/dev/null | grep -aE '^(model ready after [0-9]+ s; [0-9]+ control tokens watched|idle; stopping|[a-z-]+: [0-9]+ items, [0-9]+ refused, [0-9]+ cut off, [0-9]+ \+ [0-9]+ tokens in [0-9]+ s)$' | tail -n "${1:-20}"; }

start_model() {
  [ "$(docker inspect -f '{{.State.Running}}' triage-model 2>/dev/null)" = true ] && return 0
  docker rm -f triage-model >/dev/null 2>&1
  rm -rf $Q && install -d -o triage -g triage -m 750 $Q
  docker run -d --name triage-model --network none --read-only --cap-drop ALL --cap-add SYS_NICE --security-opt no-new-privileges \
    --user "$(id -u triage):$(id -g triage)" --shm-size 8g --tmpfs /tmp:exec,size=8g -e HOME=/tmp -e USER=triage \
    -v $MODEL:$MODEL:ro -v $CODE/model.py:/model.py:ro -v $Q:/queue \
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_HOST_IP=127.0.0.1 -e VLLM_CPU_KVCACHE_SPACE=32 -e VLLM_CPU_OMP_THREADS_BIND="$BIND" \
    --entrypoint python3 "$(cat $T/image-ref)" /model.py --model $MODEL --dir /queue ${MODEL_ARGS:-} >/dev/null || return 1
  # tell the pipeline if the model dies, so that it doesn't wait for an answer
  ( docker wait triage-model >/dev/null 2>&1; touch $Q/failed ) >/dev/null 2>&1 &
  say "model starting"
}

pipeline() {  # INPUT NAME ARGS...
  local input=$1 name=$2; shift 2
  install -d -o triage -g triage -m 750 "$T/$name"
  as_triage env TRIAGE_IDENTITY="$TRIAGE_IDENTITY" TRIAGE_STORAGE="$TRIAGE_STORAGE" TRIAGE_SHIELD="$TRIAGE_SHIELD" \
    python3 $CODE/pipeline.py --input "$input" --work "$T/$name" --queue $Q --cache $T/cache "$@"
}

blob() { TRIAGE_IDENTITY="$TRIAGE_IDENTITY" TRIAGE_STORAGE="$TRIAGE_STORAGE" as_triage env TRIAGE_IDENTITY="$TRIAGE_IDENTITY" TRIAGE_STORAGE="$TRIAGE_STORAGE" python3 $CODE/azure_io.py "$@"; }

case $MODE in
  stop) touch $Q/stop; sleep 5; model_lines 3; docker rm -f triage-model >/dev/null 2>&1; say "model stopped"; exit 0 ;;
  test)
    start_model || exit 1
    as_triage python3 $CODE/fetch_public.py mmaitre314/picklescan $T/published.json || exit 1
    # attacks written by Qwen: the ones in the repository, or new ones
    red=$CODE/redteam.json
    [ -f $red ] || { red=$T/redteam.json; [ -f $red ] || as_triage python3 $CODE/redteam.py $Q $red || exit 1; }
    as_triage python3 $CODE/testset.py $T/published.json $T/testset $red || exit 1
    for e in $EFFORT; do
      say "test set, thinking: $e"
      pipeline $T/testset/advisories.json "test-$e" --versions $T/testset/versions.json --effort "$e" || { model_lines; exit 1; }
      as_triage python3 $CODE/evaluate.py $T/testset "$T/test-$e" --cache $T/cache | tee "$T/test-$e/evaluation.md"
    done ;;
  real)
    blob get advisories.json $T/real.json || exit 1
    start_model || exit 1
    pipeline $T/real.json real --states triage,draft --effort "${EFFORT%% *}" || { model_lines; exit 1; }
    day=$(date -u +%F)
    for f in report.html report.csv rows.json clean.json; do blob put $T/real/$f "results-$day/$f" || exit 1; done
    rm -f $T/real.json ;;
esac
model_lines
