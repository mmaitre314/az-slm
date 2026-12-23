#!/bin/bash
# E33 chain: Qwen4-35B-A3B-FP8 (MoE, ~3B active) on vLLM CPU, on an E16ds_v6 (128 GiB), no agent in the loop.
# Needs vLLM's CPU backend for Qwen4 (merged after v0.36.0rc1), so it uses the official nightly CPU image and
# pins it by digest once pulled. No model-repository code runs: *.py files are not downloaded, trust_remote_code
# stays off, and the tokenizer is the checkpoint's plain tokenizer-compat/ (tokenizer.json + Jinja template).
#
# Env: STEPS (space-separated, default all, in order), SMOKE=1 (setup + a 4-question smoke test, then stop),
#      IMAGE, KV (GiB of KV cache). Steps:
#   smoke    4 GSM8K + 4 MMLU questions, outputs shown (is the text sane?)
#   sweep    E18's random-token workloads at 16/64, larger batches, and real-text prompts
#   sweep16k the same with --max-num-batched-tokens 16384 (more tokens per expert per step)
#   quality  E16's GSM8K 200 + MMLU 400, thinking off, same questions as Qwen3.8-27B
#   mtp1 mtp3  GSM8K with speculative decoding from the model's own MTP layer, 1 and 3 draft tokens
#   readout readout256  E30's decision readout (BANKING77-8 + six jev-bench sets) at 64, and at 256 sequences
#   ref27    Qwen3.8-27B W8A8 on this VM and image (E18's 64-prompt workloads)
#   ref4b    Qwen3.5-4B decision readout, first 1,000 BANKING77-8 items (E30's reference model)
#   mmlufix mmlu27  MMLU again by forced choice and with room to explain, for Qwen4 and the 27B (added after the
#            first run: Qwen4 often explains instead of giving one letter); mmlulow: Qwen4 with light thinking
#   mtpsweep  512/128 real text with 3 draft tokens at 64-256 prompts
#   llamacpp ggml-org Q4_K_M: batched output check (E04) and llama-batched-bench, AMX and no-AMX builds
set -uo pipefail
B=/opt/azslm/bench
R=/mnt/data/results
M=/mnt/data/models
D=/mnt/data/dm/data
HF=/opt/azslm/venv/bin/hf
KV=${KV:-24}
SMOKE=${SMOKE:-0}
STEPS=${STEPS:-"smoke sweep sweep16k quality mtp1 mtp3 readout readout256 ref27 ref4b llamacpp"}
Q4=$M/Qwen/Qwen4-35B-A3B-FP8
Q4_REV=96ea0a8503cae69ab63ba4710bce595e50d2998e
W27=$M/Avesed/Qwen3.8-27B-INT8-W8A8
Q35=$M/Qwen/Qwen3.5-4B
LOG=$R/chain.log
BIND=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -u | cut -d, -f1 | paste -sd,)
mkdir -p $R $M $D /mnt/data/vllm-cache /mnt/data/datasets
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
save() { bash $B/save_results.sh chain.log e33-sweep.jsonl quality-summary.jsonl quality-compact.jsonl summary-e33.jsonl 'e33-p-*.jsonl' \
  e33-score.txt mem.jsonl e33-top.log 'e33-*.log' llama-*.jsonl vllm-image.txt model-revisions.txt vm-info.txt >/dev/null 2>&1; }
want() { [[ " $STEPS " == *" $1 "* ]]; }

while [ ! -f /var/lib/azslm/setup-done ]; do sleep 5; done
{ echo "vmSize $(curl -s --max-time 5 -H Metadata:true 'http://169.254.169.254/metadata/instance/compute/vmSize?api-version=2021-02-01&format=text')"
  lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket"; free -g | head -2; cat /var/lib/azslm/llama.cpp.version; } > $R/vm-info.txt 2>&1

# ---- setup: image (pinned by digest), weights, datasets ----
get() {  # repo revision local-dir : weights and configs only, no Python files
  [ -f "$3/.azslm-complete" ] && return 0
  local rev=$2; [ "$rev" = main ] && rev=$(curl -sS "https://huggingface.co/api/models/$1" | jq -r .sha)
  HF_XET_HIGH_PERFORMANCE=1 $HF download "$1" --revision "$rev" --exclude '*.py' --local-dir "$3" > "$R/e33-hf.log" 2>&1 \
    && touch "$3/.azslm-complete" && echo "$1 $rev" >> $R/model-revisions.txt || log "download FAILED: $1"
}
if [ ! -s $R/image-ref ]; then
  log "setup start"
  IMAGE=${IMAGE:-vllm/vllm-openai-cpu:nightly-x86_64} REPOS=" " bash $B/vllm_setup.sh > $R/e33-setup.log 2>&1 || log "setup FAILED"
  docker image inspect "${IMAGE:-vllm/vllm-openai-cpu:nightly-x86_64}" --format '{{index .RepoDigests 0}}' > $R/image-ref
fi
IMAGE=$(cat $R/image-ref)
get Qwen/Qwen4-35B-A3B-FP8 $Q4_REV $Q4 &
( DEBIAN_FRONTEND=noninteractive; $HF download openai/gsm8k --repo-type dataset --include 'main/test-*.parquet' --local-dir /mnt/data/datasets/gsm8k
  $HF download cais/mmlu --repo-type dataset --include 'all/test-*.parquet' --local-dir /mnt/data/datasets/mmlu ) >> $R/e33-setup.log 2>&1 &
wait
[ -s /mnt/data/datasets/mmlu_test.jsonl ] || docker run --rm -v /mnt/data:/mnt/data -v $B:/bench:ro --entrypoint python3 "$IMAGE" \
  /bench/e16_convert.py /mnt/data/datasets >> $R/e33-setup.log 2>&1
docker run --rm --entrypoint python3 "$IMAGE" -c "import os, vllm; p = os.path.join(os.path.dirname(vllm.__file__), 'models/qwen4_exp/cpu/model.py'); print('vllm', vllm.__version__, 'qwen4 CPU backend:', os.path.exists(p))" 2>/dev/null | tail -n 1 >> $R/vllm-image.txt
log "setup done: $(tail -n 1 $R/vllm-image.txt); Qwen4 $(du -sh $Q4 2>/dev/null | cut -f1); gsm8k $(wc -l < /mnt/data/datasets/gsm8k_test.jsonl) mmlu $(wc -l < /mnt/data/datasets/mmlu_test.jsonl)"
save

Q4X="\"tokenizer\": \"$Q4/tokenizer-compat\", \"tokenizer_mode\": \"hf\", \"language_model_only\": true, \"enable_prefix_caching\": false"

# step NAME TIMEOUT_MIN SCRIPT ARGS... : one container; logs, memory low-water mark and errors recorded
step() {
  local name=$1 tmo=$2 script=$3; shift 3
  want "${name%%:*}" || return 0
  log "STEP $name start"
  docker rm -f e33 >/dev/null 2>&1
  { echo "== $name $(date -u +%T)"; top -bn1 -o %CPU | sed -n 1,10p; } >> $R/e33-top.log
  ( lo=999999999; hi=0; echo $BASHPID > /tmp/memwatch.pid
    while :; do
      read -r a n < <(awk '/^MemAvailable/ {a=$2} /^AnonPages/ {n=$2} END {print a, n}' /proc/meminfo)
      [ "$a" -lt $lo ] && lo=$a; [ "$n" -gt $hi ] && hi=$n
      echo "{\"step\": \"$name\", \"min_available_gib\": $((lo/1048576)), \"max_anon_gib\": $((hi/1048576))}" > /tmp/mem-last.json
      sleep 2
    done ) &
  local watch=$!
  timeout -k 30 $((tmo*60)) docker run --rm --name e33 --privileged --shm-size 8g -v /mnt/data:/mnt/data -v $B:/bench:ro \
    -v /mnt/data/vllm-cache:/root/.cache/vllm -e RUN="$name" -e OUT=$R/e33-sweep.jsonl -e HF_HUB_OFFLINE=1 \
    -e VLLM_CPU_KVCACHE_SPACE=$KV -e VLLM_CPU_OMP_THREADS_BIND="$BIND" \
    --entrypoint python3 "$IMAGE" /bench/$script "$@" 2>&1 | tr '\r' '\n' > "$R/e33-$name.log"
  local rc=${PIPESTATUS[0]}
  kill $watch 2>/dev/null; wait $watch 2>/dev/null; cat /tmp/mem-last.json >> $R/mem.jsonl
  docker rm -f e33 >/dev/null 2>&1
  log "STEP $name rc=$rc $(cat /tmp/mem-last.json)"
  grep -E '^SUMMARY|^\{"model"' "$R/e33-$name.log" | cut -c1-420 | sed 's/^/  /' >> "$LOG"
  [ "$rc" -ne 0 ] && grep -iE "error|exception|killed|not support" "$R/e33-$name.log" | tail -n 6 | cut -c1-300 | sed 's/^/  ! /' >> "$LOG"
  # per question: id, answer, reference, correct, output tokens (the full texts stay on the VM)
  [ -f $R/quality-tasks.jsonl ] && jq -c '{run, tag, benchmark, id, answer, reference, correct, n: .n_out_tokens, fin: .finish_reason, method}' $R/quality-tasks.jsonl > $R/quality-compact.jsonl
  ls $R/e33-p-*.jsonl >/dev/null 2>&1 && python3 $B/dm_score.py $R/e33-p-*.jsonl --md > $R/e33-score.txt 2>&1
  save
  return 0
}
quality() { local n=$1 t=$2 tag=$3 bench=$4 extra=$5; shift 5
  step "$n" "$t" quality_tasks.py $Q4 --tag "$tag" --benchmarks "$bench" --max-num-seqs 64 --show 4 --extra "{$Q4X$extra}" "$@"; }

quality smoke 25 qwen4-smoke gsm8k,mmlu "" --limit 4 --out-tasks $R/smoke-tasks.jsonl --out-summary $R/smoke-summary.jsonl
[ "$SMOKE" = 1 ] && { log "smoke done"; exit 0; }

step sweep 60 vllm_sweep.py $Q4 --run e33 --extra "{$Q4X, \"max_num_seqs\": 256}" --plan \
  "prefill:512:1:random@16+64;decode:32:256:random@16+64;mixed:512:128:random@16+64+128;prefill:512:1:text@64;mixed:512:128:text@64+128+256"
step sweep16k 45 vllm_sweep.py $Q4 --run e33-mbt16k --extra "{$Q4X, \"max_num_seqs\": 256, \"max_num_batched_tokens\": 16384}" --plan \
  "prefill:512:1:text@64;mixed:512:128:random@64;mixed:512:128:text@64+128+256"
quality quality 60 qwen4-fp8 gsm8k,mmlu ""
quality mtp1 40 qwen4-fp8-mtp1 gsm8k ", \"speculative_config\": {\"method\": \"mtp\", \"num_speculative_tokens\": 1}"
quality mtp3 40 qwen4-fp8-mtp3 gsm8k ", \"speculative_config\": {\"method\": \"mtp\", \"num_speculative_tokens\": 3}"

# ---- decision readout, E30's items and prompt ----
if want readout || want readout256 || want ref4b; then
  [ -f $D/banking77_8.jsonl ] || python3 $B/dm_data.py >> $R/e33-setup.log 2>&1 || log "dm_data FAILED"
  ls $D/jev_*.jsonl >/dev/null 2>&1 || python3 $B/dm_jevbench_e30.py --out $D >> $R/e33-setup.log 2>&1 || log "jev convert FAILED"
fi
JEV=$(ls $D/jev_*.jsonl 2>/dev/null | paste -sd,)
step readout 45 dm_readout.py $Q4 --tag qwen4-35b-a3b-fp8 --data "$D/banking77_8.jsonl,$JEV" --out $R/e33-p-readout.jsonl \
  --summary $R/summary-e33.jsonl --extra "{$Q4X}"
step readout256 30 dm_readout.py $Q4 --tag qwen4-35b-a3b-fp8-n256 --data "$D/banking77_8.jsonl" --out $R/e33-p-readout256.jsonl \
  --summary $R/summary-e33.jsonl --max-num-seqs 256 --extra "{$Q4X, \"max_num_batched_tokens\": 16384}"

# ---- references on this VM and image ----
want ref27 && get Avesed/Qwen3.8-27B-INT8-W8A8 main $W27
step ref27 45 vllm_sweep.py $W27 --run e33-ref --extra '{"max_num_seqs": 256, "enable_prefix_caching": false}' --plan \
  "prefill:512:1:random@64;mixed:512:128:random@64;mixed:512:128:text@64"
want ref4b && get Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a $Q35
step ref4b 25 dm_readout.py $Q35 --tag qwen3.5-4b-ref --data "$D/banking77_8.jsonl" --limit 1000 --out $R/e33-p-ref4b.jsonl --summary $R/summary-e33.jsonl

# ---- follow-up: fair MMLU scoring, light thinking, MTP on the cost workload ----
quality mmlufix 40 qwen4-fp8 mmlu_letter,mmlu_long ""
step mtpsweep 40 vllm_sweep.py $Q4 --run e33-mtp3 --extra "{$Q4X, \"max_num_seqs\": 256, \"max_num_batched_tokens\": 16384, \"speculative_config\": {\"method\": \"mtp\", \"num_speculative_tokens\": 3}}" --plan \
  "mixed:512:128:text@64+128+256"
step mmlu27 40 quality_tasks.py $W27 --tag w8a8 --benchmarks mmlu_letter,mmlu_long --max-num-seqs 64 --show 2 --extra '{"enable_prefix_caching": false}'
quality mmlulow 45 qwen4-fp8 mmlu_low ""

# ---- llama.cpp ----
if want llamacpp; then
  log "STEP llamacpp start"
  G=$M/ggml-org/Qwen4-35B-A3B-GGUF
  rev=$(curl -sS https://huggingface.co/api/models/ggml-org/Qwen4-35B-A3B-GGUF | jq -r .sha)
  HF_XET_HIGH_PERFORMANCE=1 $HF download ggml-org/Qwen4-35B-A3B-GGUF --revision "$rev" --include 'Qwen4-35B-A3B-Q4_K_M-*.gguf' --local-dir $G > $R/e33-hf.log 2>&1
  echo "ggml-org/Qwen4-35B-A3B-GGUF $rev Q4_K_M" >> $R/model-revisions.txt
  [ -x /opt/llama.cpp/build-noamx/bin/llama-batched-bench ] || { sed 's/--target /--target llama-server /' $B/build_noamx.sh > /tmp/build_noamx.sh; bash /tmp/build_noamx.sh > $R/e33-noamx-build.log 2>&1; }
  GG=$(ls $G/Qwen4-35B-A3B-Q4_K_M-00001-of-*.gguf | head -1)
  for b in build build-noamx; do
    timeout 900 python3 $B/e33_llama_check.py --bin /opt/llama.cpp/$b/bin/llama-server --model "$GG" --label "$b" --n 16 >> $R/llama-check.jsonl 2>> $R/e33-llama-check.log
    log "  llama check: $(tail -n 1 $R/llama-check.jsonl | cut -c1-300)"
    timeout 1500 /opt/llama.cpp/$b/bin/llama-batched-bench -m "$GG" -c 21000 -b 2048 -ub 512 -npp 512 -ntg 128 -npl 1,16,32 -t 8 -tb 16 \
      --output-format jsonl 2> $R/e33-llama-$b.log | grep '^{' | jq -c --arg b "$b" '. + {quant: "Q4_K_M", build: $b}' >> $R/llama-batched.jsonl
    log "  llama bench $b: $(grep "\"$b\"" $R/llama-batched.jsonl | jq -r '"npl \(.pl): prefill \(.speed_pp|floor), decode \(.speed_tg|floor) t/s;"' | tr '\n' ' ')"
    save
  done
fi

# ---- pack a small bundle for the harvest ----
save
bash $B/dm_pack.sh > $R/e33-pack.log 2>&1
log "chain done; $(tail -n 1 $R/e33-pack.log)"
save
