#!/bin/bash
# E39: `vllm serve` + `vllm bench serve` with different builds of the kernels.   deploy.py run VM bench/e39_serve.sh --background serve -e ARMS="base search both"
# Prompts of random tokens, one at a time: 4 of 16,000 tokens (128 tokens of output), 2 of 128,000 and one of 256,000 (32 of output; the last one not
# for topk, whose share is small there). Before that, for the arms in GSM, GSM8K
# with 50 examples in the prompt (about 10,000 tokens, so that the sparse attention has to choose), 250 questions, 64 at a time; one question first, so
# that the examples are in the prefix cache. ONLY_GSM=1: nothing else. LONG=1: also one prompt of 1,000,000 tokens.
set -uo pipefail
R=/mnt/data/results; M=/mnt/data/models/Qwen/Qwen4-35B-A3B-FP8; T=$M/tokenizer-compat
export HOME=/root HF_HOME=/mnt/data/hf VLLM_TARGET_DEVICE=cpu VLLM_NO_USAGE_STATS=1 VLLM_CPU_KVCACHE_SPACE=${KV:-48} HF_HUB_DISABLE_TELEMETRY=1
export VLLM_CPU_OMP_THREADS_BIND=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -u | cut -d, -f1 | paste -sd,)  # one CPU of each core
cd /mnt/data/vllm && source .venv/bin/activate
preload=$PWD/.venv/lib/libiomp5.so:/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
log() { echo "$(date -u +%T) $*" | tee -a $R/e39-serve.log; }
save() { bash /opt/azslm/bench/save_results.sh e39-serve.log 'e39-*.json' 'e39-*.txt' > /dev/null 2>&1; }  # after every run: /mnt/data is gone if the VM is stopped
mkdir -p /mnt/data/tasks && cat > /mnt/data/tasks/gsm8k_long.yaml <<'YAML'
include: gsm8k.yaml
task: gsm8k_long
fewshot_config: {sampler: first_n, split: train}
YAML
cp "$(python -c 'import lm_eval, os; print(os.path.dirname(lm_eval.__file__))')/tasks/gsm8k/gsm8k.yaml" /mnt/data/tasks/
bench() {  # name, input tokens, output tokens, prompts
  # Every length needs its own seed: with the same one, the longer prompts begin with the shorter ones, which are in the prefix cache by then.
  timeout 7200 vllm bench serve --backend openai --base-url http://127.0.0.1:8000 --model qwen4 --tokenizer $T --tokenizer-mode hf --dataset-name random --seed $2 \
    --random-input-len $2 --random-output-len $3 --num-prompts $4 --max-concurrency 1 --ignore-eos --temperature 0 --ready-check-timeout-sec 0 --disable-tqdm \
    --percentile-metrics ttft,tpot,e2el --save-result --save-detailed --result-dir $R --result-filename e39-$1-$2.json > $R/e39-$1-$2.txt 2>&1
  log "$1, $4 x $2 tokens: $(grep -E 'Mean TTFT|Mean TPOT|Benchmark duration' $R/e39-$1-$2.txt | tr -s ' ' | paste -sd';')"
  save
}
gsm8k() {  # name, questions, file
  timeout 3000 lm_eval --model local-completions --tasks gsm8k_long --include_path /mnt/data/tasks --num_fewshot 50 --limit $2 --log_samples --output_path $R/gsm-$1-$2 \
    --model_args "model=qwen4,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=64,max_retries=1,tokenized_requests=False,tokenizer=$T,max_length=20000,timeout=3000" \
    --gen_kwargs temperature=0,max_gen_toks=512 > $R/e39-gsm-$1-$2.txt 2>&1
  log "$1: GSM8K, $2 questions: $(grep -E 'exact_match' $R/e39-gsm-$1-$2.txt | tr -s ' |' ' ' | paste -sd';')"
  save
}
for arm in ${ARMS:-base both search topk}; do
  cp /mnt/data/lib/$arm.so vllm/_C.abi3.so
  log "$arm: start, _C $(sha256sum vllm/_C.abi3.so | cut -c1-12)"
  LD_PRELOAD=$preload vllm serve $M --served-model-name qwen4 --tokenizer $T --tokenizer-mode hf --language-model-only --dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 \
    --max-model-len ${WINDOW:-262144} --max-num-seqs ${SEQS:-64} --max-num-batched-tokens 16384 --enable-prefix-caching --port 8000 > $R/e39-server-$arm.log 2>&1 & server=$!
  for i in $(seq 1 300); do curl -sf -m 5 http://127.0.0.1:8000/health > /dev/null && break; kill -0 $server 2>/dev/null || break; sleep 2; done
  if ! curl -sf -m 5 http://127.0.0.1:8000/health > /dev/null; then log "$arm: FAILED: $(grep -iE 'error|exception' $R/e39-server-$arm.log | tail -n 2 | cut -c1-300)"; kill $server; wait $server; continue; fi
  log "$arm: ready"
  case " ${GSM-both base} " in *" $arm "*) gsm8k $arm 1; gsm8k $arm 250;; esac
  [ -z "${ONLY_LONG:-}${ONLY_GSM:-}" ] && { bench $arm 16000 128 4; bench $arm 128000 32 2; [ $arm = topk ] || bench $arm 256000 32 1; }
  [ -n "${LONG:-}${ONLY_LONG:-}" ] && bench $arm 1000000 16 1
  kill $server; wait $server 2>/dev/null; sleep 3
done
log end
