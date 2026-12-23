#!/bin/bash
# Is Qwen4-35B-A3B on vLLM CPU usable as an OpenAI-compatible API for a coding agent? (E33 follow-up)
# Starts `vllm serve` on localhost only, with what Codex needs (Responses API, tool calls, reasoning parser),
# prefix caching and speculative decoding, runs serve_probe.py against it, and stops it. Nothing listens
# outside the VM. Env: TESTS (default single,turns,parallel,tools), WAIT_JOB (background job to wait for first), KV (GiB), MTP (draft tokens, 0 = off).
set -uo pipefail
B=/opt/azslm/bench
R=/mnt/data/results
Q4=/mnt/data/models/Qwen/Qwen4-35B-A3B-FP8
if [ -n "${WAIT_JOB:-}" ]; then while [ ! -f /mnt/data/jobs/$WAIT_JOB.exit ]; do sleep 5; done; fi
IMAGE=$(cat $R/image-ref)
BIND=$(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -u | cut -d, -f1 | paste -sd,)
spec=(); [ "${MTP:-3}" -gt 0 ] && spec=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${MTP:-3}}")
docker rm -f q4srv >/dev/null 2>&1
docker run -d --name q4srv --privileged --shm-size 8g -p 127.0.0.1:8000:8000 -v /mnt/data:/mnt/data -v /mnt/data/vllm-cache:/root/.cache/vllm \
  -e HF_HUB_OFFLINE=1 -e VLLM_CPU_KVCACHE_SPACE=${KV:-32} -e VLLM_CPU_OMP_THREADS_BIND="$BIND" --entrypoint vllm "$IMAGE" \
  serve $Q4 --served-model-name qwen4-35b-a3b --tokenizer $Q4/tokenizer-compat --tokenizer-mode hf --language-model-only --dtype bfloat16 \
  --max-model-len 131072 --max-num-seqs 16 --max-num-batched-tokens 8192 --enable-prefix-caching --enable-prompt-tokens-details \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 "${spec[@]}" --host 0.0.0.0 --port 8000 > /dev/null
for i in $(seq 1 120); do
  curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null && break
  [ -z "$(docker ps -q -f name=q4srv)" ] && { echo "server exited"; docker logs q4srv 2>&1 | grep -iE "error|exception" | tail -n 15 | cut -c1-300; exit 1; }
  sleep 5
done
echo "server ready after ~$((i*5)) s, MTP=${MTP:-3}"
python3 $B/serve_probe.py --out $R/serve-probe.jsonl --label "mtp${MTP:-3}" --tests "${TESTS:-single,turns,parallel,tools}"
rc=$?
docker logs q4srv 2>&1 | grep -iE "prefix cache hit rate|error" | tail -n 6 | cut -c1-260
docker rm -f q4srv >/dev/null 2>&1
bash $B/save_results.sh serve-probe.jsonl
exit $rc
