#!/bin/bash
# E40 chain: the experts turned into INT8 while loading, against the FP8 checkpoint as it is. No agent in the loop.
#   VM 1: deploy.py run VM bench/e40_chain.sh --background e40 -e PARTS="speed"      (E16ds_v6, about 70 minutes)
#   VM 2: deploy.py run VM bench/e40_chain.sh --background e40 -e PARTS="quality"    (E16ds_v6, about 2.6 hours)
#   the same with -e VARIANTS="int8 int8bf" once FP8's results are back in /mnt/data/results (about 2.6 hours)
# Needs bench/ in /opt/azslm/bench and triage/ in /opt/azslm/triage (deploy.py push VM triage --dest /opt/azslm/triage).
#
#   speed    E36's harness: prefill, a whole job with as many requests as fit, decode with 256 requests to 1; FP8, then INT8
#   quality  E35's harness: 5,000 MMLU questions by letter, the 1,319 GSM8K problems, 400 MMLU questions with `low` thinking, the 159 triage
#            reports, and all versions read the texts that FP8 wrote; FP8, then INT8
# VARIANTS: fp8, int8 (made from the FP8 file, so rounded twice) and, for quality only, int8bf (made from the original BF16 file, rounded once;
#           needs 19 GiB more, because the n-gram table then comes in BF16, too, and 114 GB of downloads). int8bf hasn't run yet.
# Every request's own state is in 16 bits, as recommended since E36. TRY=1: only a few questions each, to test the chain.
set -uo pipefail
[ -f /opt/azslm/triage/model.py ] || [[ "${PARTS:-quality}" != *quality* ]] || { echo "copy the triage code first: deploy.py push VM triage --dest /opt/azslm/triage"; exit 1; }
PARTS=${PARTS:-"speed quality"}
VARIANTS=${VARIANTS:-"fp8 int8"}
B=/opt/azslm/bench
R=/mnt/data/results
INT8='"quantization_config": {"moe": "int8_per_channel_weight_only"}'
STATE='"mamba_ssm_cache_dtype": "bfloat16"'
for part in $PARTS; do
  if [ $part = speed ]; then
    STEPS="$(printf 'e40-%s ' $VARIANTS)" bash $B/e36_chain.sh
  else
    for v in $VARIANTS; do
      file=fp8; [ $v = int8bf ] && file=bf16
      engine="{$STATE}"; [ $v = fp8 ] || engine="{$STATE, $INT8}"
      ARMS=$file VARIANT=$v ENGINE=$engine KV=32 MAX_MINUTES=120 STEPS=${STEPS:-"sanity letter gsm8k low agree letter2 triage"} \
        ARGS="--letters 5000 --gsm8k 1319 --reference fp8 ${TRY:+--limit 8}" bash $B/e35_chain.sh
    done
    for v in int8 int8bf; do
      [ ! -f $R/e35-agree-$v.json ] || python3 $B/e40_report.py agree $R $v > $R/e40-agree-$v.json
    done
  fi
done
( cd $R && tar -cf - $(ls chain.log mem.jsonl vllm-image.txt model-revisions.txt vm-info.txt e40-*.json* e36-*.jsonl e36-*.txt e35-top.log e35-sum-* e35-items-* e35-examples-* \
    e35-rows-* e35-triage-* e35-pipeline-* 2>/dev/null) | xz -9e ) > /var/lib/azslm/bundle.tar.xz
bash $B/save_results.sh chain.log mem.jsonl 'e40-*' 'e36-*' 'e35-sum-*' 'e35-items-*' 'e35-rows-*' 'e35-triage-*' > /dev/null 2>&1
echo "$(date -u +%FT%TZ) E40 done; $(stat -c 'bundle %s bytes' /var/lib/azslm/bundle.tar.xz)" | tee -a $R/chain.log
