#!/bin/bash
# Prepare a VM for the triage: Docker, the pinned vLLM image and the pinned Qwen4 weights. Contains no advisories.
# Nothing from the model repository is run: *.py files are not downloaded and trust_remote_code stays off.
set -euo pipefail
IMAGE=vllm/vllm-openai-cpu@sha256:fa5a980ad4054b45f01a3168778167884615f6a61eb9ba98cdc9bd0470acfc7c
REPO=Qwen/Qwen4-35B-A3B-FP8
REV=96ea0a8503cae69ab63ba4710bce595e50d2998e
T=/mnt/data/triage
until [ -f /var/lib/azslm/setup-done ]; do sleep 3; done
mkdir -p $T /mnt/data/results
id triage >/dev/null 2>&1 || useradd --system --home-dir $T --shell /usr/sbin/nologin triage
chown triage: $T && chmod 750 $T
IMAGE=$IMAGE REPOS=" " bash /opt/azslm/bench/vllm_setup.sh > /mnt/data/results/image.log 2>&1 &
HF_XET_HIGH_PERFORMANCE=1 /opt/azslm/venv/bin/hf download $REPO --revision $REV --exclude '*.py' --local-dir /mnt/data/models/$REPO > /mnt/data/results/hf.log 2>&1 &
wait %1 && echo "image ready $(date -u +%T)"
wait %2 && echo "weights ready $(date -u +%T): $(du -sh /mnt/data/models/$REPO | cut -f1)"
[ -z "$(find /mnt/data/models/$REPO -name '*.py' -print -quit)" ] && echo "no Python files in the checkpoint"
echo $IMAGE > $T/image-ref
