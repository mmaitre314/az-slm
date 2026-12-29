#!/bin/bash
# E39: the end-to-end results in a small bundle.   deploy.py run VM bench/e39_pack.sh, then deploy.py fetch VM /mnt/data/e39-serve.tar.xz ...
set -euo pipefail
R=/mnt/data/results; O=/mnt/data/e39-serve
rm -rf $O; mkdir -p $O
cp $R/e39-serve.log $O/serve.txt
[ -f $R/e39-depth.log ] && cp $R/e39-depth.log $O/depth.txt && for d in $R/depth-*/; do a=$(basename $d); cp $d/e37-speed.jsonl $O/$a.jsonl; done
/mnt/data/vllm/.venv/bin/python - <<'PY'
import glob, json, os, re
R, O = "/mnt/data/results", "/mnt/data/e39-serve"
for f in sorted(glob.glob(f"{R}/e39-*-[0-9]*.json")):
    r = json.load(open(f))
    keep = {k: r[k] for k in ("date", "completed", "failed", "duration", "total_input_tokens", "total_output_tokens", "mean_ttft_ms", "median_ttft_ms", "mean_tpot_ms",
                              "median_tpot_ms", "mean_e2el_ms", "input_lens", "generated_texts", "errors") if k in r}
    keep["ttfts"] = [round(x, 3) for x in r["ttfts"]]
    json.dump(keep, open(f"{O}/{os.path.basename(f)}", "w"), ensure_ascii=False)
    text = open(f[:-4] + "txt").read()
    open(f"{O}/{os.path.basename(f)[:-4]}txt", "w").write(text[text.index("============ Serving"):])
for d in sorted(glob.glob(f"{R}/gsm-*-250")):
    arm = os.path.basename(d).split("-")[1]
    text = open(f"{R}/e39-gsm-{arm}-250.txt").read()
    open(f"{O}/gsm8k-{arm}.txt", "w").write("\n".join(line for line in text.splitlines() if line.startswith("|") or "num_fewshot" in line) + "\n")
    rows = {}
    for f in glob.glob(f"{d}/**/samples_*.jsonl", recursive=True):
        for line in open(f):
            r = json.loads(line)
            rows.setdefault(r["doc_id"], {})[r.get("filter", "")] = [int(r["exact_match"]), (r.get("filtered_resps") or [""])[0]]
    json.dump(rows, open(f"{O}/gsm8k-{arm}.json", "w"), ensure_ascii=False, separators=(",", ":"))
PY
/root/.local/bin/uv pip freeze --python /mnt/data/vllm/.venv/bin/python 2>/dev/null | grep -iE "^(vllm|torch|transformers|lm.eval|triton|numpy|intel-openmp)[=@ -]" | sed 's/ @ file.*//' > $O/versions.txt || true
{ /mnt/data/vllm/.venv/bin/python --version; g++ --version | head -1; lscpu | grep "Model name"; } >> $O/versions.txt
cd /mnt/data && tar cJf e39-serve.tar.xz e39-serve && ls -l e39-serve.tar.xz | awk '{print $5, "bytes"}'; ls $O | tr '\n' ' '
