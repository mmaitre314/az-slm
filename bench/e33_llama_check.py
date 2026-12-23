#!/usr/bin/env python3
"""Does llama-server give the same quality when requests are decoded together? (E04's AMX bug check, E33)

Starts llama-server on localhost, asks the first N GSM8K questions one at a time and then all N at once
(greedy, thinking off, same prompt and scoring as quality_tasks.py), and prints one JSON line with the
number correct in both modes and the wall time and output tokens of each. Corrupted batched decoding shows
as a drop in `correct_parallel`. Standard library only; runs on the VM host.

  e33_llama_check.py --bin /opt/llama.cpp/build/bin/llama-server --model x.gguf --label build --n 16
"""
import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, "/opt/azslm/bench")
from quality_tasks import GSM8K_PROMPT, canon_number, extract_gsm8k  # noqa: E402  (imports no vLLM at module level)

URL = "http://127.0.0.1:8099"


def ask(prompt):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 400,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=800) as r:
        d = json.load(r)
    return d["choices"][0]["message"].get("content") or "", d["usage"]["completion_tokens"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--data", default="/mnt/data/datasets/gsm8k_test.jsonl")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.data)][: a.n]
    prompts = [GSM8K_PROMPT.format(question=r["question"]) for r in rows]
    refs = [canon_number(r["answer"].rsplit("####", 1)[1]) for r in rows]
    srv = subprocess.Popen([a.bin, "-m", a.model, "--host", "127.0.0.1", "--port", "8099", "-np", str(a.n), "-c", str(a.n * 1024),
                            "-t", "8", "-tb", "16", "--jinja"], stdout=subprocess.DEVNULL, stderr=sys.stderr)
    out = {"label": a.label, "n": a.n}
    try:
        t0 = time.time()
        while True:
            try:
                if urllib.request.urlopen(URL + "/health", timeout=5).status == 200:
                    break
            except OSError:
                pass
            if srv.poll() is not None or time.time() - t0 > 400:
                raise SystemExit(json.dumps({**out, "error": "llama-server did not start"}))
            time.sleep(2)
        for mode, workers in (("single", 1), ("parallel", a.n)):
            t = time.time()
            with cf.ThreadPoolExecutor(workers) as ex:
                res = list(ex.map(ask, prompts))
            wall = time.time() - t
            out[f"correct_{mode}"] = sum(extract_gsm8k(txt)[0] == ref for (txt, _), ref in zip(res, refs))
            out[f"out_tok_{mode}"] = sum(k for _, k in res)
            out[f"wall_s_{mode}"] = round(wall, 1)
            out[f"sample_{mode}"] = res[0][0][-90:]
        print(json.dumps(out))
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
