#!/usr/bin/env python3
"""E36: tables from the raw results.   e36_report.py RAW_DIR [USD per VM hour, default 1.326]"""
import json
import math
import os
import re
import statistics
import sys

raw = sys.argv[1]
usd = float(sys.argv[2]) if len(sys.argv) > 2 else 1.326


def load(name):
    path = os.path.join(raw, name)
    return [json.loads(line) for line in open(path) if line.startswith("{")] if os.path.exists(path) else []


def table(title, head, rows):
    print(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + " ---: |" * len(head))
    for r in rows:
        print("| " + " | ".join("" if v is None else str(v) for v in r) + " |")


def experts(n):  # share of the experts that n tokens need, if each token picks 8 of 256 at random
    return 1 - (1 - 8 / 256) ** n


def fit(points, terms):
    """Least squares for t(n) = sum of factors x terms, on relative errors. points: (n, seconds)."""
    rows = [([f(n) / t for f in terms], 1.0) for n, t in points]
    k = len(terms)
    m = [[sum(r[i] * r[j] for r, _ in rows) for j in range(k)] + [sum(r[i] * y for r, y in rows)] for i in range(k)]
    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        m[i] = [x / m[i][i] for x in m[i]]
        for j in range(k):
            if j != i:
                m[j] = [x - m[j][i] * y for x, y in zip(m[j], m[i])]
    return [r[k] for r in m]


# ---- the VM ----
cores, every, vllm = load("e36-hw-cores.jsonl"), load("e36-hw-all.jsonl"), load("e36-matmul.jsonl")
for name, rows in (("one thread per core", cores), ("all hyperthreads", every)):
    if rows:
        table(f"Memory, {name}", ["threads", "read GB/s", "copy GB/s"],
              [(r["threads"], r["gb_s"], next(c["gb_s"] for c in rows if c["test"] == "copy" and c["threads"] == r["threads"])) for r in rows if r["test"] == "read"])
        print("\nAMX on data in the cache:", ", ".join(f"{r['tflops']} TFLOPS with {r['threads']} threads" for r in rows if r["test"] == "amx"))
if cores and vllm:
    probe = {r["rows"]: r for r in cores if r["test"] == "stream"}
    top = max(r["tflops"] for r in vllm)
    table("Weights from memory: rows of input per load of the weights", ["rows", "probe TFLOPS", "probe GB/s", "vLLM TFLOPS", "vLLM GB/s", "of vLLM's best"],
          [(r["rows"], probe.get(r["rows"], {}).get("tflops"), probe.get(r["rows"], {}).get("weights_gb_s"), r["tflops"], r["weights_gb_s"], f"{100 * r['tflops'] / top:.0f}%") for r in vllm])

# ---- the model ----
def model(steps, variant):
    for r in steps:
        if r["kind"] == "engine":
            print(f"\nengine{variant}: {r['steps']}, {r['budget']} tokens per step, room for {r['fit']} requests, {r['blocks']} blocks of {r['block_tokens']} tokens, loaded in {r['load_s']} s")
    pre = [r for r in steps if r["kind"] == "prefill"]
    if pre:
        top = max(r["tok_s"] for r in pre)
        table(f"Prefill{variant}: tokens computed in one step", ["prompts", "tokens each", "tokens", "seconds", "spread", "tokens/s", "of the best", "$/M input", "one step"],
              [(r["prompts"], r["length"], r["tokens"], round(statistics.median(r["seconds"]), 3), f"{100 * (max(r['seconds']) / min(r['seconds']) - 1):.0f}%", r["tok_s"], f"{100 * r['tok_s'] / top:.0f}%",
                f"{usd / 3600 / r['tok_s'] * 1e6:.2f}", r["one_step"]) for r in pre])
    dec = sorted((r for r in steps if r["kind"] == "decode"), key=lambda r: r["requests"])
    if dec:
        a, b, c = fit([(r["requests"], r["median_s"]) for r in dec], [lambda n: 1.0, experts, lambda n: n])
        one = next((r["tok_s"] for r in dec if r["requests"] == 1), None)
        table(f"Decode{variant}: requests that write together", ["requests", "s per step", "spread", "tokens/s", "against 1 request", "tokens/s per request", "$/M output", "fit s", "experts in use"],
              [(r["requests"], r["median_s"], f"{100 * (max(r['step_s']) / min(r['step_s']) - 1):.0f}%", r["tok_s"], f"{r['tok_s'] / one:.1f}×" if one else None, round(r["tok_s"] / r["requests"], 2),
                f"{usd / 3600 / r['tok_s'] * 1e6:.2f}", round(a + b * experts(r["requests"]) + c * r["requests"], 4), f"{100 * experts(r['requests']):.0f}%") for r in dec])
        print(f"\nfit: {a:.4f} s + {b:.4f} s x experts in use + {c:.5f} s x requests; limit {1 / c:.0f} tokens/s")
    job = [r for r in steps if r["kind"] == "job"]
    if job:
        table(f"Whole jobs{variant}, 512 tokens in and 128 out", ["requests", "together", "seconds", "tokens/s", "all writing after s", "first finished s", "decode tokens/s", "steps", "$/M", "$/1,000 requests"],
              [(r["requests"], r["together"], r["seconds"], r["tok_s"], r["all_begun_s"], r["first_end_s"], r["decode_tok_s"], r["steps"], f"{usd / 3600 / r['tok_s'] * 1e6:.2f}",
                f"{usd / 3600 * r['seconds'] / r['requests'] * 1000:.2f}") for r in job])


steps = load("e36-steps.jsonl")
model([r for r in steps if "tag" not in r], "")
model([r for r in steps if r.get("tag") == "state16"], " with a 16-bit state")

# ---- the same questions with E35's FP8 run (32-bit state) ----
table("The update of the state alone, per request and step", ["state", "where", "what", "ms", "GB/s read and written"],
      [(r["state"], r["where"], r.get("what", "vLLM's update"), r["ms"], r.get("gb_s", "")) for r in load("e36-state.jsonl")])
mine = {r["step"]: r for r in load("e35-items-state16.jsonl")}
reference = os.path.join(raw, "../../E35-qwen4-bf16-high/raw/e35-items-fp8.jsonl")
if mine and os.path.exists(reference):
    ref, rows = {r["step"]: r for r in map(json.loads, open(reference))}, []
    for step in mine:
        if step in ref:
            old = {i: a == b for i, a, b in zip(ref[step]["ids"], ref[step]["answer"], ref[step]["reference"])}
            new = {i: a == b for i, a, b in zip(mine[step]["ids"], mine[step]["answer"], mine[step]["reference"])}
            assert old.keys() == new.keys()
            plus, minus = sum(new[i] and not old[i] for i in new), sum(old[i] and not new[i] for i in new)
            n = plus + minus
            p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(plus, minus) + 1)) / 2 ** n)
            rows.append((step, len(new), sum(new.values()), sum(old.values()), plus, minus, round(p, 2), round(sum(mine[step]["n"]) / len(new)), round(sum(ref[step]["n"]) / len(old))))
    table("Same questions, 16-bit against 32-bit state (E35)", ["test", "questions", "right, 16-bit", "right, 32-bit", "only 16-bit right", "only 32-bit right", "p (McNemar)", "tokens per answer, 16-bit", "32-bit"], rows)

# ---- where the time goes ----
unit = {"us": 1e-6, "ms": 1e-3, "s": 1.0}
for f in sorted(os.listdir(raw)):
    m = re.fullmatch(r"e36-profile-(.+)\.txt", f)
    if not m:
        continue
    ops, total = [], None
    for line in open(os.path.join(raw, f)):
        cols = re.split(r"\s{2,}", line.strip())
        t = re.match(r"Self CPU time total: ([\d.]+)(us|ms|s)", line)
        if t:
            total = float(t[1]) * unit[t[2]]
        if len(cols) >= 7 and re.fullmatch(r"[\d.]+%", cols[1]):
            v = re.fullmatch(r"([\d.]+)(us|ms|s)", cols[2])
            ops.append((float(cols[1][:-1]), float(v[1]) * unit[v[2]], cols[0], cols[-1]))
    if ops:
        table(f"Profile {m[1]}: {total if total is None else round(total, 2)} s in all", ["share", "seconds", "operation", "calls"],
              [(f"{p:.1f}%", round(s, 3), n, c) for p, s, n, c in sorted(ops, reverse=True)[:14]])
