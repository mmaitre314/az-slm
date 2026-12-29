#!/usr/bin/env python3
"""From the small model's measured steps to E36's whole job. Prints every prediction that the documents quote.

  python3 project.py          reads ../results; RUNS and OPS point to other folders (from run_engine.sh and run_ops.sh)

1. scale40.py scales each part of a step to 40 layers. Times are seconds on 2 cores; a quarter of that is the prediction for 8 cores.
2. Prefill: E36's 625 tokens/s times the ratio of the scaled steps.
3. Decode with 608 requests: the small model explains 2.28 of E36's 2.50 s per step. The rest stays constant.
4. Job: 512 tokens in, 128 out, relative to E36's 475 tokens/s.
"""
import glob, json, os, statistics as st
from scale40 import step

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("RUNS", f"{HERE}/../results/engine")
OPS = os.environ.get("OPS", f"{HERE}/../results")
KINDS = {"a": "vLLM", "b": "variants", "c": "INT8", "d": "INT8 + variants"}
# E36, 16-bit state: prefill and decode in tokens/s, whole job, and seconds per decode step by number of requests
E36_PREFILL, E36_DECODE, E36_JOB = 625.4, 242.76, 474.5
E36_STEP = {64: 0.5117, 192: 1.0706, 256: 1.2798, 608: 608 / E36_DECODE}
PRICE = {"E16ds_v6": 1.326, "E16s_v6": 1.088}  # $ per hour, all-in, from the user's cost table

def job(prefill, decode):
    return E36_JOB * (512 / E36_PREFILL + 128 / E36_DECODE) / (512 / prefill + 128 / decode)

def median(prefix, name, want, repeats):
    r = [step(glob.glob(f"{RUNS}/{prefix}{i}/prof/{name}_*.json.gz")[0], want) for i in range(1, repeats + 1)]
    return {k: st.median(x[k] for x in r) for k in r[0]}

def show(name, parts):
    t = sum(parts.values()); print(f"  {name:16s} {t:6.2f}  " + "  ".join(f"{k} {v:.2f} ({v/t:.0%})" for k, v in parts.items()))

print("Prefill, 16,384 tokens in a step (2 layers, 64 experts), scaled")
prefill = {name: median("p" + k, "prefill-16384", "(16384)", 3) for k, name in KINDS.items()}
for name, parts in prefill.items(): show(name, parts)

print("Decode, scaled. Sparse attention and output layer come from other runs and don't change.")
decode = {}
for n in (256, 608):
    for k, name in KINDS.items():
        parts = median("g" + k, f"decode-{n}", f"generation_{n}({n})", 2)
        parts["sparse attention"] = (10 * 0.0093 + 0.032 * 4) * n / 256; parts["output layer"] = 0.0186 * 248320 / 32000 * n / 256
        decode[n, name] = parts; show(f"{n} {name}", parts)

P0, REST = sum(prefill["vLLM"].values()), E36_STEP[608] - sum(decode[608, "vLLM"].values()) / 4
rates = lambda p, d: (E36_PREFILL * P0 / p, 608 / (d / 4 + REST))

print("Whole job with 608 requests")
for name in KINDS.values():
    p, d = rates(sum(prefill[name].values()), sum(decode[608, name].values())); j = job(p, d)
    print(f"  {name:16s} prefill {p:4.0f} ({p/E36_PREFILL:.2f}x)  decode {d:4.0f} ({d/E36_DECODE:.2f}x)  job {j:4.0f} tok/s ({j/E36_JOB:.2f}x)  " + "  ".join(f"${v/(j*3600)*1e6:.2f} per million on {k}" for k, v in PRICE.items()))

print("One change at a time")
for base, new in (("vLLM", "variants"), ("INT8", "INT8 + variants")):
    p, d = prefill[base], decode[608, base]; q, e = prefill[new], decode[608, new]; p0, d0 = rates(sum(p.values()), sum(d.values()))
    changes = [("one task per expert", ("experts",)), ("hyper-connections", ("hyper-connections",)), ("state update", ("linear attention",))]
    for name, keys in changes:
        dp = sum(q[k] - p[k] for k in keys) if name != "state update" else 0; p1, d1 = rates(sum(p.values()) + dp, sum(d.values()) + sum(e[k] - d[k] for k in keys))
        print(f"  on top of {base:5s} {name:20s} prefill {p1/p0:.3f}x  decode {d1/d0:.3f}x  job {job(p1, d1)/job(p0, d0):.3f}x")

print("704 requests instead of 608")
per = (E36_STEP[608] - E36_STEP[256]) / 352; d = 704 / (E36_STEP[608] + 96 * per)
print(f"  {per*1e3:.2f} ms per further request, decode {d:.0f}, job {job(E36_PREFILL, d)/E36_JOB - 1:+.1%}")

print("4-bit experts (MXFP4) on D16s_v6, 64 GiB, $0.836 per hour, 185 requests")
ms = {(f, r["format"], r["tokens"]): r["median_ms"] for f in ("vllm", "variant") for r in map(json.loads, filter(lambda l: l[0] == "{", open(f"{OPS}/formats-{f}.txt")))}
at = lambda f, q, n=185: ms[f, q, 64] + (ms[f, q, 256] - ms[f, q, 64]) * (n - 64) / 192
now = E36_STEP[192] - 7 * (E36_STEP[256] - E36_STEP[192]) / 64
for f in ("vllm", "variant"):
    p = P0 + (ms[f, "mxfp4", 16384] - ms["vllm", "fp8", 16384]) * 40 / 1e3; d = now + (at(f, "mxfp4") - at("vllm", "fp8")) * 10 / 1e3
    if f == "variant": p += prefill["variants"]["hyper-connections"] - prefill["vLLM"]["hyper-connections"]; d -= 0.30e-3 * 185
    j = job(E36_PREFILL * P0 / p, 185 / d); print(f"  {f:8s} job {j:.0f} tok/s, ${0.836/(j*3600)*1e6:.2f} per million")
