#!/usr/bin/env python3
"""Time single operators of vLLM's Qwen4 CPU path with the real sizes. ops.py LIB OP TOKENS[,TOKENS...] [threads]
OP: moe (router, 256 FP8 experts, shared expert), hc (hyper-connection mix), dense (the large projections, oneDNN)"""
import json, os, sys, time
import torch
lib, op, tokens = sys.argv[1], sys.argv[2], [int(t) for t in sys.argv[3].split(",")]
threads = int(sys.argv[4]) if len(sys.argv) > 4 else 2
torch.set_num_threads(threads); torch.ops.load_library(lib); C = torch.ops._C; torch.manual_seed(1)
H, I, E = 2048, 512, 256
tag = {k: v for k, v in os.environ.items() if k.startswith(("VLLM_LAB", "THP"))}
def timed(f, flop, name, n):
    if VARIANTS: return paired(f, flop, name, n)
    f(); ts = []; total = time.perf_counter()
    while len(ts) < 3 or (time.perf_counter() - total < 3 and len(ts) < 40):
        t = time.perf_counter(); out = f(); ts.append(time.perf_counter() - t)
    ts.sort(); b = ts[0]
    print(json.dumps({"op": name, "tokens": n, "ms": round(b * 1e3, 2), "median_ms": round(ts[len(ts) // 2] * 1e3, 2), "gflops": round(flop / b / 1e9), **tag}), flush=True)
    return out
VARIANTS = [dict(kv.split("=") for kv in v.split(",") if kv) for v in os.environ.get("AB", "").split(";")] if os.environ.get("AB") is not None else None
def paired(f, flop, name, n, budget=float(os.environ.get("BUDGET", 25))):
    """Run the variants in turn, again and again, in one process, and compare each round with the first variant."""
    keys = {k for v in VARIANTS for k in v}; ts = [[] for _ in VARIANTS]; begin = time.perf_counter()
    def put(v):
        for k in keys: os.environ.pop(k, None)
        os.environ.update(v)
    for v in VARIANTS: put(v); f()
    while len(ts[0]) < 5 or (time.perf_counter() - begin < budget and len(ts[0]) < 200):
        for i, v in enumerate(VARIANTS):
            put(v); t = time.perf_counter(); f(); ts[i].append(time.perf_counter() - t)
    med = lambda x: sorted(x)[len(x) // 2]
    for i, v in enumerate(VARIANTS):
        r = sorted(a / b for a, b in zip(ts[0], ts[i]))
        print(json.dumps({"op": name, "tokens": n, "variant": ",".join(f"{k.replace('VLLM_LAB_', '')}={x}" for k, x in v.items()) or "vllm", "rounds": len(r), "ms": round(min(ts[i]) * 1e3, 2), "median_ms": round(med(ts[i]) * 1e3, 2),
                          "gflops": round(flop / med(ts[i]) / 1e9), "speedup": round(med(r), 3), "q25_q75": [round(r[len(r) // 4], 3), round(r[3 * len(r) // 4], 3)]}), flush=True)
def fp8(*shape):
    w = torch.randint(0, 256, shape, dtype=torch.uint8); w[(w & 127) == 127] ^= 1; return w.view(torch.float8_e4m3fn)
if op == "moe":
    router = C.convert_weight_packed((torch.randn(E, H) * 0.05).bfloat16())
    w13, w2 = C.convert_weight_packed(fp8(E, 2 * I, H)), C.convert_weight_packed(fp8(E, H, I))
    s13, s2 = torch.full((E, 2 * I // 128, H // 128), 2e-3), torch.full((E, H // 128, I // 128), 2e-3)
    gu, dn, g = C.convert_weight_packed((torch.randn(2 * I, H) * 0.02).bfloat16()), C.convert_weight_packed((torch.randn(H, I) * 0.02).bfloat16()), (torch.randn(H) * 0.02).bfloat16()
    for n in tokens:
        x = torch.randn(n, H).bfloat16()
        out = timed(lambda: C.qwen_moe_cpu(x, router, w13, w2, s13, s2, [128, 128], 8, gu, dn, g), 2.0 * n * (8 * 3 * H * I + 3 * H * I + H * E), "moe", n)
        if os.environ.get("SAVE"): torch.save(out, f"{os.environ['SAVE']}-{n}.pt")
elif op == "hc":
    S, W, R = 4, 4 * H, 256
    down, up, norm = C.convert_weight_packed((torch.randn(272, W) * 0.02).bfloat16()), C.convert_weight_packed((torch.randn(W, R) * 0.1).bfloat16()), (torch.randn(W) * 0.1).bfloat16()
    for n in tokens:
        hid, blk, inj = torch.randn(n, W).bfloat16(), torch.randn(n, H).bfloat16(), torch.randn(n, S).bfloat16()
        timed(lambda: C.hc_gated_residual_mix_cpu(hid, blk, inj, norm, down, up, S, R, 1e-6, S), 2.0 * n * W * (272 + R), "hc", n)
