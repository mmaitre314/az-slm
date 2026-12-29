"""vLLM's own operator for the state update in decode, with the lab switch VLLM_LAB_STATE, compared in turn in one process."""
import json, os, sys, time, torch
N = int(os.environ.get("THREADS", 2)); torch.set_num_threads(N); torch.ops.load_library(sys.argv[1]); H, D, BF = 32, 128, torch.bfloat16
VAR = ["", "1", "1024", "2048", "4096"]
with torch.inference_mode():
    torch.manual_seed(0); al, dt = torch.zeros(H, dtype=BF), torch.zeros(H, dtype=BF)
    def given(n): return [torch.randn(1, n, 16 if i < 2 else H, D).to(BF) for i in range(3)] + [torch.randn(n, H).to(BF) for _ in range(2)], torch.arange(n, dtype=torch.int32), torch.arange(n + 1, dtype=torch.int32)
    def up(st, g):
        (q, k, v, a, b), sl, cu = g; return torch.ops._C.fused_sigmoid_gating_delta_rule_update_cpu(al, dt, q, k, v, a, b, st, sl, cu, True, 1.0, 20.0)
    def put(v): os.environ.pop("VLLM_LAB_STATE", None); v and os.environ.update(VLLM_LAB_STATE=v)
    for name, ty, layers in (("FP32", torch.float32, 10), ("BF16", BF, 20)):
        n = 64; g = given(n); base = (torch.rand(n, H, D, D) * 0.1).to(ty); outs = []
        for v in VAR[:4]:
            put(v); s = base.clone(); o = [up(s, g).clone() for _ in range(3)]; outs.append((s, o))
        same = [torch.equal(outs[0][0], x[0]) and all(torch.equal(a, b) for a, b in zip(outs[0][1], x[1])) for x in outs[1:]]
        st = [base.clone() for _ in range(layers)]; ts = {v: [] for v in VAR}; small = base[:4].clone(); gs = given(4); tc = {v: [] for v in VAR}
        for r in range(12):
            for v in VAR:
                put(v); t = time.perf_counter()
                for s in st: up(s, g)
                ts[v].append((time.perf_counter() - t) / layers / n)
                t = time.perf_counter()
                for _ in range(100): up(small, gs)
                tc[v].append((time.perf_counter() - t) / 400)
        med = lambda x: sorted(x)[len(x) // 2]
        for v in VAR:
            sp = sorted(a / b for a, b in zip(ts[""][1:], ts[v][1:]))
            print(json.dumps({"state": name, "variant": {"": "vllm", "1": "rows"}.get(v, f"rows, {v} bytes ahead"), "from_memory_ms": round(med(ts[v][1:]) * 30 * N / 8 * 1e3, 3), "in_cache_ms": round(med(tc[v][1:]) * 30 * N / 8 * 1e3, 3), "speedup": round(med(sp), 2), "q25_q75": [round(sp[len(sp)//4], 2), round(sp[3*len(sp)//4], 2)]}), flush=True)
        print(name, "same results as vLLM, bit for bit:", same, flush=True)
