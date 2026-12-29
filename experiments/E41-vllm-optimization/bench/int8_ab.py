import json, os, sys, time, torch
N = int(os.environ.get("THREADS", 2)); torch.set_num_threads(N); torch.ops.load_library(sys.argv[1]); C = torch.ops._C; torch.manual_seed(1); H, I, E, K = 2048, 512, 256, 8
w13, w2 = C.convert_weight_packed(torch.randint(-127, 128, (E, 2 * I, H), dtype=torch.int8)), C.convert_weight_packed(torch.randint(-127, 128, (E, H, I), dtype=torch.int8)); s, t = torch.full((E, 2 * I), 2e-4), torch.full((E, H), 2e-4)
V = [{}, {"VLLM_LAB_MOE": "2"}, {"VLLM_LAB_MOE": "3"}, {"VLLM_LAB_MOE": "3", "VLLM_LAB_RUN": "16"}, {"VLLM_LAB_MOE": "3", "VLLM_LAB_RUN": "4"}]; med = lambda x: sorted(x)[len(x) // 2]
def put(v): [os.environ.pop(k, None) for k in ("VLLM_LAB_MOE", "VLLM_LAB_RUN")]; os.environ.update(v)
for T in (64, 256, 608, 4096, 16384):
    x = torch.randn(T, H).bfloat16(); ids = torch.rand(T, E).topk(K, dim=1).indices.int(); p = torch.softmax(torch.randn(T, K), 1); out = torch.empty_like(x); res = []
    def run(): C.fused_experts_cpu(out, x, w13, w2, p, ids, 1, s, t, None, None, None, None, None, None, None, None, True, 0)
    for v in V: put(v); run(); res.append(out.clone())
    ts = [[] for _ in V]; t0 = time.perf_counter()
    while len(ts[0]) < 6 or (time.perf_counter() - t0 < 10 and len(ts[0]) < 100):
        for i, v in enumerate(V): put(v); a = time.perf_counter(); run(); ts[i].append(time.perf_counter() - a)
    for i, v in enumerate(V): print(T, " ".join(f"{k[9:]}={x}" for k, x in v.items()) or "vllm", f"{med(ts[i])*1e3:.1f} ms  {2*T*K*3*H*I/med(ts[i])/1e9:.0f} GFLOPS  speedup {med([a/b for a, b in zip(ts[0], ts[i])]):.2f}  same result: {torch.equal(res[0], res[i])}", flush=True)
