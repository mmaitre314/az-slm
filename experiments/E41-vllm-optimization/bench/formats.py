"""The routed experts of one Qwen4 layer in different number formats, same tokens and same routing. formats.py LIB TOKENS"""
import json, os, sys, time, torch
N = int(os.environ.get("THREADS", 2)); torch.set_num_threads(N); torch.ops.load_library(sys.argv[1]); C = torch.ops._C; torch.manual_seed(1)
H, I, E, K = 2048, 512, 256, 8; names = os.environ.get("FORMATS", "fp8,mxfp4,int8").split(","); med = lambda x: sorted(x)[len(x) // 2]
def fp8(*s):
    w = torch.randint(0, 256, s, dtype=torch.uint8); w[(w & 127) == 127] ^= 1; return w.view(torch.float8_e4m3fn)
def make(name):
    if name == "bf16": return C.convert_weight_packed((torch.randn(E, 2 * I, H) * 0.02).bfloat16()), C.convert_weight_packed((torch.randn(E, H, I) * 0.02).bfloat16()), None, None, None, 0
    if name == "fp8": return C.convert_weight_packed(fp8(E, 2 * I, H)), C.convert_weight_packed(fp8(E, H, I)), torch.full((E, 8, 16), 2e-3), torch.full((E, 16, 4), 2e-3), [128, 128], 2
    if name == "mxfp4":
        r = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8); c = lambda *s: torch.full(s, 121, dtype=torch.uint8)
        return C.convert_weight_packed(r(E, 2 * I, H // 2)), C.convert_weight_packed(r(E, H, I // 2)), C.convert_scale_packed(c(E, 2 * I, H // 32)), C.convert_scale_packed(c(E, H, I // 32)), None, 4
    if name == "int8": return C.convert_weight_packed(torch.randint(-127, 128, (E, 2 * I, H), dtype=torch.int8)), C.convert_weight_packed(torch.randint(-127, 128, (E, H, I), dtype=torch.int8)), torch.full((E, 2 * I), 2e-4), torch.full((E, H), 2e-4), None, 1
def int4(groups):
    from vllm.model_executor.layers.fused_moe.experts.cpu_moe import prepare_int4_moe_layer_for_cpu as f
    r = lambda *s: torch.randint(-2**31, 2**31 - 1, s, dtype=torch.int32); sc = lambda *s: torch.full(s, 3e-3, dtype=torch.bfloat16)
    a, b, s, t, z, y = f(r(E, H // 8, 2 * I), r(E, I // 8, H), sc(E, H // groups, 2 * I), sc(E, I // groups, H)); return a, b, s, t, None, 3, z, y
w = {n: (int4(int(n[5:])) if n.startswith("int4") else make(n)) for n in names}
for n in names: print(n, f"{sum(t.numel() * t.element_size() for t in w[n][:4] if t is not None) / 1e6:.0f} MB per layer", flush=True)
for T in [int(t) for t in sys.argv[2].split(",")]:
    x = torch.randn(T, H).bfloat16(); ids = torch.rand(T, E).topk(K, dim=1).indices.int(); p = torch.softmax(torch.randn(T, K), 1); out = torch.empty_like(x)
    def run(n): a, b, s, t, bs, m, *z = w[n]; z = z or [None, None]; C.fused_experts_cpu(out, x, a, b, p, ids, m, s, t, z[0], z[1], None, bs, None, None, None, None, True, 0)
    ts = {n: [] for n in names}; [run(n) for n in names]; t0 = time.perf_counter()
    while len(ts[names[0]]) < 5 or (time.perf_counter() - t0 < 12 and len(ts[names[0]]) < 100):
        for n in names: t = time.perf_counter(); run(n); ts[n].append(time.perf_counter() - t)
    for n in names: print(json.dumps({"tokens": T, "format": n, "median_ms": round(med(ts[n]) * 1e3, 1), "against_first": round(med([a / b for a, b in zip(ts[names[0]], ts[n])]), 2), "gflops": round(2 * T * K * 3 * H * I / med(ts[n]) / 1e9)}), flush=True)
