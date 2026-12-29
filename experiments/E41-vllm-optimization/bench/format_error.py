"""How far are the experts' outputs from the exact result in FP8, INT8 and MXFP4? Random weights, vLLM's kernels. FP8 -> INT8 as vLLM converts it at load."""
import sys, torch
torch.ops.load_library(sys.argv[1]); C = torch.ops._C; torch.manual_seed(3); H, I, E, K, T = 2048, 512, 16, 8, 256; F8 = torch.float8_e4m3fn
def to_fp8(w):  # one scale per 128 x 128 block
    e, n, k = w.shape; b = w.view(e, n // 128, 128, k // 128, 128); s = b.abs().amax((2, 4), keepdim=True) / 448; q = (b / s).to(F8); return q.view(e, n, k), s.view(e, n // 128, k // 128), (q.float() * s).view(e, n, k)
def to_int8(w): s = w.abs().amax(2, keepdim=True) / 127; q = (w / s).round().clamp(-127, 127); return q.to(torch.int8), s.squeeze(2)
def exact(x, a, b, ids, p):
    o = torch.zeros(T, H)
    for t in range(T):
        for j in range(K): e = ids[t, j]; g, u = (a[e] @ x[t]).chunk(2); o[t] += p[t, j] * (b[e] @ (torch.nn.functional.silu(g) * u))
    return o
def run(m, x, a, b, sa, sb, bs, ids, p): o = torch.empty(T, H, dtype=torch.bfloat16); C.fused_experts_cpu(o, x, C.convert_weight_packed(a), C.convert_weight_packed(b), p, ids, m, sa, sb, None, None, None, bs, None, None, None, None, True, 0); return o.float()
for name, heavy in (("normal weights and inputs", False), ("heavy-tailed weights, a few inputs 30 times larger", True)):
    a, b = torch.randn(E, 2 * I, H) * 0.02, torch.randn(E, H, I) * 0.02; x = torch.randn(T, H)
    if heavy: a *= torch.randn_like(a).abs().add(0.3); b *= torch.randn_like(b).abs().add(0.3); x[:, :4] *= 30
    x = x.bfloat16(); ids = torch.rand(T, E).topk(K, 1).indices.int(); p = torch.softmax(torch.randn(T, K), 1); ref = exact(x.float(), a, b, ids, p); err = lambda o: f"{((o - ref).norm() / ref.norm()).item():.2%}"
    qa, sa, da = to_fp8(a); qb, sb, db = to_fp8(b); ia, ta = to_int8(da); ib, tb = to_int8(db); ja, ua = to_int8(a); jb, ub = to_int8(b)
    print(f"{name}: BF16 {err(run(0, x, a.bfloat16(), b.bfloat16(), None, None, None, ids, p))}, FP8 {err(run(2, x, qa, qb, sa, sb, [128, 128], ids, p))}, INT8 made from FP8 {err(run(1, x, ia, ib, ta, tb, None, ids, p))}, INT8 made from the original {err(run(1, x, ja, jb, ua, ub, None, ids, p))}")
