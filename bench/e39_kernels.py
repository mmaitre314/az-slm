"""E39: time the two kernels of Qwen4's sparse attention search in one build of vLLM's CPU extension, and keep what they return.

    python e39_kernels.py LIBRARY OUT.pt [REPEATS]        one line of JSON per case; OUT.pt gets the scores and picks for e39_same.py
                                                          (writing takes a few milliseconds, so those cases get 5 times as many calls)

Every case is one call as vLLM makes it. Qwen4: BF16 keys, 4 queries per token, one key per 4 tokens, pages of 160 keys. DeepSeek V4 (made-up
data in its layout): FP8 keys with a scale each, 64 weighted queries per token, pages of 64 keys, one row of the page table per token.
"""
import json
import os
import statistics
import sys
import time
import types

import torch

library, out_path, repeats = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5
torch.ops.load_library(library)
search, best = torch.ops._C.paged_mqa_logits_cpu, torch.ops._C.topk_transform_512_cpu
if os.environ.get("AMX_SEARCH_LIB"):  # the add-on of amx_search/ in place of vLLM's kernels
    vllm = types.ModuleType("vllm")  # all that the add-on needs of vLLM; the real module would load a second library
    vllm._cpu_ops = types.SimpleNamespace(paged_mqa_logits_cpu=search, topk_transform_512_cpu=best)
    sys.modules["vllm"] = vllm
    sys.path.insert(0, "/opt/azslm/amx_search")
    import amx_search

    amx_search.load()
    search, best = amx_search.search, amx_search.best
torch.manual_seed(0)
kept = {}


def run(name, q, cache, weight, visible, table, page_keys, columns, scaled, factor, row_req):
    raw = torch.empty((q.shape[0], 512), dtype=torch.int32)
    pages_out = None if row_req is not None else torch.empty_like(raw)
    times = []
    for i in range((repeats if "read" in name else 5 * repeats) + 1):  # the first call also creates the multiplication kernels
        t0 = time.perf_counter()
        scores = search(q, cache, weight, visible, table, page_keys, columns, scaled, factor, row_req)
        t1 = time.perf_counter()
        if row_req is not None:
            best(scores, visible, None, None, 0, raw)
        else:
            best(scores, visible, table, pages_out, page_keys, raw)
        times.append((t1 - t0, time.perf_counter() - t1))
    ms = [[round(1000 * t[k], 3) for t in times] for k in (0, 1)]
    print(json.dumps({"case": name, "search_ms": statistics.median(ms[0][1:]), "best_ms": statistics.median(ms[1][1:]), "first_ms": ms[0][0],
                      "search_all": ms[0][1:], "best_all": ms[1][1:]}), flush=True)
    rows = torch.linspace(0, q.shape[0] - 1, min(64, q.shape[0])).long()  # enough rows to compare, not gigabytes
    kept[name] = (visible[rows].clone(), [scores[r, : int(visible[r])].clone() for r in rows], raw[rows].clone())


def qwen4(name, rows, keys, requests=1, prefill=False, mixed=False):
    """`rows` tokens; each of the requests has its own pages, and tokens are spread over the requests in order. mixed: lengths from almost 0 to `keys`."""
    page_keys = 160
    per_req = -(-keys // page_keys)
    # keys that resemble each other a little, as real ones do: noise around a few directions
    cache = torch.randn(per_req * requests, page_keys * 128).mul_(0.7).add_(torch.randn(1, page_keys * 128), alpha=0.3).to(torch.bfloat16)
    table = torch.randperm(per_req * requests).view(requests, per_req).to(torch.int32)
    q = torch.randn(rows, 4, 128).to(torch.bfloat16)
    visible = (torch.arange(rows) - rows + 1).div(4, rounding_mode="floor").add(keys).clamp(min=0).to(torch.int32) if prefill else torch.full((rows,), keys, dtype=torch.int32)
    if mixed:
        visible = (torch.rand(rows) * keys).long().clamp(min=600).to(torch.int32)
    run(name, q, cache, None, visible, table, page_keys, keys, False, 128**-0.5, (torch.arange(rows) % requests).sort().values.to(torch.int32))


def deepseek(name, rows, keys, requests=1):
    page_keys, heads = 64, 64
    per_req = -(-keys // page_keys)
    cache = torch.empty(per_req * requests, page_keys * 132, dtype=torch.uint8)
    cache[:, : page_keys * 128] = torch.randn(per_req * requests, page_keys * 128).to(torch.float8_e4m3fn).view(torch.uint8)
    cache[:, page_keys * 128 :] = (torch.rand(per_req * requests, page_keys) * 0.05 + 0.01).view(torch.uint8)
    of_req = torch.randperm(per_req * requests).view(requests, per_req).to(torch.int32)
    table = of_req[(torch.arange(rows) % requests).sort().values].contiguous()
    q = torch.randn(rows, heads, 128).to(torch.float8_e4m3fn)
    run(name, q, cache, torch.rand(rows, heads) * 0.1, torch.full((rows,), keys, dtype=torch.int32), table, page_keys, keys, True, 1.0, None)


CASES = {
    "read 16k": lambda n: qwen4(n, 8192, 4096, prefill=True),
    "read 131k": lambda n: qwen4(n, 1024, 32768, prefill=True),
    "read 1M": lambda n: qwen4(n, 128, 262144, prefill=True),
    "write, 1 request, 1M": lambda n: qwen4(n, 1, 262144),
    "write, 1 request, 16k": lambda n: qwen4(n, 1, 4096),
    "write, 64 requests, 40k each": lambda n: qwen4(n, 64, 10000, requests=64),
    "write, 256 requests, 7k each": lambda n: qwen4(n, 256, 1750, requests=256),
    "write, 64 requests, same 1M": lambda n: qwen4(n, 64, 262144),
    "write, 64 requests, up to 40k": lambda n: qwen4(n, 64, 10000, requests=64, mixed=True),
    "write, 256 requests, up to 7k": lambda n: qwen4(n, 256, 1750, requests=256, mixed=True),
    "write, 8 requests, up to 262k": lambda n: qwen4(n, 8, 65536, requests=8, mixed=True),
    "deepseek, read 32k keys": lambda n: deepseek(n, 128, 32768),
    "deepseek, write, 16 requests, 8k keys": lambda n: deepseek(n, 16, 8192, requests=16),
    "deepseek, write, 1 request, 32k keys": lambda n: deepseek(n, 1, 32768),
}
for name, case in CASES.items():
    if name.startswith(tuple(os.environ.get("CASES", "").split(","))):  # CASES=write,read: only these
        case(name)
torch.save(kept, out_path)
