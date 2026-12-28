#!/usr/bin/env python3
"""E36: vLLM's own BF16 matrix multiplication with weights that don't fit into the caches, for more and more input rows.

One input row is what one token brings along. With 1 row every weight is loaded for a single multiplication; with 512 rows
it is used 512 times before the next one is needed. Runs inside the vLLM container; prints one JSON line per row count.
"""
import argparse
import json
import time

import torch
import vllm._C  # noqa: F401  (registers torch.ops._C)

ap = argparse.ArgumentParser()
ap.add_argument("--gib", type=int, default=4, help="GiB of weights")
a = ap.parse_args()

OUT, IN = 4096, 2048  # one matrix: 16 MiB in BF16
if hasattr(torch.cpu, "_init_amx"):
    torch.cpu._init_amx()
with torch.inference_mode():
    plain = (torch.rand(OUT, IN) * 1e-3).to(torch.bfloat16)
    weights = [torch.ops._C.convert_weight_packed(plain) for _ in range(a.gib * 1024 // 16)]
    n = len(weights) * OUT * IN
    for rows in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        x = torch.rand(rows, IN).to(torch.bfloat16)
        y = torch.empty(rows, OUT, dtype=torch.bfloat16)
        best = 1e9
        for _ in range(4):
            t = time.perf_counter()
            for w in weights:
                torch.ops._C.weight_packed_linear(y, x, w, None, True)
            best = min(best, time.perf_counter() - t)
        print(json.dumps({"test": "vllm", "threads": torch.get_num_threads(), "rows": rows, "tflops": round(2 * rows * n / best / 1e12, 3),
                          "weights_gb_s": round(2 * n / best / 1e9, 1)}), flush=True)
