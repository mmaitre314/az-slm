"""E39: the choice of the 512 best with scores that ascend, so that every score beats all before it: the worst case for a cutoff and for a heap.

    python e39_worst.py LIBRARY         one line of JSON per order of the scores
"""
import json
import statistics
import sys
import time

import torch

torch.ops.load_library(sys.argv[1])
torch.manual_seed(0)
rows, keys = 1024, 32768
for order in ("random", "ascending", "all equal"):
    scores = torch.rand(rows, keys)
    scores = scores.sort(dim=1).values if order == "ascending" else torch.ones_like(scores) if order == "all equal" else scores
    seen, out, ms = torch.full((rows,), keys, dtype=torch.int32), torch.empty((rows, 512), dtype=torch.int32), []
    for _ in range(6):
        t0 = time.perf_counter()
        torch.ops._C.topk_transform_512_cpu(scores, seen, None, None, 0, out)
        ms.append(round(1000 * (time.perf_counter() - t0), 2))
    print(json.dumps({"order": order, "rows": rows, "keys": keys, "median_ms": statistics.median(ms[1:]), "all_ms": ms, "sum": int(out.long().sum())}), flush=True)
