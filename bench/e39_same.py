"""E39: do two builds return the same? Compares what e39_kernels.py kept.   python e39_same.py BASE.pt NEW.pt"""
import json
import sys

import torch

base, new = (torch.load(p) for p in sys.argv[1:3])
for name, (visible, scores, picks) in base.items():
    _, scores2, picks2 = new[name]
    off = max(float((a - b).abs().max() / a.abs().max()) for a, b in zip(scores, scores2))
    lost = sum(len(set(a.tolist()) - set(b.tolist())) for a, b in zip(picks, picks2))
    print(json.dumps({"case": name, "rows": len(visible), "largest difference of a score, relative to the row's largest": float(f"{off:.2g}"),
                      "rows with the same picks": sum(set(a.tolist()) == set(b.tolist()) for a, b in zip(picks, picks2)), "picks that differ": lost,
                      "same order": bool(torch.equal(picks, picks2))}))
