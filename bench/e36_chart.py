#!/usr/bin/env python3
"""E36: chart of tokens per second by requests in the batch, as SVG.   e36_chart.py RAW_DIR OUT.svg"""
import json
import math
import sys

rows = [r for r in map(json.loads, open(f"{sys.argv[1]}/e36-steps.jsonl")) if "tag" not in r]
prefill = [(r["prompts"], r["tok_s"]) for r in rows if r["kind"] == "prefill" and r["length"] == 512]
decode = {r["requests"]: r["tok_s"] for r in rows if r["kind"] == "decode"}
for r in rows:  # beyond the ladder: the largest whole job, while all its requests write
    if r["kind"] == "job" and r["requests"] > max(decode) and r["decode_tok_s"]:
        decode[r["requests"]] = r["decode_tok_s"]
decode = sorted(decode.items())

W, H, L, R, T, B = 760, 430, 56, 24, 84, 58
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#ececec", "#c9c9c9"
last = max(decode[-1][0], prefill[-1][0])
top = math.ceil(max(v for _, v in prefill + decode) * 1.08 / 100) * 100
X = lambda n: L + 10 + (W - L - R - 34) * math.log2(n) / math.log2(last)
Y = lambda v: H - B - (H - B - T) * v / top
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d" '
       'font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
       '<title id="t">Tokens per second by batch size</title>',
       '<desc id="d">' + "; ".join(f"{name}: " + ", ".join(f"{n} requests {v:.0f} tokens per second" for n, v in pts) for name, pts in (("Prefill", prefill), ("Decode", decode))) + "</desc>",
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
       f'<text x="{L - 40}" y="30" font-size="17" font-weight="600" fill="{INK}">Reading prompts hardly needs a batch, writing answers does</text>',
       f'<text x="{L - 40}" y="51" font-size="13" fill="{SOFT}">Tokens per second, Qwen4-35B-A3B FP8 on 8 CPU cores (Standard_E16ds_v6), prompts of 512 tokens</text>']
step = 100 if top <= 800 else 200
for v in range(0, top + 1, step):
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{AXIS if v == 0 else GRID}" stroke-width="1"/>'
               f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" font-size="12" fill="{SOFT}" text-anchor="end">{v}</text>')
ticks = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256) if n <= last] + ([last] if last > 256 else [])
for n in ticks:
    out.append(f'<text x="{X(n):.1f}" y="{H - B + 20}" font-size="12" fill="{SOFT}" text-anchor="middle">{n}</text>')
out.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 12}" font-size="13" fill="{SOFT}" text-anchor="middle">Requests in the batch</text>')
for name, pts, color, at, shift in (("Reading prompts (prefill)", prefill, "#257de0", 8, 32), ("Writing answers (decode)", decode, "#f47230", 4, -44)):
    out.append(f'<polyline points="{" ".join(f"{X(n):.1f},{Y(v):.1f}" for n, v in pts)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    out += [f'<circle cx="{X(n):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="2"/>' for n, v in pts]
    for n, v in pts:
        if n in (1, 64, 128, 256, last):
            out.append(f'<text x="{X(n):.1f}" y="{Y(v) - 12:.1f}" font-size="12" font-weight="600" fill="{INK}" text-anchor="middle">{v:.0f}</text>')
    x, y = X(at), Y(dict(pts)[at]) + shift  # the name, next to a coloured line key
    out.append(f'<line x1="{x - 14:.1f}" x2="{x + 4:.1f}" y1="{y - 4:.1f}" y2="{y - 4:.1f}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>'
               f'<text x="{x + 11:.1f}" y="{y:.1f}" font-size="13" fill="{INK}">{name}</text>')
out.append("</svg>")
open(sys.argv[2], "w").write("\n".join(out) + "\n")
