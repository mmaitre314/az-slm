#!/usr/bin/env python3
"""E36: chart of tokens per second by tokens computed in one step, for prefill and decode, as SVG.   e36_chart.py RAW_DIR OUT.svg"""
import json
import math
import sys

everything = [json.loads(line) for line in open(f"{sys.argv[1]}/e36-steps.jsonl")]
rows = [r for r in everything if "tag" not in r]
small = [(r["requests"], r["decode_tok_s"]) for r in everything if r.get("tag") == "state16" and r["kind"] == "job"]  # drawn as a ring
prefill = sorted((r["tokens"], r["tok_s"], r["prompts"]) for r in rows if r["kind"] == "prefill")
decode = {r["requests"]: r["tok_s"] for r in rows if r["kind"] == "decode"}
for r in rows:  # beyond the ladder: the largest whole job, while all its requests write
    if r["kind"] == "job" and r["requests"] > max(decode) and r["decode_tok_s"]:
        decode[r["requests"]] = r["decode_tok_s"]
decode = sorted((n, v, n) for n, v in decode.items())

W, H, L, R, T, B = 760, 440, 56, 28, 84, 60
INK, SOFT, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#ececec", "#c9c9c9", "#257de0", "#f47230"
last, top = prefill[-1][0], math.ceil(max(v for _, v, _ in prefill) * 1.08 / 100) * 100
X = lambda n: L + 12 + (W - L - R - 24) * math.log2(n) / math.log2(last)
Y = lambda v: H - B - (H - B - T) * v / top
many = lambda n, word: f"{n:,} {word}{'' if n == 1 else 's'}"


def text(x, y, s, size=12, color=INK, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d" '
       'font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
       '<title id="t">Tokens per second by the number of tokens computed in one step</title>',
       '<desc id="d">Prefill: ' + ", ".join(f"{n} tokens {v:.0f}" for n, v, _ in prefill) + ". Decode: " + ", ".join(f"{many(n, 'request')} {v:.0f}" for n, v, _ in decode)
       + "".join(f", with a 16-bit state {many(n, 'request')} {v:.0f}" for n, v in small) + "</desc>",
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
       text(L - 40, 30, "What counts is how many tokens share a step", 17, weight=600),
       text(L - 40, 51, "Tokens per second, Qwen4-35B-A3B FP8 on 8 CPU cores (Standard_E16ds_v6)", 13, SOFT)]
for v in range(0, top + 1, 100):
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{AXIS if v == 0 else GRID}" stroke-width="1"/>' + text(L - 8, Y(v) + 4, v, color=SOFT, anchor="end"))
out += [text(X(4 ** k), H - B + 20, f"{4 ** k:,}", color=SOFT, anchor="middle") for k in range(9) if 4 ** k <= last]
out.append(text((L + W - R) / 2, H - 12, "Tokens computed in one step", 13, SOFT, "middle"))
for pts, color in ((prefill, BLUE), (decode, ORANGE)):
    out.append(f'<polyline points="{" ".join(f"{X(n):.1f},{Y(v):.1f}" for n, v, _ in pts)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    out += [f'<circle cx="{X(n):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="2"/>' for n, v, _ in pts]
best = max(prefill, key=lambda r: r[1])[0]
for n, v, k in prefill:  # selected values: the best one above the line, others below it
    if n == best:
        out.append(text(X(n), Y(v) - 13, f"{many(k, 'prompt')}: {v:.0f}", anchor="middle"))
    elif n == last:
        out.append(text(X(n) + 6, Y(v) + 22, f"{many(k, 'prompt')}: {v:.0f}", anchor="end"))
    elif n in (512, 4096):
        out.append(text(X(n) + 8, Y(v) + 17, f"{many(k, 'prompt')}{' of 512 tokens' if k == 1 else ''}: {v:.0f}"))
for n, v, k in decode:
    if n in (1, 64, 256):
        out.append(text(X(n) + (0 if n == 1 else 8), Y(v) + (-12 if n == 1 else 17), f"{many(k, 'request')}: {v:.0f}"))
    elif n == decode[-1][0]:
        out.append(text(X(n) + 10, Y(v) + (7 if small else 3), f"{many(k, 'request')}: {v:.0f}"))
for n, v in small:
    out.append(f'<line x1="{X(decode[-1][0]):.1f}" y1="{Y(decode[-1][1]):.1f}" x2="{X(n):.1f}" y2="{Y(v):.1f}" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="4 3"/>'
               f'<circle cx="{X(n):.1f}" cy="{Y(v):.1f}" r="4" fill="#ffffff" stroke="{ORANGE}" stroke-width="2"/>' + text(X(n) + 10, Y(v) + 1, f"{many(n, 'request')}, 16-bit state: {v:.0f}"))
for x, y, color, name in ((X(16) - 34, Y(330), BLUE, "Reading prompts (prefill)"), (L + 12, Y(145), ORANGE, "Writing answers (decode)")):
    out.append(f'<line x1="{x:.1f}" x2="{x + 18:.1f}" y1="{y - 4:.1f}" y2="{y - 4:.1f}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>' + text(x + 25, y, name, 13, weight=600))
out.append("</svg>")
open(sys.argv[2], "w").write("\n".join(out) + "\n")
