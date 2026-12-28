#!/usr/bin/env python3
"""E37: charts as SVG.   e37_chart.py RAW_DIR READING.svg FITS.svg

READING.svg  tokens per second while a prompt is read, by the number of tokens before it, with vLLM's search and with the faster one
FITS.svg     the longest context for each request, by the number of requests at once (calculated; a ring marks what was run)
"""
import glob
import json
import math
import sys

rows = [json.loads(line) for path in sorted(glob.glob(f"{sys.argv[1]}/*/e37-speed.jsonl")) for line in open(path)]
W, H, L, R, T, B = 760, 440, 64, 28, 84, 60
INK, SOFT, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#ececec", "#c9c9c9", "#257de0", "#f47230"


def text(x, y, s, size=12, color=INK, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def page(title, sub, desc, body, name):
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d" '
            'font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">', f'<title id="t">{title}</title>', f'<desc id="d">{desc}</desc>',
            f'<rect width="{W}" height="{H}" fill="#ffffff"/>', text(L - 48, 30, title, 17, weight=600), text(L - 48, 51, sub, 13, SOFT)]
    open(name, "w").write("\n".join(head + body + ["</svg>"]) + "\n")


def line(pts, color, dash=""):
    return (f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"'
            + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")


def dot(x, y, color):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="2"/>'


def key(x, y, color, name):
    return f'<line x1="{x:.1f}" x2="{x + 18:.1f}" y1="{y - 4:.1f}" y2="{y - 4:.1f}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>' + text(x + 25, y, name, 13, weight=600)


# ---- reading ----
data = {w: sorted((r["depth"] + r["tokens"] / 2, r["tok_s"], r["depth"]) for r in rows if r["kind"] == "read" and r["search"] == w and r["tokens"] == 8000) for w in ("vllm", "amx")}
top = math.ceil(max(v for d in data.values() for _, v, _ in d) * 1.06 / 100) * 100
X = lambda n: L + 10 + (W - L - R - 30) * n / 1048576
Y = lambda v: H - B - (H - B - T) * v / top
body = []
for v in range(0, top + 1, 100):
    body.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{AXIS if v == 0 else GRID}" stroke-width="1"/>' + text(L - 8, Y(v) + 4, v, color=SOFT, anchor="end"))
body += [text(X(n * 1024), H - B + 20, s, color=SOFT, anchor="middle") for n, s in ((0, "0"), (256, "256K"), (512, "512K"), (768, "768K"), (1024, "1M"))]
body.append(text((L + W - R) / 2, H - 12, "Tokens already read before this point", 13, SOFT, "middle"))
names = {"vllm": ("vLLM's own search", ORANGE, 20), "amx": ("Search rewritten for AMX", BLUE, -14)}
for w, (name, color, off) in names.items():
    pts = [(X(n), Y(v)) for n, v, _ in data[w]]
    body.append(line(pts, color))
    body += [dot(x, y, color) for x, y in pts]
    for (n, v, d), (x, y) in zip(data[w], pts):
        if d in (256000, 512000) or n == data[w][-1][0]:
            body.append(text(x, y + off, f"{v:.0f}", anchor="middle"))
    if w == "vllm":
        n, v, _ = data[w][0]
        body.append(text(X(n) + 2, Y(v) + 24, f"{v:.0f}", anchor="middle"))
    near = min(zip(data[w], pts), key=lambda p: abs(p[0][0] - 640000))[1]
    body.append(key(X(560000), near[1] + (-34 if w == "amx" else 46), color, name))
page("Reading slows down as the context grows", "Tokens per second while a prompt is read, Qwen4-35B-A3B FP8 on 8 CPU cores (Standard_E16ds_v6)",
     " ".join(f"{names[w][0]}: " + ", ".join(f"after {d:,} tokens {v:.0f}" for _, v, d in data[w]) + "." for w in data), body, sys.argv[2])

# ---- what fits ----
BLOCKS, TOKENS, FIXED = 4289, 640, 5
longest = lambda n: min(1048576, max(0, (BLOCKS - 1) // n - FIXED) * TOKENS)
ran = sorted({(r["requests"], r["context"]) for r in rows if r["kind"] == "write" and r["requests"] * (r["context"] / TOKENS + FIXED) > 0.93 * BLOCKS})
top, low = 2 ** 20, 2 ** 10
X = lambda n: L + 14 + (W - L - R - 60) * math.log2(n) / math.log2(640)
Y = lambda v: H - B - (H - B - T) * math.log2(v / low) / math.log2(top / low * 1.25)
body = []
for k in range(0, 11, 2):
    v = low * 2 ** k
    body.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{AXIS if k == 0 else GRID}" stroke-width="1"/>'
                + text(L - 8, Y(v) + 4, f"{v // 1024}K" if v < top else "1M", color=SOFT, anchor="end"))
body += [text(X(n), H - B + 20, n, color=SOFT, anchor="middle") for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)]
body.append(text((L + W - R) / 2, H - 12, "Requests at once", 13, SOFT, "middle"))
curve = [2 ** (k / 16) for k in range(0, 149)]
body.append(line([(X(n), Y(min(top, max(low, ((BLOCKS - 1) / n - FIXED) * TOKENS)))) for n in curve], BLUE))
for n, c in ran:
    body.append(dot(X(n), Y(c), BLUE) + text(X(n) + 9, Y(c) - 7, f"{n} × {c:,}"))
page("Memory: longer contexts mean fewer requests at once", "Longest context for each request, prompt and answer together, with 54 GiB of cache on a 128 GiB VM",
     "Line: calculated. Dots: run on the VM with the cache full. " + ", ".join(f"{n} requests of {c:,} tokens" for n, c in ran), body, sys.argv[3])
