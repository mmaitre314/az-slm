#!/usr/bin/env python3
"""E37: tables from the raw results.   e37_report.py RAW_DIR [USD per VM hour, default 1.326]      RAW_DIR has one folder per VM"""
import collections
import json
import math
import os
import re
import sys

from e37_context import score, undisturbed

raw = sys.argv[1]
folders = sorted(d for d in os.listdir(raw) if os.path.isdir(os.path.join(raw, d))) or [""]
usd = float(sys.argv[2]) if len(sys.argv) > 2 else 1.326


def load(name):
    paths = [(d, os.path.join(raw, d, name)) for d in folders]
    return [{"vm": d, **json.loads(line)} for d, path in paths if os.path.exists(path) for line in open(path) if line.startswith("{")]


def table(title, head, rows):
    print(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + " ---: |" * len(head))
    for r in rows:
        print("| " + " | ".join("" if v is None else str(v) for v in r) + " |")


def e36(n):  # tokens/s of n requests with 512 tokens in and 128 out and the 16-bit state (E36's fit)
    return n / (0.0939 + 0.2286 * (1 - (31 / 32) ** n) + 0.00373 * n)


def cost(tok_s):  # USD per million tokens
    return f"{usd / 3600 / tok_s * 1e6:.2f}" if tok_s else None


def at(points, x):  # between measured points, in a straight line
    points = sorted(points)
    for (a, p), (b, q) in zip(points, points[1:]):
        if x <= b:
            return p + (q - p) * (x - a) / (b - a)
    (a, p), (b, q) = points[-2:]
    return q + (q - p) * (x - b) / (b - a)


speed, steps, answers = load("e37-speed.jsonl"), load("e37-reading.jsonl"), load("e37-answers.jsonl")
as_run = collections.Counter((a["stage"], a["kind"]) for a in answers if a["right"])
for a in answers:  # score again: the run counted every number in the answer, also those in an explanation after it
    a["share"], a["right"], _ = score(a["kind"], a["expected"], "" if a["answer"].startswith("cut off:") else "</think>" + a["answer"])
rows = collections.defaultdict(list)
for r in speed:
    rows[r["kind"]].append(r)

table("Engines", ["VM", "steps", "window", "requests allowed", "state", "blocks", "tokens per block", "requests of a full window that fit", "loaded in s"],
      [(r["vm"], r["steps"], f"{r['window']:,}", r["seqs"], r["state"], r["blocks"], r["block_tokens"], r["fit"], r["load_s"]) for r in rows["engine"]])
table("Memory while they ran", ["VM", "arm", "cache GiB", "least free GiB", "most used by programs GiB"], [(r["vm"], r["arm"], r["cache_gib"], r["min_available_gib"], r["max_anon_gib"]) for r in load("mem.jsonl")])

clock = collections.defaultdict(list)
for r in load("e37-clock.jsonl"):
    clock[r["vm"], r["arm"]].append(r["mhz"])
table("CPU clock while they ran, one value every 20 s", ["VM", "arm", "values", "lowest", "median", "highest"], [(vm, a, len(v), min(v), sorted(v)[len(v) // 2], max(v)) for (vm, a), v in clock.items()])

scan = collections.defaultdict(dict)
for r in load("e37-scan.jsonl"):
    scan[r["vm"], r["test"], r.get("kind", ""), r["context"], r["tokens"]][r["way"]] = r
if scan:
    ways = list(dict.fromkeys(w for v in scan.values() for w in v))
    table("The search alone, ms per token for 10 layers", ["VM", "what", "tokens in the context", "tokens searched together", *ways, "faster"],
          [(vm, f"{t} {k}".strip(), f"{c:,}", n, *(v[w]["ms_per_token"] if w in v else None for w in ways), f"{list(v.values())[0]['ms_per_token'] / list(v.values())[-1]['ms_per_token']:.1f}×")
           for (vm, t, k, c, n), v in scan.items()])
hw = collections.defaultdict(dict)
for r in load("e37-hw.jsonl"):
    hw[r["vm"]][r["test"], r["threads"], r.get("rows")] = r.get("gb_s") or r.get("tflops")
table("The VMs, 8 threads", ["VM", "read GB/s", "copy GB/s", "AMX TFLOPS", "with weights from memory, 1 row", "32 rows", "512 rows"],
      [(vm, *(h.get(k) for k in (("read", 8, None), ("copy", 8, None), ("amx", 8, None), ("stream", 8, 1), ("stream", 8, 32), ("stream", 8, 512)))) for vm, h in hw.items()])

# ---- reading, random contexts ----
pairs = collections.defaultdict(dict)
for r in rows["read"]:
    pairs[r["depth"], r["tokens"]][r["search"]] = r
table("Reading: one step after so many earlier tokens (random contexts)",
      ["earlier tokens", "tokens", "s, vLLM", "tok/s", "search s", "best 512 s", "attention s", "rest s", "$/M", "s, AMX", "tok/s", "search s", "best 512 s", "$/M", "faster"],
      [(f"{d:,}", n, *(x for w in ("vllm", "amx") for x in ((p[w]["seconds"], p[w]["tok_s"], p[w]["scan_s"], p[w]["best_s"]) + (
          (round(p[w]["attention_s"] + p[w]["dense_s"], 2), round(p[w]["seconds"] - p[w]["scan_s"] - p[w]["best_s"] - p[w]["attention_s"] - p[w]["dense_s"], 2)) if w == "vllm" else ()) + (cost(p[w]["tok_s"]),))),
        f"{p['vllm']['seconds'] / p['amx']['seconds']:.2f}×") for (d, n), p in sorted(pairs.items(), key=lambda x: (x[0][1], x[0][0])) if len(p) == 2])
whole = {}
for w in ("vllm", "amx"):
    pts = [(d + n / 2, p[w]["ms_per_token"]) for (d, n), p in pairs.items() if w in p and n == 8000]
    if len(pts) > 2:
        whole[w] = lambda size, pts=pts: sum(at(pts, x + 2000) * 4 for x in range(0, size, 4000))
if len(whole) == 2:
    table("Reading a whole text, from the steps above", ["tokens", "minutes, vLLM", "tok/s", "USD", "minutes, AMX", "tok/s", "USD"],
          [(f"{n:,}", *(x for w in ("vllm", "amx") for x in (round(whole[w](n) / 60, 1), round(n / whole[w](n)), f"{whole[w](n) / 3600 * usd:.2f}"))) for n in (16000, 64000, 128000, 256000, 512000, 768000, 1048000)])

pairs = collections.defaultdict(dict)
for r in rows["prompts"]:
    pairs[r["vm"], r["prompts"], r["length"]][r["search"]] = r
table("Reading: several real prompts together", ["VM", "prompts", "tokens each", "seconds, vLLM", "tok/s", "search s", "best 512 s", "attention s", "$/M", "seconds, AMX", "tok/s", "$/M"],
      [(vm, n, f"{c:,}", p["vllm"]["seconds"], p["vllm"]["tok_s"], p["vllm"]["scan_s"], p["vllm"]["best_s"], round(p["vllm"]["attention_s"] + p["vllm"]["dense_s"], 2), cost(p["vllm"]["tok_s"]),
        p["amx"]["seconds"], p["amx"]["tok_s"], cost(p["amx"]["tok_s"])) for (vm, n, c), p in sorted(pairs.items(), key=lambda x: (x[0][0], x[0][2])) if len(p) == 2])

# ---- writing, random contexts ----
pairs = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows["write"]:
    pairs[r["vm"], r["asked"], r["context"]][r["search"]].append(r)
mean = lambda rs, k: sum(r[k] for r in rs) / len(rs)
short = {(vm, n): p["vllm"] for (vm, n, c), p in pairs.items() if c == 1000}
table("Writing: all requests together, each with its own context (random contexts; repeated cases averaged)",
      ["VM", "requests", "ran together", "tokens each", "runs", "s per step", "tok/s", "per request", "against 1,000 tokens", "against E36", "search s", "best 512 s", "attention s", "$/M", "AMX: s per step", "tok/s", "search s"],
      [(vm, n, max(r["requests"] for r in p["vllm"]), f"{c:,}", len(p["vllm"]), round(mean(p["vllm"], "step_s"), 4), round(mean(p["vllm"], "tok_s"), 1), round(mean(p["vllm"], "tok_s") / n, 2),
        f"{100 * mean(p['vllm'], 'tok_s') / mean(short[vm, n], 'tok_s') - 100:+.0f}%" if (vm, n) in short else None, f"{100 * mean(p['vllm'], 'tok_s') / e36(n) - 100:+.0f}%",
        round(mean(p["vllm"], "scan_s"), 4), round(mean(p["vllm"], "best_s"), 4), round(mean(p["vllm"], "attention_s") + mean(p["vllm"], "dense_s"), 4), cost(mean(p["vllm"], "tok_s")),
        round(mean(p["amx"], "step_s"), 4), round(mean(p["amx"], "tok_s"), 1), round(mean(p["amx"], "scan_s"), 4)) for (vm, n, c), p in sorted(pairs.items()) if len(p) == 2])
table("Control: 64 requests write, random against real contexts", ["VM", "context", "real", "temperature", "s per step", "tok/s", "search s", "best 512 s", "attention s", "sampling s", "AMX: tok/s"],
      [(r["vm"], f"{r['context']:,}", "real" if r["real"] else "random", r["temperature"], r["step_s"], r["tok_s"], r["scan_s"], r["best_s"], round(r["attention_s"] + r["dense_s"], 4), r["sample_s"],
        next(o["tok_s"] for o in rows["control"] if o["search"] == "amx" and all(o[k] == r[k] for k in ("vm", "context", "real", "temperature")))) for r in rows["control"] if r["search"] == "vllm"])

# ---- the real text ----
if steps:
    checked = [s for s in steps if s["mode"] == "check"]
    table("The real text: steps that searched both ways", ["earlier tokens", "tokens", "search s, vLLM", "AMX", "best 512 s, vLLM", "AMX", "rows with the same 512", "of", "same blocks %"],
          [(f"{s['depth']:,}", s["tokens"], s["vllm_scan_s"], s["scan_s"], s["vllm_best_s"], s["best_s"], s["same_rows"], s["checked_rows"], round(100 * s["same_picks"] / s["checked_picks"], 5)) for s in checked])
    alone = undisturbed(steps)
    table("The real text: tokens/s by depth (without the time that the comparison takes)", ["earlier tokens", "tokens", "s, vLLM", "tok/s", "$/M", "s, AMX", "tok/s", "$/M", "faster", "search and best 512, share with vLLM's", "with AMX"],
          [(f"{s['depth']:,}", n, *(x for t in (own, amx) for x in (round(t, 1), round(n / t), cost(n / t))), f"{own / amx:.2f}×", f"{100 * (s['vllm_scan_s'] + s['vllm_best_s']) / own:.0f}%", f"{100 * (s['scan_s'] + s['best_s']) / amx:.0f}%")
           for s in checked for n, amx, own in [alone[s["stage"], s["depth"]]]])
    slow = [(s["depth"] + s["tokens"] / 2, (s["vllm_scan_s"] + s["vllm_best_s"]) / s["tokens"]) for s in checked]
    done, spent, spent_vllm, out = 0, 0.0, 0.0, []
    for stage in sorted({s["stage"] for s in steps}):
        mine = [s for s in steps if s["stage"] == stage]
        own = sum(alone[stage, s["depth"]][1] for s in mine)
        searched = sum(s["scan_s"] + s["best_s"] for s in mine)
        other = own - searched + sum(s["tokens"] * at(slow, s["depth"] + s["tokens"] / 2) for s in mine)
        spent, spent_vllm, n = spent + own, spent_vllm + other, stage - done
        out.append((f"{stage:,}", round(sum(s["s"] for s in mine) / 60, 1), round(own / 60, 1), round(n / own), round(spent / 60, 1), f"{spent / 3600 * usd:.2f}", cost(stage / spent),
                    round(other / 60, 1), round(n / other), round(spent_vllm / 60, 1), f"{spent_vllm / 3600 * usd:.2f}", cost(stage / spent_vllm)))
        done = stage
    table("The real text, read in stages (min: without the comparison; vLLM's search calculated from the checked steps)",
          ["up to", "min measured, with the comparison", "min for this stage", "tok/s", "min in all", "USD in all", "$/M", "vLLM: min for this stage", "tok/s", "min in all", "USD in all", "$/M"], out)

if answers:
    kinds = ["code", "crates", "two records", "list", "absent"]
    stages = sorted({a["stage"] for a in answers})
    cell = lambda got: f"{sum(a['right'] for a in got)}/{len(got)}" if got else None
    table("Answers", ["text up to", *kinds, "all", "list items found", "thinking and answer, tokens", "cut off"],
          [(f"{s:,}", *(cell([a for a in answers if a["stage"] == s and a["kind"] == k]) for k in kinds), cell([a for a in answers if a["stage"] == s]),
            f"{100 * sum(a['share'] for a in answers if a['stage'] == s and a['kind'] == 'list') / max(1, sum(a['stage'] == s and a['kind'] == 'list' for a in answers)):.0f}%",
            round(sum(a["tokens"] for a in answers if a["stage"] == s) / sum(a["stage"] == s for a in answers)), sum(a["tokens"] >= 1024 for a in answers if a["stage"] == s)) for s in stages])
    table("Two records, with every number in the answer counted (as during the run)", ["text up to", "right"], [(f"{s:,}", as_run[s, "two records"]) for s in stages])
    table("Single facts by place in the text", ["text up to", "first quarter", "second", "third", "last"],
          [(f"{s:,}", *(cell([a for a in answers if a["stage"] == s and a["kind"] in ("code", "crates") and q / 4 <= a["depth"] < (q + 1) / 4]) for q in range(4))) for s in stages])
    print("\nwrong answers:")
    for a in answers:
        if not a["right"]:
            print(f"  {a['stage']:>9,} {a['kind']:11} at {a['depth']} expected {a['expected']} got {a['answer'][:90]!r} ({a['tokens']} tokens)")

table("Questions, all at once", ["text up to", "asked", "seconds", "output tokens", "output tok/s", "s per step", "search s per step", "$ per 1,000 questions, without reading the text"],
      [(f"{r['stage']:,}", r["asked"], r["seconds"], r["output_tokens"], round(r["output_tokens"] / r["seconds"], 1), r.get("step_s"), r.get("scan_s"), f"{r['seconds'] / r['asked'] * 1000 / 3600 * usd:.2f}") for r in rows["questions"]])
pairs = collections.defaultdict(dict)
for r in rows["shared text"]:
    pairs[r["requests"], r["context"]][r["search"]] = r
table("Writing: all requests share one text", ["requests", "tokens", "s per step, vLLM", "tok/s", "search s", "s per step, AMX", "tok/s", "search s", "faster"],
      [(n, f"{c:,}", p["vllm"]["model_s"], p["vllm"]["tok_s"], p["vllm"]["scan_s"], p["amx"]["model_s"], p["amx"]["tok_s"], p["amx"]["scan_s"], f"{p['vllm']['model_s'] / p['amx']['model_s']:.2f}×") for (n, c), p in sorted(pairs.items()) if len(p) == 2])

# ---- whole jobs, calculated: reading at the speed of one text of that length, then writing at the step time measured for that many requests ----
def reading(vm):  # seconds to read a text of n tokens with vLLM's search
    if vm in {s["vm"] for s in steps}:
        points = [(s["depth"] + n / 2, own / n) for s in steps if s["vm"] == vm and s["mode"] == "check" for n, _, own in [undisturbed([x for x in steps if x["vm"] == vm])[s["stage"], s["depth"]]]]
    else:
        points = [(r["depth"] + 4000, r["ms_per_token"] / 1000) for r in rows["read"] if r["vm"] == vm and r["search"] == "vllm" and r["tokens"] == 8000]
    return lambda n: sum(at(points, x + n / 400) * n / 200 for x in (n * i / 200 for i in range(200)))


def short_prompt(vm, together):  # seconds per token below 2,048 tokens, where no search is needed: a step with one prompt, or a full step with 14
    for r in rows["prompts"]:
        if r["vm"] == vm and r["search"] == "vllm" and r["length"] < 2048:
            tokens, _, seconds = r["steps"][1 if together else 0]
            return seconds / tokens


writes = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows["write"]:
    if r["search"] == "vllm":
        writes[r["vm"], r["requests"]][r["context"]].append(r["step_s"])
out = []
for vm in folders:
    for prompt, many in ((740, 608), (6_500, 256), (17_380, 128), (39_140, 64), (82_020, 32), (270_180, 10), (522_500, 5), (1_047_500, 2)):
        if (vm, many) not in writes or (vm, 1) not in writes or len(writes[vm, 1]) < 3:
            continue
        alone = together = reading(vm)(prompt)
        if prompt < 2048 and short_prompt(vm, True):
            alone, together = prompt * short_prompt(vm, False), prompt * short_prompt(vm, True)
        step = lambda n: at([(c, sum(v) / len(v)) for c, v in writes[vm, n].items()], prompt + 250) if len(writes[vm, n]) > 1 else sum(sum(v) / len(v) for v in writes[vm, n].values())
        one, full = alone + 500 * step(1), together + 500 * step(many) / many
        out.append((vm, f"{prompt:,}", round(alone, 1), round(500 * step(1), 1), f"{one / 3600 * usd * 1000:.2f}", many, round(together, 1), round(500 * step(many) / many, 1), f"{full / 3600 * usd * 1000:.2f}", f"{one / full:.2f}×", f"{100 * together / full:.0f}%"))
table("Whole jobs, calculated: a prompt and an answer of 500 tokens (vLLM's search)",
      ["VM", "prompt tokens", "reading, s", "writing alone, s", "$ per 1,000 requests, one at a time", "as many as fit", "reading, s per request", "writing, s per request", "$ per 1,000 requests, together", "cheaper", "share of reading"], out)

out = []
for (vm, n), cases in sorted(writes.items()):
    points = [(c, sum(v) / len(v)) for c, v in cases.items()]
    longest = max(c for c, _ in points)
    if len(points) < 2 or longest < 7000:
        continue
    answer = min(262144, longest - 1000)
    seconds = sum(at(points, 1000 + answer * (i + 0.5) / 500) * answer / 500 for i in range(500))
    hour = next(i for i in range(1, answer) if sum(at(points, 1000 + i * (j + 0.5) / 20) * i / 20 for j in range(20)) > 3600) if seconds > 3600 else None
    out.append((vm, n, f"{answer:,}", round(seconds / 3600, 1), f"{seconds / 3600 * usd:.2f}", cost(n * answer / seconds), f"{hour:,}" if hour else None))
table("Long answers, calculated: every request writes until its context is full, or 262,144 tokens, after a prompt of 1,000 tokens (vLLM's search)",
      ["VM", "requests", "tokens each", "hours", "USD", "$/M", "tokens each in the first hour"], out)

for d in folders:
    for name in sorted(os.listdir(os.path.join(raw, d))):
        if re.match(r"e37-profile-", name):
            print(f"\n{d} {name}:")
            for line in open(os.path.join(raw, d, name)).read().splitlines()[:16]:
                print("  " + line[:170])
