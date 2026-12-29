#!/usr/bin/env python3
"""E39: tables for the README and the PR texts from experiments/E39-vllm-patch/raw.

    python3 bench/e39_report.py kernels RAW_DIR        one call of each kernel, main and patched
    python3 bench/e39_report.py short RAW_DIR          the same, condensed for the README and the PR texts
    python3 bench/e39_report.py serve RAW_DIR          `vllm bench serve`: time to first token, time per token, same texts? GSM8K
"""
import glob
import json
import os
import statistics
import sys

NAMES = {
    "read 16k": "reading, 8,192 tokens × 4,096 keys (16,000 tokens of context)",
    "read 131k": "reading, 1,024 × 32,768 (131,000)",
    "read 1M": "reading, 128 × 262,144 (1M)",
    "write, 1 request, 1M": "writing, 1 request with 1M tokens",
    "write, 1 request, 16k": "writing, 1 request with 16,000",
    "write, 64 requests, 40k each": "writing, 64 requests with 40,000 each",
    "write, 256 requests, 7k each": "writing, 256 requests with 7,000 each",
    "write, 64 requests, same 1M": "writing, 64 requests about the same 1M",
    "write, 64 requests, up to 40k": "writing, 64 requests of mixed length, up to 40,000",
    "write, 256 requests, up to 7k": "writing, 256 requests of mixed length, up to 7,000",
    "write, 8 requests, up to 262k": "writing, 8 requests of mixed length, up to 262,000",
    "deepseek, read 32k keys": "DeepSeek V4 layout, reading, 128 × 32,768",
    "deepseek, write, 16 requests, 8k keys": "DeepSeek V4 layout, writing, 16 requests",
    "deepseek, write, 1 request, 32k keys": "DeepSeek V4 layout, writing, 1 request",
}


def rows(path):
    return [json.loads(line) for line in open(path)]


def ms(values):
    m = statistics.median(values)
    return f"{m:.0f}" if m >= 100 else f"{m:.1f}" if m >= 10 else f"{m:.2f}"


def kernels(raw):
    """Each build on its own. A build that leaves a function as it is shows how much the times vary by chance."""
    labels = {"base": "main", "search": "patch 1", "topk": "patch 2", "both": "both"}
    for isa in ("amx", "avx512"):
        data = rows(f"{raw}/kernels-{isa}.jsonl")
        builds = [b for b in labels if any(r["build"] == b for r in data)]
        for title, get in (("the search", lambda r: r["search_all"][1:]), ("the choice of the 512", lambda r: r["best_all"][1:]),
                           ("both functions together", lambda r: [x + y for x, y in zip(r["search_all"][1:], r["best_all"][1:])])):
            print(f"\n{isa}, {title}: milliseconds per call, median (fastest to slowest); the first 2 calls of each case and process aren't counted\n")
            print("| case | " + " | ".join(labels[b] + ("" if b == "base" else " | ") for b in builds) + " |\n| --- |" + " ---: |" * (2 * len(builds) - 1))
            for case, name in NAMES.items():
                values = {b: [v for r in data if r["case"] == case and r["build"] == b for v in get(r)] for b in builds}
                cells = []
                for b in builds:
                    cells.append(f"{ms(values[b])} ({ms([min(values[b])])}–{ms([max(values[b])])})")
                    if b != "base":
                        cells.append(f"{statistics.median(values['base']) / statistics.median(values[b]):.2f}×")
                print(f"| {name} | " + " | ".join(cells) + " |")
    if os.path.exists(f"{raw}/worst.jsonl"):
        print("\nthe choice with other orders of the scores, 1,024 rows × 32,768 scores: milliseconds per call\n\n| order | main | patch 2 | |\n| --- | ---: | ---: | ---: |")
        data = rows(f"{raw}/worst.jsonl")
        for order in dict.fromkeys(r["order"] for r in data):
            old, new = ([v for r in data if r["order"] == order and r["build"] == b for v in r["all_ms"][1:]] for b in ("base", "topk"))
            print(f"| {order} | {ms(old)} | {ms(new)} | {statistics.median(old) / statistics.median(new):.1f}× |")
    for f in sorted(glob.glob(f"{raw}/same-*.jsonl")):
        r = rows(f)
        print(f"\n{os.path.basename(f)}: the same picks in {sum(x['rows with the same picks'] for x in r)} of {sum(x['rows'] for x in r)} rows; scores differ by at most",
              max(x["largest difference of a score, relative to the row's largest"] for x in r), "of the row's largest; other order in:", [x["case"] for x in r if not x["same order"]])


def short(raw):
    """The tables of the README and of the two PR texts: each patch on its own, with and without AMX."""
    data = {isa: rows(f"{raw}/kernels-{isa}.jsonl") for isa in ("amx", "avx512")}

    def cell(isa, case, build, what, against=None):
        value = lambda b: statistics.median([v for r in data[isa] if r["case"] == case and r["build"] == b for v in r[what][1:]])
        x = value(build)
        text = f"{x:.3f}" if x < 0.1 else ms([x])
        return text + (f" ({value(against) / x:.{0 if value(against) / x >= 10 else 1}f}×)" if against else "")

    for title, columns in {
        "README": (("search: main", "amx", "base", "search_all", None), ("patch 1", "amx", "search", "search_all", "base"), ("patch 1 without AMX", "avx512", "search", "search_all", "base"),
                   ("choice of the 512: main", "amx", "base", "best_all", None), ("patch 2", "amx", "topk", "best_all", "base")),
        "PR 1": (("main", "amx", "base", "search_all", None), ("this PR", "amx", "search", "search_all", "base"), ("main, no AMX", "avx512", "base", "search_all", None),
                 ("this PR, no AMX", "avx512", "search", "search_all", "base")),
        "PR 2": (("main", "amx", "base", "best_all", None), ("this PR", "amx", "topk", "best_all", "base")),
    }.items():
        print(f"\n{title}\n\n| case | " + " | ".join(c[0] for c in columns) + " |\n| --- |" + " ---: |" * len(columns))
        for case, name in NAMES.items():
            if not (title == "PR 2" and case.startswith("deepseek")):
                print(f"| {name} | " + " | ".join(cell(isa, case, build, what, against) for _, isa, build, what, against in columns) + " |")


def serve(raw):
    runs = {}
    for f in glob.glob(f"{raw}/e39-*-*.json"):
        arm, length = os.path.basename(f)[4:-5].rsplit("-", 1)
        runs[int(length), arm] = json.load(open(f))
    for length in sorted({k[0] for k in runs}):
        base = runs.get((length, "base"))
        print(f"\nprompts of {length:,} random tokens, one at a time\n")
        print("| build | requests | first token: mean, s | each, s | | per further token, ms | whole run, s | same texts as main |\n| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |")
        for arm in ("base", "search", "topk", "both"):
            r = runs.get((length, arm))
            if not r:
                continue
            first = r["ttfts"]
            texts = "" if base is None or arm == "base" or "generated_texts" not in r else f"{sum(a == b for a, b in zip(r['generated_texts'], base['generated_texts']))} of {len(first)}"
            gain = f"{statistics.mean(base['ttfts']) / statistics.mean(first):.2f}×" if base else ""
            print(f"| {arm} | {r['completed']} | {statistics.mean(first):.1f} | {', '.join(f'{x:.1f}' for x in first)} | {gain} | {r['mean_tpot_ms']:.1f} | {r['duration']:.0f} | {texts} |")

    if os.path.exists(f"{raw}/gsm8k-base.json") and os.path.exists(f"{raw}/gsm8k-both.json"):  # per question: {filter: [right, answer]}
        old, new = (json.load(open(f"{raw}/gsm8k-{arm}.json")) for arm in ("base", "both"))
        for name in next(iter(old.values())):
            a, b = ({q: r[name] for q, r in x.items()} for x in (old, new))
            plus, minus = sum(b[q][0] > a[q][0] for q in a), sum(b[q][0] < a[q][0] for q in a)
            print(f"\nGSM8K ({name}), {len(a)} questions: main {sum(r[0] for r in a.values())} right, both patches {sum(r[0] for r in b.values())};",
                  f"only main right {minus}, only patched right {plus}; the same answer {sum(a[q][1] == b[q][1] for q in a)}")


if __name__ == "__main__":
    {"kernels": kernels, "short": short, "serve": serve}[sys.argv[1]](sys.argv[2])
