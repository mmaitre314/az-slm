#!/usr/bin/env python3
"""E39: tables for the README and the PR texts from experiments/E39-vllm-patch/raw.

    python3 bench/e39_report.py kernels RAW_DIR        one call of each kernel, main and patched
    python3 bench/e39_report.py short RAW_DIR          the same, condensed for the README and the PR texts
    python3 bench/e39_report.py serve RAW_DIR          `vllm bench serve`: time to first token, time per token, same texts? GSM8K
    python3 bench/e39_report.py depth RAW_DIR          single steps deep in a long text, and whole texts calculated from them
"""
import glob
import json
import os
import re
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
    """The tables of the README and of the two PR texts: each patch on its own. Main doesn't use AMX, so its times from the run with AMX stand for both."""
    data = {isa: rows(f"{raw}/kernels-{isa}.jsonl") for isa in ("amx", "avx512")}

    def cell(isa, case, build, what):
        x, main = (statistics.median([v for r in data[i] if r["case"] == case and r["build"] == b for v in r[what][1:]]) for i, b in ((isa, build), ("amx", "base")))
        gain = main / x
        return (f"{x:.3f}" if x < 0.1 else ms([x])) + ("" if build == "base" else f" ({gain:.{0 if gain >= 10 else 1 if gain >= 2 else 2}f}×)")

    qwen = {"read 16k": "prompt, 8,192 rows, 16,000 tokens of context", "read 131k": "prompt, 1,024 rows, 131,000 tokens of context", "read 1M": "prompt, 128 rows, 1M tokens of context",
            "write, 1 request, 1M": "decode, 1 request with 1M tokens", "write, 1 request, 16k": "decode, 1 request with 16,000",
            "write, 64 requests, 40k each": "decode, 64 requests with 40,000 each", "write, 256 requests, 7k each": "decode, 256 requests with 7,000 each",
            "write, 64 requests, same 1M": "decode, 64 requests sharing 1M", "write, 64 requests, up to 40k": "decode, 64 requests of mixed length, up to 40,000",
            "write, 256 requests, up to 7k": "decode, 256 requests of mixed length, up to 7,000", "write, 8 requests, up to 262k": "decode, 8 requests of mixed length, up to 262,000"}
    deepseek = {"deepseek, read 32k keys": "DeepSeek-V4 layout, prompt, 128 rows, 32,768 keys", "deepseek, write, 16 requests, 8k keys": "DeepSeek-V4 layout, decode, 16 requests",
                "deepseek, write, 1 request, 32k keys": "DeepSeek-V4 layout, decode, 1 request"}
    search = (("amx", "base", "search_all"), ("amx", "search", "search_all"), ("avx512", "search", "search_all"))
    best = (("amx", "base", "best_all"), ("amx", "topk", "best_all"))
    for title, names, head, columns in (
            ("README", NAMES, "search: main | patch 1 | patch 1 without AMX | choice of the 512: main | patch 2", search + best),
            ("PR 1", qwen | deepseek, "main | this PR | this PR without AMX", search), ("PR 2", qwen, "main | this PR", best)):
        print(f"\n{title}\n\n| case | {head} |\n| --- |" + " ---: |" * len(columns))
        for case, name in names.items():
            print(f"| {name} | " + " | ".join(cell(isa, case, build, what) for isa, build, what in columns) + " |")


def watched(raw):
    """The mean times from the log lines that survived the end of the VM (serve-watch.txt). The last run of a kind counts."""
    line = re.compile(r"[\d:]+ (\w+), (\d+) x (\d+) tokens: Benchmark duration \(s\): ([\d.]+) ;Mean TTFT \(ms\): ([\d.]+) ;Mean TPOT \(ms\): ([\d.]+)")
    runs = {(int(m[3]), m[1]): (int(m[2]), float(m[5]) / 1000, float(m[6])) for m in map(line.match, open(f"{raw}/serve-watch.txt")) if m}
    print("| prompts, one at a time | main | patch 1 | patch 2 | both |\n| --- | ---: | ---: | ---: | ---: |")
    for length in sorted({k[0] for k in runs}):
        n, base, _ = runs[length, "base"]
        cells = [f"{runs[length, arm][1]:.1f}" + (f" ({base / runs[length, arm][1]:.2f}×)" if arm != "base" else "") if (length, arm) in runs else "–" for arm in ("base", "search", "topk", "both")]
        print(f"| {n} × {length:,} tokens | " + " | ".join(cells) + " |")
    each = [r[2] for r in runs.values()]
    print(f"\nEach further token: {min(each):.0f} to {max(each):.0f} ms;", ", ".join(f"{arm} {length:,}: {r[2]:.1f}" for (length, arm), r in sorted(runs.items())))


def serve(raw):
    if os.path.exists(f"{raw}/serve-watch.txt") and not glob.glob(f"{raw}/e39-*-*.json"):
        watched(raw)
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


def depth(raw):
    """Steps of 8,000 tokens after so many earlier ones (e39_depth.sh), and what they add up to for a whole text."""
    data = {arm: [r for r in rows(f"{raw}/depth-{arm}.jsonl") if r["kind"] == "read"] for arm in ("base", "both")}
    mean = lambda arm, d, n, what: statistics.mean(r[what] for r in data[arm] if (r["depth"], r["tokens"]) == (d, n))
    print("\n| earlier tokens | tokens in the step | main, s | search | choice | both patches, s | search | choice | faster |\n| ---: |" + " ---: |" * 8)
    for n, d in sorted({(r["tokens"], r["depth"]) for r in data["base"]}):
        a, b = ([mean(arm, d, n, x) for x in ("seconds", "scan_s", "best_s")] for arm in ("base", "both"))
        print(f"| {d:,} | {n:,} | " + " | ".join(ms([x]) for x in a + b) + f" | {a[0] / b[0]:.2f}× |")
    spread = [max(v) / min(v) - 1 for arm in data for n, d in {(r["tokens"], r["depth"]) for r in data[arm]} for v in [[r["seconds"] for r in data[arm] if (r["tokens"], r["depth"]) == (n, d)]]]
    print(f"\nThe two measurements of each step differ by {100 * statistics.median(spread):.1f}% (median), at most {100 * max(spread):.1f}%")

    def whole(arm, size):  # seconds, with the milliseconds per token between two measured depths in a straight line
        points = sorted((d + 4000, mean(arm, d, 8000, "ms_per_token")) for d in {r["depth"] for r in data[arm] if r["tokens"] == 8000})
        total = 0
        for x in range(2000, size, 4000):
            i = max(1, min(len(points) - 1, sum(p[0] < x for p in points)))
            (a, p), (b, q) = points[i - 1:i + 1]
            total += 4 * (p if x < points[0][0] else p + (q - p) * (x - a) / (b - a))
        return total

    print("\n| a text of so many tokens | main, minutes | both patches | faster |\n| ---: | ---: | ---: | ---: |")
    for n in (16_000, 64_000, 128_000, 256_000, 512_000, 1_048_000):
        a, b = whole("base", n), whole("both", n)
        print(f"| {n:,} | {a / 60:.1f} | {b / 60:.1f} | {a / b:.2f}× |")


if __name__ == "__main__":
    {"kernels": kernels, "short": short, "serve": serve, "depth": depth}[sys.argv[1]](sys.argv[2])
