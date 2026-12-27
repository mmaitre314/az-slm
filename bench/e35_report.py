#!/usr/bin/env python3
"""E35: compares the BF16 and FP8 checkpoints of Qwen4-35B-A3B, and thinking levels, from what e35_chain.sh saved. Standard library only.

  e35_report.py compare RESULTS_DIR > e35-compare.json      on the VM: how often do both models write the same text?
  e35_report.py tables experiments/E35-qwen4-bf16-vs-fp8/raw --e33 experiments/E33-qwen4-moe-cpu/raw --e34 experiments/E34-advisory-triage/raw
"""
import argparse
import json
import math
import os
import statistics

BF, FP, HIGH = "bf16", "fp8", "fp8-high"
PRICE = {BF: 1.653, FP: 1.653, HIGH: 1.326}  # $/h, all-in: E20ds_v6 and E16ds_v6 (COST_MODEL.md)
SURE = [(0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01)]


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def mcnemar(b, c):
    """Exact two-sided test on the questions that only one of the two gets right."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def paired(a, b):
    """a, b: {id: right?}. Difference a - b in points with a 95% interval, and the counts behind it."""
    ids = a.keys() & b.keys()
    d = [a[i] - b[i] for i in ids]
    mean, half = statistics.fmean(d), 1.96 * statistics.pstdev(d) / math.sqrt(len(d))
    win, lose = d.count(1), d.count(-1)
    return f"{100 * mean:+.2f} [{100 * (mean - half):+.2f}, {100 * (mean + half):+.2f}]", win, lose, mcnemar(win, lose)


def compare(folder):
    texts = {t: {(r["step"], r["id"]): r for r in load(f"{folder}/e35-texts-{t}.jsonl")} for t in (BF, FP)}
    out = {"written": {}}
    for step in dict.fromkeys(k[0] for k in texts[BF]):  # each model's own answer to the same question
        pairs = [(a["o"], texts[FP][k]["o"]) for k, a in texts[BF].items() if k[0] == step and k in texts[FP]]
        if pairs:
            parts = [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) for a, b in pairs if a != b]
            out["written"][step] = {"texts": len(pairs), "identical": len(pairs) - len(parts), "median_token_where_they_part": statistics.median(parts) if parts else None,
                                    "median_length": statistics.median(len(a) for a, _ in pairs)}
    read = {t: load_json(f"{folder}/e35-agree-{t}.json") for t in (BF, FP)}
    if read[BF] and read[FP]:  # the same text, read by both
        n = again = same = 0
        lp = {BF: 0.0, FP: 0.0}
        sure = [[0, 0] for _ in SURE]
        for x, y in zip(read[BF], read[FP]):
            assert (x["step"], x["id"]) == (y["step"], y["id"])
            for token, tx, ty, lx, ly in zip(texts[BF][x["step"], x["id"]]["o"], x["top"], y["top"], x["lp"], y["lp"]):
                n += 1
                again += tx == token
                same += tx == ty
                lp[BF] += lx
                lp[FP] += ly
                k = next(i for i, (lo, hi) in enumerate(SURE) if lo <= math.exp(lx) < hi)
                sure[k][0] += 1
                sure[k][1] += tx == ty
        out["read"] = {"texts": len(read[BF]), "positions": n, "bf16_again": round(again / n, 5), "same_top_token": round(same / n, 5),
                       "by_bf16_probability": [{"from": lo, "to": min(hi, 1), "positions": c, "same": s} for (lo, hi), (c, s) in zip(SURE, sure)],
                       "mean_log_probability": {k: round(v / n, 5) for k, v in lp.items()}}
    return out


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|---" + "|---:" * (len(head) - 1) + "|")
    for r in rows:
        print("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    print()


def tables(raw, e33, e34):
    tags = [t for t in (BF, FP, HIGH) if os.path.exists(f"{raw}/e35-sum-{t}.jsonl")]
    sums = {t: load(f"{raw}/e35-sum-{t}.jsonl") for t in tags}
    items = {t: {r["step"]: r for r in load(f"{raw}/e35-items-{t}.jsonl")} for t in tags}
    right = lambda r: {i: int(a == ref) for i, a, ref in zip(r["ids"], r["answer"], r["reference"])}  # noqa: E731
    steps = {t: {r["step"]: r for r in sums[t] if r["step"] != "speed"} for t in tags}
    for t in tags:
        for r in sums[t]:
            if "error" in r:
                print(f"ERROR in {t} {r['step']}: {r['error']}\n")

    print("### Speed\n")
    speed = {t: {(r["input_len"], r["output_len"], r["prompts"]): r for r in sums[t] if r["step"] == "speed"} for t in tags}
    per_m = lambda t, r: PRICE[t] / (r["tok_s"] * 3600) * 1e6  # noqa: E731
    rows = []
    for k, f in speed.get(FP, {}).items():
        b = speed.get(BF, {}).get(k)
        rows.append([f"{k[0]} in / {k[1]} out, {k[2]} prompts", b and f"{b['tok_s']:.0f}", f"{f['tok_s']:.0f}", b and f"{100 * (b['tok_s'] / f['tok_s'] - 1):+.1f}%",
                     b and f"{per_m(BF, b):.2f}", f"{per_m(FP, f):.2f}"])
    table(["workload", "BF16 tokens/s", "FP8 tokens/s", "BF16 against FP8", "BF16 $/M tokens", "FP8 $/M tokens"], rows)

    print("### Quality, paired by question\n")
    rows = []
    for s in ("letter", "gsm8k", "low"):
        if s in items.get(BF, {}) and s in items.get(FP, {}):
            b, f = items[BF][s], items[FP][s]
            diff, win, lose, p = paired(right(b), right(f))
            changed = sum(x != y for x, y in zip(b["answer"], f["answer"]))
            rows.append([s, len(b["ids"]), f"{100 * steps[BF][s]['accuracy']:.2f}%", f"{100 * steps[FP][s]['accuracy']:.2f}%", diff, f"+{win} / -{lose}", f"{p:.2f}", changed,
                         f"{steps[BF][s]['seconds']:.0f} / {steps[FP][s]['seconds']:.0f}", f"{steps[BF][s]['tokens_out']:,} / {steps[FP][s]['tokens_out']:,}"])
    table(["test", "questions", "BF16", "FP8", "BF16 - FP8, points", "only one right", "p", "answers that differ", "seconds", "tokens out"], rows)
    if "letter" in items.get(BF, {}) and "letter" in items.get(FP, {}):
        d = [x - y for x, y in zip(items[BF]["letter"]["p_right"], items[FP]["letter"]["p_right"]) if x is not None and y is not None]
        print(f"Probability of the right letter, BF16 - FP8: {statistics.fmean(d):+.2f} points ± {1.96 * statistics.pstdev(d) / math.sqrt(len(d)):.2f}")
    for t in (BF, FP):
        if "letter2" in items.get(t, {}):
            first, second = (dict(zip(items[t][s]["ids"], items[t][s]["answer"])) for s in ("letter", "letter2"))
            print(f"{t}: {sum(first[i] != a for i, a in second.items())} of {len(second)} letters change when the same questions run in another order")
    c = load_json(f"{raw}/e35-compare.json") or {}
    print("\n" + json.dumps(c, indent=1) + "\n")

    print("### Thinking (FP8, the same 400 questions)\n")
    levels = {}
    old = {}
    for r in load(f"{e33}/quality-compact.jsonl") if e33 else []:
        if r["tag"] == "qwen4-fp8":
            old.setdefault(r["benchmark"], {})[r["id"]] = r
    if "mmlu_long" in old:
        levels["off, free text (E33)"] = ({i: int(r["correct"]) for i, r in old["mmlu_long"].items()}, [r["n"] for r in old["mmlu_long"].values()], None)
        new = load_json(f"{e33}/mmlu-low-rescored.json")["answers"]
        levels["low (E33)"] = ({int(i): int(a == old["mmlu_low"][int(i)]["reference"]) for i, a in new.items()}, [r["n"] for r in old["mmlu_low"].values()], None)
    for t, s in ((BF, "low"), (FP, "low"), (HIGH, "high")):
        if s in items.get(t, {}):
            levels[f"{s} ({t})"] = (right(items[t][s]), items[t][s]["n"], (t, steps[t][s]))
    rows = []
    for name, (ok, n, info) in levels.items():
        n = sorted(n)
        cost = info and PRICE[info[0]] * info[1]["seconds"] / 3600 / len(n) * 1000
        rows.append([name, f"{100 * statistics.fmean(ok.values()):.2f}%", f"{statistics.fmean(n):.0f}", f"{statistics.median(n):.0f}", n[int(0.9 * len(n))], n[-1],
                     info and info[1]["cut_off"], info and f"{info[1]['seconds']:.0f}", info and f"{cost:.2f}"])
    table(["level", "right", "mean tokens out", "median", "90th percentile", "longest", "cut off", "seconds", "$ per 1,000 questions"], rows)
    top = "high (fp8-high)"
    for name in levels:
        if top in levels and name != top:
            diff, win, lose, p = paired(levels[top][0], levels[name][0])
            print(f"high against {name}: {diff} points, +{win} / -{lose}, p = {p:.3f}")

    print("\n### Triage\n")
    rows = {t: {r[0]: r for r in load_json(f"{raw}/e35-rows-{t}.json") or []} for t in tags}
    ref = {r["id"]: [r["id"], r["claim"], None, r["bucket"], " ".join(sorted(f for f in r["flags"] if f != "prompt_shield"))] for r in (load(f"{e34}/run3-results.jsonl") if e34 else [])}
    out = []
    for name, a, b in (("BF16 against FP8, low", rows.get(BF), rows.get(FP)), ("FP8 high against FP8 low", rows.get(HIGH), rows.get(FP)), ("FP8 low against E34", rows.get(FP), ref)):
        if a and b:
            ids = a.keys() & b.keys()
            out.append([name, len(ids)] + [sum(a[i][k] != b[i][k] for i in ids) if k != 2 or b is not ref else "" for k in (1, 2, 3, 4)])
    table(["reports with a different ...", "reports", "claim", "functions", "result", "flags"], out)
    for t in tags:
        path = f"{raw}/e35-triage-{t}.md"
        if os.path.exists(path):
            with open(path) as f:
                print(f"#### {t}\n{f.read()}")

    print("### Memory\n")
    table(["checkpoint", "lowest available, GiB", "most used by programs, GiB"], [[r["arm"], r["min_available_gib"], r["max_anon_gib"]] for r in load(f"{raw}/mem.jsonl")])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["compare", "tables"])
    ap.add_argument("folder")
    ap.add_argument("--e33", default="")
    ap.add_argument("--e34", default="")
    a = ap.parse_args()
    if a.what == "compare":
        print(json.dumps(compare(a.folder)))
    else:
        tables(a.folder, a.e33, a.e34)


if __name__ == "__main__":
    main()
