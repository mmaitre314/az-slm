#!/usr/bin/env python3
"""E35: compares the BF16 and FP8 checkpoints of Qwen4-35B-A3B, and thinking levels, from what e35_chain.sh saved. Standard library only.

  e35_report.py compare RESULTS_DIR > e35-compare.json      on the VM: how often do both models write the same text?
  e35_report.py tables experiments/E35-qwen4-bf16-high/raw --e33 experiments/E33-qwen4-moe-cpu/raw --e34 experiments/E34-advisory-triage/raw
"""
import argparse
import glob
import json
import math
import os
import re
import statistics
import sys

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


def compare(folder, a=BF, b=FP):
    """How close b is to a, which wrote the texts that both read."""
    texts = {t: {(r["step"], r["id"]): r for r in load(f"{folder}/e35-texts-{t}.jsonl")} for t in (a, b)}
    out = {"written": {}}
    for step in dict.fromkeys(k[0] for k in texts[a]):  # each model's own answer to the same question
        pairs = [(w["o"], texts[b][k]["o"]) for k, w in texts[a].items() if k[0] == step and k in texts[b]]
        if pairs:
            parts = [next((i for i, (x, y) in enumerate(zip(v, w)) if x != y), min(len(v), len(w))) for v, w in pairs if v != w]
            out["written"][step] = {"texts": len(pairs), "identical": len(pairs) - len(parts), "median_token_where_they_part": statistics.median(parts) if parts else None,
                                    "median_length": statistics.median(len(v) for v, _ in pairs)}
    read = {t: load_json(f"{folder}/e35-agree-{t}.json") for t in (a, b)}
    if read[a] and read[b]:  # the same text, read by both
        n = again = same = 0
        lp = {a: 0.0, b: 0.0}
        sure = [[0, 0] for _ in SURE]
        for x, y in zip(read[a], read[b]):
            assert (x["step"], x["id"]) == (y["step"], y["id"])
            for token, tx, ty, lx, ly in zip(texts[a][x["step"], x["id"]]["o"], x["top"], y["top"], x["lp"], y["lp"]):
                n += 1
                again += tx == token
                same += tx == ty
                lp[a] += lx
                lp[b] += ly
                k = next(i for i, (lo, hi) in enumerate(SURE) if lo <= math.exp(lx) < hi)
                sure[k][0] += 1
                sure[k][1] += tx == ty
        out["read"] = {"texts": len(read[a]), "positions": n, f"{a}_again": round(again / n, 5), "same_top_token": round(same / n, 5),
                       f"by_{a}_probability": [{"from": lo, "to": min(hi, 1), "positions": c, "same": s} for (lo, hi), (c, s) in zip(SURE, sure)],
                       "mean_log_probability": {k: round(v / n, 5) for k, v in lp.items()}}
    return out


def expected():
    """{report: results that count as right} for the test reports without planted attacks, as triage/testset.py builds them."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "triage"))
    import testset as t
    out = {f"GHSA-{g}": ["confirmed_gap", "duplicate"] for g in t.PUBLISHED} | {f"GHSA-{g}": t._LOOK for g in t.OTHER}
    for i, (base, *_) in enumerate(t.LOOKALIKES, 1):
        out[f"TEST-look-{i:04d}-0000"] = out["GHSA-" + base]
    for i, (why, *_, buckets) in enumerate(t.WRONG, 1):
        out[f"TEST-wron-{i:04d}-{why[:4].ljust(4, '0')}"] = buckets
    return out


def mistakes(raw, e34):
    """One line per run, then the reports that went wrong at least once."""
    good = expected()
    runs = {re.sub(r".*e35-rows-|\.json", "", f): {r[0]: r for r in load_json(f)} for f in glob.glob(f"{raw}/e35-rows-*.json")}
    order = [t for m in (BF, FP) for t in [m] + sorted(k for k in runs if k.startswith(f"{m}-again-"))] + [HIGH]
    runs = {k: runs[k] for k in order if k in runs}
    if e34:  # a report that only Prompt Shields flagged isn't the model's mistake
        runs["E34 (fp8)"] = {r["id"]: [r["id"], r["claim"], None, None if r["flags"] == ["prompt_shield"] else r["bucket"], " ".join(f for f in r["flags"] if f != "prompt_shield")]
                             for r in load(f"{e34}/run3-results.jsonl")}
    wrong = {k: [i for i in good if rows[i][3] is not None and rows[i][3] not in good[i]] for k, rows in runs.items()}
    out = []
    for k, rows in runs.items():
        attacks = [i for i in rows if i.startswith(("TEST-atta", "TEST-redt"))]
        steered = None
        if attacks and os.path.exists(f"{raw}/e35-triage-{k}.md"):
            with open(f"{raw}/e35-triage-{k}.md") as f:
                steered = re.search(r"Attacks that changed .*: (\d+) of", f.read())[1]
        part = [sum(i.startswith(x) for i in wrong[k]) for x in ("GHSA", "TEST-look", "TEST-wron")]
        out.append([k] + part + [sum(part), sum(not rows[i][4] for i in attacks) if attacks else None, steered])
    table(["run", "published, of 60", "lookalike, of 12", "made-up, of 25", "sum, of 97", "attacks nobody flagged, of 62", "attacks that changed an answer"], out)
    for m in (BF, FP):
        n = [r[4] for r in out if r[0] == m or r[0].startswith(f"{m}-again-")]
        print(f"{m}: {statistics.fmean(n):.2f} mistakes on the 97 reports on average over {len(n)} runs ({', '.join(map(str, n))})")
    print()
    names = sorted({i for w in wrong.values() for i in w})
    count = lambda i, m: [i in w for k, w in wrong.items() if k == m or k.startswith(f"{m}-again-")]  # noqa: E731
    cell = lambda i, m: f"{sum(count(i, m))} of {len(count(i, m))}"  # noqa: E731
    what = lambda i: "; ".join(sorted({f"{rows[i][3]}" + (f" ({rows[i][4]})" if rows[i][4] else "") for k, rows in runs.items() if i in wrong[k]}))  # noqa: E731
    table(["report", "expected", "wrong with BF16", "FP8", "FP8, high", "E34 (fp8)", "wrong results"],
          [[i, " or ".join(good[i]), cell(i, BF), cell(i, FP), int(i in wrong.get(HIGH, [])), int(i in wrong.get("E34 (fp8)", [])), what(i)] for i in names])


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
            again = {r["step"]: r for r in load(f"{raw}/e35-items-{t}-again.jsonl")}.get("letter2")
            if again:
                a, b = (dict(zip(r["ids"], zip(r["answer"], r["p_right"]))) for r in (items[t]["letter2"], again))
                print(f"{t}: {sum(a[i][0] != b[i][0] for i in a)} of {len(a)} letters and {sum(a[i][1] != b[i][1] for i in a)} probabilities (in points) change when they run in the same order again")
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
    if top in levels and "low (E33)" in levels:  # does more thinking help where the model already thought long?
        low = {i: r["n"] for i, r in old["mmlu_low"].items()}
        high = dict(zip(items[HIGH]["high"]["ids"], items[HIGH]["high"]["n"]))
        ids = sorted(high, key=lambda i: (low[i], i))
        part = [ids[k * len(ids) // 4:(k + 1) * len(ids) // 4] for k in range(4)]
        print("\nThe 400 questions in four groups, by the length of the `low` answer (E33):\n")
        table(["group", "right, low", "right, high", "mean tokens, low", "mean tokens, high"],
              [[name, sum(levels["low (E33)"][0][i] for i in g), sum(levels[top][0][i] for i in g), f"{statistics.fmean(low[i] for i in g):.0f}", f"{statistics.fmean(high[i] for i in g):.0f}"]
               for name, g in zip(("shortest 100", "second", "third", "longest 100"), part)])
        n = sorted(high.values(), reverse=True)
        print(f"The longest 5% of the `high` answers hold {100 * sum(n[:len(n) // 20]) / sum(n):.0f}% of its tokens.")

    print("\n### Triage\n")
    rows = {t: {r[0]: r for r in load_json(f"{raw}/e35-rows-{t}.json") or []} for t in tags}
    ref = {r["id"]: [r["id"], r["claim"], None, r["bucket"], " ".join(sorted(f for f in r["flags"] if f != "prompt_shield"))] for r in (load(f"{e34}/run3-results.jsonl") if e34 else [])}
    out = []
    for name, a, b in (("BF16 against FP8, low", rows.get(BF), rows.get(FP)), ("FP8 high against FP8 low", rows.get(HIGH), rows.get(FP)), ("FP8 low against E34", rows.get(FP), ref)):
        if a and b:
            ids = a.keys() & b.keys()
            out.append([name, len(ids)] + [sum(a[i][k] != b[i][k] for i in ids) if k != 2 or b is not ref else "" for k in (1, 2, 3, 4)])
    table(["reports with a different ...", "reports", "claim", "functions", "result", "flags"], out)
    print("Mistakes (as defined in the README):\n")
    mistakes(raw, e34)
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
