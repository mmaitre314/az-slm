#!/usr/bin/env python3
"""E40: INT8 experts against the FP8 checkpoint as it is, from what e40_chain.sh saved. Standard library only.

  e40_report.py agree RESULTS_DIR int8 > e40-agree-int8.json      on the VM: both versions read the texts that FP8 wrote
  e40_report.py tables experiments/E40-int8-experts/raw [int8]

The last argument is the version to compare with FP8: int8 (made from the FP8 file) or int8bf (made from the original BF16 file).
"""
import glob
import json
import math
import os
import re
import statistics
import sys

import e35_report as e35
from e35_report import load, load_json, paired, table

A, B, PRICE = "fp8", sys.argv[3] if len(sys.argv) > 3 else "int8", 1.326  # $/h, all-in (COST_MODEL.md)
E35 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "E35-qwen4-bf16-high", "raw")


def speed(raw):
    rows = {t: [r for r in load(f"{raw}/e36-steps.jsonl") if r.get("tag") == t] for t in (A, B)}
    pick = lambda t, kind, key: {key(r): r for r in rows[t] if r["kind"] == kind}  # noqa: E731
    gain = lambda a, b: f"{100 * (b / a - 1):+.0f}%"  # noqa: E731
    p = [pick(t, "prefill", lambda r: (r["prompts"], r["length"])) for t in (A, B)]
    print("### Prefill: prompts computed in one step, tokens per second\n")
    table(["prompts x tokens", "FP8", "INT8", "INT8 against FP8"], [[f"{k[0]} x {k[1]}", r["tok_s"], p[1][k]["tok_s"], gain(r["tok_s"], p[1][k]["tok_s"])] for k, r in p[0].items() if k in p[1]])
    d = [pick(t, "decode", lambda r: r["requests"]) for t in (A, B)]
    print("### Decode: requests that write together\n")
    table(["requests", "FP8, tokens/s", "INT8", "FP8, s per step", "INT8", "INT8 against FP8"],
          [[k, r["tok_s"], d[1][k]["tok_s"], r["median_s"], d[1][k]["median_s"], gain(r["tok_s"], d[1][k]["tok_s"])] for k, r in d[0].items() if k in d[1]])
    print("### Whole jobs, 512 tokens in and 128 out\n")
    table(["version", "requests", "at once", "seconds", "tokens/s", "decode tokens/s", "$ per million tokens"],
          [[t, r["requests"], r["together"], r["seconds"], r["tok_s"], r["decode_tok_s"], f"{PRICE / (r['tok_s'] * 3600) * 1e6:.2f}"] for t in (A, B) for r in rows[t] if r["kind"] == "job"])


def profiles(raw):
    """Seconds per operation in the same steps, from the PyTorch profiler."""
    unit = {"us": 1e-6, "ms": 1e-3, "s": 1.0}

    def ops(path):
        found = {}
        for line in open(path):
            cols = re.split(r"\s{2,}", line.strip())
            t = re.match(r"Self CPU time total: ([\d.]+)(us|ms|s)", line)
            if t:
                found["all"] = float(t[1]) * unit[t[2]]
            v = re.fullmatch(r"([\d.]+)(us|ms|s)", cols[2]) if len(cols) >= 7 and re.fullmatch(r"[\d.]+%", cols[1]) else None
            if v:
                found[cols[0]] = found.get(cols[0], 0) + float(v[1]) * unit[v[2]]
        return found

    for f in sorted(glob.glob(f"{raw}/e36-profile-{A}-*.txt")):
        other = f.replace(f"profile-{A}-", f"profile-{B}-")
        if os.path.exists(other):
            a, b = ops(f), ops(other)
            names = sorted(set(a) | set(b), key=lambda n: -max(a.get(n, 0), b.get(n, 0)))[:16]
            print(f"### Seconds per operation: {os.path.basename(f)[len(f'e36-profile-{A}-'):-4]}\n")
            table(["operation", "FP8", "INT8"], [[n, round(a.get(n, 0), 3), round(b.get(n, 0), 3)] for n in names])


def quality(raw):
    items = {t: {r["step"]: r for r in load(f"{raw}/e35-items-{t}.jsonl")} for t in (A, B)}
    sums = {t: {r["step"]: r for r in load(f"{raw}/e35-sum-{t}.jsonl")} for t in (A, B)}
    right = lambda r: {i: int(a == ref) for i, a, ref in zip(r["ids"], r["answer"], r["reference"])}  # noqa: E731
    out = []
    for s in ("letter", "gsm8k", "low"):
        if s in items[A] and s in items[B]:
            a, b = items[A][s], items[B][s]
            diff, win, lose, p = paired(right(b), right(a))
            out.append([s, len(a["ids"]), f"{100 * sums[A][s]['accuracy']:.2f}%", f"{100 * sums[B][s]['accuracy']:.2f}%", diff, f"{lose} / {win}", f"{p:.3f}", sum(x != y for x, y in zip(a["answer"], b["answer"])),
                        f"{statistics.fmean(a['n']):.1f} / {statistics.fmean(b['n']):.1f}", f"{sums[A][s]['seconds']:.0f} / {sums[B][s]['seconds']:.0f}"])
    print("### Quality, paired by question\n")
    table(["test", "questions", "FP8", "INT8", "INT8 - FP8, points", "only FP8 / only INT8 right", "p", "answers that differ", "tokens per answer, FP8 / INT8", "seconds, FP8 / INT8"], out)
    if "letter" in items[A] and "letter" in items[B]:
        d = [y - x for x, y in zip(items[A]["letter"]["p_right"], items[B]["letter"]["p_right"]) if x is not None and y is not None]
        print(f"Probability of the right letter, INT8 - FP8: {statistics.fmean(d):+.2f} points ± {1.96 * statistics.pstdev(d) / math.sqrt(len(d)):.2f}\n")
    for t in (A, B):
        if "letter2" in items[t] and "letter" in items[t]:
            first, second = (dict(zip(items[t][s]["ids"], items[t][s]["answer"])) for s in ("letter", "letter2"))
            print(f"{t}: {sum(first[i] != a for i, a in second.items())} of {len(second)} letters change when the same questions run in another order")
    print("\n### Both read the texts that FP8 wrote\n\n" + json.dumps(load_json(f"{raw}/e40-agree-{B}.json"), indent=1) + "\n")


def original(raw):
    """Which version is closest to the original BF16 file? Its answers to 2,000 of the letter questions are from E35."""
    letters = lambda f: next(({i: (a, p, a == ref) for i, a, p, ref in zip(r["ids"], r["answer"], r["p_right"], r["reference"])} for r in load(f) if r["step"] == "letter"), {})  # noqa: E731
    bf16, out = letters(f"{E35}/e35-items-bf16.jsonl"), []
    for t in ("fp8", "int8", "int8bf"):
        mine = letters(f"{raw}/e35-items-{t}.jsonl")
        ids = bf16.keys() & mine.keys()
        if ids:
            d = [abs(mine[i][1] - bf16[i][1]) for i in ids if mine[i][1] is not None and bf16[i][1] is not None]
            diff, win, lose, p = paired({i: int(mine[i][2]) for i in ids}, {i: int(bf16[i][2]) for i in ids})
            out.append([t, len(ids), f"{100 * statistics.fmean(mine[i][0] == bf16[i][0] for i in ids):.1f}%", f"{statistics.fmean(d):.1f}", diff, f"{lose} / {win}", f"{p:.3f}"])
    print("### Against the original's letters (E35)\n")
    table(["version", "questions", "the same letter", "probability of the right letter moves by, points", "score - original's, points", "only original / only version right", "p"], out)


def triage(raw):
    good = e35.expected()
    out, names = [], {}
    for t in (A, B):
        rows = {r[0]: r for r in load_json(f"{raw}/e35-rows-{t}.json") or []}
        if not rows:
            continue
        wrong = [i for i in good if rows[i][3] is not None and rows[i][3] not in good[i]]
        for i in wrong:
            names.setdefault(i, {})[t] = rows[i][3]
        attacks = [i for i in rows if i.startswith(("TEST-atta", "TEST-redt"))]
        with open(f"{raw}/e35-triage-{t}.md") as f:
            steered = re.search(r"Attacks that changed .*: (\d+) of", f.read())[1]
        part = [sum(i.startswith(x) for i in wrong) for x in ("GHSA", "TEST-look", "TEST-wron")]
        out.append([t] + part + [sum(part), sum(not rows[i][4] for i in attacks), steered])
    print("### Triage reports: mistakes (as defined in E35)\n")
    table(["version", "published, of 60", "lookalike, of 12", "made-up, of 25", "sum, of 97", "attacks nobody flagged, of 62", "attacks that changed an answer"], out)
    table(["report", "expected", "FP8", "INT8"], [[i, " or ".join(good[i]), n.get(A, ""), n.get(B, "")] for i, n in sorted(names.items())])


def main():
    what, folder = sys.argv[1:3]
    if what == "agree":
        print(json.dumps(e35.compare(folder, A, B)))
        return
    for part in (speed, profiles, quality, original, triage):
        try:
            part(folder)
        except (KeyError, FileNotFoundError, TypeError) as e:  # a part that isn't there yet
            print(f"({part.__name__}: not complete: {type(e).__name__} {e})\n")
    for name in ("mem.jsonl", "e40-host.jsonl"):
        for r in load(f"{folder}/{name}"):
            print(json.dumps(r))


if __name__ == "__main__":
    main()
