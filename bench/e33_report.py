#!/usr/bin/env python3
"""Tables for E33 (Qwen4-35B-A3B on vLLM CPU) from the harvested raw files. Standard library only.

  e33_report.py experiments/E33-qwen4-moe-cpu/raw --price 1.326 \
      --quality-ref experiments/E16-task-quality/raw/quality-tasks.jsonl

Prints markdown: throughput and $ per million tokens per workload, quality with a paired comparison against
Qwen3.8-27B W8A8 and BF16 (exact McNemar test on the questions the two models score differently),
speculative decoding, the decision readout, memory, and the llama.cpp runs.
"""
import argparse
import json
import math
import os


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()] if os.path.exists(path) else []


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw")
    ap.add_argument("--price", type=float, required=True, help="all-in $/h of the VM")
    ap.add_argument("--quality-ref", default="")
    a = ap.parse_args()
    per_m = lambda tps: a.price / (tps * 3600) * 1e6  # noqa: E731
    f = lambda name: os.path.join(a.raw, name)  # noqa: E731

    rows = []
    for r in load(f("e33-sweep.jsonl")):
        model = "Qwen3.8-27B W8A8" if "27B" in r["model"] else "Qwen4-35B-A3B FP8"
        out = r["total_output_tokens"] / r["elapsed_time"] if r["output_len"] > 1 else None
        rows.append([model, f"{r['workload']} {r['input_len']}/{r['output_len']}", r.get("prompts"), r["num_prompts"],
                     r.get("max_num_batched_tokens"), r["elapsed_time"], f"{r['tokens_per_second']:.0f}",
                     f"{out:.1f}" if out else None, f"{per_m(r['tokens_per_second']):.2f}",
                     f"{a.price * r['elapsed_time'] / 3600 / r['num_prompts'] * 1000:.2f}"])
    print("### Throughput\n")
    table(["model", "workload (in/out)", "prompts", "batch", "max batched tokens", "wall (s)", "total tok/s", "output tok/s",
           "$/M tokens", "$ per 1k requests"], rows)

    q = load(f("quality-compact.jsonl"))
    ref = load(a.quality_ref) if a.quality_ref else []
    tags = {}
    for r in ref + q:
        tags.setdefault((r["benchmark"], r["tag"]), {})[r["id"]] = r
    fix = f("mmlu-low-rescored.json")  # light-thinking answers re-read from the end of each output
    if os.path.exists(fix):
        low = tags.pop(("mmlu_low", "qwen4-fp8"), {})
        new = {int(i): v for i, v in json.load(open(fix))["answers"].items()}
        tags[("mmlu", "qwen4-fp8-light-thinking")] = {i: {**low[i], "answer": v, "correct": v == low[i]["reference"]} for i, v in new.items()}
    print("### Quality (paired by question)\n")
    rows = []
    for (bench, tag), d in sorted(tags.items()):
        row = [bench, tag, len(d), f"{100 * sum(x['correct'] for x in d.values()) / len(d):.2f}%"]
        for base in ("w8a8", "qwen4-fp8"):
            o = tags.get((bench, base))
            if not o or base == tag:
                row.append(None)
                continue
            ids = set(d) & set(o)
            win = sum(d[i]["correct"] and not o[i]["correct"] for i in ids)
            lose = sum(o[i]["correct"] and not d[i]["correct"] for i in ids)
            row.append(f"{100 * (win - lose) / len(ids):+.2f} (+{win}/−{lose}, p = {mcnemar(win, lose):.3f})")
        rows.append(row)
    table(["benchmark", "model tag", "n", "accuracy", "vs Qwen3.8-27B W8A8", "vs Qwen4 FP8"], rows)

    print("### Quality runs: time and speculative decoding\n")
    rows = []
    for r in load(f("quality-summary.jsonl")):
        s = r.get("spec") or {}
        rows.append([r["tag"], r["benchmark"], f"{100 * r['accuracy']:.2f}%", r["wall_seconds"], r["output_tokens"],
                     f"{r['output_tokens'] / r['wall_seconds']:.1f}", r["n_truncated"], s.get("acceptance_rate"), s.get("mean_acceptance_length")])
    table(["tag", "benchmark", "accuracy", "wall (s)", "output tokens", "output tok/s", "truncated", "acceptance rate",
           "tokens per step"], rows)

    print("### Decision readout\n")
    best = {}
    for r in load(f("summary-e33.jsonl")):
        k = (r["model"], r["dataset"])
        if r["n"] and (k not in best or r["items_per_s"] > best[k]["items_per_s"]):
            best[k] = r
    score = {(r["model"], r["dataset"]): r for r in load(f("score-all.jsonl"))}
    rows = []
    for (m, ds), r in best.items():
        sc = score.get((m, ds), {})
        rows.append([m, ds, r["n"], f"{100 * sc['acc']:.1f}" if sc.get("acc") is not None else None, sc.get("ece"),
                     sc.get("ece_T_heldout"), f"{r['prompt_tokens'] / r['n']:.0f}", f"{r['tok_per_s']:.0f}", r["items_per_s"],
                     f"{a.price / (r['items_per_s'] * 3.6):.4f}"])
    table(["model", "set", "n", "accuracy %", "ECE", "ECE after T", "tok/item", "prompt tok/s", "decisions/s", "$ per 1k decisions"], rows)

    print("### Memory\n")
    table(["step", "lowest MemAvailable (GiB)", "peak anonymous (GiB)"],
          [[r["step"], r["min_available_gib"], r["max_anon_gib"]] for r in load(f("mem.jsonl"))])

    print("### llama.cpp\n")
    table(["build", "npl", "prefill t/s", "decode t/s", "total t/s", "$/M total"],
          [[r["build"], r["pl"], f"{r['speed_pp']:.0f}", f"{r['speed_tg']:.1f}", f"{r['speed']:.0f}", f"{per_m(r['speed']):.2f}"]
           for r in load(f("llama-batched.jsonl"))])
    for r in load(f("llama-check.jsonl")):
        print("- " + json.dumps({k: v for k, v in r.items() if not k.startswith("sample")}))


if __name__ == "__main__":
    main()
