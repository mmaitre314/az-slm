#!/usr/bin/env python3
"""The tables of experiments/E38-vm-speed/README.md from its raw data.   python3 bench/e38_report.py experiments/E38-vm-speed/raw"""
import json
import pathlib
import statistics as st
import sys


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")] if path.exists() else []


def hosts(raw):
    data, order = rows(raw / "hosts.jsonl"), []
    for r in data:
        key = (r["region"], r["host"], r["placement"])
        if key not in order:
            order.append(key)
    print("| region | host | measured | AMX, 8 cores | clock with it | AMX, 1 core | clock with it | light work, 8 cores | AVX-512 | memory |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    best = max(r["amx"] for r in data)
    summary = []
    for key in order:
        g = [r for r in data if (r["region"], r["host"], r["placement"]) == key]
        m = {k: st.mean(r[k] for r in g) for k in ("amx", "amx_ghz", "amx_1", "amx_1_ghz", "clock", "avx512", "memory")}
        summary.append((key, m, g))
        print(f"| {key[0]} | {key[1]} | {len(g)}× | {m['amx']:.1f} TFLOPS | {m['amx_ghz']:.2f} GHz | {m['amx_1']:.2f} | {m['amx_1_ghz']:.2f} | "
              f"{m['clock']:.2f} | {m['avx512']:.0f} GFLOPS | {m['memory']:.0f} GB/s |")
    print()
    for region in dict.fromkeys(k[0] for k, _, _ in summary):
        v = [m["amx"] for k, m, _ in summary if k[0] == region]
        print(f"{region}: {len(v)} placements on {len({k[1] for k, _, _ in summary if k[0] == region})} hosts, AMX {min(v):.1f} to {max(v):.1f} TFLOPS, median {st.median(v):.1f}")
    v = [m["amx"] for _, m, _ in summary]
    print(f"H1 all placements: {min(v):.1f} to {max(v):.1f}, the best is {max(v) / min(v) - 1:.0%} above the worst; memory "
          f"{min(m['memory'] for _, m, _ in summary):.0f} to {max(m['memory'] for _, m, _ in summary):.0f} GB/s")
    v = [r["amx"] / r["amx_ghz"] for r in data]
    print(f"H2 TFLOPS per GHz: {min(v):.2f} to {max(v):.2f}, spread {max(v) / min(v) - 1:.1%}")
    ref = max(m["amx_1"] for _, m, _ in summary)
    print("H3 one core against the best host's: " + ", ".join(f"{k[1]} {m['amx_1'] / ref - 1:+.0%}" for k, m, _ in summary))
    print("H5 same placement, largest change between measurements: " + ", ".join(
        f"{k[1]} {max(r['amx'] for r in g) / min(r['amx'] for r in g) - 1:.1%}" for k, _, g in summary if len(g) > 1))
    print(f"H6 within 10% of the best: {sum(m['amx'] >= 0.9 * best for _, m, _ in summary)} of {len(summary)} placements")
    moved = [r["moved_s"] for r in data if r.get("moved_s")]
    if moved:
        print(f"A move takes {min(moved)} to {max(moved)} s, median {st.median(moved):.0f}")


def serve(raw):
    data = rows(raw / "serve.jsonl")
    print("\n| vLLM server | the text read in | tokens/s | 8 questions about it, together | tokens reused | right |\n| --- | ---: | ---: | ---: | ---: | ---: |")
    for label, name in (("off", "as it is"), ("on", "with `amx_search`")):
        g = [r for r in data if r["label"] == label]
        if g:
            first, rest = g[0], g[1:]
            print(f"| {name} | {first['first_token_s'] / 60:.1f} minutes | {first['prompt_tokens'] / first['first_token_s']:.0f} | {max(r['wall_s'] for r in rest):.0f} s | "
                  f"{sum(r['cached_tokens'] or 0 for r in rest) / sum(r['prompt_tokens'] for r in rest):.1%} | {sum(r['right'] for r in g)} of {len(g)} |")
    a, b = ([r["answer"] for r in data if r["label"] == x] for x in ("off", "on"))
    if a and b:
        t = [next(r["first_token_s"] for r in data if r["label"] == x) for x in ("off", "on")]
        print(f"\nReading {t[0] / t[1]:.2f}× as fast; {sum(x == y for x, y in zip(a, b))} of {len(a)} answers are the same.")


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    hosts(folder)
    serve(folder)
