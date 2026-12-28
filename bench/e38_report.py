#!/usr/bin/env python3
"""The tables of experiments/E38-vm-speed/README.md from its raw data.   python3 bench/e38_report.py experiments/E38-vm-speed/raw"""
import json
import pathlib
import statistics as st
import sys

KINDS = (("fast", 3.3, 9), ("in between", 2.33, 3.3), ("slow", 0, 2.33))  # by the clock with AMX on all cores, in GHz


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")] if path.exists() else []


def spread(v):
    return max(v) / min(v) - 1


def placements(data):
    out = {}
    for r in data:
        r["amx_core"] = r["amx"] / r["cores"]
        out.setdefault((r["vm"], r["placement"]), []).append(r)
    done = []
    for g in out.values():
        m = {k: st.mean(r[k] for r in g) for k in ("amx", "amx_core", "amx_ghz", "amx_1", "amx_1_ghz", "clock", "avx512_ghz", "memory")}
        kind = next(k for k, low, high in KINDS if low <= m["amx_ghz"] < high)
        done.append({**{k: g[0][k] for k in ("region", "host", "size", "vm", "placement", "time")}, **m, "kind": kind, "rows": g})
    return done


def hosts(raw):
    data = rows(raw / "hosts.jsonl")
    p = placements(data)
    print("| VM | placement | region, host | AMX, all cores | clock with it | clock, light work | clock, AVX-512 | memory | |\n| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for x in p:
        if x["size"] == "E16ds_v6":
            print(f"| `{x['vm']}` | {x['placement']} | {x['region']}, {x['host']} | {x['amx']:.1f} TFLOPS | {x['amx_ghz']:.2f} GHz | {x['clock']:.2f} | {x['avx512_ghz']:.2f} | {x['memory']:.0f} GB/s | {x['kind']} |")
    print("\n| region | placements | fast | in between | slow | AMX per core, TFLOPS |\n| --- | ---: | ---: | ---: | ---: | --- |")
    for region in sorted({x["region"] for x in p}, key=lambda r: (-sum(x["kind"] == "fast" for x in p if x["region"] == r) / sum(x["region"] == r for x in p), r)):
        g = [x for x in p if x["region"] == region]
        print(f"| {region} | {len(g)} | " + " | ".join(str(sum(x["kind"] == k for x in g)) for k, _, _ in KINDS) + " | " + ", ".join(f"{x['amx_core']:.2f}" for x in g) + " |")
    print("\n| kind | placements | clock with AMX | light work | AVX-512 | AMX per core |\n| --- | ---: | ---: | ---: | ---: | ---: |")
    span = lambda v: f"{min(v):.2f} to {max(v):.2f}"
    for k, _, _ in KINDS:
        g = [r for x in p if x["kind"] == k for r in x["rows"]]
        print(f"| {k} | {sum(x['kind'] == k for x in p)} | " + " | ".join(span([r[c] for r in g]) for c in ("amx_ghz", "clock", "avx512_ghz", "amx_core")) + " |")
    print()
    for vm in ("hx-a", "hs-westus3"):
        v = [x["amx"] for x in p if x["vm"] == vm]
        big = [x["memory"] for x in p if x["vm"] == vm]
        print(f"H1 {vm}: {min(v):.2f} to {max(v):.2f} TFLOPS in {len(v)} placements, {spread(v):+.0%}; memory {min(big):.0f} to {max(big):.0f} GB/s")
    print(f"H2 AMX per core and GHz: spread {spread([r['amx_core'] / r['amx_ghz'] for r in data]):.1%}; the speeds themselves {spread([r['amx_core'] for r in data]):.0%}")
    best = max(x["amx_1"] for x in p)
    for k, _, _ in KINDS:
        v = [x["amx_1"] / best - 1 for x in p if x["kind"] == k]
        print(f"H3 one core alone, {k}: {min(v):+.0%} to {max(v):+.0%} against the best host")
    v = [spread([r["amx"] for r in x["rows"]]) for x in p if len(x["rows"]) > 1]
    gap = [(int(t[-1][:2]) * 60 + int(t[-1][3:5])) - (int(t[0][:2]) * 60 + int(t[0][3:5])) for x in p if len(x["rows"]) > 1 for t in [[r["time"] for r in x["rows"]]]]
    print(f"H5 two measurements on the same host, up to {max(gap)} minutes apart: {max(v):.1%} at most")
    top = max(x["amx_core"] for x in p)
    print(f"H6 within 10% of the best: {sum(x['amx_core'] >= 0.9 * top for x in p)} of {len(p)} placements on {len({(x['region'], x['host']) for x in p})} hosts")
    both = [r for r in {x["region"] for x in p} if len({x["kind"] == "fast" for x in p if x["region"] == r}) > 1]
    print("H4, H7 regions with fast and other hosts:", ", ".join(sorted(both)))
    print("settings of the hosts:", sorted({(r.get("throttle_max"), r.get("throttle_min"), r.get("idle_max")) for r in data if r.get("throttle_max")}))
    moved = [r["moved_s"] for r in data if r.get("moved_s")]
    print(f"a move takes {min(moved)} to {max(moved)} s, median {st.median(moved):.0f}")
    for r in rows(raw / "series.jsonl"):
        print(f"second by second, {r['region']} host {r['host']}: {len(r['amx'])} s, {min(r['amx']):.2f} to {max(r['amx']):.2f} TFLOPS")


def serve(raw):
    data = rows(raw / "serve.jsonl")
    print("\n| vLLM server | the text read in | tokens/s | first word of 8 more answers | right |\n| --- | ---: | ---: | ---: | ---: |")
    t = {}
    for label, name in (("off", "as it is"), ("on", "with `amx_search`")):
        g = [r for r in data if r["label"] == label]
        t[label] = g[0]["first_token_s"]
        print(f"| {name} | {t[label] / 60:.1f} minutes | {g[0]['prompt_tokens'] / t[label]:.0f} | {st.median(r['first_token_s'] for r in g[1:]):.1f} s | {sum(r['right'] for r in g)} of {len(g)} |")
    a, b = ([r["answer"] for r in data if r["label"] == x] for x in ("off", "on"))
    print(f"\nReading {t['off'] / t['on']:.2f}× as fast; {sum(x == y for x, y in zip(a, b))} of {len(a)} answers are the same.")


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    hosts(folder)
    serve(folder)
