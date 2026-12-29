"""Scale one step of the small model to 40 layers (30 linear attention, 10 sparse attention, 40 MoE, 81 hyper-connections). Seconds on 2 cores."""
import glob, gzip, json, os, sys
def step(path, want):
    ev = [e for e in json.load(gzip.open(path))["traceEvents"] if e.get("ph") == "X" and "dur" in e]; runs = []
    for s in [e for e in ev if e["name"].startswith("execute_context") and want in e["name"]]:
        a, b = s["ts"], s["ts"] + s["dur"]
        x = sorted((e["ts"], -e["dur"], e["name"]) for e in ev if e["tid"] == s["tid"] and a <= e["ts"] and e["ts"] + e["dur"] <= b and (e["name"].startswith("_C::") or "ple_" in e["name"]))
        seg, hc, end = [0.0], [], -1
        for ts, d, n in x:
            if ts < end: continue
            end = ts - d
            if "hc_gated" in n: hc.append(-d / 1e6); seg.append(0.0)
            else: seg[-1] += -d / 1e6
        runs.append((seg, hc))
    runs = [r for r in runs if len(r[1]) == len(runs[-1][1])]; med = lambda v: sorted(v)[len(v) // 2]
    if len(runs) > 2: runs = runs[1:]
    seg = [med([r[0][i] for r in runs]) for i in range(len(runs[0][0]))]; hc = [med([r[1][i] for r in runs]) for i in range(len(runs[0][1]))]
    two = len(hc) == 5
    out = {"experts": 40 * (seg[2] + seg[4]) / 2 if two else 40 * seg[2], "hyper-connections": 81 * sum(hc) / len(hc), "linear attention": 30 * seg[1]}
    if two: out["sparse attention"] = 10 * seg[3]
    out["n-gram"] = seg[0]; return out
if __name__ == "__main__":
    for run in sys.argv[2:]:
        name, want = sys.argv[1].split(":"); r = step(glob.glob(f"{os.environ.get('RUNS', 'runs')}/{run}/prof/{name}_*.json.gz")[0], want); t = sum(r.values())
        print(f"{run:6s} {t:6.1f} s  " + "  ".join(f"{k} {v:.1f} ({v/t:.0%})" for k, v in r.items()))
