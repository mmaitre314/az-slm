"""The small model's prediction against E36, from all runs with vLLM's unchanged code. Medians of each part."""
import glob, os, statistics as st
from scale40 import step
M = os.environ.get("RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results/engine")) + "/"
def med(runs, name, want):
    r = [step(glob.glob(f"{M}{x}/prof/{name}_*.json.gz")[0], want) for x in runs]
    keys = {k for x in r for k in x}; return {k: st.median(x[k] for x in r if k in x) for k in sorted(keys)}
qsa = lambda n: (10 * (0.0055 + 0.0038) + 0.032 * 4) * n / 256; lm = lambda n: 0.0186 * 248320 / 32000 * n / 256
rows = []
for n, runs, ref in ((512, ("prof1", "ga1", "ga2"), 337.6), (4096, ("prof1", "prof5"), 559), (16384, ("prof3", "prof5", "pa1", "pa2", "pa3"), 625.4)):
    r = med([x for x in runs if x != "prof3" or n == 16384], f"prefill-{n}", f"({n})")
    if n == 16384:  # 256 experts per layer for everything but sparse attention, which only the two-layer runs have
        q = med(("prof3", "prof5"), f"prefill-{n}", f"({n})"); q["sparse attention"] = r["sparse attention"]; r = q
    t = sum(r.values()); print(f"prefill {n:6d}: {t:6.1f} s on 2 cores, {n/(t/4):4.0f} tok/s, E36 {ref:.0f}, {n/(t/4)/ref-1:+.0%}   " + "  ".join(f"{k} {v:.2f} ({v/t:.0%})" for k, v in r.items()))
for n, runs, ref in ((64, ("dec1", "dec3"), 0.5117), (256, ("ga1", "ga2"), 1.2798), (608, ("ga1", "ga2"), 2.5045)):
    r = med(runs, f"decode-{n}", f"generation_{n}({n})"); r["sparse attention"] = qsa(n); r["output layer"] = lm(n)
    t = sum(r.values()); print(f"decode  {n:6d}: {t:6.2f} s on 2 cores, {t/4:.2f} s per step, E36 {ref:.2f}, {t/4/ref-1:+.0%}   " + "  ".join(f"{k} {v:.2f} ({v/t:.0%})" for k, v in r.items()))
