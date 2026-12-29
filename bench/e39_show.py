"""E39: median and best of the timings of e39_kernels.py per case and build.   python e39_show.py FILE.jsonl [search_all|best_all]"""
import json, collections, statistics, sys
t = collections.defaultdict(lambda: collections.defaultdict(list))
what = sys.argv[2] if len(sys.argv) > 2 else "search_all"
for l in open(sys.argv[1]):
    r = json.loads(l); t[r["case"]][r["build"]] += r[what][1:]
for c, b in t.items(): print(c.replace("requests", "req").ljust(30), {k: (round(statistics.median(v), 3), round(min(v), 3)) for k, v in b.items()}, {len(v) for v in b.values()})
