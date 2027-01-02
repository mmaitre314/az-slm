#!/usr/bin/env python3
"""The triage steps: clean, Prompt Shields, read (model), check, judge (model), sort. Run by run.sh on the VM and by laptop/laptop.py.

  python3 pipeline.py --input advisories.json --work DIR [--queue DIR] [--states triage,draft] [--repo OWNER/REPO]
                      [--versions versions.json] [--no-shield] [--effort low]

The queue directory is shared with model.py. Results: DIR/report.html, report.csv, clean.json, rows.json. The output of this
script holds only counts, because it ends up in logs that an AI assistant reads.
--versions maps advisory IDs to picklescan versions, to check old advisories against the version they were about.
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
import urllib.error

import check
import clean
import prompts
import report


def say(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def load(path, states):
    """All advisories in a file made by `gh api --paginate` (one JSON array, or one per page)."""
    with open(path, "rb") as f:
        data = f.read()
    s = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")  # older PowerShell writes UTF-16
    dec, pos, rows = json.JSONDecoder(), 0, []
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        d, pos = dec.raw_decode(s, pos)
        for x in d if isinstance(d, list) else [d]:
            rows += x if isinstance(x, list) else [x]
    unique = {r.get("ghsa_id"): r for r in rows if not states or r.get("state") in states}
    return list(unique.values())


def save_json(path, data):
    """Replaces a file in one step, so that an interrupted run never leaves half of it."""
    with open(path + ".tmp", "w") as f:
        json.dump(data, f)
    for i in range(50):
        try:
            return os.replace(path + ".tmp", path)
        except PermissionError:  # on Windows, while a virus scanner looks at the old file
            if i == 49:
                raise
            time.sleep(0.1)


MODEL_TIMEOUT = 5400  # seconds to wait for one batch
LIMITS = {"off": (1400, 1200), "low": (1400, 1200), "high": (5000, 4000)}  # most tokens per answer, thinking included: read, judge


def question_key(schema, effort, max_tokens, item):
    return hashlib.sha256(json.dumps([schema, effort, max_tokens, item["system"], item.get("about") or item["user"]]).encode()).hexdigest()


def by_file(queue, name, job):
    """Hand a job to model.py and wait for its answers."""
    req, ans = f"{queue}/{name}.request.json", f"{queue}/{name}.answer.json"
    if os.path.exists(ans):
        os.remove(ans)
    with open(req + ".tmp", "w") as f:
        json.dump(job, f)
    os.replace(req + ".tmp", req)
    t = time.time()
    while not os.path.exists(ans):
        if time.time() - t > MODEL_TIMEOUT or os.path.exists(f"{queue}/failed"):
            raise SystemExit(f"no answer from the model for {name}")
        time.sleep(0.5)
    with open(ans) as f:
        d = json.load(f)
    os.remove(req)
    return d["items"], d["seconds"]


def ask(queue, name, schema, items, effort, max_tokens, keep=None, cache=None):
    """Put questions to the model. Returns {id: parsed answer or None} and the run's numbers. `queue` is the directory shared with
    model.py, or a function that takes a job and yields its answers one by one. `cache` is a file with earlier answers: the same
    question isn't asked again, so a repeated run only works on what is new."""
    keep = keep or (lambda text: prompts.parse(text, schema))
    old = {}
    if cache and os.path.exists(cache):
        with open(cache) as f:
            old = json.load(f)
    key = {i["id"]: question_key(schema, effort, max_tokens, i) for i in items}
    got = {i: keep(old[k]) for i, k in key.items() if k in old}
    items = [{k: i[k] for k in ("id", "system", "user")} for i in items if got.get(i["id"]) is None]
    if not items:
        say(f"{name}: " + (f"all {len(got)} answered in an earlier run" if got else "nothing to ask"))
        return got, {"seconds": 0, "tokens_in": 0, "tokens_out": 0, "n": 0, "refused": []}
    known, refused, tin, tout = len(got), set(), 0, 0
    job = {"schema": schema, "effort": effort, "max_tokens": max_tokens, "items": items}
    t = saved = time.time()
    answers, seconds = (queue(name, job), None) if callable(queue) else by_file(queue, name, job)
    try:
        for i in answers:
            got[i["id"]] = keep(i["text"]) if i["finish"] == "stop" else None
            if got[i["id"]] is not None:
                old[key[i["id"]]] = i["text"]
            if i["finish"] == "control_tokens":
                refused.add(i["id"])
            tin, tout = tin + i["tokens_in"], tout + i["tokens_out"]
            if cache and time.time() - saved > 10:
                save_json(cache, old)
                saved = time.time()
    finally:  # also when it was interrupted
        if cache:
            save_json(cache, old)
    seconds = round(time.time() - t, 1) if seconds is None else seconds
    say(f"{name}: {len(items)} prompts{f' ({known} more answered in an earlier run)' if known else ''}, {sum(v is None for v in got.values())} without a usable answer, "
        f"{tin} tokens in, {tout} out, {seconds} s")
    return got, {"seconds": seconds, "tokens_in": tin, "tokens_out": tout, "n": len(items), "refused": sorted(refused)}


def ask_twice(queue, name, schema, items, effort, max_tokens, cache):
    """Items without a usable answer get a second try without thinking."""
    got, stats = ask(queue, name, schema, items, effort, max_tokens, cache=cache)
    again = [i for i in items if got.get(i["id"]) is None and i["id"] not in stats["refused"]]
    if again and effort != "off":
        more, s2 = ask(queue, name + "-again", schema, again, "off", 700, cache=cache)
        got.update(more)
        for k in ("seconds", "tokens_in", "tokens_out"):
            stats[k] += s2[k]
    return got, stats


def shield_all(rows, cache_path):
    """Prompt Shields on overlapping pieces of each report. Answers are cached by content, because the free tier is limited."""
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    import azure_io
    pieces = {r["id"]: clean.windows(r["shield_text"]) for r in rows}
    key = {p: hashlib.sha256(p.encode()).hexdigest() for ps in pieces.values() for p in ps}
    todo = [p for p in key if key[p] not in cache]
    batches = [todo[i:i + azure_io.MAX_DOCS] for i in range(0, len(todo), azure_io.MAX_DOCS)]
    calls = 0
    with cf.ThreadPoolExecutor(3) as ex:
        for batch, result in zip(batches, ex.map(azure_io.shield, batches)):
            calls += 1
            cache.update({key[p]: bool(v) for p, v in zip(batch, result)})
    save_json(cache_path, cache)
    say(f"Prompt Shields: {len(key)} pieces, {calls} requests")
    return {i: [cache[key[p]] for p in ps] for i, ps in pieces.items()}


def look_up(wanted, cache):
    """Source code for each (module, name, package, created); one thread per package."""
    if not wanted:
        return {}
    src = check.Sources(cache)
    groups = collections.defaultdict(list)
    for u in sorted(wanted):
        groups[u[2] if u[2] not in ("", "python") else u[0].split(".")[0]].append(u)

    def work(group):
        out = {}
        for u in group:
            try:
                out[u] = src.find(*u)
            except Exception as e:  # never print what was being looked up
                out[u] = {"status": "lookup_failed", "where": type(e).__name__, "source": None, "facts": {}}
        return out
    with cf.ThreadPoolExecutor(8) as ex:
        return {u: hit for part in ex.map(work, groups.values()) for u, hit in part.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--queue", help="directory shared with model.py; default: WORK/queue")
    ap.add_argument("--cache", default="/mnt/data/triage/cache", help="one per model: answers are remembered by question")
    ap.add_argument("--answers", help="file with the remembered answers; default: CACHE/answers.json")
    ap.add_argument("--states", default="", help="comma-separated; default: all")
    ap.add_argument("--repo", default="mmaitre314/picklescan")
    ap.add_argument("--versions")
    ap.add_argument("--effort", default="low", choices=list(LIMITS))
    ap.add_argument("--no-shield", action="store_true")
    a = ap.parse_args()
    queue = a.queue or f"{a.work}/queue"
    os.makedirs(queue, exist_ok=True)
    run(a, queue, "Qwen4")


def run(a, queue, model):
    """All steps, with the settings in `a` (see main). `queue` is how to reach the model (see ask), `model` its name for the report."""
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    answers = a.answers or f"{a.cache}/answers.json"
    t0, stats = time.time(), {}

    raw = load(a.input, set(filter(None, a.states.split(","))))
    rows = [clean.clean(r) for r in raw]
    say(f"cleaned {len(rows)} advisories: {dict(collections.Counter(f for r in rows for f in r['flags'])) or 'no flags'}")
    if not rows:
        raise SystemExit("nothing to do")

    if not a.no_shield:
        hits = shield_all(rows, f"{a.cache}/shield.json")
        for r in rows:
            r["shield_hits"] = sum(hits[r["id"]])
            if r["shield_hits"]:
                r["flags"].append("prompt_shield")

    # read
    got, stats["read"] = ask_twice(queue, "read", prompts.READ_SCHEMA, [prompts.read_request(r) for r in rows], a.effort, LIMITS[a.effort][0], answers)
    for r in rows:
        d = got.get(r["id"])
        r["read_ok"] = d is not None
        r.update(d or {"explanation": "(no usable answer from the model)", "claim": None, "functions": [], "package": "", **{k: False for k in prompts.RISKS}})
        r["flags"] += [k for k in prompts.RISKS if r[k]]
        if r["id"] in stats["read"]["refused"]:
            r["flags"].append("refused")

    # check: find each function's source without running anything, then ask picklescan about the names
    dropped = 0
    for r in rows:  # a name that isn't in the report was made up by the model
        real = [f for f in r["functions"] if re.search(rf"\b{re.escape(f['name'].split('.')[-1])}\b", r["text"])]
        dropped += len(r["functions"]) - len(real)
        names = dict.fromkeys(w for f in real for w in check.as_written(r["text"], f["module"], f["name"]))
        r["functions"] = [{"module": n.rsplit(".", 1)[0], "name": n.rsplit(".", 1)[1]} for n in names]
    releases = check.picklescan_versions()  # before the many look-ups, so that it's quickly clear if there is no network
    found = look_up({(f["module"], f["name"], r["package"], (r.get("created") or "")[:19]) for r in rows for f in r["functions"]}, f"{a.cache}/sources")
    say(f"looked up {len(found)} functions; dropped {dropped} names that aren't in the report")
    versions = {}
    if a.versions:
        with open(a.versions) as f:
            versions = json.load(f)
    latest = list(releases)[-1]
    by_version = collections.defaultdict(list)
    for r in rows:
        for f in r["functions"]:
            hit = found[(f["module"], f["name"], r["package"], (r.get("created") or "")[:19])]
            if hit.get("split"):
                f["module"], f["name"] = hit["split"]
            f.update(status=hit["status"], where=hit["where"], dist=hit["facts"].get("dist"), effect=None, chosen_by_caller=None, why=None, _source=hit["source"])
            if check.young(hit["facts"], r.get("created")) and "young_package" not in r["flags"]:
                r["flags"].append("young_package")
            by_version[versions.get(r["id"], latest), "verdict"].append(f)
            by_version[versions.get(r["id"]) or check.picklescan_at(releases, r.get("created")), "verdict_then"].append(f)  # when the report was written
    for (v, field), fs in by_version.items():
        verdicts = check.scan([(f["module"], f["name"]) for f in fs], check.picklescan_release(v, a.cache))
        for f, verdict in zip(fs, verdicts):
            f[field] = verdict
    fs = [f for r in rows for f in r["functions"]]
    say(f"functions: {dict(collections.Counter(f['status'] for f in fs))}; picklescan: {dict(collections.Counter(f['verdict'] for f in fs))}")
    if any(f["status"] == "lookup_failed" for f in fs):
        say("Some functions couldn't be looked up (`lookup_failed`), so they weren't judged. If the network was the reason, run the same command again: it keeps the model's answers")

    # judge: from the source code, not from the report. One question per function that isn't caught yet
    need = {(f["module"], f["name"], f["where"]): f for f in fs if f["verdict"] != "dangerous" and f["_source"]}
    ids = {k: f"f{i}" for i, k in enumerate(sorted(need))}
    got, stats["judge"] = ask_twice(queue, "judge", prompts.JUDGE_SCHEMA,
                                    [prompts.judge_request(ids[k], f"{k[0]}.{k[1]}", k[2], clean.defuse(need[k]["_source"])) for k in sorted(need)], a.effort, LIMITS[a.effort][1], answers)
    for f in fs:
        d = got.get(ids.get((f["module"], f["name"], f["where"])))
        if d and f["verdict"] != "dangerous":
            f.update(effect=d["effect"], chosen_by_caller=d["chosen_by_caller"], why=d["explanation"])
        f.pop("_source")

    report.sort(rows)
    for r in rows:
        r.pop("shield_text")
    version = "of each advisory's time" if versions else latest
    report.write_all(rows, a.work, a.repo, version, model)
    save_json(f"{a.work}/rows.json", {"stats": stats, "picklescan": version, "rows": rows})
    say("buckets: " + ", ".join(f"{b} {n}" for b, n in collections.Counter(r["bucket"] for r in rows).most_common()))
    say("flags: " + (", ".join(f"{b} {n}" for b, n in collections.Counter(x for r in rows for x in r["flags"]).most_common()) or "none"))
    say(f"done in {time.time() - t0:.0f} s")


def quietly(main):
    """Runs main() and never shows a traceback, because that could quote a report."""
    try:
        return main()
    except Exception as e:
        tb, where = e.__traceback__, []
        while tb:
            where.append(f"{os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno}")
            tb = tb.tb_next
        code = ""
        if isinstance(e, urllib.error.HTTPError):
            code = f" {int(e.code)}" + (f" ({e.reason})" if re.fullmatch(r"\w+ \d+", str(e.reason)) else "")  # why triage-lookup has no connection, see container.py
        sys.exit(f"failed: {type(e).__name__}{code} at {' > '.join(where)}")


if __name__ == "__main__":
    quietly(main)
