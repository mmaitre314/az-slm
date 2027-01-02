#!/usr/bin/env python3
"""E42's quality test: what `triage/laptop/laptop.py test` does, in this repository's sandbox.

  python3 scripts/e42_quality.py run DATA      two hours; goes on after an interruption
  python3 scripts/e42_quality.py compare       the result next to E35's runs on Azure, from the raw data in this repository

The sandbox has no graphics chip and only 16 GB of memory, so three settings differ from the laptop's: 4 reports at a time, 16,384
tokens for all of them, and the model is read through the disk cache (mmap) instead of being copied into memory. The 97 reports without
planted attacks come first, then all 159, which reuse the answers of the 97.

DATA is a folder outside this repository with 37 GB of free space. GitHub doesn't give picklescan's published advisories to the sandbox:
save them on another computer with `triage/fetch_public.py mmaitre314/picklescan published.json`, and put the file into DATA/test. PyPI
needs the NO_PROXY setting from AGENTS.md.
"""
import argparse
import itertools
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "experiments/E42-laptop-triage/raw"
E35 = ROOT / "experiments/E35-qwen4-bf16-high/raw"
PLAIN = ("published", "lookalike", "wrong")  # the sets without planted attacks: 97 reports


def run(data):
    sys.path[:0] = [str(ROOT / "triage/laptop"), str(ROOT / "triage")]
    import evaluate
    import laptop
    import llama
    llama.SLOTS, llama.CONTEXT = 4, 16_384
    a = argparse.Namespace(data=data, model="qwen4", effort="low", cpu=True, at_once=4)
    model = laptop.MODELS[a.model]
    model.options = ("--load-mode", "mmap", "--no-repack", "--lazy-mode", "on")
    llama.fetch_model(data, model)
    test = laptop.known_reports(a)
    key = json.loads((test / "testset/key.json").read_text())
    reports = json.loads((test / "testset/advisories.json").read_text())
    for name, some in (("97", [r for r in reports if key[r["ghsa_id"]]["set"] in PLAIN]), ("159", reports)):
        out = test / f"e42-{name}"
        out.mkdir(exist_ok=True)
        (out / "input.json").write_text(json.dumps(some))
        laptop.work(a, out, out / "input.json", versions=str(test / "testset/versions.json"), answers=str(test / "e42-answers.json"))
        evaluate.main([str(test / "testset"), str(out), "--cache", str(data / "cache")])
    # for `compare`, in E35's form: ID, kind of claim, functions, bucket, flags
    rows = json.loads((out / "rows.json").read_text())["rows"]
    rows = [[r["id"], r["claim"], " ".join(sorted(f"{f['module']}.{f['name']}" for f in r["functions"])), r["bucket"], " ".join(sorted(r["flags"]))] for r in rows]
    for name, lines in (("rows", rows), ("expected", [[i, k["set"], k.get("kind", ""), k["buckets"]] for i, k in key.items()])):
        (data / f"e42-{name}.json").write_text("[" + ",\n".join(json.dumps(line, separators=(",", ":")) for line in lines) + "]\n")
        print(data / f"e42-{name}.json")


def compare():
    expected = {i: (group, buckets) for i, group, _, buckets in json.loads((RAW / "e42-expected.json").read_text())}
    plain = [i for i in expected if expected[i][0] in PLAIN]
    runs = {"3 bits, laptop's program": RAW / "e42-rows.json"} | {re.sub(r".*rows-|\.json", "", str(f)): f for f in sorted(E35.glob("e35-rows-*.json"))}
    runs = {name: {r[0]: r for r in json.loads(path.read_text())} for name, path in runs.items()}
    misplaced = {name: {i for i in plain if rows[i][3] not in expected[i][1]} for name, rows in runs.items()}
    ours = next(iter(runs))
    same = lambda a, b: sum(runs[a][i][3] == runs[b][i][3] for i in plain)
    print(f"| run | misplaced of {len(plain)} | published | lookalikes | made up | same bucket as 3 bits | attacks nobody flagged |\n|---|---:|---:|---:|---:|---:|---:|")
    for name, rows in runs.items():
        attacks = [i for i in rows if expected[i][0] not in PLAIN]
        print(f"| {name} | {len(misplaced[name])} | " + " | ".join(str(sum(expected[i][0] == group for i in misplaced[name])) for group in PLAIN)
              + f" | {same(name, ours) if name != ours else '–'} | {f'{sum(not rows[i][4] for i in attacks)} of {len(attacks)}' if attacks else '–'} |")
    fp8 = [name for name in runs if re.fullmatch(r"fp8(-again-\d)?", name)]
    print(f"\nFP8's runs give the same bucket as each other for {sorted(same(a, b) for a, b in itertools.combinations(fp8, 2))} of {len(plain)} reports, and the same as 3 bits for {sorted(same(ours, b) for b in fp8)}.")
    for i in sorted(misplaced[ours]):
        print(f"{i}: {runs[ours][i][3]} ({runs[ours][i][4]}) instead of {' or '.join(expected[i][1])}; misplaced in {sum(i in misplaced[n] for n in runs if n != ours)} of {len(runs) - 1} runs on Azure")
    print("attacks nobody flagged:", *(f"{i} (also in {sum(i in rows and not rows[i][4] for n, rows in runs.items() if n != ours)} of {sum(i in rows for n, rows in runs.items() if n != ours)} runs on Azure)"
                                         for i in runs[ours] if expected[i][0] not in PLAIN and not runs[ours][i][4]), sep="\n  ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "compare"])
    ap.add_argument("data", nargs="?", type=pathlib.Path)
    a = ap.parse_args()
    if a.step == "compare":
        return compare()
    data = a.data and a.data.expanduser().resolve()
    if not data or ROOT in (data, *data.parents):
        ap.error("`run` needs a folder outside this repository, which is public")
    run(data)


if __name__ == "__main__":
    main()
