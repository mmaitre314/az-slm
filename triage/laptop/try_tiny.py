#!/usr/bin/env python3
"""Runs every command once with the real llama.cpp and a tiny model (0.5 GB): `setup` with known reports, the others with three made-up ones.
It shows that the parts work together on a computer. The answers of such a small model are of no use.

  python triage/laptop/try_tiny.py [FOLDER]     # FOLDER keeps the downloads for the next time
  python triage/laptop/try_tiny.py --podman     # the same with container.py. Deletes everything afterwards, so it refuses if there is something already
"""
import json
import os
import pathlib
import sys
import tempfile
import urllib.error

import container
import fetch_public
import laptop
import llama
import prompts

REPORTS = [("Missing detection when calling profile.run", "### Summary\n`profile.run` is not on the blocklist. A pickle file can call this function to run Python code, and picklescan "
            "doesn't report it as dangerous.\n\n### Details\nModule: `profile`, function: `run`"),
           ("Missing detection when calling json.loads", "### Summary\n`json.loads` is not on the blocklist. A pickle file can call this function, and picklescan doesn't report it as "
            "dangerous.\n\n### Details\nModule: `json`, function: `loads`"),
           ("Broken zip files are skipped", "picklescan skips a zip file when one checksum in it is wrong, but PyTorch reads the file anyway.")]


def main(folder, program):
    data, out = pathlib.Path(folder, "data"), pathlib.Path(folder, "table.json")
    step = lambda *args: program.main([*map(str, args), "--data", str(data)])
    if program is container and os.name == "nt":  # here the model is copied into the containers' volume; elsewhere they download it
        llama.fetch_model(data, laptop.MODELS["tiny"])
    try:
        step("setup", "--model", "tiny", "--effort", "off")
    except (urllib.error.HTTPError, SystemExit):  # without a login, GitHub allows 60 requests per hour and address, and its test machines share theirs
        try:
            fetch_public.fetch(laptop.REPO, str(pathlib.Path(folder, "published.json")))
        except urllib.error.HTTPError as e:
            print(f"`setup` didn't get the published advisories: HTTP {e.code}")
        else:  # GitHub answers again, or it wasn't the reason
            step("setup", "--model", "tiny", "--effort", "off")
    (data / "real").mkdir(exist_ok=True)
    (data / "real/advisories.json").write_text(json.dumps([{"ghsa_id": f"TEST-tiny-0000-{i:04d}", "state": "triage", "summary": title, "description": text, "created_at": "2026-06-01T00:00:00Z"}
                                                           for i, (title, text) in enumerate(REPORTS)]))
    if program is laptop:
        form = prompts.READ_SCHEMA["properties"]  # such a small model can only name this function, so that the next steps have something to do
        form["claim"]["enum"] = ["unlisted_function"]
        form["functions"] |= {"minItems": 1, "maxItems": 1}
        form["functions"]["items"]["properties"] = {"module": {"enum": ["json"]}, "name": {"enum": ["loads"]}}
    step("run", "--effort", "off", "--at-once", 3)
    step("table", out)
    rows = json.loads(out.read_text())
    print(json.dumps(rows, indent=1))
    step("delete")
    assert len(rows) == 3 and not (data / "real").exists()
    if program is laptop:
        named = {r["id"][-1]: [f["module"] + "." + f["name"] for f in r.get("functions", [])] for r in rows}
        assert named == {"0": [], "1": ["json.loads"], "2": []}  # names that aren't in the report are dropped
    else:
        left = program.podman("volume", "ls", capture_output=True, text=True).stdout
        assert "triage-models" in left and "triage-real" not in left, left
        step("delete", "--everything")
        assert not any("triage" in program.podman(kind, "ls", capture_output=True, text=True).stdout for kind in ("volume", "image", "container"))


if __name__ == "__main__":
    args, program = sys.argv[1:], laptop
    if "--podman" in args:
        args.remove("--podman")
        program = container
        if "triage-" in container.podman("volume", "ls", capture_output=True, text=True).stdout:
            sys.exit("container.py was already in use here, and this would delete its model and reports.")
    with tempfile.TemporaryDirectory() as d:
        main(args[0] if args else d, program)
