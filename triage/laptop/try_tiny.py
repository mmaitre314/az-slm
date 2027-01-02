#!/usr/bin/env python3
"""Runs every command once with the real llama.cpp and a tiny model (0.5 GB): `setup` with known reports, the others with three made-up ones.
It shows that the parts work together on a computer. The answers of such a small model are of no use.

  python triage/laptop/try_tiny.py [FOLDER]     # FOLDER keeps the downloads for the next time
"""
import json
import pathlib
import sys
import tempfile
import urllib.error

import laptop
import llama
import prompts

TINY = llama.Model("Qwen3.5-0.8B, 4 bits", "unsloth/Qwen3.5-0.8B-GGUF", "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
                   [("Qwen3.5-0.8B-Q4_K_M.gguf", 532_517_120, "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517")],
                   {"off": {"chat_template_kwargs": {"enable_thinking": False}}}, laptop.MODELS["qwen4"].options)
REPORTS = [("Missing detection when calling profile.run", "### Summary\n`profile.run` is not on the blocklist. A pickle file can call this function to run Python code, and picklescan "
            "doesn't report it as dangerous.\n\n### Details\nModule: `profile`, function: `run`"),
           ("Missing detection when calling json.loads", "### Summary\n`json.loads` is not on the blocklist. A pickle file can call this function, and picklescan doesn't report it as "
            "dangerous.\n\n### Details\nModule: `json`, function: `loads`"),
           ("Broken zip files are skipped", "picklescan skips a zip file when one checksum in it is wrong, but PyTorch reads the file anyway.")]


def main(folder):
    data = pathlib.Path(folder, "data")
    laptop.MODELS.clear()
    laptop.MODELS["tiny"] = TINY
    try:
        laptop.main(["setup", "--effort", "off", "--data", str(data)])
    except urllib.error.HTTPError as e:  # without a login, GitHub allows 60 requests per hour and address, and its test machines share theirs
        print(f"`setup` didn't get the published advisories: HTTP {e.code}")
    (data / "real").mkdir(exist_ok=True)
    (data / "real/advisories.json").write_text(json.dumps([{"ghsa_id": f"TEST-tiny-0000-{i:04d}", "state": "triage", "summary": title, "description": text, "created_at": "2026-06-01T00:00:00Z"}
                                                           for i, (title, text) in enumerate(REPORTS)]))
    form = prompts.READ_SCHEMA["properties"]  # such a small model can only name this function, so that the next steps have something to do
    form["claim"]["enum"] = ["unlisted_function"]
    form["functions"] |= {"minItems": 1, "maxItems": 1}
    form["functions"]["items"]["properties"] = {"module": {"enum": ["json"]}, "name": {"enum": ["loads"]}}
    out = pathlib.Path(folder, "table.json")
    for step in (["run", "--effort", "off", "--at-once", "3"], ["table", str(out)], ["delete"]):
        laptop.main([*step, "--data", str(data)])
    rows = json.loads(out.read_text())
    print(json.dumps(rows, indent=1))
    named = {r["id"][-1]: [f["module"] + "." + f["name"] for f in r.get("functions", [])] for r in rows}
    assert named == {"0": [], "1": ["json.loads"], "2": []} and not (data / "real").exists()  # names that aren't in the report are dropped


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as d:
            main(d)
