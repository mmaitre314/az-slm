#!/usr/bin/env python3
"""Runs everything once with the real llama.cpp, a tiny model (0.5 GB) and three made-up reports: download, questions, checks, report,
table. It shows that the parts work together on a computer. The answers of such a small model are of no use.

  python triage/laptop/try_tiny.py [FOLDER]     # FOLDER keeps the downloads for the next time
"""
import json
import pathlib
import sys
import tempfile

import laptop
import llama

TINY = llama.Model("Qwen3.5-0.8B, 4 bits", "unsloth/Qwen3.5-0.8B-GGUF", "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
                   [("Qwen3.5-0.8B-Q4_K_M.gguf", 532_517_120, "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517")],
                   {"off": {"chat_template_kwargs": {"enable_thinking": False}}})
REPORTS = [("profile.run isn't detected", "A pickle that calls `profile.run` with a string of Python code isn't reported as dangerous by picklescan."),
           ("json.loads isn't on the list", "A pickle can call `json.loads` with any string, and picklescan only says that this is suspicious."),
           ("Broken zip files are skipped", "picklescan skips a zip file when one checksum in it is wrong, but PyTorch loads the file anyway.")]


def main(folder):
    data = pathlib.Path(folder, "data")
    exe = llama.program(data)
    print("graphics:", llama.devices(exe) or "none")
    llama.fetch_model(data, TINY)
    (data / "real").mkdir(exist_ok=True)
    (data / "real/advisories.json").write_text(json.dumps([{"ghsa_id": f"TEST-tiny-0000-{i:04d}", "state": "triage", "summary": title, "description": text, "created_at": "2026-06-01T00:00:00Z"}
                                                           for i, (title, text) in enumerate(REPORTS)]))
    laptop.MODELS.clear()
    laptop.MODELS["tiny"] = TINY
    out = pathlib.Path(folder, "table.json")
    for step in (["run", "--effort", "off", "--at-once", "3"], ["table", str(out)], ["delete"]):
        laptop.main([*step, "--data", str(data)])
    rows = json.loads(out.read_text())
    print(json.dumps(rows, indent=1))
    assert len(rows) == len(REPORTS) and not (data / "real").exists()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as d:
            main(d)
