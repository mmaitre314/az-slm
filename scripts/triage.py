#!/usr/bin/env python3
"""Run the advisory triage (triage/README.md) on a VM.

  triage.py VM setup                      # image and model weights
  triage.py VM test [--effort "low off"]  # published and made-up advisories, with an evaluation
  triage.py VM real                       # the uploaded advisories; prints counts only
  triage.py VM stop                       # stop the model
  triage.py VM log NAME                   # state and output of one of these jobs
  triage.py VM table OUT.json             # fetch the clean table of the real run (IDs, buckets, function names);
                                          # OUT must be outside this repository, which is public

The names of the storage account, the identity and the Prompt Shields resource are read from the deployment of
infra/triage.bicep and passed to the VM. They are never printed.
"""
import argparse
import lzma
import pathlib
import subprocess
import sys
import tempfile

import arm

HERE = pathlib.Path(__file__).resolve().parent


def deploy(*args):
    return subprocess.run([sys.executable, str(HERE / "deploy.py"), *args]).returncode


def settings():
    status, d = arm.request("GET", arm.rg_path() + "/providers/Microsoft.Resources/deployments/triage", "2024-03-01")
    if status != 200:
        raise SystemExit("deploy infra/triage.bicep first (deployment name: triage)")
    o = {k: v["value"] for k, v in d["properties"]["outputs"].items()}
    return {"TRIAGE_IDENTITY": o["identityClientId"], "TRIAGE_STORAGE": o["storageAccount"], "TRIAGE_SHIELD": o["contentSafetyEndpoint"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vm")
    ap.add_argument("step", choices=["setup", "test", "real", "stop", "log", "table"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--effort", default="low")
    a = ap.parse_args()
    if a.step == "log":
        return deploy("job", a.vm, f"triage-{a.arg or 'test'}", "-n", "60")
    root = HERE.parent
    if a.step == "table":
        out = pathlib.Path(a.arg or ap.error("where to?")).expanduser().resolve()
        if root in out.parents:
            ap.error("this repository is public: choose a file outside of it")
        table = "/mnt/data/triage/real/clean.json"
        with tempfile.TemporaryDirectory() as d:
            if deploy("run", a.vm, "-c", f"xz -9e -k -f {table}") or deploy("fetch", a.vm, table + ".xz", f"{d}/t.xz"):
                return 1
            out.write_bytes(lzma.decompress(pathlib.Path(d, "t.xz").read_bytes()))
        return 0
    for d in ("bench", "triage") if a.step == "setup" else ("triage",):
        if deploy("push", a.vm, str(root / d), "--dest", f"/opt/azslm/{d}"):
            return 1
    if a.step == "setup":
        return deploy("run", a.vm, str(root / "triage/setup_vm.sh"), "--background", "triage-setup")
    env = [x for k, v in {**settings(), "MODE": a.step, "EFFORT": a.effort}.items() for x in ("-e", f"{k}={v}")]
    where = [] if a.step == "stop" else ["--background", f"triage-{a.step}"]
    return deploy("run", a.vm, str(root / "triage/run.sh"), *where, *env)


if __name__ == "__main__":
    sys.exit(main())
