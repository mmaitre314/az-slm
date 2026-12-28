#!/usr/bin/env python3
"""E38: move a VM between physical hosts (deallocate, start) and measure each of them with bench/e38_host.py.

    python3 scripts/deploy.py push VM bench
    python3 scripts/e38_hosts.py VM PLACEMENTS OUT.jsonl [--repeat N]     # about 3 minutes per placement
    python3 scripts/e38_hosts.py VM PLACEMENTS OUT.jsonl --region westus2 --size Standard_E4ds_v6     # creates the VM and deletes it
    python3 scripts/e38_hosts.py VM 5 /dev/null --until 3.2      # moves the VM until AMX runs at 3.2 GHz or more, 5 hosts at most

One JSON line per measurement; "moved_s" is the time from the order to stop until the VM answers again.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time
import types

import deploy

HERE = pathlib.Path(__file__).resolve().parent


def measure(vm, label):
    for attempt in range(8):  # right after a start the VM's agent may not answer yet, or another command may still run
        try:
            stdout, stderr, code = deploy.run_script(vm, f"python3 /opt/azslm/bench/e38_host.py {label}", timeout=300)
            if code == 0:
                return json.loads(stdout.splitlines()[-1])
            print(stdout[-300:], stderr[-300:], flush=True)
        except SystemExit as e:
            print("retry:", str(e)[:150], flush=True)
        time.sleep(8)
    raise SystemExit(f"{vm}: no measurement")


def cli(*args):  # deploy.py as a command. Several deployments at once can collide, because they all update the watchdog's role
    for attempt in range(5):
        p = subprocess.run([sys.executable, str(HERE / "deploy.py"), *args], capture_output=True, text=True, cwd=HERE.parent)
        if p.returncode == 0:
            return
        print("retry:", args[0], (p.stdout + p.stderr)[-300:], flush=True)
        time.sleep(20)
    raise SystemExit(f"{args[0]} failed")


def create(vm, region, size):
    cli("deploy", "infra/main.bicep", "--name", vm, "-p", f"vmName={vm}", "-p", f"vmSize={size}", "-p", f"location={region}", "-p", "priority=Regular",
        "-p", "buildLlamaCpp=false")
    with tempfile.TemporaryDirectory() as d:
        for f in ("e38_host.py", "e38_load.c"):
            (pathlib.Path(d) / f).write_text((HERE.parent / "bench" / f).read_text())
        cli("push", vm, d)
    deploy.run_script(vm, "for i in $(seq 100); do [ -f /var/lib/azslm/setup-done ] && break; sleep 2; done", timeout=300)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("vm")
    ap.add_argument("placements", type=int)
    ap.add_argument("out")
    ap.add_argument("--repeat", type=int, default=1, help="measurements per placement")
    ap.add_argument("--move-first", action="store_true", help="move before the first measurement as well")
    ap.add_argument("--until", type=float, help="stop on the first host where AMX on all cores reaches this clock, in GHz")
    ap.add_argument("--region", help="create the VM in this region first and delete it at the end")
    ap.add_argument("--size", default="Standard_E4ds_v6")
    a = ap.parse_args()
    try:  # also deletes what a failed deployment left behind
        if a.region:
            create(a.vm, a.region, a.size)
        moves(a)
    finally:
        if a.region:
            cli("teardown", "--run", a.vm)


def moves(a):
    for i in range(a.placements):
        moved = None
        if i or a.move_first:
            t = time.time()
            deploy.cmd_stop(types.SimpleNamespace(vm=a.vm))
            deploy.cmd_start(types.SimpleNamespace(vm=a.vm))
            deploy.run_script(a.vm, "true", timeout=300)
            moved = round(time.time() - t)
        for _ in range(a.repeat):
            row = measure(a.vm, a.vm)
            row["moved_s"], moved = moved, None
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{row['time']} {a.vm} host {row['host']} AMX {row['amx']} TFLOPS at {row['amx_ghz']} GHz, one core {row['amx_1']}, "
                  f"clock {row['clock']}, memory {row['memory']} GB/s, moved in {row['moved_s']} s", flush=True)
            if a.until and row["amx_ghz"] >= a.until:
                print(f"{a.vm} is on a fast host, after {i + a.move_first} moves", flush=True)
                return
    if a.until:
        raise SystemExit(f"{a.vm}: no fast host in {a.placements} placements")


if __name__ == "__main__":
    main()
