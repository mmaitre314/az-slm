#!/usr/bin/env python3
"""E38: move a VM between physical hosts (deallocate, start) and measure each of them with bench/e38_host.py.

    python3 scripts/deploy.py push VM bench /opt/azslm/bench
    python3 scripts/e38_hosts.py VM PLACEMENTS OUT.jsonl [--repeat N]     # about 4 minutes per placement

One JSON line per measurement; "moved_s" is the time from the order to stop until the VM answers again.
"""
import argparse
import json
import time
import types

import deploy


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("vm")
    ap.add_argument("placements", type=int)
    ap.add_argument("out")
    ap.add_argument("--repeat", type=int, default=1, help="measurements per placement")
    ap.add_argument("--move-first", action="store_true", help="move before the first measurement as well")
    a = ap.parse_args()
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


if __name__ == "__main__":
    main()
