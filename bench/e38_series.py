#!/usr/bin/env python3
"""AMX speed second by second: does the host's speed move, as it would if neighbours share its power, or stand still, as a setting would?

    python3 e38_series.py LABEL [SECONDS]      one JSON line; run e38_host.py first, which compiles e38_load
"""
import json
import subprocess
import sys
import time

import e38_host


def main():
    label, seconds = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    cpus = ",".join(e38_host.cores())
    row = {"label": label, "time": time.strftime("%H:%M:%S", time.gmtime()), "host": e38_host.host()["host"], "amx": []}
    while len(row["amx"]) < seconds:  # TFLOPS in each second, all cores; the pauses between them are a few milliseconds
        row["amx"].append(round(float(subprocess.run([e38_host.EXE, "amx", "1", cpus], capture_output=True, text=True, check=True).stdout), 2))
    print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
