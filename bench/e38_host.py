#!/usr/bin/env python3
"""How fast is the host that this VM runs on right now? One JSON line, in about 20 seconds. Standard library and gcc only.

    python3 e38_host.py [LABEL]

Runs e38_load.c on one core and on all cores, and reads the clock from /proc/cpuinfo meanwhile. The physical host is named by the first
letters of a hash of its name, which Hyper-V passes to the VM: enough to see whether the VM has moved, without publishing the name. The
host's power settings come the same way: the highest and lowest share of the full clock that it allows, in percent.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = "/var/tmp/e38_load"


def cores():  # one CPU of each core
    seen = {}
    for line in subprocess.run(["lscpu", "-p=CPU,CORE"], capture_output=True, text=True, check=True).stdout.splitlines():
        if not line.startswith("#"):
            cpu, core = line.split(",")
            seen.setdefault(core, cpu)
    return list(seen.values())


def host():
    try:
        raw = open("/var/lib/hyperv/.kvp_pool_3", "rb").read()  # records of a name (512 bytes) and a value (2,048)
    except OSError:
        return {"host": None}
    pairs = {raw[i:i + 512].split(b"\0")[0].decode(): raw[i + 512:i + 2560].split(b"\0")[0].decode() for i in range(0, len(raw), 2560)}
    name = pairs.get("PhysicalHostNameFullyQualified") or pairs.get("PhysicalHostName")
    return {"host": hashlib.sha256(name.encode()).hexdigest()[:6] if name else None,
            **{k: pairs.get("HostingSystemProcessor" + v) for k, v in (("throttle_max", "ThrottleMax"), ("throttle_min", "ThrottleMin"), ("idle_max", "IdleStateMax"))}}


def mhz(cpus):
    found = re.findall(r"^processor\s*:\s*(\d+)$.*?^cpu MHz\s*:\s*([\d.]+)$", open("/proc/cpuinfo").read(), re.M | re.S)
    values = [float(m) for c, m in found if c in cpus]
    return sum(values) / len(values)


def load(kind, seconds, cpus):
    p = subprocess.Popen([EXE, kind, str(seconds), ",".join(cpus)], stdout=subprocess.PIPE, text=True)
    clock, start = [], time.time()
    while p.poll() is None:
        time.sleep(0.2)
        if 0.6 < time.time() - start < seconds:
            clock.append(mhz(cpus))
    return float(p.stdout.read()), round(sum(clock) / len(clock) / 1000, 2) if clock else None


def main():
    subprocess.run(["gcc", "-O3", "-march=sapphirerapids", "-fopenmp", "-o", EXE, os.path.join(HERE, "e38_load.c")], check=True)
    every = cores()
    row = {"label": sys.argv[1] if len(sys.argv) > 1 else "", "time": time.strftime("%H:%M:%S", time.gmtime()), **host(),
           "uptime_s": round(float(open("/proc/uptime").read().split()[0])), "load": os.getloadavg()[0], "cores": len(every)}
    for kind, seconds, cpus, name in (("clock", 2, every[:1], "clock_1"), ("clock", 2, every, "clock"), ("amx", 2, every[:1], "amx_1"), ("amx", 3, every, "amx"),
                                      ("avx512", 2, every, "avx512"), ("memory", 3, every, "memory")):
        row[name], row[name + "_ghz"] = load(kind, seconds, cpus)
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
