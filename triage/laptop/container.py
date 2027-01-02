#!/usr/bin/env python3
"""The same as laptop.py, but whatever reads a report runs in containers without network, with Podman.

  python container.py setup         once: builds the image, downloads the model, checks the walls and measures the speed
  python container.py test          159 known reports (published or made up), with an evaluation
  python container.py export        fetches the repository's reports with your own GitHub login (needs the program gh)
  python container.py run           sorts the ones in triage and draft; prints counts only
  python container.py table FILE    copies the table that an AI assistant may read
  python container.py delete        deletes the reports and everything that was made from them

* triage-model: llama-server with the model. No network; it listens on a socket file.
* triage-reports: everything else that works with reports. No network either.
* triage-lookup: has network, but sees no report. It fetches what the checks ask for, from the four sites in SITES only.

None of them sees a folder of Windows: reports go in and answers come out through a pipe. The graphics chip isn't used.
The first half of this file runs on Windows, the second half in the containers.
"""
import argparse
import collections
import contextlib
import http.server
import json
import os
import pathlib
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import laptop
import llama
import pipeline
import report

IMAGE, SITES = "localhost/picklescan-triage", ("pypi.org", "files.pythonhosted.org", "codeload.github.com", "api.github.com")
CLOSED = ("--read-only", "--cap-drop=all", "--security-opt=no-new-privileges", "--log-driver=none")
CONTAINERS = {
    "triage-download": (*CLOSED, "--volume=triage-models:/data/models"),  # the only one that can change the model's files
    "triage-model": (*CLOSED, "--network=none", "--volume=triage-models:/data/models:ro", "--volume=triage-ask:/ask"),
    "triage-reports": (*CLOSED, "--network=none", "--volume=triage-models:/data/models:ro", "--volume=triage-data:/data", "--volume=triage-real:/data/real",
                       "--volume=triage-ask:/ask:ro", "--volume=triage-look:/look:ro"),
    "triage-lookup": (*CLOSED, "--volume=triage-look:/look"),
}
MAY = {"triage-download": (True, ["/data/models"]), "triage-model": (False, ["/ask"]), "triage-reports": (False, ["/data", "/data/real"]), "triage-lookup": (True, ["/look"])}  # network, writes to


# ---- on Windows ----
def podman(*args, check=True, **options):
    exe = shutil.which("podman") or sys.exit("Podman isn't installed, or this window is older than it. README.md says how to install it.")
    p = subprocess.run([exe, *map(str, args)], **options)
    if check and p.returncode:
        sys.exit(last_lines(p.stderr or b"") or p.returncode)
    return p


def last_lines(output):
    return "\n".join(output.decode("utf-8", "replace").splitlines()[-15:])


def container(name, step, *args, options=(), **more):
    """Runs one of the steps at the end of this file in a container."""
    west = -time.localtime().tm_gmtoff // 60  # so that the times it prints are those of this computer
    clock = f"--env=TZ=local{'-' if west < 0 else '+'}{abs(west) // 60}:{abs(west) % 60:02d}"
    return podman("run", "--rm", "--replace", "--name", name, clock, *CONTAINERS[name], *options, IMAGE, step, *args, **more)


def remembered(a, **new):
    """What `setup` found out."""
    path = a.data / "container.json"
    known = {**(json.loads(path.read_text()) if path.exists() else {}), **new}
    if new:
        a.data.mkdir(parents=True, exist_ok=True)
        pipeline.save_json(str(path), known)
    return known


def info():
    p = podman("info", "--format", "json", check=False, capture_output=True)
    if p.returncode:
        sys.exit("Podman's virtual machine isn't running. Create it once with `podman machine init`. Start it with `podman machine start`, also after a restart of Windows.")
    return json.loads(p.stdout)


def ready(a):
    """Stops early if something is missing, and builds the image if something changed."""
    have = info()["host"]["memTotal"]
    a.model = a.model or remembered(a).get("model") or next(iter(laptop.MODELS))
    need = laptop.MODELS[a.model].files[0][1] + 3e9
    if have < need:
        print(f"Containers can use only {have / 1e9:.0f} GB of memory here. The model wants {need / 1e9:.0f} GB, so it may get slow. README.md says how to change that (.wslconfig).")
    print("Building the image, which takes a few minutes the first time ...", flush=True)
    p = podman("build", "--tag", IMAGE, "--file", laptop.HERE / "Dockerfile", laptop.HERE.parent, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        sys.exit(last_lines(p.stdout) + "\nThe image wasn't built.")
    stop()


def stop():
    podman("rm", "--force", "--ignore", "--time", 0, *CONTAINERS, stdout=subprocess.DEVNULL)


def work(a, step):
    """One of the steps that read reports, with the two other containers at its side."""
    podman("volume", "rm", "--force", "triage-ask", "triage-look", stdout=subprocess.DEVNULL)
    threads = remembered(a).get("threads", {}).get(a.model)
    try:
        container("triage-lookup", "lookup", options=["--detach"], stdout=subprocess.DEVNULL)
        container("triage-model", "serve", "--model", a.model, *(("--threads", threads) if threads else ()), options=["--detach"], stdout=subprocess.DEVNULL)
        container("triage-reports", step, "--model", a.model, "--effort", a.effort, *(("--at-once", a.at_once) if a.at_once else ()))
    finally:
        stop()


def send(name, path):
    with open(path, "rb") as f:
        container(name, "receive", path.name, options=["--interactive"], stdin=f)


def fetch_model(a):
    model = laptop.MODELS[a.model]
    files = {path: size for path, (_, size, _) in zip(llama.model_files(a.data, model), model.files)}
    missing = json.loads(container("triage-download", "missing", "--model", a.model, stdout=subprocess.PIPE).stdout)
    need = sum(size for path, size in files.items() if path.name in missing)
    if missing and shutil.disk_usage(pathlib.Path.home()).free < need + 10e9:  # inside, the disk looks larger than it is
        sys.exit(f"The model needs {need / 1e9:.0f} GB, and 10 GB should stay free.")
    for path, size in files.items():
        if path.name in missing and path.exists():
            print(f"Copying what laptop.py has downloaded ({size / 1e9:.1f} GB) ...", flush=True)
            send("triage-download", path)
    container("triage-download", "download", "--model", a.model)


def check_walls():
    """Looks from inside whether each container is as closed as it should be."""
    for name, (network, places) in MAY.items():
        found = json.loads(container(name, "walls", stdout=subprocess.PIPE).stdout)
        wrong = {k: v for k, v in found.items() if v != {"network": network, "writes to": places}.get(k, [] if k == "folders of Windows" else False)}
        if wrong:
            sys.exit(f"The container {name} isn't closed as it should be: {wrong}")
    print("Checked from inside: what reads reports has no network. No container has special rights or sees a folder of Windows or the graphics chip.")


def fastest(a):
    """How many threads suit this processor best. Its cores differ in speed, so more isn't always better."""
    print("Trying out how many threads are fastest, which takes a few minutes ...", flush=True)
    speed = collections.defaultdict(dict)
    for line in container("triage-model", "bench", "--model", a.model, capture_output=True).stdout.splitlines():
        d = json.loads(line)
        speed[d["n_threads"]]["read" if d["n_prompt"] else "write"] = d["avg_ts"]
    for n, v in speed.items():
        print(f"  {n} threads: reads {v['read']:.0f} and writes {v['write']:.1f} tokens per second", flush=True)
    return min(speed, key=lambda n: 500 / speed[n]["read"] + 150 / speed[n]["write"])  # about one report


def setup(a):
    a.model = a.model or next(iter(laptop.MODELS))
    ready(a)
    fetch_model(a)
    check_walls()
    remembered(a, model=a.model, threads={**remembered(a).get("threads", {}), a.model: fastest(a)})
    work(a, "measure")


def test(a):
    ready(a)
    work(a, "test")


def run(a):
    export = laptop.export_file(a)
    ready(a)
    send("triage-reports", export)
    work(a, "sort")
    got = json.loads(container("triage-reports", "results", stdout=subprocess.PIPE).stdout)
    # Only data comes out. The files are written here, so that not even a report that took over its container could put a script or a message into them
    report.write_all(report.sort(got["rows"]), export.parent, laptop.REPO, got["picklescan"], laptop.MODELS[a.model].title)
    laptop.where(export.parent)


def delete(a):
    info()
    stop()
    podman("volume", "rm", "--force", "triage-real", "triage-ask", "triage-look", *(("triage-data", "triage-models") if a.everything else ()), stdout=subprocess.DEVNULL)
    if a.everything:
        podman("rmi", "--force", "--ignore", IMAGE, stdout=subprocess.DEVNULL)
        (a.data / "container.json").unlink(missing_ok=True)
    laptop.delete(a)


# ---- in the containers ----
def walls(a):
    """What this container could do."""
    status = dict(line.split(":", 1) for line in pathlib.Path("/proc/self/status").read_text().splitlines())
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        network = s.connect_ex(("1.1.1.1", 53)) == 0  # only looks for a way there and sends nothing

    def writable(folder):
        try:
            with tempfile.TemporaryFile(dir=folder):
                return True
        except OSError:
            return False
    print(json.dumps({"is root": os.getuid() == 0, "has rights": any(int(status[k], 16) for k in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")),
                      "can get rights": status["NoNewPrivs"].strip() != "1", "can use every system call": status["Seccomp"].strip() != "2",
                      "folders of Windows": [line.split()[1] for line in pathlib.Path("/proc/mounts").read_text().splitlines() if line.split()[2] in ("9p", "drvfs", "virtiofs")],
                      "graphics chip": os.path.exists("/dev/dxg"), "network": network, "writes to": [f for f in ("/", "/triage", "/data", "/data/models", "/data/real", "/ask", "/look") if writable(f)]}))


def missing(a):
    print(json.dumps([p.name for p in llama.model_files(a.data, laptop.MODELS[a.model]) if not p.exists()]))


def receive(a):
    """A file from Windows. One of the model's files isn't complete until `download` has compared its checksum."""
    path = {p.name: p.with_name(p.name + ".part") for m in laptop.MODELS.values() for p in llama.model_files(a.data, m)}.get(a.file, a.data / "real/advisories.json")
    path.parent.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        shutil.copyfileobj(sys.stdin.buffer, f, 1 << 20)


def bench(a):
    exe, n = llama.program(pathlib.Path("/opt")).with_name("llama-bench"), os.cpu_count()
    threads = sorted({max(1, round(n * part)) for part in (0.25, 0.35, 0.5, 0.65, 0.8, 1)})
    os.execv(exe, [str(x) for x in (exe, "--model", llama.model_files(a.data, laptop.MODELS[a.model])[0], "--threads", ",".join(map(str, threads)), "-p", 512, "-n", 32, "-r", 1,
                                    "--load-mode", "mmap", "--lazy-mode", "on", "--repack", 0, "--output", "jsonl")])


def serve(a):
    m = laptop.MODELS[a.model]
    m.options = ("--load-mode", "mmap", "--lazy-mode", "on", "--no-repack")  # as in E42: if memory gets short, Linux can drop parts of the model
    llama.keep_running(llama.Server(llama.program(pathlib.Path("/opt")), llama.model_files(a.data, m)[0], m, a.server / "llama.log", cpu=True, file=a.server / "llama.sock", threads=a.threads))


class SameSite(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):  # leaves it to the one who asked, whose next request is checked like the first
        pass


class Lookup(http.server.BaseHTTPRequestHandler):
    """Passes requests on to SITES."""
    opener = urllib.request.build_opener(SameSite)

    def do_GET(self):
        site = self.headers["Host"]
        if site not in SITES or not self.path.startswith("/"):  # https://pypi.org@other.site/ would be another site
            return self.send_error(403)
        request = urllib.request.Request(f"https://{site}{self.path}", method=self.command, headers={k: self.headers[k] for k in ("User-Agent", "Accept", "Range") if k in self.headers})
        try:
            answer = self.opener.open(request, timeout=60)
        except urllib.error.HTTPError as e:
            answer = e
        except OSError as e:
            e = e.reason if isinstance(getattr(e, "reason", None), OSError) else e
            return self.send_error(502, f"{type(e).__name__} {e.errno or 0}")
        with answer:
            self.send_response(answer.status)
            for k in ("Content-Type", "Content-Length", "Content-Range", "Link", "Location"):
                if k in answer.headers:
                    self.send_header(k, answer.headers[k])
            self.end_headers()
            shutil.copyfileobj(answer, self.wfile)

    do_HEAD = do_GET

    def log_message(self, *_):
        pass


def lookup(a, path="/look/lookup.sock"):
    class Listener(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
    with Listener(path, Lookup) as s:
        s.serve_forever()


class ThroughLookup(urllib.request.HTTPSHandler):
    """Hands every request of this container to the one with network."""
    def __init__(self, path="/look/lookup.sock"):
        super().__init__()
        self.path = path

    def https_open(self, request):
        return self.do_open(lambda host, timeout: llama.SocketFile(self.path, timeout), request)


def results(a):
    with open(a.data / "real/rows.json", "rb") as f:
        shutil.copyfileobj(f, sys.stdout.buffer)


def inside(args):
    steps = {"walls": walls, "missing": missing, "receive": receive, "download": lambda a: llama.fetch_model(a.data, laptop.MODELS[a.model]), "bench": bench, "serve": serve, "lookup": lookup,
             "measure": laptop.measure, "test": laptop.test, "sort": laptop.sort, "results": results}
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=steps)
    ap.add_argument("file", nargs="?")
    ap.add_argument("--model")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--at-once", type=int)
    ap.add_argument("--threads", type=int)
    ap.set_defaults(data=pathlib.Path("/data"), server=pathlib.Path("/ask"), cpu=True)
    a = ap.parse_args(args)
    if a.step in ("measure", "test", "sort"):
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({}), ThroughLookup))
    steps[a.step](a)


def main(args=None):
    args = sys.argv[1:] if args is None else args
    if args[:1] == ["inside"]:
        return inside(args[1:])
    laptop.command_line(__doc__, {"setup": setup, "test": test, "export": laptop.fetch, "run": run, "table": laptop.table, "delete": delete}, args, containers=True)


if __name__ == "__main__":
    laptop.start(main)
