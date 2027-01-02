"""llama.cpp on the maintainer's own computer: downloads it and a model, starts it and puts questions to it.

* Only pinned files are used: every download has a SHA-256 checksum here, and one that differs is deleted.
* llama-server listens on this computer only, wants a random key, has no tools and isn't allowed to download anything.
* Its log can quote a report, so the log stays in the data folder, and only numbers are ever taken from it.
"""
import collections
import concurrent.futures as cf
import dataclasses
import hashlib
import http.client
import json
import os
import pathlib
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

WINDOWS = os.name == "nt"
BUILD = "b13895"
RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/llama-{BUILD}-bin-"
PROGRAM = {  # the official builds: for any graphics chip with a Vulkan driver, and one for the CPU only, used in tests on Linux
    "nt": ("win-vulkan-x64.zip", 31_271_768, "6ac73346eb5f5f1b561ea5e15e33f1db6199ea00d85c093d8ba399024a752c40"),
    "posix": ("ubuntu-x64.tar.gz", None, "81ceae9d635a396eb11a4e4d57249a70f5a59861aa32b8f43ff191abae753ae3"),
}
SLOTS = 8  # most requests at the same time
CONTEXT = 24_576  # tokens for all of them together; if they need more, the newest one waits
PER_REQUEST = 12_288


@dataclasses.dataclass
class Model:
    title: str  # for the report
    repo: str
    revision: str
    files: list  # (path in the repository, size, SHA-256); llama.cpp is given the first one
    efforts: dict  # thinking -> what to add to a request
    options: tuple = ()


class Lost(Exception):
    """llama-server went away while it was working on a request."""


# ---- downloads ----
def download(url, path, size, sha256, pause=2.0):
    """Fetches a file, or the rest of it after an interruption. It gets its name only once its checksum is right."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part, digest, have, tries = path.with_name(path.name + ".part"), hashlib.sha256(), 0, 0
    if part.exists():
        with open(part, "rb") as f:
            while block := f.read(1 << 22):
                digest.update(block)
                have += len(block)
    started, first, shown = time.time(), have, 0.0
    while size is None or have < size:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "advisory-triage", **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:
                    raise SystemExit("The download can't be continued. Delete the file that ends in .part and start again.")
                size = have + int(r.headers["Content-Length"]) if size is None else size
                while block := r.read(1 << 20):
                    f.write(block)
                    digest.update(block)
                    have += len(block)
                    if size > 1e8 and time.time() - shown > (1 if sys.stdout.isatty() else 60):
                        shown, speed = time.time(), (have - first) / max(time.time() - started, 0.1)
                        text = f"  {have / 1e9:.1f} of {size / 1e9:.1f} GB, {speed / 1e6:.0f} MB/s, {(size - have) / max(speed, 1) / 60:.0f} min left"
                        print(f"\r{text:<60}" if sys.stdout.isatty() else text, end="" if sys.stdout.isatty() else "\n", flush=True)
        except (OSError, http.client.HTTPException) as e:
            code, tries = getattr(e, "code", None), tries + 1
            if code in (401, 403, 404, 410) or tries > 30:
                raise SystemExit(f"Download failed ({f'HTTP {code}' if code else type(e).__name__}): {url}") from None
            time.sleep(min(pause * tries, 30))
    if sys.stdout.isatty() and shown:
        print()
    if digest.hexdigest() != sha256 or have != size:
        part.unlink()
        raise SystemExit(f"{path.name} isn't the file that was expected (its checksum differs), so it was deleted. Start again.")
    os.replace(part, path)
    return path


def program(data):
    """Path of llama-server; downloads and unpacks it the first time."""
    name, size, sha256 = PROGRAM[os.name]
    folder = data / f"llama.cpp-{BUILD}"
    if not folder.exists():
        print(f"Downloading llama.cpp {BUILD} ...", flush=True)
        archive = download(RELEASE + name, data / name, size, sha256)
        new = folder.with_name(folder.name + ".new")
        shutil.rmtree(new, ignore_errors=True)
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(new)
        else:
            with tarfile.open(archive) as t:
                t.extractall(new, filter="data")
        os.replace(new, folder)
        archive.unlink()
    return next(folder.rglob("llama-server.exe" if WINDOWS else "llama-server"))


def model_files(data, model):
    return [data / "models" / file.rsplit("/", 1)[-1] for file, _, _ in model.files]


def fetch_model(data, model):
    """Path of the model's first file; downloads what is missing."""
    todo = [(path, *file) for path, file in zip(model_files(data, model), model.files) if not path.exists()]
    need = sum(size for _, _, size, _ in todo) - sum(p.stat().st_size for p in (data / "models").glob("*.part"))
    data.mkdir(parents=True, exist_ok=True)
    if need > 0 and shutil.disk_usage(data).free < need + 10e9:
        raise SystemExit(f"The model needs {need / 1e9:.0f} GB, and 10 GB should stay free. There are {shutil.disk_usage(data).free / 1e9:.0f} GB free.")
    for path, file, size, sha256 in todo:
        print(f"Downloading {model.title}: {path.name} ({size / 1e9:.1f} GB) ...", flush=True)
        download(f"https://huggingface.co/{model.repo}/resolve/{model.revision}/{file}", path, size, sha256)
    return model_files(data, model)[0]


# ---- control tokens ----
def control_tokens(path):
    """The texts that the model's tokenizer turns into control tokens, from the header of a GGUF file. llama-server does that for
    any text it gets, also inside a report."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    found = {}
    with open(path, "rb") as f:
        number = lambda kind: struct.unpack("<" + kind, f.read(struct.calcsize(kind)))[0]
        text = lambda: f.read(number("Q"))
        if f.read(4) != b"GGUF" or number("I") not in (2, 3):
            raise ValueError("not a GGUF file")
        number("Q")
        for _ in range(number("Q")):
            key, kind = text().decode(), number("I")
            if kind == 8:
                text()
            elif kind == 9:
                kind, n = number("I"), number("Q")
                if kind == 8:
                    found[key] = [text() for _ in range(n)]
                else:
                    raw = f.read(sizes[kind] * n)
                    found[key] = struct.unpack(f"<{n}i", raw) if key == "tokenizer.ggml.token_type" else None
            else:
                f.read(sizes[kind])
    kinds = found["tokenizer.ggml.token_type"]
    return sorted({t.decode("utf-8", "replace") for t, k in zip(found["tokenizer.ggml.tokens"], kinds) if k in (3, 4) and t.strip()})


# ---- the server ----
class Server:
    """A running llama-server, for use in a with statement. ask() has the form that pipeline.ask expects."""

    def __init__(self, exe, path, model, log, cpu=False, at_once=SLOTS, patience=900):
        self.exe, self.path, self.model, self.log, self.cpu, self.at_once, self.patience = exe, path, model, pathlib.Path(log), cpu, at_once, patience
        self.control, self.process, self.starts, self.key = control_tokens(path), None, 0, secrets.token_urlsafe(32)
        self.work = collections.Counter()  # tokens and milliseconds, as measured by llama-server

    def __enter__(self):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    def start(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        command = [self.exe, "--model", self.path, "--host", "127.0.0.1", "--port", self.port, "--offline", "--no-ui", "--no-slots",
                   "--parallel", SLOTS, "--kv-unified", "--ctx-size", CONTEXT, "--kv-unified-per-slot", PER_REQUEST, "--cache-ram", 0, "--ctx-checkpoints", 4,
                   "--sleep-idle-seconds", 600, "--prio", -1, "--log-colors", "off", "--log-verbosity", 4, *(("--device", "none") if self.cpu else ()), *self.model.options]
        # settings that the user made for other uses of llama.cpp, such as another address to listen on, don't apply here, except for
        # those of the graphics driver: GGML_VK_DISABLE_COOPMAT=1, for example, helps with wrong answers on some newer Intel chips
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("LLAMA_", "GGML_")) or k.upper().startswith("GGML_VK_")}
        self.starts += 1
        began = time.time()
        with open(self.log, "wb") as log:
            try:
                self.process = subprocess.Popen(list(map(str, command)), env={**env, "LLAMA_API_KEY": self.key}, stdin=subprocess.DEVNULL, stdout=log,
                                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0)
            except OSError as e:
                raise SystemExit(f"Windows didn't start llama-server (error {e.winerror}). A computer managed by a company may block programs without a signature."
                                 if WINDOWS else f"llama-server didn't start: {type(e).__name__}") from None
        die_together(self.process)
        while not self._healthy():
            if self.process.poll() is not None or time.time() - began > self.patience:
                code = self.process.poll()
                self.stop()
                raise SystemExit(why(code, self.log))
            time.sleep(0.5)

    def _healthy(self):
        try:
            return self._call("GET", "/health", timeout=5)[0] == 200
        except Lost:
            return False

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def _call(self, method, path, body=None, timeout=3600):
        """Status and answer. Talks to this computer directly, whatever proxy is set up."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request(method, path, json.dumps(body) if body else None, {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        except (OSError, http.client.HTTPException, ValueError):
            raise Lost from None
        finally:
            c.close()

    def _one(self, job, item):
        """One question. What went wrong comes back as a word in `finish`, never as text."""
        none = {"id": item["id"], "text": "", "tokens_in": 0, "tokens_out": 0}
        if any(t in item["user"] for t in self.control):
            return {**none, "finish": "control_tokens"}
        status, d = self._call("POST", "/v1/chat/completions", {
            "messages": [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["user"]}], "temperature": 0, "max_tokens": job["max_tokens"],
            "response_format": {"type": "json_schema", "json_schema": {"name": "form", "strict": True, "schema": job["schema"]}},
            "reasoning_budget_tokens": max(0, job["max_tokens"] - 500), **self.model.efforts[job["effort"]]})  # so that the answer fits after the thinking
        if status != 200:
            return {**none, "finish": "too_long" if (d.get("error") or {}).get("type") == "exceed_context_size_error" else "error"}
        use, t = d["usage"], d.get("timings") or {}
        self.work.update({k: t.get(k, 0) for k in ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms")})
        return {"id": item["id"], "text": d["choices"][0]["message"].get("content") or "", "finish": d["choices"][0]["finish_reason"],
                "tokens_in": use["prompt_tokens"], "tokens_out": use["completion_tokens"]}

    def ask(self, name, job):
        """Answers the questions of a job, a few at a time, and yields each answer as soon as it's there."""
        todo, running, lost = collections.deque(job["items"]), {}, collections.Counter()
        pool, began, done, shown = cf.ThreadPoolExecutor(SLOTS), time.time(), 0, time.time()
        try:
            while todo or running:
                while todo and len(running) < self.at_once:
                    item = todo.popleft()
                    running[pool.submit(self._one, job, item)] = item, self.starts
                for f in cf.wait(running, timeout=0.5, return_when=cf.FIRST_COMPLETED).done:  # short waits: on Windows, Ctrl+C can't end a long one
                    item, start = running.pop(f)
                    try:
                        answer = f.result()
                    except Lost:
                        if start == self.starts:  # the first to notice
                            self.stop()
                            if self.starts > 5:
                                raise SystemExit("llama-server keeps failing. Try the option --cpu, or close other programs.") from None
                            print("  llama-server stopped; starting it again", flush=True)
                            self.start()
                        lost[item["id"]] += 1
                        if lost[item["id"]] < 3:
                            todo.append(item)
                            continue
                        answer = {"id": item["id"], "text": "", "finish": "error", "tokens_in": 0, "tokens_out": 0}
                    done += 1
                    yield answer
                if done and time.time() - shown > 60:
                    shown = time.time()
                    print(f"  {name}: {done} of {len(job['items'])}, about {(shown - began) / done * (len(job['items']) - done) / 60:.0f} min left", flush=True)
        except BaseException:  # also when interrupted: ends the running requests
            self.stop()
            raise
        finally:
            pool.shutdown(cancel_futures=True)


def die_together(process):
    """On Windows, ends llama-server whenever this script ends, also when its window is closed."""
    if WINDOWS:
        import ctypes
        k, pointer = ctypes.windll.kernel32, ctypes.c_void_p
        k.CreateJobObjectW.restype = pointer
        job = pointer(k.CreateJobObjectW(None, None))  # stays open until this script ends
        limits = struct.pack("<16xI124x", 0x2000)  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION with only KILL_ON_JOB_CLOSE set
        k.SetInformationJobObject(job, 9, limits, len(limits))
        k.AssignProcessToJobObject(job, pointer(int(process._handle)))


def why(code, log):
    """A reason for a failed start, made of fixed words only."""
    text = pathlib.Path(log).read_text("utf-8", "replace")
    if WINDOWS and code in (0xC0000135, 0xC0000139):
        return ("llama-server needs Microsoft's Visual C++ runtime. Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe and try again.")
    if re.search(r"OutOfDeviceMemory|OutOfHostMemory|failed to allocate|unable to allocate|not enough memory|bad_alloc", text, re.I):
        return "There isn't enough memory for the model. Close other programs, or try --cpu or a smaller --model."
    if "DeviceLost" in text:
        return "The graphics driver gave up. Update Intel's driver, or try --cpu."
    return f"llama-server didn't start ({'it took too long' if code is None else f'exit code {code & 0xFFFFFFFF:#x}'}). Its log: {log}"


def devices(exe):
    """Graphics chips that llama.cpp can use: [(name, memory in MiB)]"""
    out = subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=120,
                         creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0).stdout
    return [(name.strip(), int(mib)) for name, mib in re.findall(r"^\s+Vulkan\d+:\s*(.+?)\s*\((\d+) MiB", out, re.M)]


def split(log):
    """Where the model is, from llama-server's log: GB with the graphics chip, with the processor, and left on the disk until they're needed."""
    text = pathlib.Path(log).read_text("utf-8", "replace")
    found = re.findall(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB", text)
    gpu = sum(float(mib) for name, mib in found if re.fullmatch(r"Vulkan\d+", name))
    disk = sum(float(mib) for mib in re.findall(r"\(size = (\d+) MiB\) lazy read enabled", text))
    return [mib * 2**20 / 1e9 for mib in (gpu, max(0, sum(float(mib) for _, mib in found) - gpu - disk), disk)]
