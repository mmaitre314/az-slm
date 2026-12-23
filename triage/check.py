"""Step 3: check what the model read out of a report with ordinary code. Nothing named in a report is imported,
installed or run.

* scan(): does a given picklescan version flag the named functions? It scans a tiny pickle built from the names alone.
* Sources: finds the function's source code, in CPython's library or in the package's published wheel. Only the
  needed files are read (HTTP range requests into the wheel), as text.
"""
import ast
import datetime
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile

UA = {"User-Agent": "advisory-triage"}
SCAN = r'''
import io, json, logging, sys
sys.path.insert(0, sys.argv[1])
logging.disable(logging.CRITICAL)
from picklescan.scanner import scan_pickle_bytes
out = []
for m, n in json.load(sys.stdin):
    verdicts = set()
    a, b = m.encode(), n.encode()
    for data in (b"\x80\x02c" + a + b"\n" + b + b"\n)R.",
                 b"\x80\x04X" + len(a).to_bytes(4, "little") + a + b"X" + len(b).to_bytes(4, "little") + b + b"\x93)R."):
        try:
            verdicts.update(g.safety.value for g in scan_pickle_bytes(io.BytesIO(data), "x").globals)
        except Exception as e:
            verdicts.add("error")
    order = ["error", "innocuous", "suspicious", "dangerous"]
    out.append(min(verdicts, key=order.index) if verdicts else "error")
print(json.dumps(out))
'''


def scan(names, picklescan_src):
    """picklescan's weakest verdict over two pickle encodings for each (module, name)."""
    p = subprocess.run([sys.executable, "-I", "-c", SCAN, picklescan_src], input=json.dumps(names), capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError("picklescan check failed: " + (p.stderr.strip().splitlines() or ["?"])[-1][:200])
    return json.loads(p.stdout)


def _get(url, headers=None, limit=60_000_000):
    with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(headers or {})}), timeout=60) as r:
        data = r.read(limit + 1)
        if len(data) > limit:
            raise ValueError("download too large")
        return data, r.headers


# ---- picklescan releases ----
def picklescan_release(version, cache):
    """Directory with the given released version of picklescan (wheel unpacked, not installed)."""
    d = f"{cache}/picklescan-{version}"
    if not os.path.isdir(d + "/picklescan"):
        meta = json.loads(_get(f"https://pypi.org/pypi/picklescan/{version}/json")[0])
        url = next(f["url"] for f in meta["urls"] if f["packagetype"] == "bdist_wheel")
        with zipfile.ZipFile(io.BytesIO(_get(url)[0])) as z:
            z.extractall(d)
    return d


def picklescan_versions():
    rel = json.loads(_get("https://pypi.org/pypi/picklescan/json")[0])["releases"]
    ok = [v for v, files in rel.items() if any(f["packagetype"] == "bdist_wheel" for f in files) and re.fullmatch(r"[\d.]+", v)]
    return sorted(ok, key=lambda v: tuple(map(int, v.split("."))))


# ---- source code ----
class RangeFile(io.RawIOBase):
    """Read-only file over HTTP range requests, so a few files can be read out of a very large wheel."""
    BLOCK = 256 * 1024

    def __init__(self, url, budget=80_000_000):
        self.url, self.pos, self.blocks, self.left = url, 0, {}, budget
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def readinto(self, buf):
        data = self._read(len(buf))
        buf[:len(data)] = data
        return len(data)

    def _read(self, n):
        n = max(0, min(n, self.size - self.pos))
        if not n:
            return b""
        first, last = self.pos // self.BLOCK, (self.pos + n - 1) // self.BLOCK
        need = [b for b in range(first, last + 1) if b not in self.blocks]
        while need:  # fetch each run of missing blocks with one request
            run = [need.pop(0)]
            while need and need[0] == run[-1] + 1:
                run.append(need.pop(0))
            lo, hi = run[0] * self.BLOCK, min((run[-1] + 1) * self.BLOCK, self.size) - 1
            self.left -= hi - lo + 1
            if self.left < 0:
                raise ValueError("wheel needs too much data")
            data, _ = _get(self.url, {"Range": f"bytes={lo}-{hi}"})
            for k, b in enumerate(run):
                self.blocks[b] = data[k * self.BLOCK:(k + 1) * self.BLOCK]
        data = b"".join(self.blocks[b] for b in range(first, last + 1))
        off = self.pos - first * self.BLOCK
        self.pos += n
        return data[off:off + n]


class Tree:
    """Python files of one distribution, by path; `read` returns text."""

    def __init__(self, label, names, read, facts=None):
        self.label, self.names, self._read, self.facts, self.cache = label, set(names), read, facts or {}, {}

    def text(self, path):
        if path not in self.cache:
            self.cache[path] = self._read(path).decode("utf-8", "replace") if path in self.names else None
        return self.cache[path]

    def module_file(self, parts):
        base = "/".join(parts)
        return next((p for p in (base + ".py", base + "/__init__.py") if p in self.names), None)


def stdlib_tree(version, cache):
    """CPython's Lib/ for a branch such as 3.11, from GitHub's source archive."""
    path = f"{cache}/cpython-{version}.zip"
    if not os.path.exists(path):
        data, _ = _get(f"https://codeload.github.com/python/cpython/tar.gz/refs/heads/{version}", limit=80_000_000)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t, zipfile.ZipFile(path + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
            for m in t:
                name = m.name.split("/", 1)[-1]
                if m.isfile() and name.startswith("Lib/") and name.endswith(".py") and "/test/" not in name.replace("Lib/test/support", ""):
                    z.writestr(name[4:], t.extractfile(m).read())
        os.replace(path + ".tmp", path)
    z = zipfile.ZipFile(path)
    return Tree(f"Python {version} standard library", z.namelist(), z.read)


# import name -> name on PyPI, where they differ
PYPI_NAMES = {"sklearn": "scikit-learn", "PIL": "pillow", "cv2": "opencv-python", "yaml": "pyyaml", "bs4": "beautifulsoup4", "skimage": "scikit-image",
              "google": "protobuf", "dateutil": "python-dateutil", "attr": "attrs", "Crypto": "pycryptodome", "OpenSSL": "pyopenssl", "pkg_resources": "setuptools",
              "_distutils_hack": "setuptools", "git": "gitpython", "zmq": "pyzmq", "win32com": "pywin32", "IPython": "ipython", "tf_keras": "tf-keras"}


MAX_FILE = 3_000_000  # bytes, unpacked: larger "source files" are not read


class Sources:
    """Not for use by several threads on the same package; different packages are fine."""

    def __init__(self, cache, stdlib=("3.11", "3.14")):
        self.trees, self.meta = {}, {}
        os.makedirs(cache, exist_ok=True)
        self.stdlib = [stdlib_tree(v, cache) for v in stdlib]

    def package(self, name, before):
        """The newest release of a PyPI package that existed on the day the report was written."""
        name = re.sub(r"[-_.]+", "-", name).lower()
        try:
            if name not in self.meta:
                self.meta[name] = None
                self.meta[name] = json.loads(_get(f"https://pypi.org/pypi/{name}/json")[0])
            meta = self.meta[name]
            if meta is None:
                return None
            rel = {v: [f for f in files if not f.get("yanked")] for v, files in meta["releases"].items()}
            first = min((f["upload_time"] for files in rel.values() for f in files), default=None)
            old = [(max(f["upload_time"] for f in files), v) for v, files in rel.items() if files and re.fullmatch(r"[\d.]+(?:post\d+)?", v)
                   and (not before or min(f["upload_time"] for f in files) <= before)]
            version = max(old)[1] if old else meta["info"]["version"]
            if (name, version) not in self.trees:
                self.trees[name, version] = None
                self.trees[name, version] = self._open(name, version, rel.get(version) or meta["urls"], {"first_upload": first})
            return self.trees[name, version]
        except (urllib.error.HTTPError, urllib.error.URLError, ValueError, KeyError, zipfile.BadZipFile, OSError):
            return None

    @staticmethod
    def _open(name, version, files, facts):
        wheels = [f for f in files if f["packagetype"] == "bdist_wheel" and f["url"].startswith("https://files.pythonhosted.org/")]
        wheels.sort(key=lambda f: ("none-any" not in f["filename"], "manylinux" not in f["filename"], "x86_64" not in f["filename"], f["size"]))
        if not wheels:
            return Tree(f"{name} {version} on PyPI (no wheel)", [], None, facts)
        z = zipfile.ZipFile(io.BufferedReader(RangeFile(wheels[0]["url"]), 256 * 1024))
        return Tree(f"{name} {version} on PyPI", [i.filename for i in z.infolist() if i.filename.endswith(".py") and i.file_size <= MAX_FILE], z.read, facts)

    def find(self, module, name, package="", created=None):
        """Where module.name is defined: {"status", "where", "source", "facts"}. status is found, builtin, no_such_name,
        no_such_module or no_package."""
        dotted = module.split(".") + name.split(".")
        top = dotted[0]
        for tree in self.stdlib:
            if tree.module_file([top]):
                hit = lookup(tree, dotted)
                if hit:
                    return hit
        if top in sys.builtin_module_names or top in sys.stdlib_module_names or top == "__builtin__":
            known = any(t.module_file([top]) for t in self.stdlib)
            return {"status": "no_such_name" if known else "builtin", "where": "Python standard library", "source": None, "facts": {}}
        worst = {"status": "no_package", "where": None, "source": None, "facts": {}}
        before = (created or "")[:19] or None
        for candidate in dict.fromkeys(c for c in (PYPI_NAMES.get(top), package if package not in ("", "python") else None, top) if c):
            tree = self.package(candidate, before)
            if tree is None:
                continue
            hit = lookup(tree, dotted)
            if hit:
                return hit
            status = "no_such_name" if any(tree.module_file(dotted[:k]) for k in range(len(dotted) - 1, 1, -1)) else "no_such_module"
            worst = {"status": status, "where": tree.label, "source": None, "facts": tree.facts}
        return worst


def young(facts, created, days=180):
    """True if the package first appeared shortly before the report: someone may have made it for the report."""
    if not facts.get("first_upload") or not created:
        return False
    a, b = (datetime.datetime.fromisoformat(s[:19]) for s in (facts["first_upload"], created))
    return b - a < datetime.timedelta(days=days)


# ---- finding a definition in a tree ----
MAX_SOURCE = 7000


def lookup(tree, dotted, hops=4):
    """The definition of a dotted name; the longest prefix that is a module wins."""
    for k in range(len(dotted) - 1, 0, -1):
        path = tree.module_file(dotted[:k])
        if not path:
            continue
        found = definition(tree, path, dotted[:k], dotted[k:], hops)
        if found:
            src, where = found
            return {"status": "found", "where": f"{tree.label}, {where}", "source": src, "facts": tree.facts,
                    "split": (".".join(dotted[:k]), ".".join(dotted[k:]))}  # where the module ends and the name starts
    return None


def _segment(text, node):
    lines = text.splitlines()
    first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    return "\n".join(lines[first - 1:node.end_lineno])


def _definitions(body):
    """name -> node for a module or class body, looking into if/try blocks too. Later definitions win, as in Python."""
    out = {}
    for n in body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                out[a.asname or a.name.split(".")[0]] = (n, a)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                for x in ast.walk(t):
                    if isinstance(x, ast.Name):
                        out[x.id] = n
        elif isinstance(n, (ast.If, ast.Try, ast.With)):
            for part in ("orelse", "handlers", "finalbody", "body"):
                for b in getattr(n, part, []) or []:
                    for name, node in _definitions(b.body if isinstance(b, ast.ExceptHandler) else [b]).items():
                        out[name] = node
    return out


def definition(tree, path, module, qualname, hops):
    text = tree.text(path)
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError, RecursionError):
        # e.g. Python 2 code: fall back to showing the lines around the definition
        m = re.search(rf"^[ \t]*(?:def|class)[ \t]+{re.escape(qualname[-1])}\b", text or "", re.M)
        return (text[m.start():m.start() + 3000], path) if m else None
    defs = _definitions(body)
    node = defs.get(qualname[0])
    if node is None:
        for n in body:  # from x import *
            if isinstance(n, ast.ImportFrom) and n.names[0].name == "*" and hops:
                hit = _follow(tree, path, module, n, qualname, hops)
                if hit:
                    return hit
        return None
    if isinstance(node, tuple):
        imp, alias = node
        if not hops:
            return None
        if isinstance(imp, ast.ImportFrom):
            return _follow(tree, path, module, imp, [alias.name, *qualname[1:]], hops)
        target = alias.name.split(".") if alias.asname else [alias.name.split(".")[0]]
        hit = lookup(tree, target + qualname[1:], hops - 1) if len(qualname) > 1 else None
        return (hit["source"], hit["where"].split(", ", 1)[1]) if hit else None
    owner = node
    for part in qualname[1:]:
        if not isinstance(owner, ast.ClassDef):
            return None
        inner = _definitions(owner.body).get(part)
        if inner is None and not owner.bases:
            return None
        if inner is None:  # perhaps inherited: show the class, which names its bases
            return excerpt(text, owner, None, defs), f"{path} (class {owner.name}; {part} is inherited)"
        if isinstance(inner, tuple):
            return None
        owner_of, owner = owner, inner
        node = inner
    return excerpt(text, node, owner_of if len(qualname) > 1 else None, defs), path


def _follow(tree, path, module, imp, qualname, hops):
    is_package = path.endswith("/__init__.py")
    base = list(module) if is_package else list(module[:-1])
    if imp.level:
        base = base[:len(base) - (imp.level - 1)] if imp.level > 1 else base
    else:
        base = []
    target = base + (imp.module.split(".") if imp.module else [])
    hit = lookup(tree, target + qualname, hops - 1) if target else None
    return (hit["source"], hit["where"].split(", ", 1)[1]) if hit else None


def excerpt(text, node, owner, defs):
    """The definition, the class line and __init__ around a method, and the helpers it calls from the same file."""
    parts = []
    src = _segment(text, node)
    if owner is not None:
        head = _segment(text, owner).splitlines()[0]
        methods = {n.name: n for n in owner.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        parts.append(head)
        if "__init__" in methods and methods["__init__"] is not node:
            parts.append(_segment(text, methods["__init__"])[:1500])
    else:
        methods = {}
    parts.append(src[:MAX_SOURCE - 1000])
    used = {n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    selfs = {n.func.attr for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id in ("self", "cls")}
    helpers = [defs[u] for u in sorted(used) if isinstance(defs.get(u), (ast.FunctionDef, ast.ClassDef)) and defs[u] is not node]
    helpers += [methods[s] for s in sorted(selfs) if s in methods and methods[s] is not node]
    for h in helpers:
        extra = _segment(text, h)
        if sum(map(len, parts)) + len(extra) > MAX_SOURCE:
            continue
        parts.append(f"# also in this file:\n{extra}")
    return "\n\n".join(parts)
