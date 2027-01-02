"""Step 3: check what the model read out of a report with ordinary code. Nothing named in a report is imported,
installed or run.

* scan(): does a given picklescan version flag the named functions? It scans a tiny pickle built from the names alone.
* Sources: finds the function's source code, in CPython's library or in the package's published wheel. Only the
  needed files are read (HTTP range requests into the wheel), as text.
"""
import ast
import concurrent.futures as cf
import datetime
import functools
import http.client
import importlib
import importlib.machinery
import importlib.util
import inspect
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

UA = {"User-Agent": "advisory-triage"}
MAX_FILE = 3_000_000  # bytes, unpacked: larger "source files" are not read
STDLIB = "(standard library)"  # not a possible name on PyPI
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


def get(url, headers=None, limit=60_000_000, method="GET"):
    """(content, headers). Tries again for a while if the network or the site has a problem. 404 isn't a problem but an answer."""
    for pause in (2, 10, 30, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(headers or {})}, method=method), timeout=60) as r:
                data = r.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("download too large")
                if method == "GET" and len(data) < int(r.headers.get("Content-Length") or 0):
                    raise http.client.IncompleteRead(data)
                return data, r.headers
        except (OSError, http.client.HTTPException) as e:
            if pause is None or (isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code not in (403, 408, 429)):  # GitHub says 403 for "too many requests"
                raise
            time.sleep(pause)


def as_written(text, module, name):
    """The report's own spellings of a function's full name. The model may tidy a name up ("operator" for "_operator"), and
    that difference can be the whole point of a report. Names that differ only in leading underscores count as spellings."""
    full, last = f"{module}.{name}", re.escape(name.split(".")[-1])
    found = set(re.findall(rf"(?<![\w.])((?:[A-Za-z_]\w*\.)+{last})(?!\w)", text))
    found |= {f"{m}.{name.split('.')[-1]}" for m, names in re.findall(r"\bfrom[ \t]+([\w.]+)[ \t]+import[ \t]+([^\n#]+)", text) if re.search(rf"(?<!\w){last}(?!\w)", names)}
    found |= {f"{m}.{name.split('.')[-1]}" for m in re.findall(rf"c([A-Za-z_][\w.]*)(?:\\n|\s)+{last}(?!\w)", text)}  # pickle's GLOBAL instruction
    plain = lambda s: s.lstrip("_").replace("._", ".")
    return sorted(f for f in found if plain(f) == plain(full)) or [full]


# ---- picklescan releases ----
def picklescan_release(version, cache):
    """Directory with the given released version of picklescan (wheel unpacked, not installed)."""
    d = f"{cache}/picklescan-{version}"
    if not os.path.isdir(d + "/picklescan"):
        meta = json.loads(get(f"https://pypi.org/pypi/picklescan/{version}/json")[0])
        url = next(f["url"] for f in meta["urls"] if f["packagetype"] == "bdist_wheel")
        with zipfile.ZipFile(io.BytesIO(get(url)[0])) as z:
            z.extractall(d)
    return d


def picklescan_versions():
    """{version: time of release}, oldest first"""
    rel = json.loads(get("https://pypi.org/pypi/picklescan/json")[0])["releases"]
    ok = {v: min(f["upload_time"] for f in files) for v, files in rel.items() if any(f["packagetype"] == "bdist_wheel" for f in files) and re.fullmatch(r"[\d.]+", v)}
    return dict(sorted(ok.items(), key=lambda x: tuple(map(int, x[0].split(".")))))


def picklescan_at(versions, day):
    """The newest version on a given day; the first one if there was none yet."""
    return ([v for v, t in versions.items() if t <= (day or "9999")] or list(versions)[:1])[-1]


# ---- source code ----
class RangeFile(io.RawIOBase):
    """Read-only file over HTTP range requests, so a few files can be read out of a very large wheel."""
    BLOCK = 256 * 1024

    def __init__(self, url, budget=80_000_000):
        self.url, self.pos, self.blocks, self.left = url, 0, {}, budget
        self.size = int(get(url, method="HEAD")[1]["Content-Length"])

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
            data, _ = get(self.url, {"Range": f"bytes={lo}-{hi}"})
            for k, b in enumerate(run):
                self.blocks[b] = data[k * self.BLOCK:(k + 1) * self.BLOCK]
        data = b"".join(self.blocks[b] for b in range(first, last + 1))
        off = self.pos - first * self.BLOCK
        self.pos += n
        return data[off:off + n]


class Tree:
    """Python files of one distribution, by path. `compiled` lists its compiled modules, which have no source here."""

    def __init__(self, label, names, read, facts=None, compiled=()):
        self.label, self.names, self._read, self.facts, self.cache = label, set(names), read, facts or {}, {}
        self.others = []  # trees that hold base classes from elsewhere
        self.compiled = {re.sub(r"\.(?:cpython|cp|abi|pypy)[^/]*$|\.(?:so|pyd)$", "", c).replace("/", ".") for c in compiled}

    def text(self, path):
        if path not in self.cache:
            self.cache[path] = self._read(path).decode("utf-8", "replace") if path in self.names else None
        return self.cache[path]

    def module_file(self, parts):
        base = "/".join(parts)
        return next((p for p in (base + ".py", base + "/__init__.py") if p in self.names), None)


def stdlib_tree(version, cache):
    """CPython's Lib/ for a release such as 3.11.9, from GitHub's source archive."""
    path = f"{cache}/python-lib-{version}.zip"
    if not os.path.exists(path):
        data, _ = get(f"https://codeload.github.com/python/cpython/tar.gz/refs/tags/v{version}", limit=80_000_000)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t, zipfile.ZipFile(path + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
            for m in t:
                name = m.name.split("/", 1)[-1]
                if m.isfile() and name.startswith("Lib/") and name.endswith(".py") and m.size <= MAX_FILE:
                    z.writestr(name[4:], t.extractfile(m).read())
        os.replace(path + ".tmp", path)
    z = zipfile.ZipFile(path)
    return Tree(f"Python {version} standard library", z.namelist(), z.read, {"dist": STDLIB})


# import name -> name on PyPI, where they differ
PYPI_NAMES = {"sklearn": "scikit-learn", "PIL": "pillow", "cv2": "opencv-python", "yaml": "pyyaml", "bs4": "beautifulsoup4", "skimage": "scikit-image",
              "google": "protobuf", "dateutil": "python-dateutil", "attr": "attrs", "Crypto": "pycryptodome", "OpenSSL": "pyopenssl", "pkg_resources": "setuptools",
              "_distutils_hack": "setuptools", "git": "gitpython", "zmq": "pyzmq", "win32com": "pywin32", "IPython": "ipython", "tf_keras": "tf-keras", "_pytest": "pytest"}


def pypi_name(name):
    """The normalized form of a package name; import names that differ from the package's name are translated."""
    return re.sub(r"[-_.]+", "-", PYPI_NAMES.get(name, name)).lower()


class Sources:
    """Not for use by several threads on the same package; different packages are fine."""

    def __init__(self, cache, stdlib=("3.11.9", "3.14.0", "3.9.21")):
        self.known = {}
        os.makedirs(cache, exist_ok=True)
        with cf.ThreadPoolExecutor(3) as ex:
            self.stdlib = list(ex.map(lambda v: stdlib_tree(v, cache), stdlib))

    def once(self, key, work):
        """The result or the error of work(), remembered because many reports name the same package."""
        if key not in self.known:
            try:
                self.known[key] = work(), None
            except Exception as e:
                self.known[key] = None, e
        result, error = self.known[key]
        if error is not None:
            raise error
        return result

    def package(self, name, before):
        """The newest release of a PyPI package that existed on the day the report was written, or None if there is no such
        package. An error means that it couldn't be read, which doesn't say anything about the report."""
        name = pypi_name(name)
        meta = self.once(name, lambda: self._about(name))
        if meta is None:
            return None
        rel = {v: [f for f in files if not f.get("yanked")] for v, files in meta["releases"].items()}
        first = min((f["upload_time"] for files in rel.values() for f in files), default=None)
        old = [(max(f["upload_time"] for f in files), v) for v, files in rel.items() if files and re.fullmatch(r"[\d.]+(?:post\d+)?", v)
               and (not before or min(f["upload_time"] for f in files) <= before)]
        version = max(old)[1] if old else meta["info"]["version"]
        tree = self.once((name, version), lambda: self._open(name, version, rel.get(version) or meta["urls"], {"first_upload": first, "dist": name}))
        tree.others = self.stdlib
        return tree

    @staticmethod
    def _about(name):
        try:
            return json.loads(get(f"https://pypi.org/pypi/{name}/json")[0])
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise

    @staticmethod
    def _open(name, version, files, facts):
        wheels = [f for f in files if f["packagetype"] == "bdist_wheel" and f["url"].startswith("https://files.pythonhosted.org/")]
        wheels.sort(key=lambda f: ("none-any" not in f["filename"], "manylinux" not in f["filename"], "x86_64" not in f["filename"], f["size"]))
        if not wheels:
            return Tree(f"{name} {version} on PyPI (no wheel)", [], None, facts)
        z = zipfile.ZipFile(io.BufferedReader(RangeFile(wheels[0]["url"]), 256 * 1024))
        return Tree(f"{name} {version} on PyPI", [i.filename for i in z.infolist() if i.filename.endswith(".py") and i.file_size <= MAX_FILE], z.read, facts,
                    [n for n in z.namelist() if n.endswith((".so", ".pyd"))])

    def find(self, module, name, package="", created=None):
        """Where module.name is defined: {"status", "where", "source", "facts"}. status is
        found; compiled (it exists, but there is no source or documentation to show); unclear (the module exists and may
        create the name while it runs); no_such_name, no_such_module, no_package. An error means that it couldn't be looked up."""
        dotted = module.split(".") + name.split(".")
        top = dotted[0]
        in_stdlib = [t for t in self.stdlib if t.module_file([top])]
        for tree in in_stdlib:
            hit = lookup(tree, dotted)
            if hit:
                return hit
        if in_stdlib or top in sys.stdlib_module_names or top == "__builtin__":
            hit = documented(["builtins", *dotted[1:]] if top == "__builtin__" else dotted)
            return hit or nothing(in_stdlib, dotted, "Python standard library")
        worst, failed = {"status": "no_package", "where": None, "source": None, "facts": {}}, None
        day = (created or "")[:19] or datetime.datetime.now(datetime.timezone.utc).isoformat()[:19]
        earlier = (datetime.datetime.fromisoformat(day) - datetime.timedelta(days=540)).isoformat()
        for candidate in dict.fromkeys(c for c in (PYPI_NAMES.get(top), package if package not in ("", "python") else None, top) if c):
            try:
                for before in (day, earlier):  # the function may be gone from the newest release
                    tree = self.package(candidate, before)
                    if tree is None:
                        break
                    hit = lookup(tree, dotted)
                    if hit:
                        return hit
                    if before == day or worst["status"] in ("no_such_module", "no_package"):
                        worst = nothing([tree], dotted, tree.label, tree.facts)
            except Exception as e:
                failed = e
        if failed is not None:  # it may be in the package that couldn't be read
            raise failed
        return worst


def nothing(trees, dotted, label, facts=None):
    """What to say about a name that wasn't found. Only a module that is fully readable can prove that a name is missing."""
    seen = set()
    for tree in trees:
        k = next((k for k in range(len(dotted) - 1, 0, -1) if tree.module_file(dotted[:k])), 0)
        if k > 1 or (k and (len(dotted) == 2 or not tree.module_file(dotted[:k]).endswith("/__init__.py"))):
            seen.add("unclear" if opaque(tree, dotted[:k]) else "no_such_name")
    status = "unclear" if "unclear" in seen else "no_such_name" if seen else "no_such_module"
    return {"status": status, "where": label, "source": None, "facts": facts or {}}


def opaque(tree, module, hops=4):
    """True if a module may define names that can't be seen in its source: created while it runs, or from a compiled module."""
    path = tree.module_file(module)
    if not path or not hops:
        return True
    text = tree.text(path) or ""
    if re.search(r"^def __getattr__|\bglobals\(\)|\bsys\.modules\[|^\s*setattr\(", text, re.M):
        return True
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError, RecursionError):
        return True
    return any(opaque(tree, _target(path, module, n), hops - 1) for n in _statements(body) if isinstance(n, ast.ImportFrom) and n.names[0].name == "*")


def documented(dotted):
    """Documentation of a function that Python itself implements in C, for example posix.system. Only modules that are
    compiled into the interpreter or shipped with it as compiled extensions are loaded; no Python file is run. What only
    Linux has comes from unix_docs.json, so that Windows gives the same answers."""
    def hit(module, name, doc):
        return {"status": "found", "where": f"Python standard library, compiled module {module}", "facts": {"dist": STDLIB}, "split": (module, name),
                "source": f"# {module}.{name} is implemented in C. Its documentation:\n{(doc or '(none)')[:3000]}"}
    for k in range(len(dotted) - 1, 0, -1):
        module = ".".join(dotted[:k])
        if k > 1 or module not in sys.stdlib_module_names:
            continue
        try:
            spec = importlib.util.find_spec(module)
            if not (spec and spec.loader and (spec.loader is importlib.machinery.BuiltinImporter or isinstance(spec.loader, importlib.machinery.ExtensionFileLoader))):
                continue
            obj = importlib.import_module(module)
            for part in dotted[k:]:
                obj = getattr(obj, part)
        except (ImportError, AttributeError, ValueError):
            continue
        return hit(module, ".".join(dotted[k:]), inspect.getdoc(obj))
    name = ".".join(dotted[1:])
    return hit(dotted[0], name, unix_docs()[dotted[0]][name]) if name in unix_docs().get(dotted[0], {}) else None


@functools.cache
def unix_docs():
    """{module: {name: documentation}}, written by unix_docs.py"""
    with open(pathlib.Path(__file__).with_name("unix_docs.json"), encoding="utf-8") as f:
        return json.load(f)["modules"]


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
            if ".".join(dotted[:k]) in tree.compiled and k == len(dotted) - 1:
                return {"status": "compiled", "where": f"{tree.label}, compiled module {'.'.join(dotted[:k])}", "source": None, "facts": tree.facts, "split": (".".join(dotted[:k]), dotted[-1])}
            continue
        found = definition(tree, path, dotted[:k], dotted[k:], hops)
        if found:
            src, where, sure = found
            return {"status": ("found" if sure else "unclear") if src else "compiled", "where": f"{tree.label}, {where}", "source": src, "facts": tree.facts,
                    "split": (".".join(dotted[:k]), ".".join(dotted[k:]))}  # where the module ends and the name starts
    return documented(dotted) if tree.label.startswith("Python ") else None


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


def _statements(body):
    """Statements that run when the module is loaded, including those inside if, try and with."""
    for n in body:
        yield n
        for part in ("body", "orelse", "finalbody") if isinstance(n, (ast.If, ast.Try, ast.With)) else ():
            yield from _statements(getattr(n, part, []))
        for h in getattr(n, "handlers", []) if isinstance(n, ast.Try) else ():
            yield from _statements(h.body)


def _passed_on(hit):
    return (hit["source"], hit["where"].split(", ", 1)[1], hit["status"] != "unclear") if hit else None


def definition(tree, path, module, qualname, hops):
    """(source or None, where, True if the name certainly exists) or None"""
    text = tree.text(path)
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError, RecursionError):
        # e.g. Python 2 code: fall back to showing the lines around the definition
        m = re.search(rf"^[ \t]*(?:def|class)[ \t]+{re.escape(qualname[-1])}\b", text or "", re.M)
        return (text[m.start():m.start() + 3000], path, True) if m else None
    defs = _definitions(body)
    node = defs.get(qualname[0])
    if node is None:
        for n in _statements(body):  # from x import *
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
        return _passed_on(lookup(tree, target + qualname[1:], hops - 1) if len(qualname) > 1 else None)
    owner = node
    for i, part in enumerate(qualname[1:], 1):
        if not isinstance(owner, ast.ClassDef):
            return None
        inner = _definitions(owner.body).get(part)
        if inner is None:
            return _inherited(tree, path, module, owner, qualname[i:], defs, hops)
        if isinstance(inner, tuple):
            return None
        owner_of, owner = owner, inner
        node = inner
    return excerpt(text, node, owner_of if len(qualname) > 1 else None, defs), path, True


def _inherited(tree, path, module, owner, rest, defs, hops):
    """A name that a class doesn't define itself. It must turn up in a base class; if a base class can't be seen from here,
    the answer is the class alone, marked as not certain. Otherwise any made-up name would pass as inherited."""
    head, unseen = _segment(tree.text(path), owner)[:2500], False
    for base in owner.bases:
        names = ast.unparse(base).split("[")[0].split(".")
        hit = seen = None
        if hops and all(n.isidentifier() for n in names):
            hit = definition(tree, path, module, names + rest, hops - 1)
            seen = hit or definition(tree, path, module, names, hops - 1)
            if not seen:
                imp = defs.get(names[0])
                full = (([*imp[0].module.split("."), imp[1].name] if isinstance(imp[0], ast.ImportFrom) and imp[0].module and not imp[0].level else imp[1].name.split(".") if imp[1].asname else names[:1])
                        if isinstance(imp, tuple) else ["builtins", names[0]]) + names[1:]
                for other in [*tree.others, None]:
                    find = (lambda d: lookup(other, d, hops - 1)) if other else documented
                    hit, seen = _passed_on(find(full + rest)), find(full)
                    if seen:
                        break
        if hit and hit[2]:
            return f"{head}\n\n# {rest[0]} comes from the base class {'.'.join(names)}:\n{hit[0]}" if hit[0] else None, f"{path} (class {owner.name}; {rest[0]} is inherited)", True
        unseen = unseen or not seen or bool(hit)
    return (head, f"{path} (class {owner.name}; {rest[0]} may be inherited)", False) if unseen else None


def _target(path, module, imp):
    """The module that a `from ... import` statement in `module` refers to."""
    base = list(module) if path.endswith("/__init__.py") else list(module[:-1])
    base = base[:len(base) - (imp.level - 1)] if imp.level else []
    return base + (imp.module.split(".") if imp.module else [])


def _follow(tree, path, module, imp, qualname, hops):
    target = _target(path, module, imp)
    return _passed_on(lookup(tree, target + qualname, hops - 1) if target else None)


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
