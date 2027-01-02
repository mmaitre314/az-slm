#!/usr/bin/env python3
"""Writes unix_docs.json: the documentation of the functions that Python implements in C and that Windows doesn't have, such
as posix.posix_spawn. check.py shows it to the model where there is no source code. Run it on Linux:

  python3 triage/unix_docs.py
"""
import importlib
import inspect
import json
import pathlib
import sys

ONLY_UNIX = ["_curses", "_curses_panel", "_posixshmem", "_posixsubprocess", "fcntl", "grp", "posix", "pwd", "readline", "resource", "syslog", "termios"]
PARTLY = ["_signal", "_socket", "select", "time"]  # these exist on Windows, with fewer functions


def members(obj, prefix="", depth=1):
    """Functions and classes of a module, and the methods of its classes."""
    for name in dir(obj):
        value = getattr(obj, name, None)
        if name.startswith("__") or not callable(value) or (isinstance(value, type) and issubclass(value, BaseException)):
            continue
        yield prefix + name, (inspect.getdoc(value) or "")[:1200]
        if isinstance(value, type) and depth:
            yield from members(value, f"{prefix}{name}.", depth - 1)


if __name__ == "__main__":
    out = {m: dict(members(importlib.import_module(m))) for m in ONLY_UNIX + PARTLY}
    text = json.dumps({"python": sys.version.split()[0], "modules": out}, indent=0, sort_keys=True)
    pathlib.Path(__file__).with_suffix(".json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"{sum(map(len, out.values()))} names in {len(out)} modules, {len(text) // 1024} KB")
