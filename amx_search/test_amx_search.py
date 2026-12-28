#!/usr/bin/env python3
"""Compares amx_search.c with the same calculation in plain Python. Needs gcc and a CPU with AMX, but neither vLLM nor torch.

    python3 test_amx_search.py
"""
import array
import ctypes
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DIM, HEADS, PAGE, SCALE = 128, 4, 32, 128 ** -0.5


def bf16(x):  # rounded to the nearest number with 8 significant bits
    u = int.from_bytes(array.array("f", [x]).tobytes(), "little")
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16


def number(b):
    return array.array("f", (b << 16).to_bytes(4, "little"))[0]


def pointer(a):
    return ctypes.c_void_p(a.buffer_info()[0])


def main():
    if "amx_bf16" not in open("/proc/cpuinfo").read():
        print("skipped: this CPU has no AMX")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        so = os.path.join(tmp, "libamx_search.so")
        subprocess.run(["gcc", "-O3", "-march=sapphirerapids", "-fopenmp", "-fPIC", "-shared", "-o", so, os.path.join(HERE, "amx_search.c")], check=True)
        lib = ctypes.CDLL(so)
    n, f = ctypes.c_long, ctypes.c_float
    rnd = random.Random(37)
    pages = 12  # in the cache; a request with 5 pages of 32 keys sees up to 160 keys
    cache = array.array("H", (bf16(rnd.gauss(0, 1)) for _ in range(pages * PAGE * DIM)))
    keys = [[number(b) for b in cache[k * DIM:(k + 1) * DIM]] for k in range(pages * PAGE)]
    table = [rnd.sample(range(pages), 5) for _ in range(4)]
    table[1] = table[0]                 # two requests with the same text
    table[2] = table[2][:2] + [-1] * 3  # one with missing pages
    failures = 0
    for rows, use, columns in ((1, 1, 160), (3, 3, 97), (8, 1, 160), (13, 4, 129), (20, 2, 160)):
        q = array.array("H", (bf16(rnd.gauss(0, 1)) for _ in range(rows * HEADS * DIM)))
        req = array.array("i", sorted(i % use for i in range(rows)))
        seen = array.array("q", (rnd.randint(1, columns) for _ in range(rows)))
        flat = array.array("q", (p for t in table for p in t))
        out = array.array("f", bytes(4 * rows * columns))
        rc = lib.scan_index(pointer(q), n(HEADS * DIM), n(rows), pointer(cache), n(PAGE * DIM), n(pages), pointer(flat), n(4), n(5), n(PAGE), pointer(req),
                            pointer(seen), n(columns), f(SCALE), pointer(out))
        worst, wrong = 0.0, 0
        for r in range(rows):
            query = [[number(b) for b in q[(r * HEADS + h) * DIM:(r * HEADS + h + 1) * DIM]] for h in range(HEADS)]
            for k in range(seen[r]):
                page, got = table[req[r]][k // PAGE], out[r * columns + k]
                if page < 0:
                    wrong += got != float("-inf")
                    continue
                key = keys[page * PAGE + k % PAGE]
                want = SCALE * sum(max(0.0, sum(a * b for a, b in zip(query[h], key))) for h in range(HEADS))
                worst = max(worst, abs(got - want))
        ok = rc == 0 and worst < 1e-4 and not wrong
        failures += not ok
        print(f"{'ok    ' if ok else 'FAILED'} search: {rows} tokens of {use} requests, {columns} keys, largest difference {worst:.1e}, wrong pages {wrong}")
    for rows, columns in ((1, 100), (5, 512), (9, 3000), (4, 20011)):
        scores = array.array("f", (rnd.choice((rnd.gauss(0, 1), rnd.randint(-3, 3))) for _ in range(rows * columns)))  # with many ties
        scores[0] = float("-inf")
        seen = array.array("q", (columns - i for i in range(rows)))
        picks = array.array("i", bytes(4 * rows * 512))
        lib.best_512(pointer(scores), n(rows), n(columns), pointer(seen), pointer(picks))
        ok = True
        for r in range(rows):
            s = scores[r * columns:r * columns + seen[r]]
            want = sorted(sorted((i for i in range(len(s)) if s[i] != float("-inf")), key=lambda i: (-s[i], i))[:512])
            ok &= list(picks[r * 512:(r + 1) * 512]) == want + [-1] * (512 - len(want))
        failures += not ok
        print(f"{'ok    ' if ok else 'FAILED'} best 512: {rows} tokens, {columns} keys")
    print("all passed" if not failures else f"{failures} FAILED")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
