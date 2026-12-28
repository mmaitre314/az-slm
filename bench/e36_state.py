#!/usr/bin/env python3
"""E36: vLLM's update of the linear attention state in decode, timed alone. Is it limited by memory or by computing?

One decode step reads and writes 32 matrices of 128 x 128 numbers per request in each of 30 layers. Timed with 32-bit and with
16-bit states: from memory (4 or 2 GB, more than the caches hold) and in the cache (the states of 4 requests again and again, at
most 1 MB per core). A plain in-place multiplication of the same memory shows how fast it could be read and written at best.
Runs inside the vLLM container; prints one JSON line per measurement. Times are per request and step, for all 30 layers.
"""
import json
import statistics
import time

import torch
import vllm._C  # noqa: F401  (registers torch.ops._C)

LAYERS, HEADS, D, MANY, FEW = 30, 32, 128, 64, 4
BF16 = torch.bfloat16


def timed(f, repeat):
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return statistics.median(times[1:])


def say(**kw):
    print(json.dumps({"kind": "state", **kw}), flush=True)


with torch.inference_mode():
    torch.manual_seed(0)
    a_log, dt_bias = torch.zeros(HEADS, dtype=BF16), torch.zeros(HEADS, dtype=BF16)

    def inputs(n):
        qkv = [torch.randn(1, n, HEADS, D).to(BF16) for _ in range(3)]
        return qkv + [torch.randn(n, HEADS).to(BF16) for _ in range(2)], torch.arange(n, dtype=torch.int32), torch.arange(n + 1, dtype=torch.int32)

    def update(state, given):
        (q, k, v, a, b), slots, starts = given
        return torch.ops._C.fused_sigmoid_gating_delta_rule_update_cpu(a_log, dt_bias, q, k, v, a, b, state, slots, starts, True, 1.0, 20.0)

    many, few = inputs(MANY), inputs(FEW)
    for name, dtype in (("float32", torch.float32), ("bfloat16", BF16)):
        states = [(torch.rand(MANY, HEADS, D, D) * 0.1).to(dtype) for _ in range(LAYERS)]
        mb = LAYERS * HEADS * D * D * states[0].element_size() / 1e6

        def layers():
            for s in states:
                update(s, many)

        def plain():
            for s in states:
                s.mul_(0.999)

        def cached():
            for _ in range(LAYERS):
                update(states[0][:FEW], few)

        t = timed(layers, 6) / MANY
        say(state=name, where="memory", mb_per_request=round(mb, 1), ms=round(t * 1e3, 3), gb_s=round(2 * mb / 1e3 / t, 1))
        t = timed(cached, 40) / FEW
        say(state=name, where="cache", mb_per_request=round(mb, 1), ms=round(t * 1e3, 3))
        t = timed(plain, 6) / MANY
        say(state=name, where="memory", what="plain in-place update", ms=round(t * 1e3, 3), gb_s=round(2 * mb / 1e3 / t, 1))
        assert all(torch.isfinite(s).all() for s in states[:2]), "the state overflowed"
        del states
