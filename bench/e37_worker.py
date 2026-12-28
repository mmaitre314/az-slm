"""E37: code that runs inside vLLM's worker process. Needs PYTHONPATH=/bench in the container.

Tools  for LLM(worker_extension_cls="e37_worker.Tools"): times every engine step and the parts of it that depend on the context, and
       chooses how the index of the sparse attention is searched, step by step:
         vllm   vLLM's own code
         amx    e37_scan.c (one library call for the comparison with all keys, one for the choice of the best 512)
         check  both, and counts how often they pick the same blocks
Dummy  for LLM(kv_transfer_config={"kv_connector": "Dummy", "kv_role": "kv_both", "kv_connector_module_path": "e37_worker"}): a request with
       SamplingParams(extra_args={"fill": n}) gets n tokens of context at once, as random numbers in the cache. Nothing else is changed:
       the search and the attention do the same work as with a real text, but what the model writes makes no sense.
"""
import collections
import ctypes
import os
import time

import torch

from vllm import _cpu_ops as ops
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector, DecodeBenchConnectorScheduler, DecodeBenchConnectorWorker)

T = collections.Counter()  # seconds and counts of the current step
STEPS = []
MODES = ["vllm"]  # one per step; the last one stays
CHECK_AT = []     # depths: the first long step that starts at or after each of them runs both searches


def load():
    try:
        lib = ctypes.CDLL(os.environ.get("E37_LIB", "/mnt/data/e37_scan.so"))
    except OSError as e:
        print(f"no fast search: {e}", flush=True)
        return None
    p, n = ctypes.c_void_p, ctypes.c_long
    lib.scan_index.argtypes = [p, n, n, p, n, n, p, n, n, n, p, p, n, ctypes.c_float, p]
    lib.best_512.argtypes = [p, n, n, p, p]
    lib.best_512.restype = None
    return lib


LIB = load()


def timed(name, f):
    def g(*args, **kw):
        t = time.perf_counter()
        try:
            return f(*args, **kw)
        finally:
            T[name] += time.perf_counter() - t
    return g


vllm_scan, vllm_best = ops.paged_mqa_logits_cpu, ops.topk_transform_512_cpu
again = {}  # check: vLLM's scores for the rows that are being searched


def fast_scan(q, kvcache, visible, page_table, block, columns, scale, row_req):
    if q.stride(1) != q.shape[2]:
        q = q.contiguous()
    pages, seen, reqs = page_table.to(torch.int64).contiguous(), visible.to(torch.int64).contiguous(), row_req.to(torch.int32).contiguous()
    out = torch.empty((q.shape[0], columns), dtype=torch.float32)
    failed = LIB.scan_index(q.data_ptr(), q.stride(0), q.shape[0], kvcache.data_ptr(), kvcache.stride(0), kvcache.shape[0], pages.data_ptr(), pages.shape[0],
                            pages.shape[1], block, reqs.data_ptr(), seen.data_ptr(), columns, scale, out.data_ptr())
    if failed:
        raise RuntimeError("scan_index failed")
    return out


def scan(q, kvcache, weight, seq_lens, page_table, block_size, max_seq_len, has_k_scale=True, score_scale=1.0, token_to_req=None):
    args = (q, kvcache, weight, seq_lens, page_table, block_size, max_seq_len, has_k_scale, score_scale, token_to_req)
    T["rows"] += q.shape[0]
    T["keys"] += q.shape[0] * max_seq_len
    if MODES[0] == "vllm" or LIB is None or q.dtype != torch.bfloat16 or q.shape[1] != 4 or weight is not None or has_k_scale or token_to_req is None or block_size % 32:
        return timed("scan_s", vllm_scan)(*args)
    out = timed("scan_s", fast_scan)(q, kvcache, seq_lens, page_table, block_size, max_seq_len, score_scale, token_to_req)
    T["fast"] += 1
    if MODES[0] == "check":
        again["scores"] = timed("vllm_scan_s", vllm_scan)(*args)
    return out


def best(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices=None):
    raw = out_raw_indices
    if MODES[0] == "vllm" or LIB is None or page_tables is not None or raw is None or raw.shape[1] != 512 or raw.stride(0) != 512 or scores.stride(0) != scores.shape[1]:
        return timed("best_s", vllm_best)(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)
    t = time.perf_counter()
    seen = seq_lens.to(torch.int64).contiguous()
    LIB.best_512(scores.data_ptr(), scores.shape[0], scores.shape[1], seen.data_ptr(), raw.data_ptr())
    T["best_s"] += time.perf_counter() - t
    if "scores" in again:
        other = torch.empty_like(raw)
        timed("vllm_best_s", vllm_best)(again.pop("scores"), seq_lens, None, None, 0, other)
        a, b = raw.contiguous(), other
        T["checked_rows"] += len(a)
        T["same_rows"] += int((a == b).all(1).sum())
        base = torch.arange(len(a), dtype=torch.int64)[:, None] << 32  # positions of different rows must not look equal
        x, y = (a.to(torch.int64) + base)[a >= 0], (b.to(torch.int64) + base)[b >= 0]
        T["checked_picks"] += len(y)
        T["same_picks"] += int(torch.isin(x, y).sum())


class Tools:
    def init_worker_extension(self):  # vLLM calls this once the worker has its device
        ops.paged_mqa_logits_cpu, ops.topk_transform_512_cpu = scan, best
        ops.qsa_sparse_attention_cpu = timed("attention_s", ops.qsa_sparse_attention_cpu)
        ops.cpu_attention_with_kv_cache = timed("dense_s", ops.cpu_attention_with_kv_cache)
        runner, zeroed = self.model_runner, []
        run, sample = runner.execute_model, getattr(runner, "sample_tokens", None)

        def execute_model(scheduler_output, *args, **kw):
            zeroer = getattr(runner, "kv_block_zeroer", None)
            if zeroer is not None and not zeroed:
                zeroer.zero_block_ids = timed("zero_s", zeroer.zero_block_ids)
                zeroed.append(True)
            T.clear()
            n, tokens = len(scheduler_output.num_scheduled_tokens), scheduler_output.total_num_scheduled_tokens
            if not n or kw.get("dummy_run"):
                return run(scheduler_output, *args, **kw)
            depth = max([r.num_computed_tokens for r in scheduler_output.scheduled_new_reqs] + list(scheduler_output.scheduled_cached_reqs.num_computed_tokens))
            usual, check = MODES[0], bool(CHECK_AT) and depth >= CHECK_AT[0] and tokens >= 4000
            if check:
                CHECK_AT.pop(0)
                MODES[0] = "check"
            t = time.perf_counter()
            out = run(scheduler_output, *args, **kw)
            STEPS.append({"t": round(t, 3), "s": round(time.perf_counter() - t, 4), "tokens": tokens, "requests": n, "depth": depth, "mode": MODES[0],
                          **{k: round(v, 4) if k.endswith("_s") else int(v) for k, v in T.items()}})
            MODES[0] = usual
            if len(MODES) > 1:
                MODES.pop(0)
            return out

        def sample_tokens(*args, **kw):
            t = time.perf_counter()
            out = sample(*args, **kw)
            if STEPS:
                STEPS[-1]["sample_s"] = round(time.perf_counter() - t, 4)
            return out

        runner.execute_model = execute_model
        if sample is not None:
            runner.sample_tokens = sample_tokens

    def e37_modes(self, modes, check_at=()):
        """How the next steps search: one entry per step, the last one stays; and where to compare both ways."""
        MODES[:], CHECK_AT[:] = list(modes), list(check_at)
        STEPS.clear()
        return LIB is not None

    def e37_steps(self):
        """The steps since the last call of e37_modes or e37_steps."""
        rows = list(STEPS)
        STEPS.clear()
        return rows


class DummyScheduler(DecodeBenchConnectorScheduler):
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        p = request.sampling_params
        n = int(((p.extra_args if p else None) or {}).get("fill", 0))
        return (0 if request.request_id in self._filled_requests else n), False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            self._queue_fill(request.request_id, blocks, num_external_tokens, num_local_computed_tokens=0)
            self._filled_requests.add(request.request_id)


class DummyWorker(DecodeBenchConnectorWorker):
    pool = None

    def start_fill_kv(self, metadata):
        timed("fill_s", super().start_fill_kv)(metadata)

    def _fill_block_tensor(self, kv_cache, block_ids, fill_mean, fill_std, fill_dtype):
        if kv_cache.dim() < 2:
            return  # the states of the linear attention layers: vLLM has set the new blocks to zero, as for an empty text
        if not kv_cache.dtype.is_floating_point or not (fill_mean or fill_std):
            return super()._fill_block_tensor(kv_cache, block_ids, 0.0, 0.0, fill_dtype)
        if self.pool is None:
            self.pool = torch.randn(1 << 26).to(torch.bfloat16)
        pool = self.pool.to(kv_cache.dtype)
        for b in block_ids:
            if b < kv_cache.shape[0]:
                row = kv_cache[b]
                at = int(torch.randint(0, (pool.numel() - row.numel()) // 64, ())) * 64
                row.copy_(pool[at:at + row.numel()].view(row.shape))


class Dummy(DecodeBenchConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.WORKER:
            self.connector_worker = DummyWorker(vllm_config, kv_cache_config)

    def _make_scheduler(self, vllm_config, kv_cache_config):
        return DummyScheduler(vllm_config, kv_cache_config)


def selftest():
    """Compare both searches on random numbers, without a model: python3 e37_worker.py"""
    torch.manual_seed(37)
    keys, pages, reqs = 160, 600, 5
    cache = torch.randn(pages, keys * 128).to(torch.bfloat16)
    table = torch.randint(0, pages, (reqs, 100), dtype=torch.int32)
    table[1] = table[0]     # two requests with the same text
    table[2, 40:] = -1      # one with missing pages
    columns = 100 * keys - 37
    for rows, use in ((1, 1), (7, 3), (64, 5), (300, 1)):
        T.clear()
        q = torch.randn(rows, 4, 128).to(torch.bfloat16)
        req = (torch.arange(rows) % use).sort().values.to(torch.int32)
        seen = torch.randint(0, columns + 1, (rows,), dtype=torch.int32)
        out = torch.empty((rows, 512), dtype=torch.int32)
        MODES[:] = ["check"]
        best(scan(q, cache, None, seen, table, keys, columns, has_k_scale=False, score_scale=128 ** -0.5, token_to_req=req), seen, None, None, 0, out)
        ok = T["fast"] == 1 and T["same_rows"] == T["checked_rows"] == rows and T["same_picks"] == T["checked_picks"]
        print(f"SELFTEST {'ok' if ok else 'FAILED'} rows {rows} requests {use}", {k: round(v, 5) for k, v in T.items()}, flush=True)
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    selftest()
