"""Makes Qwen4 read long texts faster on vLLM's CPU backend: replaces the search of the sparse attention's index. See README.md.

    vllm serve ... --worker-extension-cls amx_search.Worker        with this folder on PYTHONPATH
    LLM(..., worker_extension_cls="amx_search.Worker")

When the worker starts, both searches run on the same random numbers. The new one is used only if it picks the same blocks. If not, or if
anything is missing, vLLM stays as it is. The log tells: "amx_search: on" or "amx_search: off (reason)".
"""
import ctypes
import inspect
import os

import torch

from vllm import _cpu_ops as ops

vllm_search, vllm_best = ops.paged_mqa_logits_cpu, ops.topk_transform_512_cpu
LIB = None
used = 0  # searches done by the library


def load():
    global LIB
    lib = ctypes.CDLL(os.environ.get("AMX_SEARCH_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "libamx_search.so"))
    p, n = ctypes.c_void_p, ctypes.c_long
    lib.scan_index.argtypes = [p, n, n, p, n, n, p, n, n, n, p, p, n, ctypes.c_float, p]
    lib.best_512.argtypes = [p, n, n, p, p]
    lib.best_512.restype = None
    LIB = lib


def search(q, kvcache, weight, seq_lens, page_table, block_size, max_seq_len, has_k_scale=True, score_scale=1.0, token_to_req=None):
    """The scores of every key for every token, as vLLM's paged_mqa_logits_cpu."""
    global used
    if (tuple(q.shape[1:]) != (4, 128) or q.dtype != torch.bfloat16 or kvcache.dtype != torch.bfloat16 or weight is not None or has_k_scale
            or token_to_req is None or block_size % 32):  # not the case that the library is made for
        return vllm_search(q, kvcache, weight, seq_lens, page_table, block_size, max_seq_len, has_k_scale, score_scale, token_to_req)
    if q.stride(1) != q.shape[2]:
        q = q.contiguous()
    pages, seen, reqs = page_table.to(torch.int64).contiguous(), seq_lens.to(torch.int64).contiguous(), token_to_req.to(torch.int32).contiguous()
    out = torch.empty((q.shape[0], max_seq_len), dtype=torch.float32)
    if LIB.scan_index(q.data_ptr(), q.stride(0), q.shape[0], kvcache.data_ptr(), kvcache.stride(0), kvcache.shape[0], pages.data_ptr(), pages.shape[0],
                      pages.shape[1], block_size, reqs.data_ptr(), seen.data_ptr(), max_seq_len, score_scale, out.data_ptr()):
        raise RuntimeError("amx_search: no memory, or no permission to use AMX")
    used += 1
    return out


def best(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices=None):
    """The positions of the 512 highest scores of each token, as vLLM's topk_transform_512_cpu."""
    raw = out_raw_indices
    if page_tables is not None or raw is None or raw.shape[1] != 512 or raw.stride(0) != 512 or raw.dtype != torch.int32 or scores.stride(0) != scores.shape[1]:
        return vllm_best(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)
    seen = seq_lens.to(torch.int64).contiguous()
    LIB.best_512(scores.data_ptr(), scores.shape[0], scores.shape[1], seen.data_ptr(), raw.data_ptr())


def check():
    """Compares both searches on random numbers: None if the new one can be used, else the reason why not."""
    for mine, theirs in ((search, vllm_search), (best, vllm_best)):
        if list(inspect.signature(mine).parameters) != list(inspect.signature(theirs).parameters):
            return f"{theirs.__name__} has other arguments in this version of vLLM"
    random = torch.Generator().manual_seed(37)
    keys, pages, reqs = 160, 600, 5  # keys per page, pages in the cache, requests
    cache = torch.randn(pages, keys * 128, generator=random).to(torch.bfloat16)
    table = torch.randint(0, pages, (reqs, 100), dtype=torch.int32, generator=random)
    table[1] = table[0]     # two requests with the same text
    table[2, 40:] = -1      # one with missing pages
    columns, same, total = 100 * keys - 37, 0, 0
    for rows, use in ((1, 1), (7, 3), (64, 5), (300, 1)):
        q = torch.randn(rows, 4, 128, generator=random).to(torch.bfloat16)
        req = (torch.arange(rows) % use).sort().values.to(torch.int32)
        seen = torch.randint(0, columns + 1, (rows,), dtype=torch.int32, generator=random)
        picks = []
        for find, pick in ((search, best), (vllm_search, vllm_best)):
            out = torch.empty((rows, 512), dtype=torch.int32)
            pick(find(q, cache, None, seen, table, keys, columns, has_k_scale=False, score_scale=128 ** -0.5, token_to_req=req), seen, None, None, 0, out)
            picks.append(out)
        same += int((picks[0] == picks[1]).sum())
        total += picks[0].numel()
    if used < 4:
        return "the library was not used"
    return None if same >= 0.999 * total else f"only {same} of {total} picks are the same as vLLM's"


class Worker:
    def init_worker_extension(self):  # vLLM calls this once the worker has its device
        try:
            load()
            reason = check()
        except Exception as e:  # whatever is wrong, vLLM can go on without the library
            reason = f"{type(e).__name__}: {e}"
        if reason is None:
            ops.paged_mqa_logits_cpu, ops.topk_transform_512_cpu = search, best
        print("amx_search: on" if reason is None else f"amx_search: off ({reason})", flush=True)
