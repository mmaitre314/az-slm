#!/usr/bin/env python3
"""In-process vLLM CPU sweep: load the model once, then time batches of random-token prompts.

Runs inside the vLLM container (entrypoint python3). For every (workload, batch size) it does a
short warm-up generate of the same shape (same prompt length, 2 new tokens: primes oneDNN
primitives and the compile cache for that M), then one timed `llm.generate` of `batch` requests
with `ignore_eos` and the full output length, and appends a JSON line to $OUT (default
/mnt/data/results/vllm-sweep.jsonl). The max/mean time-to-first-token of the batch splits the
wall time into prefill (until the last request has its first token) and the rest (decode).

usage: vllm_sweep.py MODEL_PATH [--run t8] [--batches 1,4,16,32]
                     [--workloads prefill:512:1,decode:32:256,mixed:512:128] [--extra '{...}']
                     [--plan 'mixed:512:128:random@16+64;mixed:512:128:text@64+128'] [--text FILE.jsonl]
--plan replaces --workloads/--batches with name:input_len:output_len:prompts@batch+batch entries, all timed
in one engine. Prompts are `random` token ids or `text`: distinct windows of real text (the string fields
of the --text JSON lines), which matters for mixture-of-experts models because random ids route tokens to
experts unrealistically, and for speculative decoding. Each row records the scheduler limits and, with a
speculative_config in --extra, the acceptance counters.
"""
import argparse
import json
import os
import random
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--run", default="t8", help="label stored in each row (thread configuration)")
    ap.add_argument("--batches", default="1,4,16,32")
    ap.add_argument("--workloads", default="prefill:512:1,decode:32:256,mixed:512:128",
                    help="name:input_len:output_len, comma separated")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--extra", default="{}", help="JSON dict of extra LLM() kwargs")
    ap.add_argument("--plan", default="", help="name:in:out:random|text@b1+b2;... (replaces --workloads/--batches)")
    ap.add_argument("--text", default="/mnt/data/datasets/gsm8k_test.jsonl", help="JSON lines used for text prompts")
    args = ap.parse_args()
    if args.plan:
        plan = []
        for entry in args.plan.split(";"):
            spec, batches = entry.strip().split("@")
            name, in_len, out_len, kind = spec.split(":")
            plan += [(name, int(in_len), int(out_len), kind, int(b)) for b in batches.split("+")]
    else:
        plan = [(w.split(":")[0], int(w.split(":")[1]), int(w.split(":")[2]), "random", int(b))
                for w in args.workloads.split(",") for b in args.batches.split(",")]

    import vllm  # noqa: E402
    from vllm import LLM, SamplingParams  # noqa: E402

    out_path = os.environ.get("OUT", "/mnt/data/results/vllm-sweep.jsonl")
    t0 = time.time()
    extra = json.loads(args.extra)
    kwargs = dict(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
                  limit_mm_per_prompt={"image": 0, "video": 0}, disable_log_stats=False)
    kwargs.update(extra)
    llm = LLM(**kwargs)
    load_s = time.time() - t0
    try:
        sched = llm.llm_engine.vllm_config.scheduler_config
        limits = {"max_num_batched_tokens": sched.max_num_batched_tokens, "max_num_seqs": sched.max_num_seqs}
    except AttributeError:
        limits = {}
    print(f"loaded in {load_s:.0f}s", flush=True)
    rng = random.Random(0)
    warm_sp = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)

    corpus = []
    if any(kind == "text" for *_, kind, _ in plan):
        docs = [json.loads(line) for line in open(args.text) if line.strip()]
        text = "\n\n".join("\n".join(str(v) for v in d.values() if isinstance(v, str)) for d in docs)
        corpus = llm.get_tokenizer().encode(text, add_special_tokens=False)
        print(f"text corpus: {len(corpus)} tokens", flush=True)
    cursor = [0]

    def make(n, length, kind="random"):
        if kind == "random":
            return [{"prompt_token_ids": [rng.randrange(1000, 100000) for _ in range(length)]} for _ in range(n)]
        out = []
        for _ in range(n):  # consecutive windows, wrapping: no two prompts of a batch share a prefix
            if cursor[0] + length > len(corpus):
                cursor[0] = rng.randrange(1, 200)
            out.append({"prompt_token_ids": corpus[cursor[0]:cursor[0] + length]})
            cursor[0] += length
        return out

    spec_on = "speculative_config" in extra
    if spec_on:
        from quality_tasks import spec_counters, spec_delta

    if not args.no_warmup:  # lazy initialisation (weight pages, thread pool, first oneDNN primitives)
        t = time.perf_counter()
        llm.generate([{"prompt_token_ids": [rng.randrange(1000, 100000) for _ in range(512)]} for _ in range(4)],
                     warm_sp, use_tqdm=False)
        print(f"global warm-up (4 x 512 in, 8 out) took {time.perf_counter() - t:.1f}s", flush=True)

    for name, in_len, out_len, kind, batch in plan:
        if not args.no_warmup:
            llm.generate(make(batch, min(in_len, 64), kind),
                         SamplingParams(temperature=0, max_tokens=2, ignore_eos=True), use_tqdm=False)
        sp = SamplingParams(temperature=0, max_tokens=out_len, ignore_eos=True)
        prompts = make(batch, in_len, kind)
        before = spec_counters(llm) if spec_on else None
        t = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t
        n_in = sum(len(o.prompt_token_ids) for o in outs)
        n_out = sum(len(o.outputs[0].token_ids) for o in outs)
        ttfts = []
        for o in outs:
            m = getattr(o, "metrics", None)
            lat = getattr(m, "first_token_latency", None) if m is not None else None
            if lat:
                ttfts.append(lat)
        row = {"model": args.model, "workload": name, "run": args.run, "num_prompts": batch,
               "input_len": in_len, "output_len": out_len, "vllm": vllm.__version__,
               "elapsed_time": round(dt, 3), "total_input_tokens": n_in, "total_output_tokens": n_out,
               "tokens_per_second": round((n_in + n_out) / dt, 2),
               "load_seconds": round(load_s, 1), "prompts": kind, **limits}
        if spec_on:
            d = spec_delta(before, spec_counters(llm))
            row["spec"] = {"config": extra["speculative_config"], "acceptance_rate": d.get("acceptance_rate"),
                           "mean_acceptance_length": d.get("mean_acceptance_length")}
        if ttfts:
            row["ttft_max_s"] = round(max(ttfts), 3)
            row["ttft_mean_s"] = round(sum(ttfts) / len(ttfts), 3)
            if out_len > 1:  # decode phase = wall time after the last request's first token
                row["decode_phase_s"] = round(dt - max(ttfts), 3)
                row["decode_tok_per_s_after_prefill"] = round(
                    (n_out - batch) / max(dt - max(ttfts), 1e-9), 2)
            row["prefill_tok_per_s_by_ttft"] = round(n_in / max(ttfts), 2)
        print(json.dumps(row), flush=True)
        with open(out_path, "a") as f:
            f.write(json.dumps(row) + "\n")
    try:  # cgroup v2 peak memory of the container (includes page cache of the weights)
        print("container_peak_gb", round(int(open("/sys/fs/cgroup/memory.peak").read()) / 1e9, 1), flush=True)
    except OSError:
        pass


if __name__ == "__main__":  # required: vLLM spawns the engine process
    main()
