#!/usr/bin/env python3
"""E36: Qwen4's tokens per second by batch size, prefill and decode measured apart. Runs inside the vLLM container.

It drives the engine step by step and times every step, so nothing has to be split afterwards:
  prefill  prompts that are computed together in ONE step: one prompt of 16 to 512 tokens, then 2 to 256 prompts of 512.
           A first request keeps the engine busy while the others arrive; the clock starts when it is done.
  jobs     whole jobs, N requests of 512 tokens in and 128 out, all submitted at once: 1 (three times), 64, 128, 256 and as
           many as fit into the cache. Decode is also timed alone, while all N requests are writing.
  ladder   256 requests write together, then some are stopped, again and again, until one is left. Every rung is timed alone.
           After four rungs the PyTorch profiler shows which operations take the time.

  top      one whole job with as many requests as fit

  e36_batch.py MODEL_DIR --steps "jobs ladder" [--budget 16384] [--seqs 512]     # one engine; --budget: tokens per step
  e36_batch.py MODEL_DIR --steps "top ladder" --seqs 1024 --state bfloat16 --tag state16   # each request's state in 16 instead of 32 bits

Appends JSON lines to --out/e36-steps.jsonl. Prompts are real text (GSM8K questions and answers, cut into pieces).
"""
import argparse
import json
import statistics
import time
import traceback

IN, OUT, MODEL_LEN = 512, 128, 1024  # a request never needs a second cache block
PREFILL = [(1, 16, 3), (1, 32, 3), (1, 64, 3), (1, 128, 3), (1, 256, 3), (1, 512, 3), (2, 512, 3), (4, 512, 3), (8, 512, 3),
           (16, 512, 2), (32, 512, 2), (64, 512, 1), (128, 512, 1), (256, 512, 1)]  # prompts, tokens each, repeats
RUNGS = [256, 192, 128, 96, 64, 48, 32, 24, 16, 8, 4, 2, 1]
PROFILED = {256, 64, 16, 1}


class Bench:
    def __init__(self, a, llm=None):
        self.a = a
        t = time.time()
        if llm is None:
            from vllm import LLM
            more = json.loads(a.engine) | ({} if a.state == "auto" else {"mamba_ssm_cache_dtype": a.state})
            llm = LLM(model=a.model, tokenizer=f"{a.model}/tokenizer-compat", tokenizer_mode="hf", dtype="bfloat16", language_model_only=True,
                      enable_prefix_caching=False, max_model_len=MODEL_LEN, max_num_seqs=a.seqs, max_num_batched_tokens=a.budget, **more,
                      profiler_config={"profiler": "torch", "torch_profiler_dir": a.profiles, "torch_profiler_with_stack": False})
        self.llm, self.engine = llm, llm.llm_engine
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        self.params = lambda n: SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True, detokenize=False, output_kind=RequestOutputKind.DELTA)
        docs = [json.loads(line) for line in open(a.text) if line.strip()]
        self.corpus = llm.get_tokenizer().encode("\n\n".join("\n".join(str(v) for v in d.values() if isinstance(v, str)) for d in docs),
                                                 add_special_tokens=False)
        self.pos = self.count = 0
        c = self.engine.vllm_config.cache_config
        self.fit = int(getattr(c, "kv_cache_max_concurrency", None) or 0)  # requests of MODEL_LEN tokens
        self.save(kind="engine", steps=a.steps, budget=a.budget, seqs=a.seqs, load_s=round(time.time() - t, 1), fit=self.fit,
                  blocks=getattr(c, "num_gpu_blocks", None), block_tokens=getattr(c, "block_size", None), corpus=len(self.corpus))

    def save(self, **row):
        if self.a.tag:
            row = {"tag": self.a.tag, **row}
        with open(f"{self.a.out}/e36-steps.jsonl", "a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
        print("SUMMARY " + json.dumps({k: v for k, v in row.items() if k != "step_s"}), flush=True)

    def submit(self, n, length, max_tokens):
        ids = []
        for _ in range(n):  # consecutive pieces of text: no two prompts of a batch start alike
            if self.pos + length > len(self.corpus):
                self.pos = self.pos % 199 + 1
            ids.append(f"r{self.count}")
            self.engine.add_request(ids[-1], {"prompt_token_ids": self.corpus[self.pos:self.pos + length]}, self.params(max_tokens))
            self.pos += length
            self.count += 1
        return ids

    def step(self):
        """Time of arrival, new tokens per request, and which requests are finished."""
        outs = self.engine.step()
        now = time.perf_counter()
        return now, {o.request_id: len(o.outputs[0].token_ids) for o in outs if o.outputs[0].token_ids}, {o.request_id for o in outs if o.finished}

    def drain(self):
        while self.engine.has_unfinished_requests():
            self.step()

    # ---- prefill ----
    def one_prefill(self, n, length):
        first = self.submit(1, IN if n <= 64 else MODEL_LEN - 8, 1)[0]
        time.sleep(0.1)
        waiting = set(self.submit(n, length, 1))
        submitted, start, arrivals = time.perf_counter(), None, []
        while waiting:
            now, new, _ = self.step()
            if first in new:
                start = now
            got = waiting & set(new)
            if got:
                arrivals.append((now, len(got)))
                waiting -= got
        self.drain()
        ok = start is not None and submitted < start and len(arrivals) == 1  # everything was there in time and ran as one step
        return arrivals[-1][0] - (start or submitted), ok

    def prefill(self):
        self.one_prefill(4, IN)  # warm up
        for n, length, repeats in [p for p in PREFILL if p[0] * p[1] <= self.a.budget]:
            runs = [self.one_prefill(n, length) for _ in range(repeats)]
            secs = [s for s, _ in runs]
            self.save(kind="prefill", prompts=n, length=length, tokens=n * length, seconds=[round(s, 4) for s in secs], one_step=all(ok for _, ok in runs),
                      tok_s=round(n * length / statistics.median(secs), 1))
        for n, length in ((1, IN), (32, IN)):
            self.profile(f"prefill-{n * length}", lambda: self.one_prefill(n, length))

    # ---- decode ----
    def profile(self, name, work):
        name = f"{self.a.tag}-{name}" if self.a.tag else name
        try:
            self.llm.start_profile(name)
            try:
                work()
            finally:
                self.llm.stop_profile()
        except Exception:
            print(f"profile {name} failed\n{traceback.format_exc()}", flush=True)

    def job(self, n):
        t0 = time.perf_counter()
        left = set(self.submit(n, IN, OUT))
        begun, log, first_end = set(), [], None  # log: arrival, requests that wrote, tokens, requests begun so far
        while left:
            now, new, done = self.step()
            begun |= set(new)
            log.append((now, len(new), sum(new.values()), len(begun)))
            if done and first_end is None:
                first_end = now
            left -= done
        end, most = log[-1][0], max(r[1] for r in log)
        all_begun = next(t for t, _, _, b in log if b == n)
        full = [(a[0], b) for a, b in zip(log, log[1:]) if b[1] == most and a[1] == most and (first_end is None or b[0] <= first_end)]
        secs = sum(b[0] - a for a, b in full)
        self.save(kind="job", requests=n, together=most, seconds=round(end - t0, 2), tok_s=round(n * (IN + OUT) / (end - t0), 1), all_begun_s=round(all_begun - t0, 2),
                  first_end_s=round(first_end - t0, 2), steps=len(log), full_steps=len(full), full_s=round(secs, 3),
                  decode_tok_s=round(sum(b[2] for _, b in full) / secs, 2) if secs else None)

    def jobs(self):
        self.job(2)  # warm up; not used
        for n in (1, 1, 1, 64, 128, 256):
            self.job(n)
        self.top()

    def top(self):
        n = min(self.fit, self.a.seqs) // 32 * 32
        if n > 256:
            self.job(n)

    def ladder(self):
        ids = self.submit(RUNGS[0], IN, MODEL_LEN - IN - 8)
        begun = set()
        while len(begun) < len(ids):
            begun |= set(self.step()[1])
        for n in RUNGS:
            if len(ids) > n:
                self.engine.abort_request(ids[n:])
                ids = ids[:n]
            wanted, times, last = 10 if n >= 128 else 16 if n >= 32 else 24, [], None
            while len(times) < wanted:
                now, new, _ = self.step()
                if set(new) != set(ids):  # a step that began before the others were stopped
                    last = None
                    continue
                if last is not None:
                    times.append(now - last)
                last = now
            self.save(kind="decode", requests=n, step_s=[round(t, 4) for t in times], median_s=round(statistics.median(times), 4),
                      tok_s=round(n * len(times) / sum(times), 2))
            if n in PROFILED:
                self.profile(f"decode-{n}", lambda: [self.step() for _ in range(5)])
        self.engine.abort_request(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--steps", required=True)
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--seqs", type=int, default=512)
    ap.add_argument("--state", default="auto", help="number format of each request's linear attention state; auto is float32")
    ap.add_argument("--engine", default="{}", help="more engine settings, as JSON")
    ap.add_argument("--tag", default="", help="marks the rows of a variant")
    ap.add_argument("--text", default="/mnt/data/datasets/gsm8k_test.jsonl")
    ap.add_argument("--out", default="/mnt/data/results")
    ap.add_argument("--profiles", default="/mnt/data/profiles")
    b = Bench(ap.parse_args())
    failed = 0
    for s in b.a.steps.split():
        try:
            getattr(b, s)()
        except Exception:
            failed += 1
            print(f"STEP {s} FAILED\n{traceback.format_exc()}", flush=True)
    print("ALL STEPS DONE" if not failed else f"{failed} STEPS FAILED", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":  # required: vLLM starts more processes
    main()
