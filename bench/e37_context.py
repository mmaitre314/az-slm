#!/usr/bin/env python3
"""E37: what does a long context cost, and does Qwen4 still find things in it? Runs inside the vLLM container, PYTHONPATH=/bench.

  read    one step of 8,000 prompt tokens after 0 to 1,032,000 earlier ones; the earlier ones are random numbers in the cache (e37_worker.py)
  write   N requests write together, each with its own context, up to a full cache (random numbers again)
  text    a real text of 1,047,168 tokens with planted records is read in five stages; after each one the model answers 100 questions
  prompts several real prompts of 1,240 to 39,640 tokens are read together, as in a job with many requests
  control 64 requests with real contexts of 1,000 and 4,000 tokens write together, against the same with random numbers

  e37_context.py MODEL_DIR --steps "read write" --cases long --window 1048576 --seqs 64 --state bfloat16
  e37_context.py MODEL_DIR --steps write --cases wide --window 17920 --seqs 640 --state bfloat16
  e37_context.py MODEL_DIR --steps text --window 1048576 --seqs 64
  e37_context.py MODEL_DIR --steps "write prompts" --cases short --window 65536 --seqs 64 --state bfloat16
  e37_context.py MODEL_DIR --steps control --window 65536 --seqs 64 --state bfloat16

vLLM keeps 16 bytes per token of the window for each of the --seqs requests (token numbers and three positions), used or not. So a long
window and many requests don't go together: 640 requests with a window of 1M tokens would take 10.7 GB for that alone.

Appends JSON lines to --out/e37-speed.jsonl (measurements), e37-reading.jsonl (every step of the real text) and e37-answers.jsonl.
"""
import argparse
import collections
import json
import random
import re
import statistics
import time
import traceback

DEPTHS = [0, 2_000, 16_000, 64_000, 128_000, 256_000, 512_000, 768_000, 1_032_000]
READ = 8_000
K = 8  # steps per search and case
CASES = {  # requests, tokens of context each. The last ones of a size fill the 54 GiB cache: (4289 blocks // requests - 5) * 640 tokens
    "long": [(1, 1_000), (1, 16_000), (1, 128_000), (1, 512_000), (1, 1_048_000), (2, 1_048_000), (5, 523_000), (10, 270_680), (32, 82_520),
             (64, 4_000), (64, 16_000), (64, 39_640)],
    "wide": [(64, 1_000), (128, 1_000), (128, 17_880), (256, 1_000), (256, 7_000), (608, 1_240)],
    "short": [(1, 1_000), (2, 1_000), (5, 1_000), (10, 1_000), (32, 1_000), (1, 4_000)]}
PROFILED = {(1, 1_048_000), (64, 39_640)}
PROMPTS = [(16, 1_240), (7, 7_000), (2, 17_880), (1, 39_640)]  # the full contexts of 608, 256, 128 and 64 requests; enough prompts for a few steps
PARTS = ("scan_s", "best_s", "attention_s", "dense_s", "fill_s", "zero_s", "sample_s")

STAGES = [16_384, 65_536, 262_144, 524_288, 1_047_276]  # rounded down to whole cache blocks: only there can another request go on
TOGETHER = 50  # questions at once
THINK = 1024   # most tokens of thinking and answer
MONTHS = "January February March April May June July August September October November December".split()
FIRST = ("Ada Boris Carla Dario Elin Farid Greta Hugo Irena Jonas Katia Leon Mira Nils Olga Pavel Quinn Rosa Stefan Tilda Umberto Vera Walter Xenia Yusuf Zora "
         "Anton Beata Cyril Dora Emil Flora Gideon Hanna Ivo Judit Karel Lena Marek Nadia Oskar Paula Rafael Sonia Tomas Ulla Viktor Wanda").split()
ITEMS = "lamps ropes shovels blankets buckets tarps ladders pumps helmets radios batteries tents".split()


def facts(stages, room, seed=37, avoid=frozenset()):
    """Records to plant, [(token position, stage, text)], and the questions of each stage. A stage asks only about records of its own, which are
    spread evenly over the part read so far; the records of later stages are there too and look the same."""
    rng = random.Random(seed)
    used, numbers = set(avoid), set()

    def name(ends):
        while True:
            w = rng.choice("B D F G H K L M N P R S T V Z Br Dr Gr Kr Tr Sk St Vl".split()) + rng.choice("aeiou") + rng.choice("l r n m lv rm nd rk st v z".split()) + rng.choice(ends)
            if w not in used:
                used.add(w)
                return w

    def number(lo, hi):
        while True:
            n = rng.randint(lo, hi)
            if n not in numbers:
                numbers.add(n)
                return n

    records, questions = [], []
    for s, size in enumerate(stages):
        span, qs = size - room, []
        at = lambda share: int(room / 2 + share * span)
        for i in range(24):
            town, person = name(["mor", "vik", "ona", "ath", "esk"]), f"{rng.choice(FIRST)} {name(['ini', 'ovan', 'ett', 'ker', 'sen'])}"
            code, crates, phone, here, there = number(10000, 99999), rng.randint(11, 98), number(1000, 9999), (i + 0.5) / 24, ((i + 12.5) / 24) % 1
            records += [(at(here), s, f"[Inspection record] On {rng.randint(1, 28)} {rng.choice(MONTHS)} the depot in {town} was inspected by {person}. "
                                   f"Its access code is {code} and it holds {crates} crates."),
                        (at(there) + 7, s, f"[Staff note] {person} can be reached at extension {phone}.")]
            qs += [("code", here, f"What is the access code of the depot in {town}?", [code]),
                   ("crates", here, f"How many crates does the depot in {town} hold?", [crates]),
                   ("two records", here, f"What is the extension of the person who inspected the depot in {town}?", [phone])]
        for i in range(16):
            firm, amounts = name(["tek", "corp", "ex", "ium"]), [number(100, 999) for _ in range(4)]
            for part, n in enumerate(amounts):
                records.append((at((part + (i + 0.5) / 16) / 4) + 13, s, f"[Supply order] {firm} ordered {n} {rng.choice(ITEMS)}."))
            qs.append(("list", None, f"How many items did {firm} order in each of its supply orders? List the quantity of every order of {firm}.", amounts))
        for i in range(12):
            qs.append(("absent", None, f"What is the access code of the depot in {name(['mor', 'vik', 'ona', 'ath', 'esk'])}?", []))
        questions.append(qs)
    return sorted(records), questions


def undisturbed(steps):
    """Seconds that each step of the real text would take alone, {(stage, depth): (tokens, AMX search, vLLM's search or None)}.

    A step of mode "check" ran both searches and then compared their picks, which takes another 1 to 4 s. Its search and attention were timed
    apart; for the rest of the step this takes the seconds per token of the steps before and after it."""
    parts = lambda s: s["scan_s"] + s["best_s"] + s["attention_s"]
    alone = sorted((s["depth"], (s["s"] - parts(s)) / s["tokens"]) for s in steps if s["mode"] != "check" and s["tokens"] > 16_000)
    out = {}
    for s in steps:
        amx, own = s["s"], None
        if s["mode"] == "check":
            near = [p for p in alone if p[0] < s["depth"]][-1:] + [p for p in alone if p[0] > s["depth"]][:1]
            amx = parts(s) + s["tokens"] * sum(r for _, r in near) / len(near)
            own = amx - s["scan_s"] - s["best_s"] + s["vllm_scan_s"] + s["vllm_best_s"]
        out[s["stage"], s["depth"]] = s["tokens"], amx, own
    return out


def score(kind, expected, text):
    """(share of the expected answers found, completely right, had an answer). Only the first paragraph counts: some answers go on with an
    explanation that contains other numbers. (During the run of 2026-12-28 the whole answer counted; e37_report.py scores the saved answers again.)"""
    if "</think>" not in text:
        return 0.0, False, False
    answer = re.sub(r"<\|[^|]*\|>", " ", text.rsplit("</think>", 1)[1]).strip().split("\n\n")[0]
    found = {int(n) for n in re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer))}
    if kind == "absent":
        ok = "none" in answer.lower() and not found
        return float(ok), ok, True
    share = len(found & set(expected)) / len(expected)
    return share, found == set(expected), True


def articles(path, characters):
    """Paragraphs of WikiText-103 without its spaces around punctuation."""
    import pyarrow.parquet as pq
    out, size = [], 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
        for line in batch.column(0).to_pylist():
            line = line.strip()
            if not line or len(line) > 2000:
                continue
            line = re.sub(r" @([-,.])@ ", r"\1", line)
            line = re.sub(r" ([,.;:?!)\]%]|'s\b)", r"\1", re.sub(r"([(\[$]) ", r"\1", line))
            out.append(re.sub(r"^(= )+(.*?)( =)+$", r"\n\2", line))
            size += len(line)
            if size > characters:
                return out
    return out


class Bench:
    def __init__(self, a, llm=None):
        self.a = a
        self.real = "text" in a.steps.split()
        t = time.time()
        if llm is None:
            from vllm import LLM
            from vllm.config import KVTransferConfig
            more = {} if a.state == "auto" else {"mamba_ssm_cache_dtype": a.state}
            if not self.real:
                more["kv_transfer_config"] = KVTransferConfig(kv_connector="Dummy", kv_role="kv_both", kv_connector_module_path="e37_worker")
            llm = LLM(model=a.model, tokenizer=f"{a.model}/tokenizer-compat", tokenizer_mode="hf", dtype="bfloat16", language_model_only=True,
                      enable_prefix_caching=self.real, max_model_len=a.window, max_num_seqs=a.seqs, max_num_batched_tokens=16384,
                      worker_extension_cls="e37_worker.Tools", **more,
                      profiler_config={"profiler": "torch", "torch_profiler_dir": a.profiles, "torch_profiler_with_stack": False})
        self.llm, self.engine, self.count = llm, llm.llm_engine, 0
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        self.SP, self.kind = SamplingParams, RequestOutputKind
        c = self.engine.vllm_config.cache_config
        fast = self.modes(["vllm"])
        self.save(kind="engine", steps=a.steps, window=a.window, seqs=a.seqs, state=a.state, load_s=round(time.time() - t, 1), fast_search=fast,
                  fit=round(float(getattr(c, "kv_cache_max_concurrency", None) or 0), 2), blocks=getattr(c, "num_gpu_blocks", None), block_tokens=getattr(c, "block_size", None))

    def save(self, file="e37-speed", quiet=False, **row):
        with open(f"{self.a.out}/{file}.jsonl", "a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
        if not quiet:
            print("SUMMARY " + json.dumps(row), flush=True)

    # ---- the worker's side ----
    def modes(self, modes, check_at=()):
        return self.llm.collective_rpc("e37_modes", args=(list(modes), list(check_at)))[0]

    def rows(self):
        return self.llm.collective_rpc("e37_steps")[0]

    def profile(self, name, work):
        try:
            self.llm.start_profile(name)
            try:
                work()
            finally:
                self.llm.stop_profile()
        except Exception:
            print(f"profile {name} failed\n{traceback.format_exc()}", flush=True)

    # ---- dummy contexts ----
    def submit(self, ids, max_tokens, fill=0, temperature=1.0):
        # the content of a dummy context means nothing, so greedy decoding could make all requests write the same word; hence temperature 1
        p = self.SP(temperature=temperature, max_tokens=max_tokens, ignore_eos=True, detokenize=False, output_kind=self.kind.DELTA, **({"extra_args": {"fill": fill}} if fill else {}))
        name = f"r{self.count}"
        self.count += 1
        self.engine.add_request(name, {"prompt_token_ids": ids}, p)
        return name

    def step(self):
        outs = self.engine.step()
        return time.perf_counter(), {o.request_id for o in outs if o.outputs[0].token_ids}

    def drain(self):
        while self.engine.has_unfinished_requests():
            self.step()

    def words(self, n, at):
        if not hasattr(self, "corpus"):
            text = "\n".join(articles(self.a.text, 2_000_000))
            self.corpus = self.llm.get_tokenizer().encode(text, add_special_tokens=False)
        c = self.corpus
        at %= len(c)
        out = c[at:at + n]
        while len(out) < n:
            out += c[:n - len(out)]
        return out

    def one_read(self, depth, mode, n, save=True):
        self.modes([mode])
        t = time.perf_counter()
        self.submit(self.words(depth + n, depth), 1, depth)
        self.drain()
        wall = time.perf_counter() - t
        rows = self.rows()
        parts = {p: round(sum(r.get(p, 0) for r in rows), 3) for p in PARTS}
        secs = sum(r["s"] for r in rows) + parts["sample_s"] - parts["fill_s"] - parts["zero_s"]
        computed = sum(r["tokens"] for r in rows)
        if save:
            self.save(kind="read", depth=depth, search=mode, tokens=computed, steps=len(rows), seconds=round(secs, 3), ms_per_token=round(secs * 1000 / computed, 3),
                      tok_s=round(computed / secs, 1), wall_s=round(wall, 2), **parts)

    def read(self):
        self.one_read(0, "vllm", 600, save=False)  # warm up
        deepest = [d for d in DEPTHS if d + 2 * READ <= self.a.window]
        for depth in deepest:
            for mode in ("vllm", "amx"):
                self.one_read(depth, mode, READ)
        for mode in ("vllm", "amx"):  # are 8,000 tokens per step as good as the 16,000 of a real long prompt?
            self.one_read(256_000, mode, 2 * READ)
        self.profile("read-0", lambda: self.one_read(0, "vllm", READ, save=False))
        self.profile("read-1032000", lambda: self.one_read(1_032_000, "vllm", READ, save=False))

    def one_write(self, n, context, kind="write", real=False, temperature=1.0):
        profiled = (n, context) in PROFILED and kind == "write"
        total = 2 * K + 2 + (5 if profiled else 0)
        if real:  # read the contexts first; the first requests already write meanwhile
            self.modes(["amx"])
            t, begun = time.perf_counter(), set()
            ids = [self.submit(self.words(context, i * context), 200, temperature=temperature) for i in range(n)]
            while len(begun) < n:
                begun |= self.step()[1]
            self.save(kind="control reading", requests=n, context=context, wall_s=round(time.perf_counter() - t, 1), tokens=sum(r["tokens"] for r in self.rows()))
        self.modes(["vllm"] * (K + 2) + ["amx"] * K)  # the first two steps don't count: one fills the cache
        if not real:
            ids = [self.submit(self.words(context, i * 1000), total, context - 1, temperature) for i in range(n)]
        arrivals = []
        while len(arrivals) < 2 * K + 2:
            now, new = self.step()
            arrivals.append((now, len(new)))
        rows = self.rows()
        if profiled:
            self.modes(["vllm"])
            self.profile(f"write-{n}x{context}", lambda: [self.step() for _ in range(3)])
        self.engine.abort_request(ids)
        while self.engine.has_unfinished_requests():
            self.step()
        together = max(r["requests"] for r in rows)
        first = rows[0]
        for mode, lo in (("vllm", 2), ("amx", K + 2)):
            sel = [r for r in rows[lo:lo + K] if r["requests"] == together == r["tokens"] and r["mode"] == mode]
            wall = [b[0] - a[0] for a, b in zip(arrivals[lo - 1:lo + K - 1], arrivals[lo:lo + K]) if b[1] == together]
            if not sel or not wall:
                print(f"write {n} x {context} {mode}: no full steps", flush=True)
                continue
            med = lambda k: round(statistics.median(r.get(k, 0) for r in sel), 4)
            step = statistics.median(wall)
            self.save(kind=kind, **({"real": real, "temperature": temperature} if kind != "write" else {}), asked=n, requests=together, context=context, search=mode, step_s=round(step, 4), tok_s=round(together / step, 2), steps=len(wall),
                      model_s=med("s"), **{p: med(p) for p in PARTS if p not in ("fill_s", "zero_s")}, first_step_s=first["s"], fill_s=first.get("fill_s", 0), zero_s=first.get("zero_s", 0))

    def write(self):
        self.one_read(0, "vllm", 600, save=False)
        for n, context in CASES[self.a.cases]:
            try:
                self.one_write(n, context)
            except Exception:
                print(f"write {n} x {context} FAILED\n{traceback.format_exc()}", flush=True)
                self.engine.abort_request([f"r{i}" for i in range(self.count)])
                self.drain()

    def control(self):
        self.one_read(0, "vllm", 600, save=False)
        for context in (1_000, 4_000):
            for real, temperature in ((False, 1.0), (False, 0.0), (True, 0.0)):
                self.one_write(64, context, "control", real, temperature)

    # ---- real prompts ----
    def prompts(self):
        self.one_read(0, "vllm", 600, save=False)
        at = 0
        for n, size in PROMPTS:
            for mode in ("vllm", "amx"):
                self.modes([mode])
                t = time.perf_counter()
                for _ in range(n):
                    self.submit(self.words(size, at), 1)
                    at += size
                self.drain()
                wall = time.perf_counter() - t
                rows = self.rows()
                secs = sum(r["s"] + r.get("sample_s", 0) for r in rows)
                self.save(kind="prompts", prompts=n, length=size, search=mode, tokens=sum(r["tokens"] for r in rows), steps=[(r["tokens"], r["requests"], r["s"]) for r in rows],
                          seconds=round(secs, 2), wall_s=round(wall, 2), tok_s=round(sum(r["tokens"] for r in rows) / secs, 1), **{p: round(sum(r.get(p, 0) for r in rows), 2) for p in PARTS})

    # ---- a real text ----
    def build(self, stages):
        """Token numbers of the prompt up to the end of the longest stage, the text around a question, and where each record begins."""
        tok = self.llm.get_tokenizer()
        ids = lambda s: tok.encode(s, add_special_tokens=False)
        chat = tok.apply_chat_template([{"role": "user", "content": "@TEXT@"}], tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        head, tail = chat.split("@TEXT@")
        stream = ids(head + "Below is a long text, and after it a question. The text is a collection of encyclopedia articles. Between them are short records about "
                            "something else: inspection records, staff notes and supply orders.\n\n<text>\n")
        paragraphs = articles(self.a.text, stages[-1] * 8)  # more than enough
        records, questions = facts(stages, room=1500, avoid=set(re.findall(r"\w+", " ".join(paragraphs))))
        todo, where, used = collections.deque(records), {}, 0
        for p in paragraphs:
            while todo and todo[0][0] <= len(stream):
                _, s, text = todo.popleft()
                where[text] = len(stream)
                stream += ids(text + "\n")
                assert len(stream) < stages[s], f"a record of stage {s} ends at {len(stream)}"
            if len(stream) >= stages[-1]:
                break
            stream += ids(p + "\n")
            used += 1
        assert len(stream) >= stages[-1] and not todo, f"text too short: {len(stream)} tokens, {len(todo)} records left"
        ask = lambda q: ids(f"\n</text>\n\nQuestion about the records in the text: {q}\nGive only the answer: the number, or all numbers if there are several. "
                            f"If the text doesn't say it, answer NONE.") + ids(tail)
        self.save(kind="text", tokens=stages[-1], paragraphs=used, records=len(records), record_tokens=sum(len(ids(r[2])) for r in records),
                  records_in=[sum(w < s for w in where.values()) for s in stages])
        return stream[:stages[-1]], ask, questions

    def text(self):
        block = self.engine.vllm_config.cache_config.block_size
        stages = [s // block * block for s in STAGES if s <= self.a.window]
        stream, ask, questions = self.build(stages)
        checks = [0] + stages[:-1] + [stages[-1] - 2 * 16_384]  # the first step of each stage and one near the end
        read_s = 0
        for s, size in enumerate(stages):
            self.modes(["amx"], [c for c in checks if (stages[s - 1] if s else 0) <= c < size])
            t = time.perf_counter()
            self.submit(stream[:size] + ask(questions[s][0][2]), 1, temperature=0.0)
            self.drain()
            read_s += time.perf_counter() - t
            for r in self.rows():
                self.save("e37-reading", quiet=True, stage=size, **r)
            self.save(kind="reading", stage=size, wall_s=round(time.perf_counter() - t, 1), all_s=round(read_s, 1))
            self.questions(size, questions[s], lambda q: stream[:size] + ask(q))
        for n in (1, 16, 64):
            self.shared(stream, ask, questions[-1], n)

    def questions(self, size, asked, prompt):
        p = self.SP(temperature=0.0, max_tokens=min(THINK, self.a.window - max(len(prompt(a[2])) for a in asked)), skip_special_tokens=False)
        self.modes(["amx"])
        t, tally, cached, tokens, limit = time.perf_counter(), collections.defaultdict(list), set(), 0, 0
        for i in range(0, len(asked), TOGETHER):
            part = asked[i:i + TOGETHER]
            for (kind, depth, q, expected), o in zip(part, self.llm.generate([{"prompt_token_ids": prompt(a[2])} for a in part], p, use_tqdm=False)):
                text, n = o.outputs[0].text, len(o.outputs[0].token_ids)
                share, right, answered = score(kind, expected, text)
                tally[kind].append((share, right))
                cached.add(o.num_cached_tokens)
                tokens += n
                limit += not answered
                self.save("e37-answers", quiet=True, stage=size, kind=kind, depth=depth and round(depth, 3), question=q, expected=expected, right=right, share=share, tokens=n,
                          answer=(text.rsplit("</think>", 1)[-1] if answered else "cut off: " + text[-80:]).strip()[:160])
        secs = time.perf_counter() - t
        steps = [r for r in self.rows() if r["requests"] == r["tokens"]]
        full = [r for r in steps if r["requests"] >= 0.8 * TOGETHER]
        self.save(kind="questions", stage=size, asked=len(asked), seconds=round(secs, 1), output_tokens=tokens, cut_off=limit, cached_tokens=sorted(cached)[:3],
                  right={k: f"{sum(r for _, r in v)}/{len(v)}" for k, v in tally.items()}, list_share=round(statistics.mean(x for x, _ in tally["list"]), 3),
                  step_s=round(statistics.median(r["s"] for r in full), 4) if full else None, scan_s=round(statistics.median(r["scan_s"] for r in full), 4) if full else None)

    def shared(self, stream, ask, questions, n):
        """N requests write about the same text."""
        self.modes(["amx"])
        ids = [self.submit(stream + ask(questions[i][2]), 200, temperature=0.0) for i in range(n)]
        begun = set()
        while len(begun) < n:
            begun |= self.step()[1]
        self.modes(["vllm"] * K + ["amx"] * K)
        for _ in range(2 * K + 3):  # a few results are from before
            self.step()
        rows = [r for r in self.rows() if r["requests"] == r["tokens"] == n][:2 * K]
        for mode in ("vllm", "amx"):
            sel = [r for r in rows if r["mode"] == mode]
            med = lambda k: round(statistics.median(r.get(k, 0) for r in sel), 4)
            if sel:
                self.save(kind="shared text", requests=n, context=len(stream), search=mode, steps=len(sel), model_s=med("s"), tok_s=round(n / (med("s") + med("sample_s")), 2),
                          **{p: med(p) for p in PARTS if p not in ("fill_s", "zero_s")})
        self.engine.abort_request(ids)
        self.drain()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--steps", required=True)
    ap.add_argument("--cases", default="long", choices=list(CASES))
    ap.add_argument("--window", type=int, default=1_048_576)
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--state", default="auto", help="number format of each request's linear attention state; auto is float32")
    ap.add_argument("--text", default="/mnt/data/datasets/wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet")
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
