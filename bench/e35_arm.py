#!/usr/bin/env python3
"""E35: all measurements for one Qwen4 checkpoint in one vLLM CPU engine, so that the model loads only once.

Runs inside the vLLM container (entrypoint python3, no network), started by e35_chain.sh. Steps, in the order given; if one
fails, that is logged and the next one still runs:
  sanity     three short questions; the script stops with exit code 3 if the answers are nonsense
  speed      real text: 512 tokens in and 1 out for 64 prompts, 512 in and 128 out for 64 and for 256 prompts
  letter     MMLU by forced choice (one token, the most likely of A-D): E16's 400 questions and 1,600 others (--letters)
  letter2    E16's 400 again in another order: how many answers change although only the batches differ?
  gsm8k      E16's 200 word problems without thinking (or the first --gsm8k of them)
  low, high  E16's 400 MMLU questions with that reasoning effort
  agree      reads what the BF16 model (or the arm --reference) wrote in gsm8k and low, and notes the most likely token at each position
  triage     answers the questions of triage/pipeline.py (E34's test reports), which runs outside this container

  e35_arm.py MODEL_DIR --tag bf16 --steps "sanity speed letter gsm8k low agree letter2 triage"

Writes to --out: e35-sum-TAG.jsonl (one line per step), e35-items-TAG.jsonl (all answers of a step in one line),
e35-examples-TAG.jsonl (a few whole outputs), e35-texts-TAG.jsonl and e35-agree-TAG.json (token IDs, for e35_report.py).
"""
import argparse
import json
import math
import random
import re
import sys
import time
import traceback

import quality_tasks as q
import triage_model  # triage/model.py, copied here by e35_chain.sh

SANITY = [("What is 17 + 25? Answer with the number only.", "42"), ("What is the capital of France? Answer with one word.", "Paris"),
          ("Continue the sequence with the next number only: 2, 4, 8, 16,", "32")]
SPEED = [(512, 1, 64), (512, 128, 64), (512, 128, 256)]  # tokens in, tokens out, prompts
THINK_LIMIT = {"low": 2048, "high": 8000}
MODEL_LEN = 16384


class Arm:
    def __init__(self, a):
        self.a = a
        t = time.time()
        self.llm = triage_model.engine(a.model, max_model_len=MODEL_LEN, max_num_seqs=a.max_num_seqs, disable_log_stats=False, **json.loads(a.engine))
        from vllm import SamplingParams
        self.SP = SamplingParams
        self.tok = self.llm.get_tokenizer()
        self.end_think = self.tok.convert_tokens_to_ids("</think>")
        self.summary(step="load", seconds=round(time.time() - t, 1), max_num_seqs=a.max_num_seqs)

    def save(self, kind, row):
        with open(f"{self.a.out}/e35-{kind}-{self.a.tag}.jsonl", "a") as f:
            f.write(json.dumps({"tag": self.a.tag, **row}, separators=(",", ":")) + "\n")

    def summary(self, **row):
        self.save("sum", row)
        print("SUMMARY " + json.dumps(row)[:600], flush=True)

    def chat(self, items, sp, **template):
        t = time.time()
        res = self.llm.chat([[{"role": "user", "content": i["prompt"]}] for i in items], sp, use_tqdm=q.make_progress(), chat_template_kwargs=template)
        return res, round(time.time() - t, 1)

    def score(self, step, items, res, secs, answers, **per_item):
        outs = [r.outputs[0] for r in res]
        n = [len(o.token_ids) for o in outs]
        right = sum(x == i["reference"] for x, i in zip(answers, items))
        self.save("items", {"step": step, "ids": [i["id"] for i in items], "reference": [i["reference"] for i in items], "answer": answers, "n": n, **per_item})
        self.summary(step=step, n=len(items), right=right, accuracy=round(right / len(items), 4), seconds=secs, tokens_in=sum(len(r.prompt_token_ids) for r in res),
                     tokens_out=sum(n), no_answer=sum(x is None for x in answers), cut_off=sum(o.finish_reason == "length" for o in outs))
        for i, o, x in list(zip(items, outs, answers))[:4]:
            self.save("examples", {"step": step, "id": i["id"], "reference": i["reference"], "answer": x, "text": o.text[:1500]})

    def keep_texts(self, step, items, res):
        for i, r in zip(items, res):
            self.save("texts", {"step": step, "id": i["id"], "p": list(r.prompt_token_ids), "o": list(r.outputs[0].token_ids)})

    # ---- steps ----
    def sanity(self):
        res, _ = self.chat([{"prompt": p} for p, _ in SANITY], self.SP(temperature=0.0, max_tokens=24), enable_thinking=False)
        texts = [r.outputs[0].text for r in res]
        good = sum(w.lower() in t.lower() for t, (_, w) in zip(texts, SANITY))
        self.summary(step="sanity", right=good, n=len(SANITY), texts=[t[:80] for t in texts])
        if good < 2:
            print("the answers are nonsense; stopping", flush=True)
            sys.exit(3)

    def speed(self):
        docs = q.read_jsonl(f"{self.a.data}/gsm8k_test.jsonl")
        corpus = self.tok.encode("\n\n".join("\n".join(str(v) for v in d.values() if isinstance(v, str)) for d in docs), add_special_tokens=False)
        pos = 0

        def windows(count, length):
            nonlocal pos
            out = []
            for _ in range(count):  # consecutive pieces of text: no two prompts of a batch start alike
                if pos + length > len(corpus):
                    pos = pos % 199 + 1
                out.append({"prompt_token_ids": corpus[pos:pos + length]})
                pos += length
            return out

        for n_in, n_out, batch in SPEED:
            self.llm.generate(windows(batch, 64), self.SP(temperature=0, max_tokens=2, ignore_eos=True), use_tqdm=False)  # warm up
            prompts = windows(batch, n_in)
            t = time.perf_counter()
            outs = self.llm.generate(prompts, self.SP(temperature=0, max_tokens=n_out, ignore_eos=True), use_tqdm=False)
            dt = time.perf_counter() - t
            tin, tout = sum(len(o.prompt_token_ids) for o in outs), sum(len(o.outputs[0].token_ids) for o in outs)
            first = [getattr(getattr(o, "metrics", None), "first_token_latency", None) or 0 for o in outs]
            self.summary(step="speed", input_len=n_in, output_len=n_out, prompts=batch, seconds=round(dt, 2), tokens_in=tin, tokens_out=tout,
                         tok_s=round((tin + tout) / dt, 1), last_first_token_s=round(max(first), 2))

    def mmlu(self, count):
        """E16's 400 questions first, then others."""
        items, _ = q.build_mmlu(self.a.data, self.a.limit)
        if count > len(items) and not self.a.limit:
            rows, used = q.read_jsonl(f"{self.a.data}/mmlu_test.jsonl"), {i["id"] for i in items}
            more = sorted(random.Random(35).sample([i for i in range(len(rows)) if i not in used], count - len(items)))
            items += [q.mmlu_item(i, rows[i]) for i in more]
        return items

    def letter(self, step="letter"):
        items = self.mmlu(self.a.letters if step == "letter" else 400)
        if step == "letter2":
            random.Random(2).shuffle(items)
        res, secs = self.chat(items, self.SP(temperature=0.0, max_tokens=1, logprobs=20), enable_thinking=False)
        share = []  # probability of the right letter among A-D, in percent
        for i, r in zip(items, res):
            p = dict.fromkeys("ABCD", 0.0)
            for lp in r.outputs[0].logprobs[0].values():
                k = (lp.decoded_token or "").strip()
                if k in p:
                    p[k] += math.exp(lp.logprob)
            share.append(round(100 * p[i["reference"]] / sum(p.values())) if sum(p.values()) else None)
        self.score(step, items, res, secs, [q.letter_choice(r.outputs[0]) for r in res], p_right=share)

    def gsm8k(self):
        items, limit = q.build_gsm8k(self.a.data, self.a.limit or self.a.gsm8k)
        res, secs = self.chat(items, self.SP(temperature=0.0, max_tokens=limit), enable_thinking=False)
        self.score("gsm8k", items, res, secs, [q.extract_gsm8k(r.outputs[0].text)[0] for r in res])
        self.keep_texts("gsm8k", items[:200], res)

    def think(self, effort):
        items = self.mmlu(400)
        # keep </think> in the text: without it the reply is glued to the reasoning
        res, secs = self.chat(items, self.SP(temperature=0.0, max_tokens=THINK_LIMIT[effort], skip_special_tokens=False), reasoning_effort=effort)
        answers, thought = [], []  # an output that was cut off while thinking has no answer
        for r in res:
            ids = list(r.outputs[0].token_ids)
            answers.append(q.extract_mmlu_long(r.outputs[0].text)[0] if "</think>" in r.outputs[0].text else None)
            thought.append(ids.index(self.end_think) if self.end_think in ids else len(ids))
        self.score(effort, items, res, secs, answers, thought=thought)
        if effort == "low":
            self.keep_texts(effort, items, res)

    def agree(self):
        docs = q.read_jsonl(f"{self.a.out}/e35-texts-{self.a.reference}.jsonl")[::2]
        groups, size = [[]], 0
        for d in docs:  # the scores of the whole vocabulary take 1 MB per token: at most 4,096 tokens at once
            if size + len(d["p"]) + len(d["o"]) > 4096 and groups[-1]:
                groups.append([])
                size = 0
            groups[-1].append(d)
            size += len(d["p"]) + len(d["o"])
        out, t = [], time.time()
        for g in groups:
            res = self.llm.generate([{"prompt_token_ids": d["p"] + d["o"]} for d in g], self.SP(temperature=0, max_tokens=1, prompt_logprobs=1), use_tqdm=False)
            for d, r in zip(g, res):
                top, lp = [], []
                for i, token in enumerate(d["o"], len(d["p"])):
                    at = r.prompt_logprobs[i]
                    top.append(max(at, key=lambda k: at[k].logprob))
                    lp.append(round(at[token].logprob, 4))
                out.append({"step": d["step"], "id": d["id"], "top": top, "lp": lp})
        with open(f"{self.a.out}/e35-agree-{self.a.tag}.json", "w") as f:
            json.dump(out, f)
        self.summary(step="agree", texts=len(out), positions=sum(len(o["top"]) for o in out), seconds=round(time.time() - t, 1))

    def triage(self):
        open(f"{self.a.queue}/ready", "w").close()  # e35_chain.sh starts the pipeline now
        triage_model.serve(self.llm, self.a.queue, MODEL_LEN, idle_minutes=10)

    def run(self, step):
        {"letter2": lambda: self.letter("letter2"), "low": lambda: self.think("low"), "high": lambda: self.think("high")}.get(step, getattr(self, step, None))()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", required=True)
    ap.add_argument("--out", default="/mnt/data/results")
    ap.add_argument("--data", default="/mnt/data/datasets")
    ap.add_argument("--queue", default="/mnt/data/triage/queue")
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--engine", default="{}", help="more engine settings, as JSON")
    ap.add_argument("--letters", type=int, default=2000)
    ap.add_argument("--gsm8k", type=int, default=200)
    ap.add_argument("--reference", default="bf16")
    ap.add_argument("--limit", type=int, default=0, help="questions per step, for a quick test")
    a = ap.parse_args()
    arm = Arm(a)
    for step in a.steps.split():
        t = time.time()
        print(f"== {step} {time.strftime('%T')}", flush=True)
        try:
            arm.run(step)
        except Exception as e:  # keep going: the other steps don't depend on this one
            traceback.print_exc()
            arm.summary(step=step, error=f"{type(e).__name__}: {e}"[:300])
        print(f"== {step} took {time.time() - t:.0f} s", flush=True)
    print("ALL STEPS DONE", flush=True)


if __name__ == "__main__":  # vLLM starts its engine in a second process
    main()
