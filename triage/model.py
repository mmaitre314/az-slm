"""Runs Qwen4 inside the vLLM container, which has no network and no tools (see run.sh). It only turns prompts into JSON.

Requests and answers are files in a shared directory, so the model is loaded once while other steps run outside:
  NAME.request.json  {"schema": {...}, "effort": "low" | "off", "max_tokens": N, "items": [{"id", "system", "user"}]}
  NAME.answer.json   {"items": [{"id", "text", "finish", "tokens_in", "tokens_out"}], "seconds", "tokens_in", "tokens_out"}
A file named "stop" ends the process. Prompts and answers are never printed.
"""
import argparse
import glob
import json
import os
import sys
import time


def control_ids(tokenizer):
    """IDs of all tokens that are added on top of the plain vocabulary: <|im_start|>, <think>, <tool_call>, ..."""
    ids = set(getattr(tokenizer, "added_tokens_decoder", {}) or {})
    return ids | set(getattr(tokenizer, "all_special_ids", []) or [])


def prompts(tokenizer, items, kwargs, control):
    """Token IDs per item. An item whose untrusted text produced a control token is refused, not repaired."""
    def ids(system, user):
        t = tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                          tokenize=False, add_generation_prompt=True, **kwargs)
        return tokenizer.encode(t, add_special_tokens=False)
    expected = {}
    out = []
    for it in items:
        s = it["system"]
        if s not in expected:
            expected[s] = [i for i in ids(s, "x") if i in control]
        p = ids(s, it["user"])
        out.append(p if [i for i in p if i in control] == expected[s] else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir", required=True, help="directory with the request and answer files")
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-num-seqs", type=int, default=96)
    ap.add_argument("--idle-minutes", type=float, default=30)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    t0 = time.time()
    llm = LLM(model=args.model, tokenizer=f"{args.model}/tokenizer-compat", tokenizer_mode="hf", dtype="bfloat16", language_model_only=True,
              enable_prefix_caching=False, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs, max_num_batched_tokens=16384,
              reasoning_parser="qwen4")
    tok = llm.get_tokenizer()
    control = control_ids(tok)
    print(f"model ready after {time.time() - t0:.0f} s; {len(control)} control tokens watched", flush=True)

    last = time.time()
    while not os.path.exists(f"{args.dir}/stop"):
        todo = [p for p in sorted(glob.glob(f"{args.dir}/*.request.json")) if not os.path.exists(p.replace(".request.", ".answer."))]
        if not todo:
            if time.time() - last > args.idle_minutes * 60:
                print("idle; stopping", flush=True)
                break
            time.sleep(1)
            continue
        with open(todo[0]) as f:
            job = json.load(f)
        name = os.path.basename(todo[0]).removesuffix(".request.json")
        kwargs = {"enable_thinking": False} if job["effort"] == "off" else {"reasoning_effort": job["effort"]}
        ids = prompts(tok, job["items"], kwargs, control)
        fits = [p is not None and len(p) + job["max_tokens"] <= args.max_model_len for p in ids]
        sp = SamplingParams(temperature=0.0, max_tokens=job["max_tokens"], skip_special_tokens=False, spaces_between_special_tokens=False,
                            structured_outputs=StructuredOutputsParams(json=job["schema"]))
        t = time.time()
        results = llm.generate([{"prompt_token_ids": p} for p, ok in zip(ids, fits) if ok], sp, use_tqdm=False) if any(fits) else []
        secs, results, items = time.time() - t, iter(results), []
        for it, p, ok in zip(job["items"], ids, fits):
            if not ok:
                items.append({"id": it["id"], "text": "", "finish": "control_tokens" if p is None else "too_long", "tokens_in": len(p or []), "tokens_out": 0})
                continue
            r = next(results)
            o = r.outputs[0]
            items.append({"id": it["id"], "text": o.text, "finish": o.finish_reason, "tokens_in": len(r.prompt_token_ids), "tokens_out": len(o.token_ids)})
        tin, tout = sum(i["tokens_in"] for i in items), sum(i["tokens_out"] for i in items)
        out = {"items": items, "seconds": round(secs, 1), "tokens_in": tin, "tokens_out": tout, "effort": job["effort"]}
        path = todo[0].replace(".request.", ".answer.")
        with open(path + ".tmp", "w") as f:
            json.dump(out, f)
        os.replace(path + ".tmp", path)
        print(f"{name}: {len(items)} items, {sum(not ok for ok in fits)} refused, {sum(i['finish'] == 'length' for i in items)} cut off, "
              f"{tin} + {tout} tokens in {secs:.0f} s", flush=True)
        last = time.time()
    return 0


if __name__ == "__main__":  # vLLM starts its engine in a second process
    sys.exit(main())
