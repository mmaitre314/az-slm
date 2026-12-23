#!/usr/bin/env python3
"""Probe a local OpenAI-compatible server the way a coding agent uses it (E33). Standard library only.

  single     one request, ~1,000 tokens in, 400 out: time to first token and decode speed
  turns      an agent-like conversation: a 16,000-token first turn, then four turns that each add ~1,000 new
             tokens; shows whether the server reuses the conversation (cached tokens) or reads it all again
  parallel   four agents at once, each with its own ~4,000-token conversation, 200 tokens out
  tools      Codex's API: /v1/responses with one function tool, six tasks; a valid call each time? Then one
round trip per call with the tool's result, recording what came back (text, another call, ...)

One JSON line per measurement in --out, and the same on stdout. Text comes from source files on the VM.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8000/v1"
MODEL = "qwen4-35b-a3b"


def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=1800) if stream else json.load(urllib.request.urlopen(req, timeout=1800))


def chat(messages, max_tokens, effort="off"):
    """Streams one chat completion; returns text, time to first token, decode tokens/s and usage."""
    t0 = time.time()
    first, text, usage = None, "", {}
    with post("/chat/completions", {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                                    "stream_options": {"include_usage": True}, "ignore_eos": True,
                                    "chat_template_kwargs": {"reasoning_effort": effort}}, stream=True) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                piece = (c["delta"].get("content") or "") + (c["delta"].get("reasoning_content") or c["delta"].get("reasoning") or "")
                if piece and first is None:
                    first = time.time()
                text += piece
    end = time.time()
    n = usage.get("completion_tokens", 0)
    return {"text": text, "ttft_s": round((first or end) - t0, 2), "decode_tok_s": round((n - 1) / max(end - (first or end), 1e-6), 1),
            "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "output_tokens": n, "wall_s": round(end - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--tests", default="single,turns,parallel,tools")
    a = ap.parse_args()
    want = a.tests.split(",")
    src = "\n".join(open(f, errors="replace").read() for f in sorted(glob.glob("/opt/llama.cpp/src/*.cpp"))[:14])
    pos = [0]

    def code(chars):  # consecutive pieces, so no two requests share text by accident
        s = src[pos[0]:pos[0] + chars]
        pos[0] += chars
        return s

    def emit(row):
        row = {"label": a.label, **{k: v for k, v in row.items() if k != "text"}}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")

    chat([{"role": "user", "content": "Say hello."}], 16)  # warm-up
    if "single" in want:
        emit({"test": "single", **chat([{"role": "user", "content": "Explain what this code does and suggest improvements.\n\n" + code(3600)}], 400)})

    msgs = [{"role": "system", "content": "You are a coding agent. Answer briefly."},
            {"role": "user", "content": "Here is part of the repository.\n\n" + code(56000) + "\n\nWhich function would you read first?"}]
    for turn in range(1, 6 if "turns" in want else 1):
        r = chat(msgs, 120)
        emit({"test": "turns", "turn": turn, **r})
        msgs += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": "Tool output:\n" + code(3500) + "\n\nWhat next?"}]

    jobs = [[{"role": "user", "content": f"Agent {i}. Review this code.\n\n" + code(14000)}] for i in range(4)]
    if "parallel" in want:
        t = time.time()
        with cf.ThreadPoolExecutor(4) as ex:
            rs = list(ex.map(lambda m: chat(m, 200), jobs))
        emit({"test": "parallel4", "wall_s": round(time.time() - t, 1), "ttft_s": [r["ttft_s"] for r in rs], "decode_tok_s": [r["decode_tok_s"] for r in rs],
              "prompt_tokens": sum(r["prompt_tokens"] for r in rs), "output_tokens": sum(r["output_tokens"] for r in rs)})

    if "tools" not in want:
        return
    tool = {"type": "function", "name": "exec_command", "description": "Run a shell command and return its output.",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "workdir": {"type": "string"}}, "required": ["cmd"]}}
    tasks = ["List the files in the current directory.", "Show the first 20 lines of README.md.", "Search the repository for the word TODO.",
             "Run the Python tests with pytest.", "Show the git log's last three commits.", "Count the lines of every .py file."]
    ok, secs, last, trips = 0, [], None, []
    results = ["README.md  src  tests", "# Demo\nA small demo project.", "src/a.py:3: # TODO: handle empty input", "3 passed in 0.12s",
               "a1b2c3 Fix parser\nd4e5f6 Add tests\n0a1b2c First commit", "  12 a.py\n  30 b.py\n  42 total"]
    for q, result in zip(tasks, results):
        t = time.time()
        d = post("/responses", {"model": MODEL, "input": q + " Use the tool.", "tools": [tool], "store": False, "reasoning": {"effort": "low"},
                                "max_output_tokens": 1500})
        secs.append(round(time.time() - t, 1))
        calls = [o for o in d["output"] if o["type"] == "function_call"]
        try:
            good = bool(calls) and calls[0]["name"] == "exec_command" and bool(json.loads(calls[0]["arguments"])["cmd"])
        except (ValueError, KeyError):
            good = False
        ok += good
        last = calls[0]["arguments"] if good else last
        if good:
            back = post("/responses", {"model": MODEL, "tools": [tool], "store": False, "reasoning": {"effort": "low"}, "max_output_tokens": 1500,
                                       "input": [{"role": "user", "content": q + " Use the tool."}, *d["output"],
                                                 {"type": "function_call_output", "call_id": calls[0]["call_id"], "output": result}]})
            txt = " ".join(c.get("text", "") for o in back["output"] if o["type"] == "message" for c in o["content"]).strip()
            trips.append({"types": [o["type"] for o in back["output"]], "status": back.get("status"), "text": txt[:80],
                          "calls": [o["arguments"][:80] for o in back["output"] if o["type"] == "function_call"]})
    emit({"test": "responses_tool_calls", "valid": ok, "of": len(tasks), "seconds": secs, "example": last})
    emit({"test": "responses_round_trips", "trips": trips})


if __name__ == "__main__":
    main()
