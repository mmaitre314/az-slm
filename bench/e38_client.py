#!/usr/bin/env python3
"""Asks a local vLLM server about a long made-up text, and times it. Standard library only (E38, for amx_search).

    python3 e38_client.py LABEL [RECORDS] >> results.jsonl

The first request reads the whole text. The next eight come together and ask about the same text, which the server should have kept.
"""
import concurrent.futures as cf
import json
import random
import re
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"


def text(records):
    rnd = random.Random(38)
    a, b, c = ("Ro Ka Ve Mi Sul Tor Ban Dre Fa Gel Hu Ost Pin Lar Nem Quo".split(), "va lo ri ske nu ta mor zi pe dan".split(),
               "kar sund heim by wick mouth stad grove rell dorf".split())
    names = [x + y + z + w for x in a for y in b for z in b for w in c]
    rnd.shuffle(names)
    rows = [(names[i], rnd.randint(1000, 9999), rnd.randint(10, 990)) for i in range(records)]
    return "\n".join(f"Record {i + 1}: the depot in {n} stores {k} crates, and its access code is {code}." for i, (n, code, k) in enumerate(rows)), rows


def ask(book, question):
    body = {"model": "qwen4", "temperature": 0, "max_tokens": 600, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [{"role": "user", "content": f"{book}\n\n{question} Answer with the number only."}]}
    t, first, answer, usage = time.time(), None, "", {}
    with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600) as r:
        for line in r:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                d = json.loads(line[6:])
                usage = d.get("usage") or usage
                for c in d.get("choices", []):
                    if first is None and any(c["delta"].get(k) for k in ("content", "reasoning_content", "reasoning")):
                        first = time.time()
                    answer += c["delta"].get("content") or ""
    return {"first_token_s": round((first or time.time()) - t, 2), "wall_s": round(time.time() - t, 2), "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "output_tokens": usage.get("completion_tokens"), "answer": answer.strip()}


def main():
    label, records = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    book, rows = text(records)
    asked = []
    for i in range(9):
        name, code, crates = rows[(2 * i + 1) * records // 18]
        asked.append((f"What is the access code of the depot in {name}?", code) if i % 2 == 0 else (f"How many crates does the depot in {name} store?", crates))
    show = lambda i, got: print(json.dumps({"label": label, "question": i, **got, "expected": asked[i][1],
                                            "right": re.findall(r"\d+", got["answer"].replace(",", "")) == [str(asked[i][1])]}), flush=True)
    show(0, ask(book, asked[0][0]))
    with cf.ThreadPoolExecutor(8) as pool:
        for i, got in enumerate(pool.map(lambda q: ask(book, q[0]), asked[1:]), 1):
            show(i, got)


if __name__ == "__main__":
    main()
