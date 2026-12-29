#!/usr/bin/env python3
"""Does the INT8 setting work with checkpoint files, and are the converted experts right?

Writes a small Qwen4 checkpoint with Transformers (real names, 2 or 4 layers of the real width, random weights, 64 experts) in BF16 and in the
block-FP8 layout of the official file. Then loads it into vLLM in several ways and compares the output layer's results with BF16.
  real_files.py make DIR [--layers 2]         writes DIR/bf16 and DIR/fp8
  real_files.py run DIR/fp8 OUT.pt [--engine JSON]
  real_files.py compare BF16.pt A.pt B.pt ...
"""
import argparse, json, os, sys
import torch

VOCAB = 4096

def make(a):
    import tiny_qwen4
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoConfig, Qwen4ExpForConditionalGeneration
    b, f = f"{a.path}/bf16", f"{a.path}/fp8"; os.makedirs(b, exist_ok=True); os.makedirs(f, exist_ok=True)
    tiny_qwen4.config(b, a.layers, False, a.experts); tiny_qwen4.config(f, a.layers, True, a.experts)
    for p in (b, f):
        c = json.load(open(f"{p}/config.json")); c["text_config"]["vocab_size"] = VOCAB; c.setdefault("vision_config", {})["depth"] = 1; json.dump(c, open(f"{p}/config.json", "w"))
    torch.manual_seed(1); m = Qwen4ExpForConditionalGeneration._from_config(AutoConfig.from_pretrained(b), dtype=torch.bfloat16)
    m.save_pretrained(b, max_shard_size="100GB"); del m
    file = next(x for x in os.listdir(b) if x.endswith(".safetensors")); out = {}; n = 0
    with safe_open(f"{b}/{file}", "pt") as s:
        for k in s.keys():
            w = s.get_tensor(k)
            if ".mlp.experts." in k and k.endswith("_proj.weight") and w.dim() == 2:  # one scale per block of 128 x 128, as in the official file
                h, v = w.shape; x = w.float(); q = torch.empty(h, v, dtype=torch.float8_e4m3fn); scale = torch.empty((h + 127) // 128, (v + 127) // 128)
                for i in range(0, h, 128):
                    for j in range(0, v, 128):
                        y = x[i:i + 128, j:j + 128]; t = y.abs().max() / 448.0; scale[i // 128, j // 128] = t; q[i:i + 128, j:j + 128] = (y / t).to(torch.float8_e4m3fn)
                out[k] = q; out[k.replace(".weight", ".weight_scale_inv")] = scale; n += 1
            else: out[k] = w
    save_file(out, f"{f}/model.safetensors", metadata={"format": "pt"}); print(f"{len(out)} tensors, {n} of them FP8 experts"); print("\n".join(sorted(k for k in out if ".experts." not in k or ".experts.0." in k)[:70]))

def run(a):
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.path, dtype="bfloat16", language_model_only=True, skip_tokenizer_init=True, enable_prefix_caching=False, max_model_len=1024, max_num_seqs=8, max_num_batched_tokens=2048,
              max_logprobs=VOCAB, seed=0, **json.loads(a.engine))
    r = __import__("random").Random(1); prompts = [{"prompt_token_ids": [r.randrange(2, VOCAB) for _ in range(n)]} for n in (20, 300, 1000, 1000)]
    res = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, detokenize=False, logprobs=VOCAB), use_tqdm=False)
    rows = []
    for o in res:
        lp = o.outputs[0].logprobs[0]; x = torch.full((VOCAB,), float("nan")); x[list(lp)] = torch.tensor([v.logprob for v in lp.values()]); rows.append(x)
    torch.save({"logits": torch.stack(rows), "tokens": [list(o.outputs[0].token_ids) for o in res]}, a.out); print("RESULT", [list(o.outputs[0].token_ids) for o in res])

def compare(files):
    base = torch.load(files[0]); center = lambda x: x - x.mean(1, keepdim=True); b = center(base["logits"])
    for f in files[1:]:
        d = torch.load(f); x = center(d["logits"]); print(f"{os.path.basename(f):28s} difference from the first file, per prompt: " + "  ".join(f"{e:.1%}" for e in ((x - b).norm(dim=1) / b.norm(dim=1)).tolist()), " same tokens:", [p == q for p, q in zip(d["tokens"], base["tokens"])])

if __name__ == "__main__":
    if sys.argv[1] == "compare": compare(sys.argv[2:]); raise SystemExit
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("path"); ap.add_argument("out", nargs="?"); ap.add_argument("--layers", type=int, default=2); ap.add_argument("--experts", type=int, default=64); ap.add_argument("--engine", default="{}")
    a = ap.parse_args(); {"make": make, "run": run}[a.what](a)
