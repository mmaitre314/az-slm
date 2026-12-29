#!/usr/bin/env python3
"""Profile vLLM's real Qwen4 CPU path with the real layer widths but only a few layers and dummy weights.

Every width is that of Qwen/Qwen4-35B-A3B-FP8 (hidden 2048, 256 experts of 512, top 8, 4 streams of rank 256, 32 x 128 x 128 state);
only the number of layers, the vocabulary and the n-gram table are smaller. Random weights route tokens almost evenly.
  tiny_qwen4.py OUT_DIR [--layers 2] [--prefill 4096] [--decode 64] [--engine JSON]
"""
import argparse, glob, json, os, shutil, statistics, sys, time

def config(path, layers, quant, experts=256):
    from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig
    kinds = {1: ["linear_attention"], 2: ["linear_attention", "indexed_attention"]}.get(layers) or (["linear_attention"] * 3 + ["indexed_attention"]) * (layers // 4)
    t = Qwen4ExpTextConfig(vocab_size=32000, hidden_size=2048, num_hidden_layers=layers, layer_types=kinds, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
        output_gate_type="silu", linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128, num_experts=experts, num_experts_per_tok=8,
        eos_token_id=1, moe_intermediate_size=512, shared_expert_intermediate_size=512, hc_count=4, hc_lowrank=256, ple_layer_ids=[2] if layers > 2 else [1], ple_embed_dim=2048,
        ngram_vocab_size_base=10007, make_ngram_vocab_size_divisible_by=512, split_ngram_parts=4, heads_per_ngram=8, ngram_size=3, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
        indexer_budget=2048, indexer_compress_ratio=4, rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "mrope_interleaved": True},
        mtp_num_hidden_layers=0, mtp={"hybrid": True}, max_position_embeddings=4096, mamba_ssm_dtype="float32")
    c = Qwen4ExpConfig(architectures=["Qwen4MoeForConditionalGeneration"], text_config=t.to_dict())
    c.save_pretrained(path)
    if quant:
        f = os.path.join(path, "config.json"); d = json.load(open(f))
        skip = ["lm_head", "model.language_model.embed_tokens"] + [f"model.language_model.layers.{i}.{m}" for i in range(layers) for m in (
            "mlp.gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "mlp.shared_expert_gate", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
            "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn.in_proj_ba", "linear_attn.in_proj_qkvz", "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "self_attn.indexer.q_proj", "self_attn.indexer.k_proj", "ple.key_proj", "ple.value_proj", "ple.ple_embedding.ngram_embedding")]
        d["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_per_tensor": False, "act_per_tensor": False, "weight_block_size": [128, 128], "modules_to_not_convert": skip}
        json.dump(d, open(f, "w"))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--layers", type=int, default=2); ap.add_argument("--prefill", default="4096"); ap.add_argument("--decode", default="64")
    ap.add_argument("--engine", default="{}"); ap.add_argument("--bf16", action="store_true"); ap.add_argument("--kv", type=float, default=1.0); ap.add_argument("--profile", action="store_true"); ap.add_argument("--budget", type=int, default=0); ap.add_argument("--experts", type=int, default=256); ap.add_argument("--len", type=int, default=1024)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    os.makedirs(a.out, exist_ok=True); m = os.path.join(a.out, "model"); config(m, a.layers, not a.bf16, a.experts)
    pre = [int(x) for x in a.prefill.split(",") if x]; dec = [int(x) for x in a.decode.split(",") if x]
    budget = a.budget or max(pre + [512])
    llm = LLM(model=m, load_format="dummy", dtype="bfloat16", language_model_only=True, skip_tokenizer_init=True, enable_prefix_caching=False, max_model_len=a.len, max_num_seqs=max(dec + [budget // 512, 4]) + 1,
              max_num_batched_tokens=budget, kv_cache_memory_bytes=int(a.kv * 2**30), seed=0, disable_log_stats=True,
              profiler_config={"profiler": "torch", "torch_profiler_dir": os.path.join(a.out, "prof"), "torch_profiler_with_stack": False}, **json.loads(a.engine))
    e = llm.llm_engine; rnd = __import__("random").Random(1); n_req = 0
    def add(length, max_tokens):
        nonlocal n_req; n_req += 1
        e.add_request(f"r{n_req}", {"prompt_token_ids": [rnd.randrange(2, 32000) for _ in range(length)]}, SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True, detokenize=False)); return f"r{n_req}"
    def step():
        o = e.step(); return time.perf_counter(), {x.request_id for x in o if x.outputs[0].token_ids}
    def drain():
        while e.has_unfinished_requests(): step()
    def prefill(tokens):
        if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0":  # everything in one process: a step starts when we ask for it
            ids = {add(512, 1) for _ in range(tokens // 512)}; t0 = time.perf_counter(); got = set(); k = 0
            while ids - got: now, new = step(); got |= new & ids; k += bool(new)
            drain(); return now - t0, k
        first = add(512, 1); time.sleep(0.05); ids = {add(512, 1) for _ in range(tokens // 512)}; start = None; got = set(); arrivals = []
        while ids - got:
            now, new = step()
            if first in new: start = now
            if new & ids: got |= new & ids; arrivals.append(now)
        drain(); return arrivals[-1] - start, len(arrivals)
    def profile(name, f):
        llm.start_profile(name); f(); llm.stop_profile()
    prefill(min(pre + [512]))
    for t in pre:
        r = [prefill(t) for _ in range(3)]
        print("RESULT " + json.dumps({"kind": "prefill", "tokens": t, "steps": r[0][1], "s": [round(x[0], 3) for x in r], "tok_s": round(t / min(x[0] for x in r), 1)}), flush=True)
        if a.profile: profile(f"prefill-{t}", lambda: prefill(t))
    for n in dec:
        ids = {add(32, 60) for _ in range(n)}; begun = set()
        while begun != ids: begun |= step()[1] & ids
        ts = [step()[0] for _ in range(20)]; d = [b - a_ for a_, b in zip(ts, ts[1:])]
        print("RESULT " + json.dumps({"kind": "decode", "requests": n, "ms": round(statistics.median(d) * 1e3, 2)}), flush=True)
        if a.profile: profile(f"decode-{n}", lambda: [step() for _ in range(5)])
        e.abort_request(list(ids)); drain()

if __name__ == "__main__":
    main()
