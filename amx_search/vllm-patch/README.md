# Two changes for vLLM

They put the faster search of [amx_search/](../) into vLLM's own source. **Nothing has been sent to vLLM.** Its rules allow code written
with AI only if a person understands it, has read every line and stands behind it, so submitting is up to you.

**One thing is missing before you can submit:** the speed test of the model has to run again. vLLM asks for its complete output, and that got lost when
Azure stopped the VM ([E39](../../experiments/E39-vllm-patch/#the-model)). The patches, their tests, the timings of the functions and the accuracy
are done. The lines marked TO DO in the PR texts show where the output goes.

| | change | PR text |
| --- | --- | --- |
| 1 | [`1-search.patch`](1-search.patch): the search, one file and two tests | [`pr-1-search.md`](pr-1-search.md) |
| 2 | [`2-topk.patch`](2-topk.patch): the choice of the 512 best, one file and one test | [`pr-2-topk.md`](pr-2-topk.md) |

They're independent: each applies to vLLM's main branch alone (tested at `32a5b8bc` and `dfca3785`, both of 2026-12-28), and both together.
Measurements: [E39](../../experiments/E39-vllm-patch/).

## What it's about

In 10 of its layers, Qwen4 doesn't look at the whole text, but only at the 2,048 tokens that matter most for the current one. To find
them it keeps one key for every 4 tokens of the text, 128 numbers each. For every token that it reads or writes, it

1. compares the keys of the whole text with 4 queries of that token and adds up the 4 results, which gives one score per key (the search);
2. takes the 512 keys with the highest scores, which stand for 2,048 tokens (the choice).

With 1M tokens of text, that's 262,144 keys for every token, in each of these layers.

## Change 1: the search

**Today** vLLM takes one token after the other and goes through all keys each time. While a prompt is read, 16,000 tokens in a row look at
the same keys, so the same keys are fetched from memory 16,000 times. And it calculates with AVX-512, although the CPU has AMX, which does
many more multiplications at once.

**The change** turns the loops around. It takes one page of 160 keys, sorts its numbers the way AMX wants them ("packing"), and compares
it with up to 512 tokens before it goes on to the next page. The multiplication is left to PyTorch's `brgemm`, which uses AMX if the CPU
has it, and AVX-512 otherwise.

How the work is split between the cores matters more than one would think. The number of keys that a token may see differs: tokens early
in a prompt see fewer, and so do requests with short texts. If each core gets one block of pages, the first cores work and the last ones
wait. So the pages are dealt out in turn, like cards (`schedule(static, 1)`).

## Change 2: the choice of the 512 best

**Today** vLLM keeps the 512 best scores so far in a heap, and compares every score with the lowest of them, one at a time.

**The change** compares 16 scores at a time with the 512th best so far, the cutoff, and keeps the ones above it. After a few thousand
scores hardly any are above it, so most groups of 16 are done after one comparison. When 2,048 scores have been kept, it throws away all
but the 512 best, which raises the cutoff. At the end it goes through the scores once more and writes down the positions of those that
reach the final cutoff.

DeepSeek V4 uses the same function with other rules (for equal scores, and for the order of the result). Its version stays as it is, but in
a function of its own.

## What it brings

With both changes, Qwen4-35B-A3B FP8 on 8 cores, one request at a time:

| | today | with both changes | |
| --- | ---: | ---: | ---: |
| time to the first token of the answer, prompt of 16,000 tokens | 31.5 s | 28.2 s | 1.12× |
| 128,000 tokens | 325 s | 238 s | 1.36× |
| 256,000 tokens | 784 s | 489 s | 1.60× |
| 1M tokens, calculated from single steps (within 4% for the prompts above) | 107 min | 40 min | 2.7× |
| each further token | 0.10 s | 0.10 s | the same |
| GSM8K with 50 examples in the prompt, 250 questions | 90.8% | 90.8% | the same |

## Weak spots, so that no reviewer surprises you

- **CPUs without AMX:** reading gets 2.2 to 2.5 times as fast in the search, but writing loses up to 0.5 ms per call (about 1% of a
  step), because packing a page for a single token doesn't pay there. Change 2 gains more than that.
- **DeepSeek V4** gains as well, 24 to 72 times in the search, but only with random numbers in its layout. Nobody ran the model.
- **Scores differ in the last digits**, because the products are added up in another order. The 512 picks were the same in all 603
  tokens that were compared.
- **Only one machine type was measured** (8 cores of a Xeon Platinum 8573C).

## How to submit

1. **Read both patches** until you could explain every line. The sections above and the PR texts say why it is the way it is. If
   something isn't clear, ask me before you ask them.
2. **Check that nobody was faster:** search [vLLM's pull requests](https://github.com/vllm-project/vllm/pulls) for `paged_mqa_logits`
   and `topk_transform_512`. On 2026-12-28 there was nothing.
3. Fork vLLM on GitHub, clone your fork, and for each change:

   ```bash
   git checkout -b cpu-qsa-search upstream/main        # upstream = https://github.com/vllm-project/vllm.git
   git apply --index /path/to/az-slm/amx_search/vllm-patch/1-search.patch
   git commit -s                                       # -s adds your Signed-off-by line, which vLLM requires
   git push origin cpu-qsa-search
   ```

   Name and email of the `Signed-off-by` line become public. GitHub's `...@users.noreply.github.com` address is an alternative. Commit
   messages:

   ```text
   [Perf][CPU] Score each page of sparse-attention index keys once per group of rows

   Pack a page of keys once and multiply it with all consecutive rows that read
   it, instead of loading every key again for each row.

   Co-authored-by: Claude
   ```

   ```text
   [Perf][CPU] Vectorize the choice of the top 512 blocks for Qwen4 sparse attention

   Compare 16 scores at a time with the 512th best so far, instead of one at a
   time with the top of a heap.

   Co-authored-by: Claude
   ```
4. **Run the tests and the speed test again** (next section), if possible on vLLM's current main branch: vLLM wants to know on which commit they
   passed. Replace the lines marked TO DO in the PR text, and the numbers if they changed.
5. Open the pull request with the title from the first line of the PR text and the rest as its body. Tick the four open boxes when
   they're true. Submit change 1 first, and change 2 once somebody has looked at the first.
6. A maintainer has to start vLLM's CI for you. Reviewers will probably ask for changes; you can hand me their comments.

## How to repeat the tests

On an `E16ds_v6` VM: about 25 minutes until all tests and timings are done, then 95 minutes for the model, together $2.70. You can also ask me to do it.

```bash
python3 scripts/deploy.py deploy infra/main.bicep --name vp-b -p vmName=vp-b -p priority=Regular -p location=northcentralus
python3 scripts/deploy.py push vp-b bench
python3 scripts/deploy.py push vp-b amx_search/vllm-patch --dest /mnt/data/patch
python3 scripts/deploy.py run vp-b bench/e39_setup.sh --background setup     # builds vLLM; another commit: -e COMMIT=...
python3 scripts/deploy.py run vp-b bench/e39_check.sh --background check     # tests and timings, log in /mnt/data/results/e39-check.log
python3 scripts/deploy.py run vp-b bench/e39_serve.sh --background serve -e GSM=none     # the model; without GSM=none also GSM8K, 15 minutes more
python3 scripts/deploy.py run vp-b bench/e39_pack.sh
python3 scripts/deploy.py fetch vp-b /mnt/data/e39-serve.tar.xz e39-serve.tar.xz         # e39-base-16000.txt and so on: the complete output
python3 scripts/deploy.py teardown --run vp-b
```

Each `--background` job has to end before the next one starts; `python3 scripts/deploy.py job vp-b setup` shows its state.
