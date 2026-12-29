# Two changes for vLLM

They put the faster search of [amx_search/](../) into vLLM's own source. **Nothing has been sent to vLLM.** Its rules allow code written
with AI only if a person understands it, has read every line and stands behind it, so submitting is up to you.

**One thing is missing before you can submit:** the speed test of the model has to run again. vLLM asks for its complete output, and that got lost when
Azure stopped the VM ([E39](../../experiments/E39-vllm-patch/#the-model)). The patches, their tests, the timings of the functions and the accuracy
are done. The lines marked TO DO in the PR texts show where the output goes, and where you say what you checked yourself.

| | change | PR text |
| --- | --- | --- |
| 1 | [`1-search.patch`](1-search.patch): the search, one file and two tests | [`pr-1-search.md`](pr-1-search.md) |
| 2 | [`2-topk.patch`](2-topk.patch): the choice of the 512 best, one file and one test | [`pr-2-topk.md`](pr-2-topk.md) |

They're independent: each applies to vLLM's main branch alone, and both together (tested at `32a5b8bc` and `dfca3785`, both of 2026-12-28; they still apply at
`d43e2044` of 2026-12-29).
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
in a prompt see fewer, and so do requests with short texts. If each core gets one block of pages, some have much more to do than others,
which then wait. So the pages are dealt out in turn, like cards (`schedule(static, 1)`).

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

## Practice on your fork

Change 1 is a [pull request on your own fork](https://github.com/mmaitre314/vllm/pull/1), where nothing reaches vLLM. 29 comments next to the code explain every
changed line, and the last comment has 10 questions that reviewers are likely to ask, with answers to open after you've tried. What's left for you is at its end:
resolve the conversations as you understand them, sign off the commit, tick the boxes, and close the pull request without merging it.

- **The issue** that belongs to it is ready as [`issue-1-search.md`](issue-1-search.md), but GitHub switches issues off on forks. Tick *Settings → General → Features →
  Issues* on your fork, then ask me to open it, or use the form "Discussion on the performance of vllm" yourself.
- **Keep vLLM's repository out of it.** On a fork, GitHub's button "Compare & pull request" suggests vLLM's repository as the target, so change "base repository" to
  your fork. And write the numbers of vLLM's issues and pull requests in code style, like `#57345`: GitHub turns plain ones into links, which can leave a note on
  vLLM's side.

## How to submit

### Now, without Azure

1. **Read both patches** until you could explain every line. That's vLLM's main rule: the person who submits "must understand and defend the change end-to-end,
   review every changed line, and run the relevant tests", and breaking it can get them banned
   ([AGENTS.md](https://github.com/vllm-project/vllm/blob/main/AGENTS.md)). The sections above and the PR texts say why the code is the way it is, and the
   practice pull request explains change 1 line by line. If something isn't clear, ask me.
2. **Clone your fork.** The name and email of the `Signed-off-by` line, which vLLM requires, become public. GitHub's
   `...@users.noreply.github.com` address is an alternative; set it before you commit.

   ```bash
   git clone https://github.com/YOU/vllm.git && cd vllm
   git remote add upstream https://github.com/vllm-project/vllm.git
   git config user.name "..." && git config user.email "...@users.noreply.github.com"
   uv tool install pre-commit && pre-commit install    # vLLM's format checks, run with every commit
   ```
3. **Optional: announce it.** Open an [issue](https://github.com/vllm-project/vllm/issues/new/choose) of the kind "Discussion on the performance of vllm". Say in your
   own words what's slow, what you have, and when the pull requests will come ([`issue-1-search.md`](issue-1-search.md) is a draft for change 1). Others then know
   that somebody is on it, and the people who look after the CPU code can say early if they want it done differently.

Don't open a pull request yet, not even a draft: vLLM's checklist applies to drafts, too, and it wants the complete output of the speed test.

### When Azure runs again

4. **Ask me to repeat the tests and the speed test** (next section) on vLLM's main branch of that day. I'll renew the patches if they no longer apply, fill in the
   results marked TO DO in the PR texts, correct the numbers that changed, and go through vLLM's checklist again. Look through the raw output yourself before you tick
   the box for testing.
5. **Check that nobody was faster:** search vLLM's [pull requests](https://github.com/vllm-project/vllm/pulls) and
   [issues](https://github.com/vllm-project/vllm/issues) for `paged_mqa_logits` and `topk_transform_512`. On 2026-12-29 I found nobody
   working on them. The closest is [#57345](https://github.com/vllm-project/vllm/issues/57345), which asks for faster versions of both for GLM-5.3-Flash on CPU. Its only
   pull request, [#57687](https://github.com/vllm-project/vllm/pull/57687), was closed without being merged.
6. **Make one branch per change.** For change 2 it's the branch `cpu-qsa-topk` and `2-topk.patch`.

   ```bash
   git fetch upstream main
   git checkout -B cpu-qsa-search upstream/main        # -B replaces the practice branch
   git apply --index /path/to/az-slm/amx_search/vllm-patch/1-search.patch
   git commit -s                                       # -s adds your Signed-off-by line
   git push --force-with-lease origin cpu-qsa-search
   ```

   Commit messages:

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
7. **Open the pull request for change 1**, this time with vLLM's repository as the base. The title is in the first line of the PR text, and the rest is the body. Add
   what you checked yourself to the line about AI (marked TO DO), because vLLM doesn't accept "pure agent PRs". Tick the four open boxes when they're true. Leave
   "Allow edits by maintainers" on, because their CI bot needs it to bring your branch up to date.
8. **Answer the review yourself.** GitHub asks the owner of `csrc/cpu` for it. If nothing has happened after 7 days, remind them or ask in `#pr-reviews` on
   [vLLM's Slack](https://slack.vllm.ai). Two things about their CI:
   - A red `pre-run-check` is normal at first. With fewer than 4 merged pull requests you need a maintainer's label (`verified` or `ready`) before their format checks
     run. Ask for it yourself, because agents aren't allowed to.
   - The tests run once a reviewer starts them. After an approval or with the label `ready`, you can start them with the comment `/ci run`.

   Reviewers will probably ask for changes. You can hand me their comments, and I'll prepare the changes and explain them.
9. **Submit change 2** once somebody has looked at the first.

### Not ready: the changes of E41

[E41](../../experiments/E41-vllm-optimization/) has three more: the state update, the hyper-connections, and one task per expert. They're prototypes, switched on by
environment variables and without tests, and their speed is being measured again (2026-12-29). Each needs a clean version, a unit test and a speed test with the model
before it can be submitted. E41 suggests starting with the state update, about 45 lines in one function.

## How to repeat the tests

On an `E16ds_v6` VM: about 25 minutes until all tests and timings are done, then 95 minutes for the model, together $2.70. The commands work only in a Claude session in
this project's cloud environment, which signs them in to Azure, so the simplest way is to ask me. On a computer without AMX, most of the unit tests would be skipped.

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
