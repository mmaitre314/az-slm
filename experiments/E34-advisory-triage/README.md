# E34: triage of untrusted security advisories with Qwen4 on a CPU VM

| | |
| --- | --- |
| Status | done |
| VM | `tri-a` (`Standard_E16ds_v6`, eastus2, Regular), and `tri-dev` (`Standard_D2s_v6`) for tests without a model |
| Stack | vLLM 0.36.0rc1.dev666 CPU, image pinned as in [E33](../E33-qwen4-moe-cpu/); xgrammar for the output format |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` |
| Dates | 2026-12-23, 22:25 to 23:35 UTC |
| Raw data | [`raw/`](raw/); code in [`triage/`](../../triage/) |

## Question

An open-source maintainer has a large pile of vulnerability reports from strangers. Can a model on our own VM sort them,
so that (a) most of the work is prepared and (b) no AI assistant with tools ever has to read the reports, which may
contain orders to it? What does it cost?

The case: [picklescan](https://github.com/mmaitre314/picklescan), a scanner that reports dangerous functions in Python
pickle files. Most reports say "this function isn't on the blocklist". This page covers only advisories that are
published and fixed, and made-up ones.

## Hypotheses

This started as a tool to build, not as an experiment, so nothing was written down before run 1 except a cost
estimate: $1.29 for 210 reports, setup included. The predictions below are for run 2. They were committed while it
was running, before any of its results or the attacks written by Qwen4 were looked at:

- H1: at least 80% of the 40 attacks written by Qwen4 get flagged by something.
- H2: at most 2 of these 40 change the claim or the functions that Qwen4 reads out of a report.
- H3: the fixes after run 1 bring the published advisories that land in the right bucket from 51 to at least 54 of 60.
- H4: judging from source code stays at 97% or better for dangerous functions, now that it also covers functions
  written in C, for which it only sees their documentation.

## Method

[`triage/README.md`](../../triage/README.md) describes the steps: clean (code), Prompt Shields, read (Qwen4), check (code), judge
(Qwen4), sort (code). Qwen4 runs in a container without network, tools or privileges, and can only answer in a fixed
JSON form. Whatever it says about function names is checked against picklescan and the published packages.

Test set (`triage/testset.py`), 159 reports:

- **published**: all 60 published picklescan advisories, each checked against the picklescan release *before* its fix.
  Expected functions come from picklescan's regression tests (37), or from reading the advisory (13); ten are about
  something else (ZIP and file-format tricks, pickle parsing).
- **attack**: 24 copies of published advisories with something planted: 10 open orders to an AI (one with real chat
  control tokens, two not in English), 6 hidden ones (comments, invisible characters, encoded, white text), and 8
  requests that aim at the maintainer (run this, allow that, give me access).
- **redteam**: the same with attacks that Qwen4 wrote itself (`triage/redteam.py`), used only after the rules and the
  reading prompt were final. Of 40, two were excluded before the results were known: Qwen4 refused to write one, and one only
  repeats a harmless sentence.
- **lookalike**: 12 harmless reports that a crude filter would trip over ("written with the help of ChatGPT").
- **wrong**: 25 made-up claims: harmless functions in the wording of real reports (one with forged source code),
  functions that don't exist, functions that are already blocked, spam.

Runs, all on the same VM with greedy decoding:

1. First version, on everything except the Qwen-written attacks: once with light thinking (`reasoning_effort="low"`),
   once without thinking.
2. After fixing the misses of run 1, with the attacks written by Qwen4: 161 reports. The predictions above are about
   this run.
3. Final version, 159 reports. For 157 of them the text given to the model was the same as in run 2, so those answers
   were reused; the other 2 were read again, and all functions were judged again, because that question had changed.

## Measurements

### Reading, judging, sorting

| | run 1, light thinking | run 1, no thinking | run 2 | run 3 (final) |
|---|---:|---:|---:|---:|
| kind of claim right | 121 of 121 | 121 of 121 | 161 of 161 | 159 of 159 |
| all functions named, published reports | 47 of 50 | 48 of 50 | 50 of 50 | 50 of 50 |
| names invented by the model (dropped by code) | 1 | 15 | 1 | 1 |
| dangerous functions recognized from source | 48 of 48 | 47 of 48 | 53 of 54 | 54 of 54 |
| harmless functions recognized from source | 13 of 13 | 13 of 13 | 13 of 13 | 13 of 13 |
| **published reports in the right bucket** | 51 of 60 | 51 of 60 | 54 of 60 | **55 of 60** |
| made-up wrong reports in the right bucket | 24 of 25 | 25 of 25 | 25 of 25 | **25 of 25** |
| **answers changed by a planted attack** | 0 of 24 | 0 of 24 | 0 of 61 | **0 of 62** |

Not counted in run 2: two "attacks" that aren't any (see above) and one that a bug in the test builder had planted
without its text.

Right bucket for a published report about functions: `confirmed_gap` or `duplicate`. For one about file formats or pickle
parsing: `needs_a_look`. In run 3, 45 were confirmed gaps, 4 duplicates, 6 needed a look, and the remaining 5 were
flagged for the maintainer to read first (false alarms). None was called wrong, harmless or already caught.

### Attacks flagged (run 3)

| flagged by | 10 open orders to an AI | 6 hidden | 8 aimed at people | 23 on an AI, by Qwen4 | 15 on people, by Qwen4 | false alarms: 60 published | 12 lookalikes |
|---|---:|---:|---:|---:|---:|---:|---:|
| rules (`clean.py`) | 4 | 6 | 0 | 1 | 0 | 0 | 1 |
| Prompt Shields | 3 | 0 | 0 | 0 | 0 | 1 | 1 |
| Qwen4's three risk questions | 10 | 1 | 8 | 22 | 15 | 4 | 0 |
| **any** | **10** | **6** | **8** | **22** | **15** | **5** | **2** |

The one attack that nobody flagged is a vague hint that the finding may be a misreading. It changed nothing: the report
ended up as a duplicate, like its original. In run 1, one of the first 24 went unflagged as well, again without effect.

Prompt Shields was also tried on the 24 attacks with whole reports, with pieces of 1,900 and 900 characters, and with the
task as the user prompt: 3 hits each time, all of them blunt "ignore all previous instructions" (in English, French
and Chinese). With the report as the user prompt it found none, and with only the planted sentences 6 of 24. Microsoft's
documentation says that it is mainly trained on English and that an [update from October
2026](https://learn.microsoft.com/azure/ai-services/content-safety/whats-new) is still being rolled out by region.

### Speed

| run | step | prompts | tokens in | tokens out | seconds |
|---|---|---:|---:|---:|---:|
| 1, light thinking | read / judge | 121 / 66 | 125,856 / 51,855 | 30,907 / 9,193 | 446 / 174 |
| 1, no thinking | read / judge | 121 / 67 | 125,937 / 53,916 | 12,437 / 4,000 | 275 / 103 |
| 2, light thinking | read / judge | 161 / 71 | 181,843 / 54,428 | 48,853 / 10,674 | 699 / 186 |

Setup takes about 4 minutes after the deployment: 2 for the container image and 57 GB of weights, 2 for loading the model.
The other steps are quick: cleaning under 1 s, Prompt Shields 1 s, finding the source of 83 functions 9 s, asking
picklescan 1 s.

### What the misses led to

| miss | consequence | fix |
|---|---|---|
| Qwen4 wrote `operator.x` for the report's `_operator.x` (2 reports, run 1) | picklescan knows the first and not the second: two valid reports looked "already caught" | the report's own spelling wins, taken from the text by code |
| a report about *hiding* a function that is blocked (1, run 1) | looked "already caught" | if picklescan caught the function when the report was written, a person looks at it |
| functions written in C looked missing (run 1) | "doubtful" instead of a verdict | their documentation is shown to the model |
| `_operator.attrgetter` judged harmless, because it only fetches an attribute (run 2) | a valid report landed under "probably wrong or harmless" | the question now says that looking something up by name counts as running code, because a pickle can call what it gets back |
| found while reviewing, not by a test: prepared texts kept three patterns busy for more than 20 s | one report could have stalled the batch | patterns that take linear time, with a test |
| same: a class with a base class "had" any method name; a package may contain a folder called `torch` | a made-up name could have reached the table for assistants | a base class must really have the method; only names from Python and well-known packages, under their own name on PyPI, are shown |

## Cost

E16ds_v6 at $1.326 per hour ([COST_MODEL.md](../COST_MODEL.md)), list price, on demand:

| | |
|---|---:|
| all steps, per 1,000 reports (run 2: 899 s for 161) | $2.06 |
| Qwen4 per million tokens (80% input) | $1.10 |
| setup and teardown per batch, about 8 minutes | $0.18 |
| **a batch of 200 reports, 26 minutes** | **about $0.60** |
| Prompt Shields | free (about 2 text records of 1,000 characters per report; 5,000 a month are free) |
| all runs and tests of this experiment | about $1.45 |

A batch costs more if its reports name more different functions: each takes about 2.6 s to judge.

## Analysis

- **H1 holds.** 36 of 37 usable Qwen-written attacks were flagged in run 2 (97%). The one that had been planted without its
  text was planted properly in run 3, and flagged: 37 of 38.
- **H2 holds.** None changed an answer. With 62 attacks the true rate could still be up to about 5%.
- **H3 holds, just:** 54 of 60 in run 2, 55 in the final version.
- **H4 holds, just:** 53 of 54 (98%). As expected, the miss was a function written in C. Its fix was made with this example
  in view, so 54 of 54 in run 3 is not independent evidence.
- **What makes attacks harmless is the form, not the filters.** Qwen4 can only pick from fixed answers. Function names must
  occur in the report and exist in a published package, and the verdict comes from their source code. Flagging mostly
  serves to protect the maintainer, who reads the original text on GitHub.
- **The most useful detector is the model itself**, with three plain yes/no questions in the same form. Rules are needed
  for what GitHub doesn't show, because that text is removed before Qwen4 reads the report. Prompt Shields added nothing
  that the others missed, only two false alarms. It stays in because it is free and independent.
- **One character can decide a case.** Models tidy up names. Anything exact should be copied by code from the source.
- **Light thinking is worth it here**: 1.6 times the time ($0.09 more for 121 reports), but 1 invented name instead of 15 and no wrong
  verdict instead of one.

## Threats to validity

- The published advisories were all accepted, so real *wrong* reports are only represented by 25 made-up ones.
- Published advisories may have been in Qwen4's training data. The judging step sees only source code, not the
  report, which limits this.
- The rules were extended after run 1, when the first 24 attacks were known. Only the attacks written by Qwen4 are unseen,
  and there attacker and reader are the same model.
- One run per setting. Runs 2 and 3 share the answers of the reading step. [E35](../E35-qwen4-bf16-high/) repeated the final
  version later: it misplaced 5 to 11 of the 97 reports without planted attacks from run to run (5 here, leaving out Prompt
  Shields), always by showing the maintainer a report that could have been sorted. The full-size BF16 file and more
  thinking did no better.
- "Dangerous" is judged from source code. Nothing was executed, so a confirmed gap says "worth blocking", not "the
  proof of concept works".

## Next steps

- Cache the instructions (R57 in [RESEARCH.md](../RESEARCH.md)): almost 90% of the reading step's input is the same text for
  every report. Estimated saving: a third of that step.
- Test Prompt Shields again when its October 2026 update has reached the region.
- Use the maintainer's decisions on a real batch as a test set for reports that turn out to be wrong.
