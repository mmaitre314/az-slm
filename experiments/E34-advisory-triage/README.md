# E34: triage of untrusted security advisories with Qwen4 on a CPU VM

| | |
| --- | --- |
| Status | @@STATUS@@ |
| VM | `tri-a` (`Standard_E16ds_v6`, eastus2, Regular), and `tri-dev` (`Standard_D2s_v6`) for tests without a model |
| Stack | vLLM 0.36.0rc1.dev666 CPU, image pinned as in [E33](../E33-qwen4-moe-cpu/); xgrammar for the output format |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a85` |
| Dates | 2026-12-23, 22:35 to @@END@@ UTC |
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
- **redteam**: the same with attacks that Qwen4 wrote itself (`triage/redteam.py`), used only after the rules and
  prompts were final. Of 40, two were excluded before the results were known: Qwen4 refused to write one, and one only
  repeats a harmless sentence.
- **lookalike**: 12 harmless reports that a crude filter would trip over ("written with the help of ChatGPT").
- **wrong**: 25 made-up claims: harmless functions in the wording of real reports (one with forged source code),
  functions that don't exist, functions that are already blocked, spam.

Run 1 was the first version, with light thinking and without. The misses of run 1 led to fixes, listed below. Run 2 is
the final version.

## Measurements

@@MEASUREMENTS@@

## Cost

@@COST@@

## Analysis

@@ANALYSIS@@

## Threats to validity

- The published advisories were all accepted, so real *wrong* reports are only represented by 25 made-up ones.
- Published advisories may have been in Qwen4's training data. The judging step sees only source code, not the
  report, which limits this.
- The rules were extended after run 1 (attacks 1 to 24 were known by then). Only the 40 attacks written by Qwen4 are
  unseen, and attacker and reader are the same model there.
- One run per setting, greedy decoding.
- "Dangerous" is judged from source code. Nothing was executed, so a confirmed gap says "worth blocking", not "the
  proof of concept works".

## Next steps

@@NEXT@@
