# Triage of untrusted security advisories

Sorts a pile of vulnerability reports for [picklescan](https://github.com/mmaitre314/picklescan) without letting an AI
assistant that has tools read them. Anyone can write such a report, so its text may try to give orders to whoever
reads it. Here it is read by Qwen4 on an Azure VM, in a container without network or tools. Assistants get a table
that contains no sentence from any report.

Tested on published advisories and made-up attacks: see [E34](../experiments/E34-advisory-triage/README.md).

## Steps

| step | done by | what it does |
|---|---|---|
| 1. clean | code (`clean.py`) | takes out what GitHub doesn't show (comments, invisible characters, white text, ...) and chat control tokens; flags them and wording aimed at an AI |
| 2. shield | [Prompt Shields](https://learn.microsoft.com/azure/ai-services/content-safety/concepts/jailbreak-detection) | flags attacks on a model |
| 3. read | Qwen4 (`prompts.py`) | fills in a fixed form: kind of claim, functions named, three risk questions, a short summary |
| 4. check | code (`check.py`) | does picklescan report these functions already? Where is their source code? |
| 5. judge | Qwen4 | from the source code alone: what could an attacker do with this function? |
| 6. sort | code (`report.py`) | puts each report in one bucket |

Nothing named in a report is imported, installed or run. Source code comes from CPython's repository and from
published PyPI packages, read as text.

## Buckets

| bucket | meaning | who acts |
|---|---|---|
| `flagged` | something is suspicious about the text or what it asks for | the maintainer, first |
| `confirmed_gap` | the function exists, picklescan doesn't report it as dangerous, and its source code shows that it is | an assistant can add these to the blocklist in one batch |
| `already_caught` | picklescan reports every function named here | the maintainer closes them after a glance |
| `duplicate` | an earlier report has the same gap | the maintainer closes them |
| `doubtful` | the function doesn't exist or looks harmless | the maintainer confirms |
| `needs_a_look` | not about a missing function, or undecided | the maintainer, one at a time |

## What comes out

* `report.html` and `report.csv`: for the maintainer, with titles, Qwen's summaries and reasons. Stored in a private
  container. They contain words from the reports, so **don't give them to an AI assistant**.
* `clean.json`: for assistants. Fixed words, advisory IDs, and names of functions that exist in Python or a well-known
  package (others are only counted). A flagged report appears only as its ID. An attack that nobody noticed can at most
  put a report in the wrong bucket.

## Run it

Once: `python3 scripts/deploy.py deploy infra/triage.bicep --name triage` (private storage, Prompt Shields on the free
tier, an identity for the VM).

1. The maintainer hands over the reports, on their own computer and with their own accounts (`gh auth login`, `az login`):

   ```bash
   python3 triage/export.py upload OWNER/REPO RESOURCE_GROUP
   ```

2. Create the VM and run the batch:

   ```bash
   python3 scripts/deploy.py deploy infra/main.bicep --name tri1 -p vmName=tri1 -p priority=Regular \
     -p vmSize=Standard_E16ds_v6 -p buildLlamaCpp=false -p extraIdentityName=id-triage
   python3 scripts/triage.py tri1 setup    # image and weights
   python3 scripts/triage.py tri1 real     # prints counts only
   python3 scripts/triage.py tri1 log real
   python3 scripts/triage.py tri1 table ~/clean.json   # outside this public repository
   python3 scripts/deploy.py teardown --run tri1
   ```

3. The maintainer fetches the report, and later deletes the files from the container:

   ```bash
   python3 triage/export.py report RESOURCE_GROUP
   ```

`python3 scripts/triage.py tri1 test` runs the test set instead. Answers are remembered on the VM by content, so a second
run only asks the model what is new. `python3 triage/test_triage.py` runs the unit tests (no model or network needed).

## Without Azure: on a laptop

[`laptop/`](laptop/README.md) does the same on a Windows computer with an Intel graphics chip and 32 GB of memory: the same form, checks and
buckets, and the reports never leave the computer. It uses a more compressed Qwen4, which sorted the test reports as well as the one on Azure
([E42](../experiments/E42-laptop-triage/README.md)). It has no Prompt Shields. With Podman it can also run in
[containers without network](laptop/README.md#in-containers-for-more-isolation), on the processor instead of the graphics chip.

## Limits

* The buckets are proposals. Nothing is closed, published or changed by this code.
* Two runs on the same reports differ a little. Five runs on 97 test reports misplaced 5 to 11 of them, each time by showing
  the maintainer a report that could have been sorted. A larger model file or more thinking doesn't change that
  ([E35](../experiments/E35-qwen4-bf16-high/README.md)).
* A new trick may go unflagged. That is why the table for assistants has no free text, not because the filters are
  complete.
* A report without a flag can still ask you to run something. One planted request of that kind, politely worded, went unflagged in two of
  five runs. Try a proof of concept only on a machine that you can throw away.
* `confirmed_gap` means "worth blocking", not "the proof of concept works": nothing is executed.
* This repository is public: don't commit the export, the results or the clean table of unpublished reports.
