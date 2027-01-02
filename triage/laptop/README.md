# Triage on a Windows laptop

Sorts vulnerability reports like the [triage on Azure](../README.md), but on your own computer. It costs nothing, and the reports never
leave the laptop; only the names of packages are looked up on PyPI. Everything is Python's standard library, so there is nothing to
`pip install`.

Made for a Core Ultra 7 165H with Arc graphics and 32 GB of memory. The model is Qwen4-35B-A3B as on Azure, in a smaller file (3 bits per weight
instead of 8), run by [llama.cpp](https://github.com/ggml-org/llama.cpp) on the graphics chip. On 159 known reports the smaller file did as well
as the one on Azure: 4 of 97 reports misplaced (Azure: 5 to 11), and none of 62 planted attacks changed an answer
([E42](../../experiments/E42-laptop-triage/README.md)).

## What you need

| | |
|---|---|
| Python 3.11 or newer | `winget install Python.Python.3.13` |
| Git | `winget install Git.Git` |
| GitHub's command line | `winget install GitHub.cli`, then `gh auth login` with the account that maintains picklescan |
| Microsoft's Visual C++ runtime, most computers have it | `winget install Microsoft.VCRedist.2015+.x64` |
| a current graphics driver | [Intel Driver & Support Assistant](https://www.intel.com/content/www/us/en/support/detect.html) |
| 37 GB of free disk space | 27 GB for the model |

## Use it

Plug the laptop in and close what you don't need. Then, in a new PowerShell window (if it doesn't know `python`, write `py`):

```powershell
git clone https://github.com/mmaitre314/az-slm
cd az-slm\triage\laptop
python laptop.py setup     # once: downloads llama.cpp and the model, tries them on 8 known reports, measures the speed
python laptop.py test      # recommended once: 159 known reports, with an evaluation; takes as long as 150 of yours
python laptop.py export    # fetches your reports with your own GitHub login
python laptop.py run       # sorts the ones in triage and draft
```

`run` ends with the path of `report.html`, for you, in a browser. Ctrl+C stops a step, and the same command goes on from there. When new reports
arrive, `export` and `run` again: only the new ones take time.

```powershell
python laptop.py table C:\Users\me\clean.json   # the table that an AI assistant may read
python laptop.py delete                          # when you're done: deletes the reports and all results, but not the model
```

`test` shows whether your graphics chip computes correctly. In E42, without one, 93 of the 97 reports without an attack came out "as expected": 57 of 60
published ones, 11 of 12 lookalikes and all 25 made-up ones. Down to 86 is normal, because answers vary a little. No attack should change what the model read.

Everything is kept in the folder `picklescan-triage` in your home folder. **Don't let an AI assistant work in that folder**, and don't
show it `report.html` or `report.csv`: they contain words from the reports. What `setup`, `test` and `run` print is safe to show: it has no
words from unpublished reports.

## What is weaker than on Azure

* **No sealed container.** On Azure the model runs without network or tools. Here llama-server is an ordinary program under your account. It
  has no tools, listens on this computer only, wants a random key and is told not to go online, but nothing enforces that from outside.
  As on Azure, the model can only fill in a fixed form, and nothing that a report names is run or imported.
* **No Prompt Shields.** In E34 it found no attack that the other checks had missed.

The more compressed model isn't on this list: in E42 it did as well as the one on Azure.

## If something goes wrong

| what you see | what helps |
|---|---|
| `Graphics: none that llama.cpp can use` | update the Intel driver, then run `setup` again. Without the graphics chip it works, but slowly |
| not enough memory | close browsers and other large programs, or use `--at-once 4` |
| many wrong answers in `setup` | a driver problem. Update it, or use `setup --cpu` |
| Windows blocks llama-server | it has no signature, and some companies block such programs. Use a private computer |
| it takes too long | `--effort off` skips the thinking: about half the time, and more mistakes |

## How it was tested

On GitHub's Windows machines (`.github/workflows/triage-windows.yml`): the unit tests with Python 3.11 to 3.15, and `setup`, `run`, `table` and
`delete` with the real llama.cpp, a tiny model and published or made-up reports. Those machines have no graphics chip, so **the Arc graphics is
first tested by your `setup`**. `export` was tested with made-up data only, because it needs your login.

## Why llama.cpp and not vLLM

vLLM is the better choice on the Azure VMs, where it answers hundreds of requests at once. It doesn't run on Windows, its support for Intel
graphics is made for data-center and Arc cards, and a laptop doesn't have the memory for hundreds of requests anyway. llama.cpp has a
ready-made Windows program for any graphics chip and can read very small model files.
