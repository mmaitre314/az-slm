# Triage on a Windows laptop

Sorts vulnerability reports like the [triage on Azure](../README.md), but on your own computer. It costs nothing, and the reports never
leave the laptop; only the names of packages are looked up on PyPI. Everything is Python's standard library, so there is nothing to
`pip install`.

Made for a Core Ultra 7 165H with Arc graphics and 32 GB of memory. The model is Qwen4-35B-A3B as on Azure, in a smaller file (3 bits per weight
instead of 8), run by [llama.cpp](https://github.com/ggml-org/llama.cpp) on the graphics chip. On 159 known reports the smaller file did as well
as the one on Azure: 4 of 97 reports misplaced (Azure: 5 to 11), and none of 62 planted attacks changed an answer
([E42](../../experiments/E42-laptop-triage/README.md)).

There are two ways to run it: directly with `laptop.py`, or [in containers](#in-containers-for-more-isolation) with `container.py`. Containers isolate better, but they
can't use the graphics chip, so they take longer.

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

## In containers, for more isolation

`container.py` has the same commands as `laptop.py`, but does the work in containers of [Podman](https://github.com/containers/podman). No container that reads a report
has network, and none sees your files:

| container | what it does | network | can write to |
|---|---|---|---|
| `triage-reports` | cleans, checks and sorts the reports | none | reports and results, in Podman's own volumes |
| `triage-model` | runs llama-server with the model | none | its log and the socket file through which it is asked |
| `triage-lookup` | fetches packages for the checks, from PyPI and GitHub only. It gets addresses like `https://pypi.org/pypi/NAME/json`, never a report | yes | its socket file |
| `triage-download` | downloads the model, only during `setup` | yes | the model |

All four use one image, which `container.py` builds on your computer from Microsoft's
[Azure Linux 4](https://learn.microsoft.com/en-us/azure/azure-linux/container-images-overview), its Python, and llama.cpp's official program.
Everything in them runs as an ordinary user without any of root's rights, and the programs can't be changed from inside. `setup` checks all this from inside each container and
stops if one of them can do more than it should. Reports go in through a pipe, and only data comes out: `report.html` and the other results are written outside, with everything escaped. `export` runs on
Windows itself, so that no container sees your GitHub login.

The price is time, because the graphics chip isn't used ([why](#why-not-on-the-graphics-chip)): expect one to two and a half hours for 150 reports instead of 30 to 75 minutes.
Nobody has measured this model on your processor yet; `setup` does it.

### Set it up once

Python, Git and GitHub's command line are needed as above, the graphics driver and the Visual C++ runtime aren't.

1. **WSL 2**, the virtual machine in which Windows runs Linux. In a PowerShell window opened as administrator: `wsl --install --no-distribution`, then restart Windows. If you
   have it already: `wsl --update`.
2. **More memory for WSL.** By default, WSL gets [half of the computer's memory](https://learn.microsoft.com/en-us/windows/wsl/wsl-config), 16 of 32 GB. In a test that was just
   enough for the model, with nothing to spare. `notepad $HOME\.wslconfig` opens the file for it. Put in these lines, then run `wsl --shutdown`, which stops everything in WSL:
   ```ini
   [wsl2]
   memory=20GB
   ```
3. **Podman.** Install `podman-installer-windows-amd64.msi` from [its latest release](https://github.com/containers/podman/releases/latest). Then, in a new PowerShell window:
   ```powershell
   podman machine init      # not needed if you already use Podman
   podman machine start     # also after every restart of Windows
   ```
4. **A trial with a tiny model** (0.5 GB) shows whether everything works together. Its answers are of no use.
   ```powershell
   python container.py setup --model tiny --effort off
   ```
5. **Optional: put Windows out of reach of Podman's virtual machine**, in case a report ever breaks out of its container. This takes away the drives and the permission to start
   Windows programs:
   ```powershell
   podman machine ssh "printf '[automount]\nenabled=false\n[interop]\nenabled=false\nappendWindowsPath=false\n[gpu]\nenabled=false\n' | sudo tee -a /etc/wsl.conf"
   podman machine stop
   podman machine start
   ```
   Other containers of yours then can't use them either. To undo it, delete the lines from that file. The door to the graphics driver (`/dev/dxg`) stays open for the virtual
   machine, even with WSL's `gpuSupport=false`, but the containers don't get it.

After that, [as above](#use-it) with `container.py` instead of `laptop.py`: `setup`, `test`, `export`, `run`, `table`, `delete`. If `laptop.py` has downloaded the model already,
it's copied, which takes another 27 GB. `podman machine stop` gives Windows its memory back.

To get rid of it, `python container.py delete --everything` also deletes the model and the image. Windows gets the disk space back only when you delete Podman's whole virtual
machine with `podman machine rm`, including everything else you have in Podman.

### Why not on the graphics chip

On Windows, a container reaches the graphics chip only through WSL. With Intel graphics and llama.cpp, that isn't ready (as of January 2027):

* **It doesn't work out of the box.** ["Intel Arc iGPU not work in WSL2"](https://github.com/microsoft/WSL/issues/12634) is an open issue since February 2025, first reported for a
  Core Ultra 7 155H, nearly the same chip as the 165H. For llama.cpp's Vulkan version, which `laptop.py` uses, you would have to build a graphics driver yourself. Its version for
  Intel's own interface (SYCL) [stopped while loading a model](https://github.com/ggml-org/llama.cpp/issues/28165) on an older chip, and that report was closed without a fix.
* **The speed is a gamble.** With such a driver, somebody in that issue got about two thirds of Windows' speed on a newer chip. Somebody else, with an Arc Pro B60 card, got
  [5.6 tokens per second instead of 99](https://forum.level1techs.com/t/arc-pro-b60-for-local-llms-llama-cpp-vulkan-numbers-native-windows-vs-wsl2-and-how-much-context-really-fits/261467).
* **It weakens the isolation.** The containers would get a door to the graphics driver of Windows.

### What the containers don't stop

* **A hole in Linux or Podman.** Whoever breaks out of a container is in Podman's virtual machine, where your Windows drives are
  [open with your rights](https://learn.microsoft.com/windows/wsl/enterprise#windows-file-system-access), unless you have done step 5. Even then it's a fence and not a wall: with
  root's rights in there, somebody could attach the drives again.
* **What you read yourself.** The results end up in `picklescan-triage` in your home folder, as with `laptop.py`, and contain words from the reports. `report.html` runs no scripts, but a
  report can still try to talk you into something.

## What is weaker than on Azure

* **No sealed container, unless you use `container.py`.** On Azure the model runs without network or tools. With `laptop.py`, llama-server is an ordinary program under your account. It
  has no tools, listens on this computer only, wants a random key and is told not to go online, but nothing enforces that from outside.
  As on Azure, the model can only fill in a fixed form, and nothing that a report names is run or imported.
* **No Prompt Shields.** In E34 it found no attack that the other checks had missed.

The more compressed model isn't on this list: in E42 it did as well as the one on Azure.

## If something goes wrong

| what you see | what helps |
|---|---|
| `Graphics: none that llama.cpp can use` | update the Intel driver, then run `setup` again. Without the graphics chip it works, but slowly |
| not enough memory | close browsers and other large programs, or use `--at-once 4` |
| you plugged the laptop in halfway through `setup`, or something else slowed it down | run `setup` again: it measures everything anew and keeps the model |
| many wrong answers in `setup` | a driver problem. Update it, or use `setup --cpu` |
| Windows blocks llama-server | it has no signature, and some companies block such programs. Use a private computer |
| it takes too long | `--effort off` skips the thinking: about half the time, and more mistakes |
| `lookup_failed` after the look-ups | PyPI didn't answer for some functions, so nothing is claimed about them. Run the same command again: it keeps the model's answers |
| `container.py`: llama-server didn't start | its log, which can contain words from reports: `podman run --rm --volume=triage-ask:/ask --entrypoint=cat localhost/picklescan-triage /ask/llama.log` |
| `container.py`: `HTTPError 502` | the container for the look-ups has no connection. Try again without a VPN, or after `podman machine stop` and `podman machine start` |
| `container.py`: the window was closed | the containers go on without it. The next command ends them, and `run` goes on from there |

## How it was tested

On GitHub's Windows machines (`.github/workflows/triage-windows.yml`): the unit tests with Python 3.11 to 3.15, and `setup`, `run`, `table` and
`delete` with the real llama.cpp, a tiny model and published or made-up reports. Those machines have no graphics chip, so **the Arc graphics is
first tested by your `setup`**. `export` was tested with made-up data only, because it needs your login.

`container.py` went through the same steps there with Podman 6.2.1 and WSL 3.0.5, with and without step 5, and on Linux with Podman 5.7. With the large model, `setup`, `run` and
`delete` ran in an agent's sandbox with 16 GB of memory and Docker in place of Podman. **Nobody has tried it on a laptop yet**, so start with the tiny model.

## Why llama.cpp and not vLLM

vLLM is the better choice on the Azure VMs, where it answers hundreds of requests at once. It doesn't run on Windows, its support for Intel
graphics is made for data-center and Arc cards, and a laptop doesn't have the memory for hundreds of requests anyway. llama.cpp has a
ready-made Windows program for any graphics chip and can read very small model files.
