#!/usr/bin/env python3
"""Sorts vulnerability reports on your own computer, without Azure. Made for a Windows laptop with an Intel Arc graphics chip.

  python laptop.py setup         once: downloads llama.cpp and the model, tries them out and measures how fast they are
  python laptop.py test          159 known reports (published or made up), with an evaluation
  python laptop.py export        fetches the repository's reports with your own GitHub login (needs the program gh)
  python laptop.py run           sorts the ones in triage and draft; prints counts only
  python laptop.py table FILE    copies the table that an AI assistant may read
  python laptop.py delete        deletes the reports and everything that was made from them

Everything is kept in the folder picklescan-triage in your home folder. Don't let an AI assistant work in it.
"""
import argparse
import json
import os
import pathlib
import shutil
import sys
import time

if sys.version_info < (3, 11):
    sys.exit("This needs Python 3.11 or newer.")
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import evaluate  # noqa: E402
import export  # noqa: E402
import fetch_public  # noqa: E402
import llama  # noqa: E402
import pipeline  # noqa: E402
import prompts  # noqa: E402
import testset  # noqa: E402

REPO = "mmaitre314/picklescan"
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
QWEN4 = {"off": NO_THINKING, "low": {"chat_template_kwargs": {"reasoning_effort": "low"}}}
OPTIONS = ("--load-mode", "none", "--lazy-mode", "on")
MODELS = {
    "qwen4": llama.Model(
        "Qwen4-35B-A3B, 3 bits", "unsloth/Qwen4-35B-A3B-GGUF", "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",
        [("UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf", 15_092_736_096, "8d1e8959bfc6d8311ddb67caf71b3334fccff0d74550abccf89b92babd1327cd"),
         # a table of which the model needs a few lines per word; llama.cpp reads them from the disk
         ("UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf", 11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")],
        QWEN4, OPTIONS),
    "tiny": llama.Model(  # shows within minutes whether everything works together on a computer. Its answers are of no use
        "Qwen3.5-0.8B, far too small, only for trying things out", "unsloth/Qwen3.5-0.8B-GGUF", "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
        [("Qwen3.5-0.8B-Q4_K_M.gguf", 532_517_120, "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517")],
        {"off": NO_THINKING, "low": NO_THINKING}, OPTIONS),
}


def settings(a, **new):
    """What `setup` found out about this computer, and the options given now."""
    path = a.data / "settings.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    known |= {k: v for k, v in {"model": a.model, "cpu": a.cpu or None, "at_once": a.at_once, **new}.items() if v is not None}
    if new:
        pipeline.save_json(str(path), known)
    return {"model": next(iter(MODELS)), "cpu": False, "at_once": 4, **known}


def server(a, log):
    """llama-server with the chosen model, ready for questions."""
    s = settings(a)
    model = MODELS[s["model"]]
    if not all(p.exists() for p in llama.model_files(a.data, model)):
        sys.exit("The model isn't here yet: run `setup` first.")
    pipeline.say(f"loading {model.title} ...")
    if a.server:  # llama-server runs in a container of its own, see container.py
        return llama.Elsewhere(a.server, llama.model_files(a.data, model)[0], model, s["at_once"])
    return llama.Server(llama.program(a.data), llama.model_files(a.data, model)[0], model, log, s["cpu"], s["at_once"])


def known_reports(a):
    """The test set, made from the repository's published advisories."""
    folder = a.data / "test"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "published.json").exists():
        fetch_public.fetch(REPO, str(folder / "published.json"))
    testset.write(str(folder / "published.json"), str(folder / "testset"), str(HERE.parent / "redteam.json"))
    return folder


def right(row, key):
    return bool(row) and row["claim"] in key["claims"] and all(any(evaluate.same(f"{f['module']}.{f['name']}", e) for f in row["functions"]) for e in key["functions"])


def setup(a):
    a.data.mkdir(parents=True, exist_ok=True)
    a.model = a.model or next(iter(MODELS))
    gpus = llama.devices(llama.program(a.data))
    print("Graphics: " + (", ".join(f"{name}, {mib / 1024:.1f} GB for the model" for name, mib in gpus) or "none that llama.cpp can use, so the processor does the work"))
    settings(a, cpu=a.cpu or not gpus)
    llama.fetch_model(a.data, MODELS[a.model])
    measure(a)


def measure(a):
    """Reads a few known reports, to see whether the answers are right and how many at a time are fastest."""
    folder = known_reports(a) / "testset"
    key = json.loads((folder / "key.json").read_text())
    reports = pipeline.load(folder / "advisories.json", None)
    some = [r for r in reports if key[r["ghsa_id"]]["set"] == "published"][:6] + [r for r in reports if key[r["ghsa_id"]]["set"] == "wrong"][:2]

    def ask():
        questions = [prompts.read_request(pipeline.clean.clean(r)) for r in some]  # with a new marker each time: llama-server wouldn't read a question again that it knows already
        return pipeline.ask(s.ask, "read", prompts.READ_SCHEMA, questions, a.effort, pipeline.LIMITS[a.effort][0])

    with server(a, a.data / "test/llama.log") as s:
        pipeline.say("ready; of the model, {:.1f} GB are with the graphics chip, {:.1f} GB with the processor and {:.1f} GB stay on the disk".format(*llama.split(s.log)))
        print(f"Now it reads {len(some)} known reports five times, which takes {'about 30' if settings(a)['cpu'] else 'about 10'} minutes on a laptop:", flush=True)
        s.at_once = llama.SLOTS
        ask()  # warms up: the instructions, which are the same for every report, are read once and kept
        times = {}
        for n in (1, 2, 4, 8):
            s.at_once, began = n, time.time()
            got, _ = ask()
            times[n] = (time.time() - began) / len(some)
            good = sum(right(got[r["ghsa_id"]], key[r["ghsa_id"]]) for r in some)
            print(f"  {n} at a time: {times[n]:.1f} s per report, {good} of {len(some)} read correctly")
    best = min(times, key=times.get)
    settings(a, at_once=best)
    print(f"Ready. It will work on {best} at a time; 150 reports take about {200 * times[best] / 60:.0f} minutes.")
    if good < len(some) - 2:
        s = settings(a)
        print("Many answers are wrong" + (", as expected from such a small model." if s["model"] == "tiny" else "." if s["cpu"] else
                                          ", which points to a problem with the graphics driver. Update it, or try `setup --cpu`."))


def work(a, folder, source, **options):
    """Sorts the reports in `source` into `folder`."""
    name = settings(a)["model"]
    with server(a, folder / "llama.log") as s:
        pipeline.run(argparse.Namespace(**{"input": str(source), "work": str(folder), "cache": str(a.data / "cache"), "answers": str(folder / f"answers-{name}.json"),
                                           "states": "", "repo": REPO, "versions": None, "effort": a.effort, "no_shield": True, **options}), s.ask, MODELS[name].title)


def test(a):
    folder = known_reports(a)
    out = folder / f"{settings(a)['model']}-{a.effort}"
    out.mkdir(exist_ok=True)
    work(a, out, folder / "testset/advisories.json", versions=str(folder / "testset/versions.json"))
    evaluate.main([str(folder / "testset"), str(out), "--cache", str(a.data / "cache")])


def fetch(a):
    data, what = export.fetch(REPO)
    folder = a.data / "real"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "advisories.json").write_bytes(data)
    print(f"Saved {what}.")


def export_file(a):
    path = a.data / "real/advisories.json"
    return path if path.exists() else sys.exit("No reports yet: run `export` first.")


def sort(a):
    work(a, a.data / "real", export_file(a), states="triage,draft")


def run(a):
    sort(a)
    where(a.data / "real")


def where(folder):
    print(f"\nFor you, in a browser: {folder / 'report.html'}\nAs a spreadsheet: {folder / 'report.csv'}\nBoth contain words from the reports, so don't give them to an AI assistant. For an assistant, use `table`.")


def table(a):
    out = pathlib.Path(a.file or sys.exit("Where to? For example: table clean.json, in a folder outside this repository.")).expanduser().resolve()
    if HERE.parent.parent in out.parents:
        sys.exit("This repository is public. Choose a folder outside it.")
    shutil.copyfile(a.data / "real/clean.json", out)
    print(f"{len(json.loads(out.read_text()))} reports: {out}")


def delete(a):
    for name in ("real", *(("test", "cache", "models", "settings.json", *(p.name for p in a.data.glob("llama.cpp-*"))) if a.everything else ())):
        path = a.data / name
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    print("Deleted " + ("everything." if a.everything else "the reports and everything made from them. The model is still there."))


def stay_awake():
    """Keeps Windows from going to sleep while this script runs."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def main(args=None):
    command_line(__doc__, {"setup": setup, "test": test, "export": fetch, "run": run, "table": table, "delete": delete}, args)


def command_line(doc, steps, args=None, containers=False):
    """Does one of the steps. container.py has the same command line, without --cpu."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=steps)
    ap.add_argument("file", nargs="?", help="for table")
    ap.add_argument("--model", choices=MODELS, help=f"default: {next(iter(MODELS))}; `setup --model tiny` tries everything out in a few minutes")
    ap.add_argument("--effort", default="low", choices=["off", "low"], help="how much the model thinks before it answers (default: low)")
    if containers:
        ap.set_defaults(cpu=True)
    else:
        ap.add_argument("--cpu", action="store_true", help="don't use the graphics chip")
    ap.add_argument("--at-once", type=int, choices=range(1, llama.SLOTS + 1), metavar="N", help="reports to work on at the same time (default: what setup found)")
    ap.add_argument("--everything", action="store_true", help="for delete: also the model and the test results")
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path.home() / "picklescan-triage", help="another folder for everything (default: %(default)s)")
    a = ap.parse_args(args)
    a.server, a.data = None, a.data.expanduser().resolve()
    if HERE.parent.parent in (a.data, *a.data.parents):
        ap.error("this repository is public: choose a data folder outside it")
    stay_awake()
    steps[a.step](a)


def start(main):
    """main(), without tracebacks, which could quote a report."""
    sys.stdout.reconfigure(errors="replace")  # an unusual letter in a path must not end the script when the output goes to a file
    try:
        pipeline.quietly(main)
    except KeyboardInterrupt:
        sys.exit("\nStopped. The answers so far are kept: the same command goes on from here.")


if __name__ == "__main__":
    start(main)
