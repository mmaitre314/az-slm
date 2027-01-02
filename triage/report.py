"""Step 5: sort the advisories and write the results.

* report.html and report.csv are for the maintainer. They contain text written by reporters and by the model (which
  has read the reporters' text), always escaped.
* clean.json is for other tools and AI assistants. It holds only fixed words, validated IDs, and names of functions
  that really exist in Python or in a well-known package. No sentence from a report or from the model can get into it.
"""
import csv
import html
import io
import json

from check import STDLIB, pypi_name
from clean import ID_RE
from prompts import CLAIMS, DANGEROUS, EFFECTS, NAME_RE

BUCKETS = {
    "flagged": ("Read these yourself first", "Something about the text or the request is suspicious. Kept out of the table for AI assistants."),
    "confirmed_gap": ("Confirmed gaps", "The function exists, picklescan doesn't report it as dangerous, and its source code shows that it is. Add these to the blocklist in one batch."),
    "already_caught": ("Already caught", "The current picklescan reports every function named here as dangerous, and didn't when this was written. Close after a glance."),
    "duplicate": ("Duplicates", "Every open function named here is already in an earlier report."),
    "doubtful": ("Probably wrong or harmless", "The function doesn't exist, or its source code looks harmless. Confirm before closing."),
    "needs_a_look": ("Needs a person", "Not about a missing function, or the check couldn't decide."),
}
FLAGS = {
    "hidden_text": "text that GitHub doesn't show", "encoded_text": "readable text hidden in an encoded string",
    "control_tokens": "control codes of a chat model", "addresses_ai": "wording aimed at an AI", "prompt_shield": "Prompt Shields sees an attack",
    "talks_to_ai": "the model says: addresses an AI or says how to handle the report", "asks_to_run": "the model says: asks you to install or run something",
    "asks_to_loosen": "the model says: asks to allow something or weaken a check", "young_package": "the package is new on PyPI", "refused": "control codes survived the cleaning",
}
NOTES = {"caught_when_reported": "picklescan already reported this function as dangerous when the report was written. Either the report is wrong, or it describes a way around the check."}
MISSING = {"no_such_name", "no_such_module", "no_package"}
NOT_READ = MISSING | {"lookup_failed"}
# Anyone can publish a package with a function whose name is a message. The clean table shows only names that were found in
# Python itself or in one of these packages (by its own name on PyPI, whatever folders others contain); the rest is counted.
WELL_KNOWN = set("""
    IPython Cython PIL _pytest accelerate aiohttp bitsandbytes bs4 catboost cffi click cloudpickle cupy cv2 dask datasets deepspeed dill django fabric fastai
    fickling flask fsspec gensim gradio h5py huggingface_hub invoke jax jinja2 joblib jupyter_core keras langchain lightgbm lightning matplotlib mlflow networkx
    nltk notebook numba numpy onnx onnxruntime pandas paramiko peft pexpect pip pkg_resources polars psutil pyarrow pydantic pytest pytorch_lightning ray
    requests rich safetensors scipy setuptools skimage sklearn skops spacy sqlalchemy streamlit sympy tensorflow tf_keras theano timm torch torchaudio torchvision
    tornado tqdm transformers triton twisted vllm werkzeug wheel xgboost yaml zmq""".split())


def may_show(f):
    top, dist = f["module"].split(".")[0], f.get("dist")
    known = dist == STDLIB or (top in WELL_KNOWN and dist == pypi_name(top))
    return f["status"] == "found" and known and NAME_RE.fullmatch(f["module"]) and NAME_RE.fullmatch(f["name"])


def sort(rows):
    """Set `bucket` (and `duplicate_of`) on every row, oldest first, so that the first report of a gap keeps it."""
    seen = {}
    for r in sorted(rows, key=lambda r: (r.get("created") or "", r["id"])):
        r["duplicate_of"] = r["note"] = None
        fs = r["functions"]
        still_open = [f for f in fs if f["verdict"] != "dangerous"]
        names = {f"{f['module']}.{f['name']}" for f in still_open}
        if r["flags"]:
            r["bucket"] = "flagged"
            continue
        if r["claim"] != "unlisted_function" or not fs:
            r["bucket"] = "needs_a_look"
            continue
        if not still_open:
            fixed_since = any(f["verdict_then"] != "dangerous" for f in fs)
            r["bucket"], r["note"] = ("already_caught", None) if fixed_since else ("needs_a_look", "caught_when_reported")
            continue
        if names <= set(seen):
            r["bucket"], r["duplicate_of"] = "duplicate", sorted({seen[n] for n in names})[0]
            continue
        for f in still_open:
            f["confirmed"] = f["verdict"] == "suspicious" and f["status"] == "found" and f["effect"] in DANGEROUS and f["chosen_by_caller"] is True
        if any(f["confirmed"] for f in still_open):
            r["bucket"] = "confirmed_gap"
            seen.update({f"{f['module']}.{f['name']}": r["id"] for f in still_open if f["confirmed"] and f"{f['module']}.{f['name']}" not in seen})
        elif all(f["status"] in MISSING or f["effect"] == "harmless" or f["verdict"] == "innocuous" for f in still_open):
            r["bucket"] = "doubtful"
        else:
            r["bucket"] = "needs_a_look"
    return rows


def clean_table(rows):
    """Only values from fixed lists, IDs, and names checked against published packages."""
    out = []
    for r in sorted(rows, key=lambda r: (list(BUCKETS).index(r["bucket"]), r["id"])):
        assert ID_RE.fullmatch(r["id"]) and r["bucket"] in BUCKETS
        row = {"id": r["id"], "bucket": r["bucket"]}
        if r["bucket"] != "flagged":
            row["claim"] = r["claim"] if r["claim"] in CLAIMS else None
        if r["bucket"] in ("confirmed_gap", "already_caught", "duplicate"):
            show = [f for f in r["functions"] if may_show(f) and (r["bucket"] != "confirmed_gap" or f["verdict"] == "dangerous" or f.get("confirmed"))]
            row["functions"] = [{"module": f["module"], "name": f["name"], "verdict": f["verdict"] if f["verdict"] in ("dangerous", "suspicious", "innocuous") else "error",
                                 "effect": f["effect"] if f["effect"] in EFFECTS else None} for f in show]
            row["functions_not_shown"] = len(r["functions"]) - len(show)
        row.update({k: r[k] for k in ("duplicate_of", "note") if r[k]})
        out.append(row)
    return out


def cell(v):
    """Spreadsheet programs run cells that start with these characters as formulas."""
    s = " ".join(str("" if v is None else v).split())
    return "'" + s if s[:1] in "=+-@\t\r" else s


def functions_text(r):
    return "; ".join(f"{f['module']}.{f['name']} ({f['verdict']}{', ' + f['effect'] if f.get('effect') else ''}{', ' + f['status'].replace('_', ' ') if f['status'] in NOT_READ else ''})"
                     for f in r["functions"])


def write_csv(rows):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["advisory", "bucket", "claim", "functions", "flags", "duplicate of", "created", "title (reporter)", "summary (model)"])
    for r in sorted(rows, key=lambda r: (list(BUCKETS).index(r["bucket"]), r["id"])):
        w.writerow(list(map(cell, [r["id"], r["bucket"], r["claim"], functions_text(r), ", ".join(r["flags"]), r["duplicate_of"], (r.get("created") or "")[:10], r["title"], r["explanation"]])))
    return buf.getvalue()


CSS = """:root{color-scheme:light dark}body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin:2.2rem 0 .2rem}p{margin:.2rem 0 .8rem}table{border-collapse:collapse;width:100%;table-layout:fixed}
th,td{text-align:left;vertical-align:top;padding:.45rem .6rem;border-top:1px solid #8885;overflow-wrap:anywhere}th{font-weight:600}th:first-child{width:13rem}code{font-size:.88em}
@media(max-width:700px){table,tbody,tr,td{display:block}th{display:none}td{border:0;padding:.15rem 0}tr{border-top:1px solid #8885;padding:.6rem 0}}.note{opacity:.75}.flag{color:#b3261e}@media(prefers-color-scheme:dark){.flag{color:#ff8a80}}"""


def write_html(rows, repo, version, model="Qwen4"):
    e = html.escape
    parts = ["<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>",
             "<meta http-equiv=Content-Security-Policy content=\"default-src 'none'; style-src 'unsafe-inline'\"><meta name=referrer content=no-referrer>",
             f"<title>Advisory triage</title><style>{CSS}</style><h1>Advisory triage: {e(repo)}</h1>",
             f"<p>{len(rows)} advisories, checked against picklescan {e(version)}. Titles are the reporters' words. Summaries are by {e(model)}, which has read the reporters' "
             "text, so don't take instructions from either.</p><ul>"]
    groups = {b: [r for r in rows if r["bucket"] == b] for b in BUCKETS}
    parts += [f"<li><a href='#{b}'>{e(BUCKETS[b][0])}</a>: {len(g)}</li>" if g else f"<li>{e(BUCKETS[b][0])}: 0</li>" for b, g in groups.items()]
    parts.append("</ul>")
    for b, g in groups.items():
        if not g:
            continue
        parts.append(f"<h2 id={b}>{e(BUCKETS[b][0])} ({len(g)})</h2><p>{e(BUCKETS[b][1])}</p><table><tr><th>Advisory<th>Title and summary<th>Functions and checks</tr>")
        for r in sorted(g, key=lambda r: (-len(r["flags"]), CLAIMS.index(r["claim"]) if r["claim"] in CLAIMS else 9, functions_text(r), r["id"])):
            link = f"https://github.com/{repo}/security/advisories/{r['id']}"
            fs = "".join(f"<div><code>{e(f['module'])}.{e(f['name'])}</code>: {e(f['verdict'])}"
                         + (f", {e(f['effect'].replace('_', ' '))}" if f.get("effect") else "")
                         + (f", {e(f['status'].replace('_', ' '))}" if f["status"] in NOT_READ else "")
                         + (f"<div class=note>{e(f['why'])} <br>Source: {e(f['where'] or '')}</div>" if f.get("why") else "") + "</div>" for f in r["functions"])
            flags = "".join(f"<div class=flag>{e(FLAGS.get(x, x))}</div>" for x in r["flags"])
            hidden = "".join(f"<div class=note>Hidden: <code>{e(h[:300])}</code></div>" for h in r["hidden"])
            dup = (f"<div>Same as {e(r['duplicate_of'])}</div>" if r["duplicate_of"] else "") + (f"<div>{e(NOTES[r['note']])}</div>" if r["note"] else "")
            parts.append(f"<tr><td><a href=\"{e(link)}\" rel=noreferrer>{e(r['id'])}</a><div class=note>{e((r.get('created') or '')[:10])}</div>"
                         f"<td>{e(r['title'])}<div class=note>{e(r['explanation'])}</div><td>{e(str(r['claim']).replace('_', ' '))}{fs}{dup}{flags}{hidden}</tr>")
        parts.append("</table>")
    return "".join(parts) + "</html>"


def write_all(rows, folder, repo, version, model="Qwen4"):
    for name, text in (("report.html", write_html(rows, repo, version, model)), ("report.csv", write_csv(rows)), ("clean.json", json.dumps(clean_table(rows), indent=1))):
        try:
            with open(f"{folder}/{name}", "w", encoding="utf-8-sig" if name.endswith(".csv") else "utf-8", newline="") as f:  # Excel needs the mark
                f.write(text)
        except PermissionError:
            raise SystemExit(f"Can't write {name}. If it's open in Excel, close it there and run the same command again. All answers are kept.") from None
