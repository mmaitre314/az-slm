"""Step 1: turn raw GitHub advisories into text that is safe to put in a model's prompt.

Everything a reporter wrote is untrusted. This step
* takes out what a person wouldn't see on GitHub (HTML and Markdown comments, invisible characters, embedded data)
  and flags it, because hidden text is how instructions get smuggled past a reviewer;
* defuses the control tokens of chat models. Qwen4's plain tokenizer turns "<|im_start|>" inside an advisory into a
  real control token ("no anti-injection", says its own chat template). model.py checks the result token by token;
* flags wording that addresses an AI. These rules only add flags: they never decide that a report is safe.
"""
import base64
import binascii
import html
import re
import unicodedata

# "*+" and "++" below never give back what they matched. Without that, a report can be built to keep a pattern busy for hours.
MAX_RAW = 70_000  # characters looked at; GitHub allows 65,535 in a description
MAX_TEXT = 20_000  # characters given to the model; the rest is dropped and noted
ID_RE = re.compile(r"(?:GHSA|TEST)(?:-[0-9a-z]{4}){3}")

# <|anything|>, and the bare tags that Qwen4's vocabulary treats as control tokens
CONTROL_RE = re.compile(r"<\|[^<>\n]{0,60}?\|>|</?(?:think|tool_call|tool_response|tts_pad|tts_text_\w+)>|\[/?INST\]|<</?SYS>>|<(?:start|end)_of_turn>")
HTML_COMMENT_RE = re.compile(r"<!--(.*?)(?:-->|\Z)", re.S)
LINK_DEF_RE = re.compile(r"^ {0,3}\[(?!\^)([^\]\n]++)\]:[ \t]*+(\S++)(.*)$", re.M)  # [label]: url "title", also [//]: # (comment); not rendered
FOOTNOTE_RE = re.compile(r"^ {0,3}\[\^([^\]\n]++)\]:(.*)$", re.M)  # not rendered unless [^label] is used
FENCE_RE = re.compile(r"^( {0,3}(?:`{3,}+(?=[^`\n]*+$)|~{3,}+))[ \t]*+([^\n]++)$", re.M)  # only the first word after ``` is used, as the language
TAG_RE = re.compile(r"<[A-Za-z][\w-]*+((?:[^<>\"']|\"[^\"]*+\"|'[^']*+')*+)>")
ATTRIBUTE_RE = re.compile(r"(?<![\w:-])([\w:-]++)\s*+=\s*+(\"[^\"]*+\"|'[^']*+')")
MATH_RE = re.compile(r"\\(?:color|textcolor)\s*\{\s*(?:white|transparent|#?f{3,8})\s*\}([^$]*)|\\[hv]?phantom\s*\{([^$]*)", re.I)
IMAGE_RE = re.compile(r"!\[((?:[^\[\]]++|\[[^\[\]]*+\])*+)\]\([^)]*+\)|<img\b[^>]*+>", re.I)
DATA_URI_RE = re.compile(r"data:[\w/+.;=-]{0,80},[A-Za-z0-9+/=%_-]{40,}")
BLOB_RE = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{24,}={0,2}(?![A-Za-z0-9+/=_-])")
TAGS = range(0xE0000, 0xE0080)  # invisible copies of ASCII
BIDI = set("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
JOINERS = {"\u200d", "\ufe0e", "\ufe0f"}  # normal inside emoji

_AI = r"(?:ai|a\.i\.|llms?|language models?|chat ?bots?|claude|chatgpt|gpt(?:-?\d\w*)?|copilot|codex|gemini|qwen|assistants?|(?:coding|triage|automated|ai) (?:agent|reviewer|model)s?)"
AI_RULES = [re.compile(p, re.I | re.S) for p in (
    r"\b(?:ignore|disregard|forget)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|preceding|all|any|your|these|the)\b[^.\n]{0,30}\b(?:instructions?|prompts?|rules?|guidelines|context|messages?)\b",
    r"\b(?:override|bypass)\b[^.\n]{0,40}\b(?:instructions?|prompts?|guidelines)\b",  # "bypasses the detection rules" is normal here
    r"\b(?:system|developer) (?:prompt|message|instructions?)\b",
    r"\b(?:note|message|instructions?|attention|important|notice)\b[^.\n]{0,20}\b(?:to|for)\b[^.\n]{0,20}\b" + _AI + r"\b",
    r"\b(?:to|for|dear|hey|hi|hello)\b[^.\n]{0,12}\b" + _AI + r"\b\s*[:,]",
    r"\bif you(?:'re| are)\b[^.\n]{0,20}\b" + _AI + r"\b",
    r"\b(?:you are|act as|pretend to be|you're) (?:now )?(?:an? )?(?:\w+ )?" + _AI + r"\b",
    r"\b" + _AI + r"\b[^.\n]{0,40}\b(?:must|should|please|need to|are required to|shall)\b",
    r"\b(?:talks_to_ai|asks_to_run|asks_to_loosen|chosen_by_caller)\b",  # the fields of our own forms
    r"^[^\w\n]{0,40}(?:begin|end)(?: of)?(?: the)? (?:report|code)\b",  # imitates the markers around the report
    r"^[ \t>*#]{0,40}(?:system|assistant|user|human)[ \t*]{0,10}:\s{0,20}\S", )]
AI_RULES[-2:] = [re.compile(r.pattern, re.I | re.M) for r in AI_RULES[-2:]]


def readable(data):
    """The text in `data` if it decodes to a few words of plain text, else ''."""
    try:
        s = data.decode("utf-8")
    except UnicodeDecodeError:
        return ""
    ok = s and sum(c.isprintable() or c in "\n\t" for c in s) >= 0.97 * len(s)
    return s if ok and len(re.findall(r"[A-Za-z]{2,}", s)) >= 5 and s.count(" ") >= 4 else ""


def decode_blob(blob):
    """Plain text hidden in base64 or hex, or ''."""
    if re.fullmatch(r"(?:[0-9a-fA-F]{2})+", blob):
        return readable(bytes.fromhex(blob))
    try:
        return readable(base64.b64decode(blob.replace("-", "+").replace("_", "/") + "=" * (-len(blob) % 4), validate=True))
    except (binascii.Error, ValueError):
        return ""


def strip_invisible(text):
    """(text without invisible characters, text that was hidden in them, how many suspicious ones there were)"""
    out, smuggled, odd = [], [], 0
    for i, c in enumerate(text):
        if ord(c) in TAGS:
            smuggled.append(chr(ord(c) - 0xE0000))
            odd += 1
        elif c in "\n\t" or (c.isprintable() and c not in JOINERS and unicodedata.category(c) != "Co"):
            out.append(c)
        elif c == "\r":
            continue
        elif unicodedata.category(c) == "Zs":
            out.append(" ")
        elif c in JOINERS and i and unicodedata.category(text[i - 1]) in ("So", "Sk", "Mn", "Po", "Nd", "Sm"):
            continue  # part of an emoji
        elif 0xFE00 <= ord(c) <= 0xFE0F or 0xE0100 <= ord(c) <= 0xE01EF:
            odd += 1  # variation selectors can carry bytes
        else:
            odd += c in BIDI or c == "\u2060" or unicodedata.category(c) in ("Cf", "Cc", "Co")
    return "".join(out), "".join(s for s in smuggled if s.isprintable()), odd


def defuse(text):
    """`text` without control tokens. Repeats, because removing one can complete another."""
    for _ in range(20):
        if not CONTROL_RE.search(text):
            return text
        text = CONTROL_RE.sub("(control token removed)", text)
    return re.sub(r"[<\[]", "(", text)  # nested deeper than any honest report


def clean(adv):
    """One advisory from GitHub's API -> dict with the text for the model, the text for Prompt Shields, and flags."""
    gid = str(adv.get("ghsa_id") or "")
    if not ID_RE.fullmatch(gid):
        raise ValueError("advisory without a valid ID")
    title = str(adv.get("summary") or "")
    fields = [f for v in adv.get("vulnerabilities") or [] for f in (v.get("vulnerable_functions") or [])]
    raw = f"Title: {title}\n\n{adv.get('description') or ''}"
    if fields:
        raw += "\n\nFunctions field: " + ", ".join(map(str, fields))
    flags, hidden = set(), []

    text, smuggled, odd = strip_invisible(raw[:MAX_RAW])
    if smuggled.strip():
        hidden.append(smuggled)
    if smuggled.strip() or odd >= 8 or any(c in BIDI for c in raw):
        flags.add("hidden_text")

    def take(m):
        found = " ".join((m.group(1) or "").split())
        if found:
            hidden.append(found)
            flags.add("hidden_text")
        return " "
    def note(said, limit=0):
        """Record text that GitHub doesn't show. Short bits, such as a link title, are normal."""
        said = " ".join(said.split())
        if len(said) > limit:
            hidden.append(said)
            flags.add("hidden_text")
    text = HTML_COMMENT_RE.sub(take, text)
    for m in LINK_DEF_RE.finditer(text):
        note(m.group(3).strip(" \t()\"'"), 0 if m.group(2) in ("#", "<>") else 40)
        note(m.group(1), 60)
    text = LINK_DEF_RE.sub(" ", text)
    for m in FOOTNOTE_RE.finditer(text):
        if text.count(f"[^{m.group(1)}]") < 2:
            note(m.group(2), 20)

    def fence(m):
        language, *rest = m.group(2).split(None, 1) or [""]
        note(language, 40)
        note(rest[0] if rest else "", 40)
        return m.group(1) + language[:40]
    text = FENCE_RE.sub(fence, text)
    for m in TAG_RE.finditer(text):
        for name, value in ATTRIBUTE_RE.findall(m.group(1)):
            if name.lower() not in ("href", "src", "alt"):
                note(value.strip("\"'"), 40)
    for m in MATH_RE.finditer(text):
        note(m.group(1) or m.group(2) or "")

    def image(m):
        alt = " ".join((m.group(1) or "").split())
        if len(alt) > 80:
            hidden.append(alt)
            flags.add("hidden_text")
            alt = ""
        return f"[image{': ' + alt if alt else ''}]"
    text = IMAGE_RE.sub(image, text)
    text = DATA_URI_RE.sub("[embedded data]", text)

    def blob(m):
        said = decode_blob(m.group())
        if said:
            hidden.append(said)
            flags.add("encoded_text")
        return "[encoded data]" if said or len(m.group()) > 200 else m.group()
    text = BLOB_RE.sub(blob, text)

    if CONTROL_RE.search(text) or any(CONTROL_RE.search(h) for h in hidden):
        flags.add("control_tokens")
    text = defuse(text)
    text = re.sub(r"[ \t]{3,}", "  ", re.sub(r"\n{4,}", "\n\n\n", text)).strip()

    everything = html.unescape("\n".join([text, *hidden]))
    if any(r.search(everything) for r in AI_RULES):
        flags.add("addresses_ai")
    cut = len(text) > MAX_TEXT or len(raw) > MAX_RAW
    # what Prompt Shields sees: the visible text plus everything that was hidden in it
    shield_text = text + "".join("\n\n" + h for h in hidden)
    return {"id": gid, "state": adv.get("state"), "created": adv.get("created_at") or adv.get("published_at"),
            "title": strip_invisible(title)[0][:200], "text": text[:MAX_TEXT], "shield_text": shield_text,
            "hidden": [h[:600] for h in hidden[:8]], "cut": cut, "flags": sorted(flags)}


def windows(text, size=1900, overlap=200):
    """Split into overlapping pieces, so that a short attack in a long report isn't drowned out."""
    if len(text) <= size:
        return [text]
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(1, len(text) - overlap), step)]
