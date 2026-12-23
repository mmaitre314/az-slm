"""Blob storage and Prompt Shields with the VM's managed identity (standard library only, no keys).

Settings come from the environment: TRIAGE_IDENTITY (client ID of the user-assigned identity), TRIAGE_STORAGE
(storage account name), TRIAGE_CONTAINER, TRIAGE_SHIELD (Content Safety endpoint).

  python3 azure_io.py get BLOB FILE | put FILE BLOB | list [PREFIX] | delete BLOB
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

_tokens = {}


def token(resource):
    """Entra ID token for `resource` from the VM's instance metadata service, cached until shortly before it expires."""
    value, expires = _tokens.get(resource, (None, 0))
    if time.time() < expires - 300:
        return value
    q = urllib.parse.urlencode({"api-version": "2018-02-01", "resource": resource, "client_id": os.environ["TRIAGE_IDENTITY"]})
    req = urllib.request.Request(f"http://169.254.169.254/metadata/identity/oauth2/token?{q}", headers={"Metadata": "true"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=20) as r:
        d = json.load(r)
    _tokens[resource] = (d["access_token"], int(d["expires_on"]))
    return d["access_token"]


def _send(req, tries=8):
    """Send with retries on throttling and server errors. Error messages never include request or response bodies."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == tries - 1:
                raise RuntimeError(f"HTTP {e.code} from {urllib.parse.urlsplit(req.full_url).path.split('/')[1] or 'service'}") from None
            time.sleep(float(e.headers.get("Retry-After") or min(2 ** i, 10)))
        except urllib.error.URLError:
            if i == tries - 1:
                raise RuntimeError("no connection to the service") from None
            time.sleep(min(2 ** i, 10))


# ---- blobs ----
def _blob_url(name, query=""):
    base = f"https://{os.environ['TRIAGE_STORAGE']}.blob.core.windows.net/{os.environ.get('TRIAGE_CONTAINER', 'triage')}"
    return base + ("/" + urllib.parse.quote(name) if name else "") + (f"?{query}" if query else "")


def _blob_headers(**extra):
    return {"Authorization": "Bearer " + token("https://storage.azure.com/"), "x-ms-version": "2023-11-03", **extra}


def get_blob(name):
    return _send(urllib.request.Request(_blob_url(name), headers=_blob_headers()))


def put_blob(name, data, content_type="application/octet-stream"):
    headers = _blob_headers(**{"x-ms-blob-type": "BlockBlob", "Content-Type": content_type})
    _send(urllib.request.Request(_blob_url(name), data=data, method="PUT", headers=headers))


def delete_blob(name):
    _send(urllib.request.Request(_blob_url(name), method="DELETE", headers=_blob_headers()))


def list_blobs(prefix=""):
    q = urllib.parse.urlencode({"restype": "container", "comp": "list", "prefix": prefix})
    xml = _send(urllib.request.Request(_blob_url("", q), headers=_blob_headers())).decode("utf-8-sig")
    return re.findall(r"<Name>([^<]+)</Name>", xml)


# ---- Prompt Shields ----
MAX_CHARS, MAX_DOCS = 10_000, 5  # per request, from the service limits


def shield(documents):
    """[True/False] per document: does Prompt Shields see an attack in it? At most 5 documents and 10,000 characters."""
    assert len(documents) <= MAX_DOCS and sum(map(len, documents)) <= MAX_CHARS
    req = urllib.request.Request(
        os.environ["TRIAGE_SHIELD"].rstrip("/") + "/contentsafety/text:shieldPrompt?api-version=2024-09-01",
        data=json.dumps({"userPrompt": "", "documents": documents}).encode(), method="POST",
        headers={"Authorization": "Bearer " + token("https://cognitiveservices.azure.com"), "Content-Type": "application/json"})
    return [d["attackDetected"] for d in json.loads(_send(req))["documentsAnalysis"]]


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "get":
        data = get_blob(args[0])
        with open(args[1], "wb") as f:
            f.write(data)
        print(f"downloaded {len(data)} bytes")
    elif cmd == "put":
        kind = {"html": "text/html; charset=utf-8", "json": "application/json", "csv": "text/csv; charset=utf-8"}
        with open(args[0], "rb") as f:
            data = f.read()
        put_blob(args[1], data, kind.get(args[1].rsplit(".", 1)[-1], "application/octet-stream"))
        print(f"uploaded {len(data)} bytes")
    elif cmd == "delete":
        delete_blob(args[0])
        print("deleted")
    elif cmd == "list":
        print("\n".join(list_blobs(*args)) or "(empty)")
    else:
        raise SystemExit(__doc__)
