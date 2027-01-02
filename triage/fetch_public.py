#!/usr/bin/env python3
"""Download a repository's published advisories without signing in, so nothing unpublished can be included.

  python3 fetch_public.py OWNER/REPO OUT.json
"""
import json
import re
import sys
import urllib.request


def pages(url):
    while url:
        req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "advisory-triage"})
        with urllib.request.urlopen(req, timeout=60) as r:
            yield from json.load(r)
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = m.group(1) if m else None


def fetch(repo, out):
    rows = [a for a in pages(f"https://api.github.com/repos/{repo}/security-advisories?state=published&per_page=100")
            if a.get("state") == "published"]
    with open(out, "w") as f:
        json.dump(rows, f)
    print(f"{len(rows)} published advisories")


if __name__ == "__main__":
    fetch(*sys.argv[1:3])
