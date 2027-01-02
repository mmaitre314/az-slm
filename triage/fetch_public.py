#!/usr/bin/env python3
"""Download a repository's published advisories without signing in, so nothing unpublished can be included.

  python3 fetch_public.py OWNER/REPO OUT.json
"""
import json
import re
import sys

import check


def pages(url):
    while url:
        data, headers = check.get(url, {"Accept": "application/vnd.github+json"})
        yield from json.loads(data)
        m = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link") or "")
        url = m.group(1) if m else None


def fetch(repo, out):
    rows = [a for a in pages(f"https://api.github.com/repos/{repo}/security-advisories?state=published&per_page=100")
            if a.get("state") == "published"]
    with open(out, "w") as f:
        json.dump(rows, f)
    print(f"{len(rows)} published advisories")


if __name__ == "__main__":
    fetch(*sys.argv[1:3])
