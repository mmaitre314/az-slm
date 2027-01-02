#!/usr/bin/env python3
"""The maintainer's side of the triage: hand the advisories over and fetch the report, with no AI assistant in between.

  python3 triage/export.py upload OWNER/REPO RESOURCE_GROUP    # GitHub -> private container
  python3 triage/export.py report RESOURCE_GROUP [FOLDER]      # newest report -> your computer

Run it on your own computer or in Azure Cloud Shell, signed in with `gh auth login` and `az login`. Being Owner isn't
enough to read or write files in a storage account, so the first run gives your own account the role "Storage Blob
Data Contributor" on this one container.
"""
import collections
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ROLE = "Storage Blob Data Contributor"
CONTAINER = "triage"
WAIT = 15  # seconds between two looks at a new role


def run(*cmd, check=True):
    exe = shutil.which(cmd[0])
    if not exe:
        sys.exit(f"{cmd[0]} isn't installed, or isn't on the PATH")
    p = subprocess.run([exe, *cmd[1:]], capture_output=True)
    if check and p.returncode:
        sys.exit(f"{' '.join(cmd[:3])} failed:\n{p.stderr.decode(errors='replace').strip()}")
    return p


def blob(action, account, *args, check=True):
    return run("az", "storage", "blob", action, "--auth-mode", "login", "--account-name", account, "--container-name", CONTAINER, *args, check=check)


def names(account):
    """Names of all files in the container, or None if the signed-in account may not see them."""
    p = blob("list", account, "--output", "json", check=False)
    if p.returncode == 0:
        return [b["name"] for b in json.loads(p.stdout)]
    if b"required permissions" in p.stderr or b"AuthorizationPermissionMismatch" in p.stderr:
        return None
    sys.exit("az storage blob list failed:\n" + p.stderr.decode(errors="replace").strip())


def open_storage(group):
    """The name of the triage storage account, once the signed-in account has access to the container."""
    accounts = json.loads(run("az", "storage", "account", "list", "--resource-group", group, "--output", "json").stdout)
    accounts = [a for a in accounts if (a.get("tags") or {}).get("azslm-shared") == "triage"]
    if len(accounts) != 1:
        sys.exit("found no storage account tagged azslm-shared=triage in this resource group: deploy infra/triage.bicep first, and check `az account show`")
    account = accounts[0]["name"]
    if names(account) is None:
        me = json.loads(run("az", "ad", "signed-in-user", "show", "--output", "json").stdout)["id"]
        print(f'Giving your account the role "{ROLE}" on the container. This usually takes a minute or two ...', flush=True)
        run("az", "role", "assignment", "create", "--assignee-object-id", me, "--assignee-principal-type", "User", "--role", ROLE,
            "--scope", f"{accounts[0]['id']}/blobServices/default/containers/{CONTAINER}", "--output", "none")
        for _ in range(40):
            time.sleep(WAIT)
            if names(account) is not None:
                break
        else:
            sys.exit("The role isn't active yet. Run the same command again in a few minutes.")
    return account


def fetch(repo):
    """All advisories of a repository with the maintainer's own GitHub login, and how many there are of each kind."""
    data = run("gh", "api", "--paginate", f"repos/{repo}/security-advisories?per_page=100").stdout
    text, dec, pos, states = data.decode("utf-8"), json.JSONDecoder(), 0, collections.Counter()
    while text[pos:].strip():  # one list per page
        pos += len(text[pos:]) - len(text[pos:].lstrip())
        page, pos = dec.raw_decode(text, pos)
        states.update(a["state"] for a in page)
    return data, f"{sum(states.values())} advisories: {', '.join(f'{n} {s}' for s, n in states.most_common())}"


def upload(repo, group):
    data, what = fetch(repo)
    account = open_storage(group)
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d, "advisories.json")
        path.write_bytes(data)
        blob("upload", account, "--name", "advisories.json", "--file", str(path), "--overwrite", "--no-progress", "--output", "none")
    print(f"Uploaded {what}. The triage reads the ones in triage and draft.")


def report(group, folder="."):
    account = open_storage(group)
    found = [n for n in names(account) if n.startswith("results-") and n.endswith(("/report.html", "/report.csv"))]
    if not found:
        sys.exit("no report yet")
    day = max(n.split("/")[0] for n in found)
    for n in [n for n in found if n.startswith(day + "/")]:
        path = pathlib.Path(folder, n.replace("/", "-")).resolve()
        blob("download", account, "--name", n, "--file", str(path), "--no-progress", "--output", "none")
        print(path)


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "upload":
        upload(*args[1:])
    elif len(args) in (2, 3) and args[0] == "report":
        report(*args[1:])
    else:
        sys.exit(__doc__)
