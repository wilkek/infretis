"""Old folders InfRETISsimo keeps aside when it writes something anew, listed and deleted on request.

Writing a run anew moves its folder to ``transitions_failed/<run>_<time>``, redoing a finished state MD moves it
to ``md_old/<state>_<time>`` and an MD of another setup goes to ``md/<state>/md_partial_old``. Nothing reads them
again: they only keep the old paths for a look back, and on a full disk they are the first thing to go. The file
explorer lists them for the project and its temperature members (🗑 Old files) and deletes the checked ones.

Only folders on this list are ever deleted: a path from the page is checked against the list computed here.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import time
from typing import Any, Dict, List

ASIDE = (("transitions_failed", "run"), ("md_old", "MD"))
STAMP = re.compile(r"^(?P<name>.+)_(?P<stamp>\d{8}-\d{6})$")


def tree_size(path: str) -> Dict[str, int]:
    """Bytes and files below ``path`` (symlinks inside are not followed and count as their own small size)."""
    nbytes, nfiles = 0, 0
    for root, dirs, files in os.walk(path):
        for name in files + [d for d in dirs if os.path.islink(os.path.join(root, d))]:
            try:
                nbytes += os.lstat(os.path.join(root, name)).st_size
                nfiles += 1
            except OSError:
                continue
    return {"bytes": nbytes, "files": nfiles}


def _members(workdir: str) -> List[Dict[str, Any]]:
    from infretis.tools.designer import temperature as TS   # pylint: disable=import-outside-toplevel

    try:
        return TS.members(TS.base_of(workdir))
    except (OSError, ValueError, KeyError):
        return [{"workdir": os.path.abspath(workdir), "name": os.path.basename(os.path.abspath(workdir)), "T": None,
                 "base": True}]


def old_entries(workdir: str, sizes: bool = True) -> List[Dict[str, Any]]:
    """Every folder kept aside in the project of ``workdir`` and its temperature members:
    {path, kind (run | MD | MD piece), name, put_aside (time it was put aside, from its name or mtime),
    member, T, bytes, files}."""
    out = []
    for m in _members(workdir):
        wd = m["workdir"]
        found = []
        for sub, kind in ASIDE:
            root = os.path.join(wd, sub)
            if not os.path.isdir(root):
                continue
            for n in sorted(os.listdir(root)):
                p = os.path.join(root, n)
                if os.path.isdir(p) and not os.path.islink(p):
                    found.append((p, kind, n))
        for p in sorted(glob.glob(os.path.join(wd, "md", "*", "md_partial_old"))):
            if os.path.isdir(p) and not os.path.islink(p):
                found.append((p, "MD piece", os.path.basename(os.path.dirname(p))))
        for p, kind, n in found:
            mt = STAMP.match(n)
            try:
                when = time.mktime(time.strptime(mt["stamp"], "%Y%m%d-%H%M%S")) if mt else os.path.getmtime(p)
            except (OSError, ValueError):
                when = None
            e = {"path": p, "kind": kind, "name": mt["name"] if mt else n, "put_aside": when,
                 "member": m.get("name"), "T": m.get("T"), "base": bool(m.get("base"))}
            if sizes:
                e.update(tree_size(p))
            out.append(e)
    return out


def delete_old(workdir: str, paths: List[str], dry: bool = True) -> Dict[str, Any]:
    """Delete the given folders, each of which must be on ``old_entries`` of this project (else nothing is deleted).
    A folder with a queued or running job is skipped. Returns {deleted: [...], skipped: {path: why}, bytes}."""
    from infretis.tools.designer import generate as gen   # pylint: disable=import-outside-toplevel

    known = {e["path"]: e for e in old_entries(workdir, sizes=False)}
    bad = [p for p in paths if p not in known]
    if bad:
        raise ValueError("not an old folder of this project (nothing deleted): " + ", ".join(bad))
    deleted, skipped, total = [], {}, 0
    for p in paths:
        act = gen.job_active(p) if os.path.isfile(os.path.join(p, "job.txt")) else None
        if act:
            skipped[p] = f"job {act['job']} is {act['state'].lower()}"
            continue
        total += tree_size(p)["bytes"]
        if not dry:
            shutil.rmtree(p)
        deleted.append(p)
    return {"deleted": deleted, "skipped": skipped, "bytes": total, "dry": dry}
