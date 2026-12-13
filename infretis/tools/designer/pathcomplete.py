"""Folder completion for the path inputs of the page (the quick input of VS Code's "Open Folder").

``complete(path, base)`` lists the folder part of what was typed, filtered by the last part: case-insensitive prefix
matches first, then substring matches; folders first, then natural order ("run2" before "run10"). Hidden entries only
when the typed part starts with ".". One ``os.scandir`` of one folder, no recursion; a slow mount (/vast) is cut off
after ``timeout`` seconds with what was read by then (``partial``). ``~`` and environment variables are expanded,
relative paths are taken from ``base`` (the open project, else the start folder of the designer).

``shortcuts(...)`` are offered on an empty input: the home folder, the open project, the start folder, the user's
project storage areas (the outsource folder used last, $PROJECT and friends, /vast.mnt/project/<name with the user
id> and the like) and the recent projects.
"""

from __future__ import annotations

import getpass
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

LIMIT = 200
TIMEOUT = 0.8
PROJECT_ROOTS = ("/vast.mnt/project", "/project", "/projects", "/proj")
PROJECT_VARS = ("PROJECT", "PROJECT_DIR", "PROJECTDIR", "PROJECT_HOME")


def expand(path: str, base: str) -> str:
    """~ and $VARS expanded; relative paths from base."""
    p = os.path.expandvars(os.path.expanduser((path or "").strip()))
    return p if os.path.isabs(p) else os.path.join(base or os.getcwd(), p)


def _natural(name: str) -> List[Any]:
    return [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in re.split(r"(\d+)", name.lower()) if x]


def status(full: str) -> Dict[str, str]:
    """What the path stands for, as the hint next to the input says it."""
    full = full.rstrip("/") or "/"
    if os.path.isdir(full):
        if os.path.isfile(os.path.join(full, "system.json")):
            return {"status": "project", "text": "is a project"}
        if not os.access(full, os.W_OK | os.X_OK):
            return {"status": "readonly", "text": "exists, not writable"}
        return {"status": "exists", "text": "exists"}
    if os.path.exists(full):
        return {"status": "file", "text": "is a file"}
    up = os.path.dirname(full)
    for _ in range(64):
        if os.path.isdir(up):
            break
        if os.path.exists(up):
            return {"status": "file", "text": f"{up} is a file"}
        up = os.path.dirname(up)
    if os.access(up, os.W_OK | os.X_OK):
        return {"status": "new", "text": "will be created"}
    return {"status": "readonly", "text": f"not writable ({up})"}


def complete(path: str, base: str, dirs_only: bool = True, limit: int = LIMIT, timeout: float = TIMEOUT) -> Dict[str, Any]:
    """The entries of the folder part of ``path`` that match its last part (see the module doc).

    Returns ``folder`` (absolute), ``typed_dir`` (what the page puts before an entry's name: the typed text up to its
    last "/"), ``prefix``, ``entries`` [{name, dir, is_project, link}], ``more`` (matches left out by ``limit``),
    ``partial`` (the folder was cut off by the timeout), ``error`` (the folder does not exist or cannot be read) and
    the ``status`` / ``text`` of the whole path (exists, project, new, readonly, file)."""
    path = path or ""
    limit = max(1, min(int(limit or LIMIT), 2000))
    typed = path.strip()
    if typed in ("~",) or re.fullmatch(r"\$\{?\w+\}?", typed):
        typed += "/"                     # "~" and "$HOME" stand for the folder itself
    cut = typed.rfind("/")
    typed_dir, prefix = (typed[:cut + 1], typed[cut + 1:]) if cut >= 0 else ("", typed)
    folder = expand(typed_dir, base) if typed_dir else (base or os.getcwd())
    out: Dict[str, Any] = {"folder": os.path.normpath(folder), "typed_dir": typed_dir, "prefix": prefix, "entries": [],
                           "more": 0, "partial": False, "error": None}
    out.update(status(expand(typed, base)) if typed else {"status": "", "text": ""})
    if not os.path.isdir(folder):
        out["error"] = f"no such folder: {out['folder']}" if not os.path.exists(folder) else f"not a folder: {out['folder']}"
        return out
    low = prefix.lower()
    hidden = prefix.startswith(".")
    stop = time.monotonic() + timeout
    raw, partial, err = _listing(folder, stop)
    if err:
        out["error"] = f"cannot read {out['folder']}: {err}"
        return out
    out["partial"] = partial
    found = []
    for name, is_dir, link in raw:
        if name.startswith(".") and not hidden:
            continue
        n = name.lower()
        rank = 0 if n.startswith(low) else 1 if low and low in n else None
        if rank is None or (dirs_only and not is_dir):
            continue
        found.append((rank, not is_dir, _natural(name), name, is_dir, link))
    found.sort()
    out["more"] = max(0, len(found) - limit)
    for _, _, _, name, is_dir, link in found[:limit]:
        proj = is_dir and _is_project(os.path.join(folder, name), stop + timeout)
        out["entries"].append({"name": name, "dir": is_dir, "is_project": proj, "link": link})
    return out


_LISTINGS: Dict[str, Tuple[float, float, List[Tuple[str, bool, bool]]]] = {}   # folder -> (mtime, when, entries)
_PROJECTS: Dict[str, Tuple[float, bool]] = {}                                  # folder -> (when, holds system.json)
CACHE_AGE = 20.0


def _listing(folder: str, stop: float) -> Tuple[List[Tuple[str, bool, bool]], bool, str]:
    """(name, is folder, is link) of every entry of ``folder``, cut off at ``stop`` (then partial and not cached);
    a complete listing is reused while the folder's mtime stays and it is younger than CACHE_AGE (typing in the same
    folder lists it once)."""
    try:
        mtime = os.stat(folder).st_mtime
    except OSError as err:
        return [], False, err.strerror or str(err)
    hit = _LISTINGS.get(folder)
    if hit and hit[0] == mtime and time.monotonic() - hit[1] < CACHE_AGE:
        return hit[2], False, ""
    raw, partial = [], False
    try:
        with os.scandir(folder) as it:
            for ent in it:
                if time.monotonic() > stop:
                    partial = True
                    break
                try:
                    is_dir = ent.is_dir()
                except OSError:
                    is_dir = False
                raw.append((ent.name, is_dir, ent.is_symlink()))
    except OSError as err:
        return [], False, err.strerror or str(err)
    if not partial:
        if len(_LISTINGS) > 256:
            _LISTINGS.clear()
        _LISTINGS[folder] = (mtime, time.monotonic(), raw)
    return raw, partial, ""


def _is_project(path: str, stop: float) -> bool:
    hit = _PROJECTS.get(path)
    if hit and time.monotonic() - hit[0] < CACHE_AGE:
        return hit[1]
    if time.monotonic() > stop:
        return False
    yes = os.path.isfile(os.path.join(path, "system.json"))
    if len(_PROJECTS) > 4096:
        _PROJECTS.clear()
    _PROJECTS[path] = (time.monotonic(), yes)
    return yes


def project_spaces(timeout: float = TIMEOUT) -> List[str]:
    """Folders on project storage the user can write to: the outsource folder used last, $PROJECT and friends, and
    the folders under the usual project roots whose name holds the user name (e.g. /vast.mnt/project/phys-<id>)."""
    from . import prefs

    out: List[str] = []

    def add(p: Optional[str]) -> None:
        if p and os.path.isdir(p) and os.access(p, os.W_OK | os.X_OK) and os.path.realpath(p) not in map(os.path.realpath, out):
            out.append(os.path.normpath(p))

    last = prefs.setting("outsource_parent")
    add(last)
    for v in PROJECT_VARS:
        add(os.environ.get(v))
    try:
        user = getpass.getuser()
    except Exception:  # pylint: disable=broad-except
        user = ""
    stop = time.monotonic() + timeout
    for root in PROJECT_ROOTS if user else ():
        if time.monotonic() > stop or not os.path.isdir(root):
            continue
        try:
            with os.scandir(root) as it:
                for ent in it:
                    if user in ent.name:
                        add(ent.path)
                    if time.monotonic() > stop:
                        break
        except OSError:
            continue
    return out


def shortcuts(project: str, start: str) -> List[Dict[str, str]]:
    """The shortcuts of an empty path input: label + absolute path, each folder once."""
    from . import prefs

    out: List[Dict[str, str]] = []
    seen = set()

    def add(label: str, p: Optional[str], kind: str) -> None:
        if not p or not os.path.isdir(p):
            return
        key = os.path.realpath(p)
        if key in seen:
            return
        seen.add(key)
        out.append({"label": label, "path": os.path.normpath(p), "kind": kind})

    add("~ home", os.path.expanduser("~"), "home")
    add("open project", project, "project")
    add("start folder", start, "start")
    add("last outsource folder", prefs.setting("outsource_parent"), "space")
    for p in project_spaces():
        add("project space", p, "space")
    try:
        recent = [r.get("path") for r in prefs.recent()][:6]
    except Exception:  # pylint: disable=broad-except
        recent = []
    for p in recent:
        add("recent", p, "recent")
    return out
