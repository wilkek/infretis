"""Frozen copies of the code the RETIS / MD jobs run with.

The designer is developed in the same checkout it runs from (infretis_packed, inftools_packed).
If run.sh pointed at that checkout, every later edit there would reach a run the next time its
job starts (Restart, requeue, a new round in a new process). Instead, run.sh and md.sh point at a
frozen copy of the *committed* code::

    <run_code root>/infretis-<sha>_inftools-<sha>/infretis/...
                                                 /inftools/...

made once per pair of commits with ``git archive`` (no git history, a few MB) and never changed
afterwards. A run keeps its copy for good: regenerating a started run keeps the code line of its
run.sh (see pages.py); only new runs and runs written anew take the newest copy.

Uncommitted edits in the checkout are not part of a copy, by design. A checkout that is not a git
work tree (a pip install) is used as it is.

The root is the setting ``run_code_dir`` (prefs), default ``<folder of the checkout>/run_code``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional

MARK = "run_code"        # every frozen copy lives below a folder of this name


def _git(root: str, *args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _toplevel(path: str) -> Optional[str]:
    top = _git(path, "rev-parse", "--show-toplevel")
    return os.path.abspath(top) if top else None


def default_root(roots: List[str]) -> str:
    try:
        from . import prefs
        root = prefs.setting("run_code_dir")
    except Exception:       # noqa: BLE001 - prefs are optional here
        root = None
    if root:
        return os.path.abspath(os.path.expanduser(root))
    return os.path.join(os.path.dirname(os.path.abspath(roots[0])), MARK)


def describe(roots: List[str]) -> List[Dict[str, Optional[str]]]:
    """Per code root: its git top level, HEAD and whether it has uncommitted changes."""
    out = []
    for r in roots:
        top = _toplevel(r)
        head = _git(top, "rev-parse", "--short=10", "HEAD") if top else None
        dirty = bool(_git(top, "status", "--porcelain", "--untracked-files=no")) if top else False
        out.append({"root": os.path.abspath(r), "top": top, "head": head, "dirty": dirty})
    return out


def _name(top: str) -> str:
    base = os.path.basename(top.rstrip(os.sep))
    for key in ("infretis", "inftools"):
        if base.startswith(key):
            return key
    return base


def frozen(roots: List[str], root: Optional[str] = None) -> List[str]:
    """The frozen copy of ``roots`` (made now if it does not exist yet); the paths to put on PYTHONPATH.

    Roots that are not git work trees, or whose root is not the top level of their repository, are
    returned unchanged.
    """
    info = describe(roots)
    pin = [i for i in info if i["top"] and i["head"] and i["top"] == i["root"]]
    if not pin:
        return [os.path.abspath(r) for r in roots]
    base = root or default_root(roots)
    tag = "_".join(f"{_name(i['top'])}-{i['head']}" for i in pin)
    dest = os.path.join(base, tag)
    if not os.path.isdir(dest):
        os.makedirs(base, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=".making_", dir=base)
        try:
            for i in pin:
                sub = os.path.join(tmp, _name(i["top"]))
                os.makedirs(sub)
                arch = subprocess.run(["git", "-C", i["top"], "archive", "--format=tar", i["head"]],
                                      capture_output=True, check=True)
                subprocess.run(["tar", "-x", "-C", sub], input=arch.stdout, check=True)
            with open(os.path.join(tmp, "FROZEN.txt"), "w", encoding="utf-8") as fh:
                fh.write("Frozen code of RETIS / MD jobs written by the designer; never edit or delete while a job "
                         "of a run whose run.sh names this folder can still start.\n")
                for i in pin:
                    fh.write(f"{_name(i['top'])}: {i['top']} @ {i['head']}"
                             f"{' (uncommitted edits there are NOT included)' if i['dirty'] else ''}\n")
            try:
                os.rename(tmp, dest)
            except OSError:          # made by someone else meanwhile
                if not os.path.isdir(dest):
                    raise
        finally:
            if os.path.isdir(tmp):
                shutil.rmtree(tmp, ignore_errors=True)
    out = []
    for i in info:
        out.append(os.path.join(dest, _name(i["top"])) if i in pin else i["root"])
    return out


def pinned_line(script_text: str) -> Optional[str]:
    """The code line (export PYTHONPATH=…run_code…) of an existing run.sh / md.sh, if it has a frozen copy."""
    for ln in script_text.splitlines():
        s = ln.strip()
        if s.startswith("export PYTHONPATH=") and f"{os.sep}{MARK}{os.sep}" in s:
            return ln
    return None


def keep_pinned(new_text: str, old_text: str) -> str:
    """``new_text`` (a freshly generated script) with the frozen code line of ``old_text`` kept, if it had one."""
    old = pinned_line(old_text)
    new = pinned_line(new_text)
    if old and new and old != new:
        return new_text.replace(new, old)
    return new_text


def unpin_file(script: str, live_line: str) -> Optional[str]:
    """Switch a job script (run.sh / md.sh) from its frozen copy to the live code before it is submitted.

    ``live_line`` is the code line for the live checkout (generate.code_line("live"): a comment line and the
    export line). The frozen export line and the comment line just above it are replaced; the change is noted in
    adjustments.log next to the script. Returns the name of the copy it used, or None when nothing changed.
    """
    try:
        with open(script, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None
    old = pinned_line(text)
    if not old:
        return None
    lines = text.splitlines(keepends=True)
    i = next(k for k, ln in enumerate(lines) if ln.rstrip("\n") == old)
    start = i - 1 if i > 0 and lines[i - 1].lstrip().startswith("#") and "codepin" in lines[i - 1] else i
    lines[start:i + 1] = [live_line.rstrip("\n") + "\n"]
    tmp = script + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("".join(lines))
    os.replace(tmp, script)
    copy = old.split(f"{os.sep}{MARK}{os.sep}", 1)[1].split(os.sep, 1)[0]
    try:
        import time
        with open(os.path.join(os.path.dirname(script), "adjustments.log"), "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + f"  {os.path.basename(script)}: code switched from the frozen "
                     f"copy {copy} to the live checkout (run_code = live) at submit\n")
    except OSError:
        pass
    return copy
