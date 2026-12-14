"""What InfRETISsimo remembers between sessions (see ROADMAP.md, section 1.3).

``~/.infretis_designer/last.json`` (per user, not per server process, so it survives restarts and a
change of login node) holds the last project, the recent projects and, per project, the last page and
selection::

    {"last": "/path/to/project",
     "projects": {"/path/to/project": {"page": "retis", "selection": {"run": "A_to_B", "T": 300},
                                       "seen": 1765540000.0}},
     "settings": {"outsource_parent": "/vast.mnt/project/<group>/designer_runs"}}

Start rules (``start_project``): an explicit project (``infretissimo play`` inside a project folder,
``--workdir``) wins; otherwise the last project if its folder still holds a ``system.json``; otherwise
none, and the page shows the landing page. ``?home`` in the URL also shows the landing page; that is
decided by the page, not here.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Any, Dict, List, Optional

MAX_RECENT = 12
PAGES = {"scheme", "md", "retis", "cv", "predictive", "rates"}


def prefs_dir() -> str:
    return os.environ.get("INFRETISSIMO_PREFS") or os.path.join(os.path.expanduser("~"), ".infretis_designer")


def prefs_file() -> str:
    return os.path.join(prefs_dir(), "last.json")


def is_project(path: str) -> bool:
    return bool(path) and os.path.isfile(os.path.join(path, "system.json"))


def load() -> Dict[str, Any]:
    """The stored state; an empty one when the file is missing or broken (never raises)."""
    try:
        with open(prefs_file(), encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError
    except (OSError, ValueError):
        return {"last": None, "projects": {}, "settings": {}}
    data.setdefault("last", None)
    for key in ("projects", "settings"):
        if not isinstance(data.get(key), dict):
            data[key] = {}
    return data


def setting(name: str, default: Any = None) -> Any:
    """A user setting that is not tied to a project (e.g. ``outsource_parent``, the suggestion of the outsource dialog)."""
    return load()["settings"].get(name, default)


def set_setting(name: str, value: Any) -> None:
    data = load()
    if value is None:
        data["settings"].pop(name, None)
    else:
        data["settings"][name] = value
    _save(data)


def _save(data: Dict[str, Any]) -> None:
    """Atomic write (two servers on two login nodes may write at the same time: last one wins)."""
    os.makedirs(prefs_dir(), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=prefs_dir(), prefix=".last.", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
        os.replace(tmp, prefs_file())
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _prune(data: Dict[str, Any]) -> None:
    projs = data["projects"]
    if len(projs) > MAX_RECENT:
        keep = sorted(projs, key=lambda p: projs[p].get("seen", 0), reverse=True)[:MAX_RECENT]
        data["projects"] = {p: projs[p] for p in keep}
    if data.get("last") not in data["projects"]:
        data["last"] = None


def remember(project: str, page: Optional[str] = None, selection: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Record that ``project`` is open (on ``page`` with ``selection``); returns its entry."""
    project = os.path.abspath(os.path.expanduser(project))
    data = load()
    ent = data["projects"].setdefault(project, {})
    if page is not None:
        if page not in PAGES:
            raise ValueError(f"unknown page {page!r}")
        ent["page"] = page
    if selection is not None:
        ent["selection"] = {k: v for k, v in selection.items() if v is not None}
    ent["seen"] = time.time()
    data["last"] = project
    _prune(data)
    _save(data)
    return ent


def forget(project: str) -> None:
    project = os.path.abspath(os.path.expanduser(project))
    data = load()
    data["projects"].pop(project, None)
    if data.get("last") == project:
        data["last"] = None
    _save(data)


def entry(project: str) -> Dict[str, Any]:
    """Last page and selection of a project ({} when never opened)."""
    return dict(load()["projects"].get(os.path.abspath(os.path.expanduser(project)), {}))


def recent() -> List[Dict[str, Any]]:
    """Recent projects, newest first, with ``exists`` (folder still holds a system.json)."""
    data = load()
    out = []
    for path, ent in sorted(data["projects"].items(), key=lambda kv: kv[1].get("seen", 0), reverse=True):
        out.append({"path": path, "page": ent.get("page"), "seen": ent.get("seen"), "exists": is_project(path)})
    return out


def start_project(explicit: Optional[str] = None) -> Dict[str, Any]:
    """Which project the page opens at start and on which page.

    Returns ``{"project": path or None, "page": ..., "selection": ..., "reason": ...}``; ``project`` None
    means: show the landing page. ``explicit`` is a folder named on the command line or the working
    directory of ``infretissimo play``; it counts only when it is a project (holds system.json).
    """
    if explicit:
        path = os.path.abspath(os.path.expanduser(explicit))
        if is_project(path):
            ent = entry(path)
            return {"project": path, "page": ent.get("page", "scheme"), "selection": ent.get("selection", {}),
                    "reason": "named at start"}
    data = load()
    last = data.get("last")
    if last and is_project(last):
        ent = data["projects"].get(last, {})
        return {"project": last, "page": ent.get("page", "scheme"), "selection": ent.get("selection", {}),
                "reason": "last project"}
    if last:
        return {"project": None, "page": None, "selection": {}, "reason": f"last project {last} is gone"}
    return {"project": None, "page": None, "selection": {}, "reason": "first start"}
