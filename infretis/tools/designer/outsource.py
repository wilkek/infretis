"""Outsourcing the RETIS runs of a project to another storage area (see ROADMAP.md, section 1.4).

Only the runs move, never the project folder itself: ``transitions/`` and ``transitions_failed/`` go to a
folder the user types in each time (the page asks for it, suggesting ``<last used parent>/<project name>``),
and become symlinks in the project. ``system.json``, the states, ``md/`` and everything else stay where they
are. Absolute paths in run.sh, infretis.toml and the job scripts stay valid through the symlinks.

``transitions_failed/`` moves along (created empty at the target if it does not exist yet): Generate and
"run anew" put old runs aside there with ``shutil.move``, which must stay a rename on the same storage
instead of copying a whole run back.

Safety rules: nothing moves while a SLURM job of the project is queued or running; the target must have
room for the data (+5 % and 1 GB) and the inodes, must not lie inside the project and must not hold
``transitions``/``transitions_failed`` already; a rename is tried first (instant); across quota areas or
filesystems (EXDEV) the data are copied with rsync twice and verified (rsync dry run without differences,
equal numbers of entries and bytes) before the original is deleted and replaced by the symlink. If the
server's working directory is inside a moved folder, it changes into the new place first.

``bring_back`` reverses it; ``warning`` gives the space banner of the page.
"""

from __future__ import annotations

import errno
import glob
import os
import re
import shutil
import subprocess
from typing import Any, Callable, Dict, List, Optional

RUN_DIRS = ("transitions", "transitions_failed")
MARGIN = 1.05
MARGIN_BYTES = 1 << 30
WARN_FREE_BYTES = 10 << 30
WARN_FREE_FRAC = 0.05


def _abs(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path.strip()))


def _real(path: str) -> str:
    return os.path.realpath(_abs(path))


def _within(path: str, root: str) -> bool:
    path, root = _real(path), _real(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _gb(n: float) -> str:
    return f"{n / (1 << 30):.1f} GB"


# ------------------------------------------------------------------ space

def space(path: str) -> Dict[str, Any]:
    """Free and total bytes / inodes of the storage area (quota tree) that holds ``path``
    (the nearest existing parent when ``path`` does not exist yet)."""
    p = _real(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    st = os.statvfs(p)
    total, free = st.f_blocks * st.f_frsize, st.f_bavail * st.f_frsize
    return {"path": p, "total": total, "free": free, "used_frac": 1 - free / total if total else 0.0,
            "inodes_total": st.f_files, "inodes_free": st.f_favail}


def warning(path: str) -> str:
    """'' or a short warning for the page when the storage area of ``path`` is nearly full."""
    try:
        s = space(path)
    except OSError:
        return ""
    msgs = []
    if s["free"] < WARN_FREE_BYTES or s["free"] < WARN_FREE_FRAC * s["total"]:
        msgs.append(f"{_gb(s['free'])} free of {_gb(s['total'])}")
    if s["inodes_total"] and s["inodes_free"] < WARN_FREE_FRAC * s["inodes_total"]:
        msgs.append(f"{s['inodes_free']} of {s['inodes_total']} inodes free")
    if not msgs:
        return ""
    return ("storage nearly full (" + ", ".join(msgs) + "): runs fail when it is full; "
            "outsource the RETIS runs to a larger storage area")


def usage(path: str) -> Dict[str, int]:
    """Apparent size in bytes and number of entries below ``path`` (symlinks not followed)."""
    nbytes, nent = 0, 0
    stack = [path]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    nent += 1
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        else:
                            nbytes += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return {"bytes": nbytes, "entries": nent}


# ------------------------------------------------------------------ jobs

def running_jobs(path: str) -> List[Dict[str, str]]:
    """SLURM jobs of this user, queued or running, with their working directory inside ``path``
    (the project, or the real place of its runs). Empty without SLURM."""
    from infretis.tools.designer import localjobs   # pylint: disable=import-outside-toplevel

    try:
        out = subprocess.run(["squeue", "--me", "-h", "-o", "%i|%j|%T|%Z"], capture_output=True, text=True,
                             timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    out += "".join(f"{j['id']}|{os.path.basename(j['folder'])}|{j['state']}|{j['folder']}\n"
                   for j in (localjobs.state(x["id"]) for x in localjobs.all_jobs()) if j.get("state") in localjobs.ACTIVE)
    roots = {_real(path)}
    jobs = []
    for line in out.splitlines():
        parts = line.split("|", 3)
        if len(parts) == 4 and any(_within(parts[3], r) for r in roots):
            jobs.append({"job": parts[0], "name": parts[1], "state": parts[2], "workdir": parts[3]})
    return jobs


def _project_jobs(project: str, jobs_fn) -> List[Dict[str, str]]:
    """Jobs in the project and in the real places of its (possibly already outsourced) run folders. Jobs inside the
    projects nested in it (the temperatures/<T> members of a temperature series, projects of their own with their own
    runs) are theirs: they do not hold up the runs of this one."""
    seen, out = set(), []
    nested = [os.path.dirname(f) for f in glob.glob(os.path.join(_abs(project), "temperatures", "*", "system.json"))]
    places = [project] + [os.path.join(project, d) for d in RUN_DIRS if os.path.islink(os.path.join(project, d))]
    for p in places:
        for j in jobs_fn(p):
            if j["job"] in seen or (p == project and j.get("workdir") and any(_within(j["workdir"], n) for n in nested)):
                continue
            seen.add(j["job"])
            out.append(j)
    return out


# ------------------------------------------------------------------ status / suggestion

def status(project: str) -> Dict[str, Any]:
    """Where the run folders of the project live now (for the page)."""
    project = _abs(project)
    dirs = {}
    for d in RUN_DIRS:
        p = os.path.join(project, d)
        if os.path.lexists(p):
            link = os.path.islink(p)
            dirs[d] = {"path": p, "outsourced": link, "target": os.path.realpath(p) if link else None}
    outsourced = [d for d, v in dirs.items() if v["outsourced"]]
    return {"project": project, "dirs": dirs, "outsourced": bool(outsourced),
            "target": os.path.dirname(dirs[outsourced[0]]["target"]) if outsourced else None,
            "warning": warning(project)}


def suggestion(project: str) -> str:
    """Suggested folder of the dialog: ``<parent used last time>/<project name>``, '' the first time. In a temperature
    series ``<parent>/<base project name>/<member folder>`` (the layout of "several temperatures": no collisions)."""
    from . import prefs

    parent = prefs.setting("outsource_parent")
    if not parent:
        return ""
    project = _abs(project)
    up = os.path.dirname(project)
    if os.path.basename(up) == "temperatures" and os.path.isfile(os.path.join(os.path.dirname(up), "system.json")):
        return os.path.join(parent, os.path.basename(os.path.dirname(up)), os.path.basename(project))
    if glob.glob(os.path.join(project, "temperatures", "*", "system.json")):
        return os.path.join(parent, os.path.basename(project), os.path.basename(project))
    return os.path.join(parent, os.path.basename(project))


# ------------------------------------------------------------------ plan

def plan(project: str, target: str, jobs_fn=running_jobs) -> Dict[str, Any]:
    """What ``outsource`` would do with the folder the user typed in, and every reason that forbids it
    (``problems``, empty = ok). The page calls this while the user types, to show sizes and free space."""
    project = _abs(project)
    problems: List[str] = []
    out: Dict[str, Any] = {"project": project, "target": None, "moves": [], "problems": problems}
    if not os.path.isfile(os.path.join(project, "system.json")):
        problems.append(f"{project} is not a designer project (no system.json)")
        return out
    if not target or not target.strip():
        problems.append("enter the folder the RETIS runs should move to")
        return out
    if not os.path.isabs(os.path.expanduser(target.strip())):
        problems.append("enter an absolute path (starting with / or ~)")
        return out
    target = _abs(target)
    out["target"] = target
    if _within(target, project):
        problems.append("the folder lies inside the project: choose a folder on another storage area")
    if os.path.exists(target) and not os.path.isdir(target):
        problems.append(f"{target} is a file")
    parent = target
    while not os.path.exists(parent):
        parent = os.path.dirname(parent)
    if not os.access(parent, os.W_OK):
        problems.append(f"no write permission in {parent}")
    already = status(project)["target"]
    if already and _real(already) != _real(target):
        problems.append(f"the RETIS runs are outsourced to {already} already: enter that folder, "
                        "or bring them back first")
    total = {"bytes": 0, "entries": 0}
    for d in RUN_DIRS:
        src, dst = os.path.join(project, d), os.path.join(target, d)
        if os.path.islink(src):
            continue                                   # already outsourced
        if os.path.lexists(dst):
            problems.append(f"{dst} exists already (another project there? choose another folder)")
            continue
        mv = {"dir": d, "src": src, "dst": dst, "create": not os.path.isdir(src)}
        if not mv["create"]:
            mv.update(usage(src))
            total["bytes"] += mv["bytes"]
            total["entries"] += mv["entries"]
        out["moves"].append(mv)
    if not any(not m["create"] for m in out["moves"]) and not problems:
        if all(os.path.islink(os.path.join(project, d)) for d in RUN_DIRS):
            problems.append("the RETIS runs are outsourced already: " + status(project)["target"])
        elif not os.path.isdir(os.path.join(project, "transitions")):
            problems.append("the project has no RETIS runs yet (transitions/): outsource after Generate, "
                            "or keep this folder for later")
    jobs = _project_jobs(project, jobs_fn)
    out["jobs"] = jobs
    if jobs:
        problems.append(f"{len(jobs)} SLURM job(s) of this project still queued or running (" +
                        ", ".join(j["job"] for j in jobs[:5]) + "): stop them or wait")
    out.update(total)
    if not problems:
        sp = space(target)
        out["free"], out["inodes_free"] = sp["free"], sp["inodes_free"]
        out["same_storage"] = os.stat(parent).st_dev == os.stat(project).st_dev
        if sp["free"] < total["bytes"] * MARGIN + MARGIN_BYTES:
            problems.append(f"not enough room in {sp['path']}: {_gb(total['bytes'])} to move, {_gb(sp['free'])} free")
        if sp["inodes_total"] and sp["inodes_free"] < total["entries"] * MARGIN + 1000:
            problems.append(f"not enough inodes in {sp['path']}: {total['entries']} entries, {sp['inodes_free']} free")
    return out


# ------------------------------------------------------------------ move

def _rsync(src: str, dst: str, progress: Callable[[str], None], label: str) -> None:
    cmd = ["rsync", "-aH", "--info=progress2", "--no-inc-recursive", src.rstrip("/") + "/", dst.rstrip("/") + "/"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    buf = ""
    assert proc.stdout is not None
    while True:
        ch = proc.stdout.read(256)
        if not ch:
            break
        buf += ch
        parts = re.split(r"[\r\n]", buf)
        buf = parts[-1]
        for line in parts[:-1]:
            m = re.search(r"(\d+)%", line)
            if m:
                progress(f"{label}: {m.group(1)} %")
    err = proc.stderr.read() if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"rsync failed ({proc.returncode}): {err.strip()[-2000:]}")


def _differences(src: str, dst: str) -> List[str]:
    out = subprocess.run(["rsync", "-aHn", "--delete", "--itemize-changes", src.rstrip("/") + "/",
                          dst.rstrip("/") + "/"], capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def _copy_verify(src: str, dst: str, progress: Callable[[str], None], label: str) -> Dict[str, int]:
    if shutil.which("rsync"):
        _rsync(src, dst, progress, f"{label}: copying")
        _rsync(src, dst, progress, f"{label}: second pass")
        progress(f"{label}: verifying")
        diff = _differences(src, dst)
        if diff:
            raise RuntimeError("copy differs from the original, nothing deleted:\n" + "\n".join(diff[:20]))
    else:
        progress(f"{label}: copying (no rsync: python copy)")
        shutil.copytree(src, dst, symlinks=True)
    a, b = usage(src), usage(dst)
    if a != b:
        raise RuntimeError(f"copy differs from the original ({a} vs {b}), nothing deleted; the copy is in {dst}")
    return a


def _move(src: str, dst: str, progress: Callable[[str], None], force_copy: bool = False) -> Dict[str, Any]:
    """Move directory src to dst (dst must not exist): rename, else copy + verify + delete."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    label = os.path.basename(src.rstrip("/")) or src
    try:
        cwd = os.getcwd()
    except OSError:
        cwd = None
    if not force_copy:
        try:
            os.rename(src, dst)          # a working directory inside src moves along (same inode)
            return {"how": "rename"}
        except OSError as err:
            if err.errno != errno.EXDEV:
                raise
    tmp = dst + ".incoming"
    if os.path.lexists(tmp):
        shutil.rmtree(tmp)
    try:
        info = _copy_verify(src, tmp, progress, label)
    except BaseException:
        progress(f"{label}: copy failed, original kept")
        raise
    os.rename(tmp, dst)
    if cwd and _within(cwd, src):
        os.chdir(os.path.normpath(os.path.join(dst, os.path.relpath(_real(cwd), _real(src)))))
    progress(f"{label}: deleting the original")
    shutil.rmtree(src)
    return {"how": "copy", **info}


def outsource(project: str, target: str, progress: Callable[[str], None] = lambda s: None,
              jobs_fn=running_jobs, force_copy: bool = False) -> Dict[str, Any]:
    """Move transitions/ and transitions_failed/ of the project into ``target`` (typed in by the user) and
    leave symlinks. The parent of ``target`` is remembered for the next suggestion."""
    from . import prefs

    pl = plan(project, target, jobs_fn)
    if pl["problems"]:
        raise ValueError("cannot outsource: " + "; ".join(pl["problems"]))
    os.makedirs(pl["target"], exist_ok=True)
    done = []
    for mv in pl["moves"]:
        if mv["create"]:
            if os.path.lexists(mv["src"]):         # a file or broken link in the way: leave it alone
                raise RuntimeError(f"{mv['src']} exists but is no folder")
            os.makedirs(mv["dst"])
            os.symlink(mv["dst"], mv["src"])
            done.append({"dir": mv["dir"], "how": "created"})
            continue
        res = _move(mv["src"], mv["dst"], progress, force_copy)
        os.symlink(mv["dst"], mv["src"])
        done.append({"dir": mv["dir"], **res})
    prefs.set_setting("outsource_parent", os.path.dirname(pl["target"]))
    progress("done")
    return {"project": pl["project"], "target": pl["target"], "moved": done}


def bring_back(project: str, progress: Callable[[str], None] = lambda s: None, jobs_fn=running_jobs,
               force_copy: bool = False) -> Dict[str, Any]:
    """Reverse of ``outsource``: the run folders come back into the project, the symlinks go."""
    project = _abs(project)
    links = [d for d in RUN_DIRS if os.path.islink(os.path.join(project, d))]
    if not links:
        raise ValueError("the RETIS runs of this project are not outsourced")
    jobs = _project_jobs(project, jobs_fn)
    if jobs:
        raise ValueError(f"{len(jobs)} SLURM job(s) of this project still queued or running")
    need = sum(usage(os.path.realpath(os.path.join(project, d)))["bytes"] for d in links)
    sp = space(project)
    if sp["free"] < need * MARGIN + MARGIN_BYTES:
        raise ValueError(f"not enough room in {sp['path']}: {_gb(need)} needed, {_gb(sp['free'])} free")
    done = []
    for d in links:
        link = os.path.join(project, d)
        real = os.path.realpath(link)
        staging = link + ".returning"
        res = _move(real, staging, progress, force_copy)
        os.unlink(link)
        os.rename(staging, link)
        done.append({"dir": d, "from": real, **res})
        try:
            os.rmdir(os.path.dirname(real))      # the outsource folder, when nothing else is left in it
        except OSError:
            pass
    progress("done")
    return {"project": project, "moved": done}
