"""Local jobs: md.sh / run.sh as background processes on a machine without SLURM (a laptop with Linux or WSL).

InfRETISsimo submits with ``sbatch`` when it finds it. Without it (or with ``INFRETISSIMO_JOBS=local``) every
job becomes a detached launcher process (``python -m infretis.tools.designer.localjobs run <id>``) that

- waits for the jobs it depends on to end well (as ``--dependency=afterok``); when one of them fails or is
  cancelled it never starts and says so (as SLURM's ``DependencyNeverSatisfied``);
- waits until enough cores are free: the ``#SBATCH --cpus-per-task`` of the running local jobs together stay
  within the cores of the machine (a job that needs more than the machine has runs alone);
- runs ``bash <script>`` in its folder, output in ``slurm-<id>.log`` as on the cluster, with ``SLURM_JOB_ID``
  and ``SLURM_CPUS_PER_TASK`` set, and records the exit code.

The job id goes to ``job.txt`` as for SLURM, so the status, the failure box and the diagnosis of the pages
work unchanged. Jobs are kept in ``<prefs>/local_jobs/<id>.json`` (prefs: ``~/.infretis_designer`` or
``$INFRETISSIMO_PREFS``). Stop ends the job's whole process group (SIGTERM, as scancel); infretis keeps
restart.toml, so Restart resumes. ``#SBATCH --time`` and ``--mem`` do not apply locally.

States as in sacct: PENDING (waiting for its dependencies or for cores), RUNNING, COMPLETED, FAILED,
CANCELLED. A job whose launcher is gone without a word (machine restarted) counts as FAILED.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

ACTIVE = ("PENDING", "RUNNING")
POLL = float(os.environ.get("INFRETISSIMO_LOCAL_POLL") or 5.0)   # seconds between the launcher's checks while it waits


# ----------------------------------------------------------------------------- where and which
def jobs_dir() -> str:
    base = os.environ.get("INFRETISSIMO_PREFS") or os.path.join(os.path.expanduser("~"), ".infretis_designer")
    d = os.path.join(base, "local_jobs")
    os.makedirs(d, exist_ok=True)
    return d


def use_local() -> bool:
    """Local jobs: INFRETISSIMO_JOBS=local, or (auto) no sbatch on this machine."""
    mode = (os.environ.get("INFRETISSIMO_JOBS") or "auto").strip().lower()
    if mode == "local":
        return True
    if mode == "slurm":
        return False
    return shutil.which("sbatch") is None


def _path(jid: int) -> str:
    return os.path.join(jobs_dir(), f"{int(jid)}.json")


def is_local(jid: Any) -> bool:
    try:
        return os.path.isfile(_path(int(jid)))
    except (TypeError, ValueError):
        return False


class _Lock:
    """One process at a time changes the registry (submission ids, the core count at a start)."""

    def __enter__(self):
        self.fh = open(os.path.join(jobs_dir(), ".lock"), "w", encoding="utf-8")   # pylint: disable=consider-using-with
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


def _read(jid: int) -> Optional[Dict[str, Any]]:
    try:
        with open(_path(jid), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write(job: Dict[str, Any]) -> None:
    tmp = _path(job["id"]) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(job, fh, indent=1)
    os.replace(tmp, _path(job["id"]))


def _update(jid: int, **changes: Any) -> Dict[str, Any]:
    job = _read(jid) or {"id": int(jid)}
    job.update(changes)
    _write(job)
    return job


def all_jobs() -> List[Dict[str, Any]]:
    out = []
    for f in os.listdir(jobs_dir()):
        if re.fullmatch(r"\d+\.json", f):
            job = _read(int(f[:-5]))
            if job:
                out.append(job)
    return sorted(out, key=lambda j: j["id"])


# ----------------------------------------------------------------------------- processes
def _start_ticks(pid: int) -> Optional[int]:
    """Start time of a process (field 22 of /proc/<pid>/stat), to tell it from a later one with the same pid."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            return int(fh.read().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _alive(pid: Optional[int], ticks: Optional[int]) -> bool:
    """The process runs (a zombie, ended but not yet collected by its parent, does not count)."""
    if not pid:
        return False
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="utf-8") as fh:
            rest = fh.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return False
    return rest[0] != "Z" and (ticks is None or int(rest[19]) == ticks)


def state(jid: Any) -> Dict[str, Any]:
    """The job with its current state; a launcher that is gone without recording an end counts as FAILED."""
    job = _read(int(jid))
    if job is None:
        return {}
    if job.get("state") in ACTIVE and not job.get("reason") and not _alive(job.get("launcher"), job.get("launcher_ticks")):
        job = _update(job["id"], state="FAILED", ended=time.time(),
                      note="the job's process is gone without an exit code (machine restarted or process killed)")
    return job


def info(jid: Any) -> Dict[str, Any]:
    """What generate.slurm_info reads from sacct: state, exit_code, elapsed."""
    job = state(jid)
    if not job:
        return {}
    t0, t1 = job.get("started"), job.get("ended") or (time.time() if job.get("state") == "RUNNING" else None)
    elapsed = ""
    if t0 and t1:
        s = int(t1 - t0)
        elapsed = f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
    st = job.get("state", "")
    return {"state": st + (f" ({job['reason']})" if st == "PENDING" and job.get("reason") else ""),
            "exit_code": f"{job['exit_code']}:0" if job.get("exit_code") is not None else "", "elapsed": elapsed,
            "local": True, "pid": job.get("pid"), "note": job.get("note", "")}


def never_starts(jid: Any) -> str:
    """'DependencyNeverSatisfied' for a pending job one of whose dependencies failed or was cancelled."""
    job = state(jid)
    return job.get("reason", "") if job.get("state") == "PENDING" else ""


def _cpus(folder: str, script: str) -> int:
    try:
        with open(os.path.join(folder, script), encoding="utf-8") as fh:
            for ln in fh:
                m = re.match(r"#SBATCH\s+--cpus-per-task[=\s]+(\d+)", ln)
                if m:
                    return int(m.group(1))
    except OSError:
        pass
    return 1


def _deps(extra: Iterable[str]) -> List[int]:
    deps: List[int] = []
    for arg in extra or []:
        m = re.match(r"--dependency=afterok:([\d:]+)$", arg)
        if m:
            deps += [int(x) for x in m.group(1).split(":") if x]
    return deps


# ----------------------------------------------------------------------------- submit / cancel
def submit(script: str, folder: str, extra: Optional[List[str]] = None) -> Tuple[int, str]:
    """Queue ``bash <script>`` in ``folder`` as a local job; returns (id, message)."""
    folder = os.path.abspath(folder)
    deps = _deps(extra or [])
    with _Lock():
        last = max([j["id"] for j in all_jobs()] + [0])
        jid = max(int(time.time()), last + 1)
        job = {"id": jid, "folder": folder, "script": script, "cpus": _cpus(folder, script), "deps": deps,
               "state": "PENDING", "submitted": time.time()}
        _write(job)
    with open(os.path.join(folder, "job.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{jid}\n")
    env = dict(os.environ)
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", "..", ".."))   # the checkout holding infretis/
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.Popen([sys.executable, "-m", "infretis.tools.designer.localjobs", "run", str(jid)],   # pylint: disable=consider-using-with
                            cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)
    _update(jid, launcher=proc.pid, launcher_ticks=_start_ticks(proc.pid), pgid=proc.pid)
    # collect the launcher when it ends (no zombies in a long-running InfRETISsimo server)
    threading.Thread(target=proc.wait, daemon=True, name=f"localjob-{jid}").start()
    return jid, f"submitted job {jid} (local)" + (f", after job{'s' if len(deps) > 1 else ''} "
                                                   f"{', '.join(map(str, deps))}" if deps else "")


def cancel(jids: Iterable[Any]) -> List[int]:
    """Stop local jobs: a pending one is marked cancelled, a running one gets SIGTERM for its whole process group."""
    done = []
    for jid in jids:
        job = state(jid)
        if not job or job.get("state") not in ACTIVE:
            continue
        _update(job["id"], cancel=True)
        pgid = job.get("pgid")
        if pgid and _alive(job.get("launcher"), job.get("launcher_ticks")):
            try:
                os.killpg(int(pgid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        if job.get("state") == "PENDING" or not _alive(job.get("launcher"), job.get("launcher_ticks")):
            _update(job["id"], state="CANCELLED", ended=time.time())
        done.append(int(job["id"]))
    return done


def active_folders() -> List[str]:
    """Folders of the local jobs that are queued or running (as squeue --me %Z)."""
    return [j["folder"] for j in (state(x["id"]) for x in all_jobs()) if j.get("state") in ACTIVE]


# ----------------------------------------------------------------------------- the launcher
def _may_start(job: Dict[str, Any]) -> Tuple[bool, str]:
    """(start now?, reason to wait or never start)."""
    for d in job.get("deps") or []:
        dep = state(d) if is_local(d) else {"state": "COMPLETED"}
        st = dep.get("state", "")
        if st in ACTIVE:
            return False, ""
        if st != "COMPLETED":
            return False, "DependencyNeverSatisfied"
    ncpu = os.cpu_count() or 1
    others = [state(j["id"]) for j in all_jobs() if j["id"] != job["id"]]
    busy = sum(j.get("cpus", 1) for j in others if j.get("state") == "RUNNING")
    # first come, first served: an older job that could start waits in front
    older = [j for j in others if j.get("state") == "PENDING" and j["id"] < job["id"] and not j.get("reason")
             and all(state(d).get("state") == "COMPLETED" for d in j.get("deps") or [] if is_local(d))]
    if older:
        return False, ""
    return (busy == 0 or busy + job.get("cpus", 1) <= ncpu), ""


def run(jid: int) -> int:
    """The launcher of one job (runs detached, in the job's folder)."""
    stop = {"flag": False}

    def on_term(*_):
        stop["flag"] = True
    signal.signal(signal.SIGTERM, on_term)
    while True:
        job = state(jid)
        if not job or job.get("cancel") or stop["flag"]:
            _update(jid, state="CANCELLED", ended=time.time())
            return 0
        with _Lock():
            go, reason = _may_start(job)
            if go:
                _update(jid, state="RUNNING", started=time.time())
        if go:
            break
        if reason:   # stays pending for ever, as in SLURM; Restart / Stop take it from there
            _update(jid, reason=reason)
            return 0
        time.sleep(POLL)
    env = dict(os.environ, SLURM_JOB_ID=str(jid), SLURM_CPUS_PER_TASK=str(job.get("cpus", 1)))
    with open(os.path.join(job["folder"], f"slurm-{jid}.log"), "ab") as log:
        proc = subprocess.Popen(["bash", job["script"]], cwd=job["folder"], env=env, stdin=subprocess.DEVNULL,  # pylint: disable=consider-using-with
                                stdout=log, stderr=subprocess.STDOUT)
        _update(jid, pid=proc.pid)
        while True:
            try:
                rc = proc.wait()
                break
            except InterruptedError:
                continue
    cancelled = stop["flag"] or bool((_read(jid) or {}).get("cancel"))
    st = "CANCELLED" if cancelled else ("COMPLETED" if rc == 0 else "FAILED")
    _update(jid, state=st, exit_code=rc if rc >= 0 else 128 - rc, ended=time.time())
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 2 and argv[0] == "run":
        return run(int(argv[1]))
    if argv and argv[0] == "list":
        for j in all_jobs():
            j = state(j["id"])
            print(j["id"], j.get("state"), j.get("reason", ""), j.get("folder"), j.get("script"))
        return 0
    print("usage: python -m infretis.tools.designer.localjobs run <id> | list", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
