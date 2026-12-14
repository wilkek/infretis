"""Several cores for InfRETISsimo's server: the read-only computations of the page in worker processes.

The server answers every request in a thread of its own, but Python runs one thread at a time (the GIL): the
status of the runs, the MDs, the MD statistics and a RETIS sheet, asked for together by one page refresh, queued
behind each other on one core however many the server's job had. They now run in a pool of worker processes,
one per core of the job (SLURM: the cores it was given, at most 16; elsewhere at most 4, a login node is shared;
``INFRETISSIMO_WORKERS`` sets it), so they run side by side. The pool starts at the first such request and stays.

Only computations that read the project go here: whatever keeps state in the server (jobs, submits, locks) stays
in the server process. Workers call functions by module and name (``run("infretis.tools.designer.generate",
"status", system, wd)``); a broken pool (a worker killed) is started anew and the call is made in the server.
The workers load the code at their start: ⟳ Server (encore) brings new code to them as well. ⟳ Server replaces the
server process in place (exec, same pid): ``shutdown`` ends the workers first, and ``reap_leftovers`` ends those an
earlier image of the process left behind (they would wait for work for ever, ~80 MB each).
"""

from __future__ import annotations

import importlib
import multiprocessing as mp
import os
import signal
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Dict, Optional

_POOL: Optional[ProcessPoolExecutor] = None
_LOCK = threading.Lock()


def cores() -> int:
    """Worker processes: INFRETISSIMO_WORKERS, else the cores this process may use (SLURM job: at most 16, elsewhere
    at most 4)."""
    env = os.environ.get("INFRETISSIMO_WORKERS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    return max(1, min(n, 16 if os.environ.get("SLURM_JOB_ID") else 4))


def _call(module: str, name: str, args: tuple, kwargs: dict) -> Any:
    return getattr(importlib.import_module(module), name)(*args, **kwargs)


def pool() -> Optional[ProcessPoolExecutor]:
    """The pool (None with one core: everything runs in the server process)."""
    global _POOL   # pylint: disable=global-statement
    with _LOCK:
        if _POOL is None and cores() > 1:
            _POOL = ProcessPoolExecutor(max_workers=cores(), mp_context=mp.get_context("spawn"))
            print(f"compute: {cores()} worker processes", flush=True)
        return _POOL


def run(module: str, name: str, *args: Any, **kwargs: Any) -> Any:
    """``module.name(*args, **kwargs)`` in a worker process; in this process without a pool or when it broke."""
    global _POOL   # pylint: disable=global-statement
    p = pool()
    if p is None:
        return _call(module, name, args, kwargs)
    try:
        return p.submit(_call, module, name, args, kwargs).result()
    except BrokenProcessPool:
        with _LOCK:
            if _POOL is p:
                _POOL = None
        return _call(module, name, args, kwargs)


def shutdown() -> None:
    """End the pool and its worker processes now (before the server replaces itself)."""
    global _POOL   # pylint: disable=global-statement
    with _LOCK:
        p, _POOL = _POOL, None
    if p is None:
        return
    procs = list((getattr(p, "_processes", None) or {}).values())
    try:
        p.shutdown(wait=False, cancel_futures=True)
    except Exception:  # pylint: disable=broad-except
        pass
    for proc in procs:
        try:
            proc.terminate()
        except Exception:  # pylint: disable=broad-except
            pass


def _leftovers(me: int) -> list:
    """multiprocessing processes (pool workers, resource tracker) whose parent is ``me``."""
    out = []
    for d in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat", encoding="utf-8") as fh:
                ppid = int(fh.read().rsplit(")", 1)[1].split()[1])
            if ppid != me:
                continue
            with open(f"/proc/{d}/cmdline", "rb") as fh:
                cmd = fh.read().replace(b"\0", b" ").decode(errors="replace")
        except (OSError, ValueError, IndexError):
            continue
        if "from multiprocessing." in cmd:
            out.append(int(d))
    return out


def reap_leftovers() -> int:
    """End the worker processes an earlier image of this process left (a server just started has spawned none
    yet, so every multiprocessing child of it is a leftover). Returns how many."""
    pids = _leftovers(os.getpid())
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    if pids:
        print(f"compute: ended {len(pids)} worker process(es) left by the server before its restart", flush=True)
    return len(pids)


def info() -> Dict[str, Any]:
    return {"workers": cores(), "started": _POOL is not None}
