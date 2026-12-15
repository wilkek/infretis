"""One writer per packed store: the ``writer.lock`` file in the load directory.

A store has one writer at a time: the run (infretis, infinit and the
repex hooks share one store object in one process) or a tool such as
``infretis-store compress``. The first writable open in a process creates
``writer.lock`` with an exclusive create (atomic on NFS v3 and up too),
holding who writes (host, pid, SLURM job, tool, start time). The lock is
re-entrant for its own process, a daemon thread touches it every
:py:data:`HEARTBEAT` seconds and it is removed when the process ends.

Another writer is refused with a message that names the holder, unless the
lock is stale: its SLURM job is over, or its process is gone (same host),
or its heartbeat is older than :py:data:`STALE_AFTER` (another host, no
SLURM). A stale lock is taken over: renamed away (one taker wins) and made
anew.

A tool takes the lock as *yielding*: a run that finds it leaves
``writer.want`` and waits (up to :py:data:`WAIT_FOR_YIELD`); the tool looks
at :py:func:`wanted` between its steps (one chunk) and stops, which
releases the lock. A run never yields to a tool.
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("main")
logger.addHandler(logging.NullHandler())

LOCK_FILE = "writer.lock"
WANT_FILE = "writer.want"
HEARTBEAT = 60.0          # s between touches of a held lock
STALE_AFTER = 600.0       # s without a heartbeat: the holder is gone (when nothing better tells)
WAIT_FOR_YIELD = 1800.0   # s a run waits for a yielding tool (a text compaction can take minutes)
LIVE_GRACE = 180.0        # s a run waits for a live writer to end (Restart: the old job is still completing)
POLL = 2.0                # s between looks while waiting

_HELD: Dict[str, Dict[str, Any]] = {}   # load_dir -> our lock record
_THREAD: Optional[threading.Thread] = None
_MUTEX = threading.Lock()


class StoreLocked(RuntimeError):
    """Another live writer holds the store."""


def lock_file(load_dir: str) -> str:
    return os.path.join(os.path.abspath(load_dir), LOCK_FILE)


def want_file(load_dir: str) -> str:
    return os.path.join(os.path.abspath(load_dir), WANT_FILE)


def _me(tool: str, yields: bool) -> Dict[str, Any]:
    return {
        "host": socket.gethostname(), "pid": os.getpid(), "job": os.environ.get("SLURM_JOB_ID", ""),
        "tool": tool, "yields": bool(yields), "since": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def read_lock(load_dir: str) -> Optional[Dict[str, Any]]:
    """The lock record, ``{}`` for an unreadable (half-written) one, None without a lock."""
    try:
        with open(lock_file(load_dir), encoding="utf-8") as fh:
            text = fh.read()
    except FileNotFoundError:
        return None
    except OSError:
        return {}
    try:
        rec = json.loads(text)
        return rec if isinstance(rec, dict) else {}
    except ValueError:
        return {}


def describe(rec: Optional[Dict[str, Any]]) -> str:
    if not rec:
        return "an unknown writer"
    job = f"job {rec['job']}, " if rec.get("job") else ""
    return f"{rec.get('tool', 'a writer')} ({job}host {rec.get('host', '?')}, pid {rec.get('pid', '?')}, since {rec.get('since', '?')})"


def _is_ours(rec: Optional[Dict[str, Any]]) -> bool:
    return bool(rec) and rec.get("host") == socket.gethostname() and int(rec.get("pid", -1)) == os.getpid()


def _slurm_alive(job: str) -> Optional[bool]:
    """True/False from squeue, None when SLURM cannot tell."""
    if not job or not shutil.which("squeue"):
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        # an unknown job id: squeue says "Invalid job id" once the job left its memory
        return False if "Invalid job id" in (out.stderr or "") else None
    state = out.stdout.strip()
    return bool(state) and not state.startswith(("COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL", "PREEMPTED", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE"))


def stale_reason(load_dir: str, rec: Optional[Dict[str, Any]]) -> str:
    """Why the lock ``rec`` is stale ("" while its holder may still write)."""
    try:
        age = time.time() - os.stat(lock_file(load_dir)).st_mtime
    except FileNotFoundError:
        return "gone"
    if not rec:
        # half-written by a writer that died between create and write, or being written right now
        return f"unreadable, no heartbeat for {age:.0f} s" if age > 2 * POLL + 5 else ""
    if rec.get("host") == socket.gethostname():
        try:
            os.kill(int(rec.get("pid", -1)), 0)
        except ProcessLookupError:
            return f"process {rec.get('pid')} is gone"
        except (PermissionError, ValueError, TypeError):
            pass
        else:
            return ""   # alive on this host (whatever SLURM says)
    alive = _slurm_alive(str(rec.get("job") or ""))
    if alive is False:
        return f"job {rec.get('job')} is over"
    if alive is None and age > STALE_AFTER:
        return f"no heartbeat for {age / 60:.0f} min"
    return ""


def _heartbeat() -> None:
    while True:
        time.sleep(HEARTBEAT)
        with _MUTEX:
            dirs = list(_HELD)
        for load_dir in dirs:
            try:
                os.utime(lock_file(load_dir))
            except OSError:
                pass


def _start_heartbeat() -> None:
    global _THREAD
    if _THREAD is None or not _THREAD.is_alive():
        _THREAD = threading.Thread(target=_heartbeat, name="store-lock-heartbeat", daemon=True)
        _THREAD.start()


def _create(load_dir: str, rec: Dict[str, Any]) -> bool:
    try:
        fd = os.open(lock_file(load_dir), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return True


def _take_over(load_dir: str, why: str, rec: Optional[Dict[str, Any]]) -> None:
    """Move a stale lock out of the way (only one of several takers succeeds; the others see the new lock)."""
    aside = lock_file(load_dir) + f".stale.{socket.gethostname()}.{os.getpid()}"
    try:
        os.replace(lock_file(load_dir), aside)
    except FileNotFoundError:
        return
    # a racing taker may have made a new lock between our read and the rename: put a live one back
    moved = None
    try:
        with open(aside, encoding="utf-8") as fh:
            moved = json.loads(fh.read() or "{}")
    except (OSError, ValueError):
        moved = None
    if rec and moved and moved != rec:
        if not os.path.exists(lock_file(load_dir)):
            os.replace(aside, lock_file(load_dir))
            return
    logger.warning("Packed store: took over the writer lock of %s: %s (%s).", describe(rec), why, load_dir)
    try:
        os.remove(aside)
    except OSError:
        pass


def acquire(load_dir: str, tool: str = "infretis run", yields: bool = False, wait: Optional[float] = None) -> Dict[str, Any]:
    """Take the writer lock of ``load_dir`` (re-entrant per process).

    ``yields``: a tool that gives way to a run (it watches :py:func:`wanted`).
    A run (``yields`` False) waits up to ``wait`` (default
    :py:data:`WAIT_FOR_YIELD`) for a yielding holder; any other live holder
    raises :py:class:`StoreLocked` at once.
    """
    load_dir = os.path.abspath(load_dir)
    with _MUTEX:
        if load_dir in _HELD:
            return _HELD[load_dir]
    wait = WAIT_FOR_YIELD if wait is None else float(wait)
    me, t_0, told, wanting = _me(tool, yields), time.time(), False, False
    try:
        while True:
            if _create(load_dir, me):
                break
            rec = read_lock(load_dir)
            if _is_ours(rec):   # left by this process (a store object made before a fork or a reload)
                me = rec
                break
            why = stale_reason(load_dir, rec)
            if why:
                _take_over(load_dir, why, rec)
                continue
            if rec and rec.get("yields") and not yields:
                if not wanting:
                    with open(want_file(load_dir), "w", encoding="utf-8") as fh:
                        fh.write(json.dumps(me) + "\n")
                    wanting = True
                if not told:
                    logger.warning("Packed store: waiting for %s to give the store free (%s).", describe(rec), load_dir)
                    told = True
                if time.time() - t_0 > wait:
                    raise StoreLocked(f"The packed store {load_dir} is still held by {describe(rec)} after {wait / 60:.0f} min "
                                      f"of waiting; stop it or remove {lock_file(load_dir)} once it is surely gone.")
                time.sleep(POLL)
                continue
            grace = 2 * POLL + 5 if (yields or not rec) else LIVE_GRACE
            if time.time() - t_0 < grace:
                if rec and not told:
                    logger.warning("Packed store: %s still holds the store, waiting up to %.0f s for it to end (%s).",
                                   describe(rec), grace, load_dir)
                    told = True
                time.sleep(POLL)   # being written right now, or the old job of a Restart is still ending
                continue
            raise StoreLocked(f"The packed store {load_dir} is in use by {describe(rec)}. Two writers would "
                              f"corrupt it. Stop the other writer first, or remove {lock_file(load_dir)} if it is surely gone.")
    finally:
        if wanting:
            try:
                os.remove(want_file(load_dir))
            except OSError:
                pass
    with _MUTEX:
        _HELD[load_dir] = me
    _start_heartbeat()
    return me


def release(load_dir: str) -> None:
    """Give the lock back (only our own)."""
    load_dir = os.path.abspath(load_dir)
    with _MUTEX:
        if _HELD.pop(load_dir, None) is None:
            return
    if _is_ours(read_lock(load_dir)):
        try:
            os.remove(lock_file(load_dir))
        except OSError:
            pass


def holds(load_dir: str) -> bool:
    return os.path.abspath(load_dir) in _HELD


def wanted(load_dir: str) -> bool:
    """A run waits for this store: a yielding tool stops after its current step."""
    return os.path.exists(want_file(load_dir))


@atexit.register
def _release_all() -> None:
    for load_dir in list(_HELD):
        release(load_dir)
