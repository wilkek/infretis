"""Stop a RETIS run once the block error of its rate does not move anymore.

Started by run.sh next to ``inft infinit``::

    python -m infretis.tools.designer.converge RUN_DIR --pid PID

Every ``every`` minutes (``[designer] converge_every``) it runs the same analysis
as the RETIS page (inft wham on the current round) and notes the relative block
error of the rate in ``convergence.json``. In the production round, with at least
``converge_min_reactive`` reactive paths, the run has converged when the block
error changed by less than ``converge_tol`` (relative) from one check to the next
``converge_checks`` times in a row, each check with new paths, the last one is below
``converge_max_err`` (0.4 = 40 %) and the skipped start of the paths suffices (the rate
of the second half alone agrees with it, pages.skip_verdict). It then writes
``converged.json`` and stops the job (scancel of its own SLURM job; infretis keeps
restart.toml after every move, so Restart continues the run if wanted). Only the
checks of the current job count: a restarted run needs new stable checks.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import tomli

DEFAULTS = {"converge_every": 30.0, "converge_tol": 0.05, "converge_checks": 3, "converge_min_reactive": 10,
            "converge_max_err": 0.4}


def logical_abspath(path: str) -> str:
    """Absolute path of ``path`` as the shell sees it: through a symlink (outsourced runs: transitions/ links to
    another disk) $PWD keeps the link, os.getcwd() does not. Files of the project (../../system.json) are found
    only from the logical path."""
    if os.path.isabs(path):
        return os.path.normpath(path)
    pwd = os.environ.get("PWD")
    try:
        if pwd and os.path.samefile(pwd, os.getcwd()):
            return os.path.normpath(os.path.join(pwd, path))
    except OSError:
        pass
    return os.path.abspath(path)


def project_dir(tdir: str) -> str:
    """Project folder of a run (the one with system.json): two levels above the run folder, taken as text on the
    logical path (``..`` through a symlinked transitions/ would leave the project), else on the physical one."""
    tried = []
    for base in (logical_abspath(tdir), os.path.realpath(tdir)):
        cand = os.path.normpath(os.path.join(base, "..", ".."))
        if os.path.isfile(os.path.join(cand, "system.json")):
            return cand
        tried.append(cand)
    raise FileNotFoundError("no system.json in " + " or ".join(dict.fromkeys(tried)))


def settings(tdir: str) -> Dict[str, Any]:
    with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
        d = tomli.load(fh).get("designer") or {}
    return {k: type(v)(d.get(k, v)) for k, v in DEFAULTS.items()}


def in_production(tdir: str) -> bool:
    """infinit is in its last round (the production run)."""
    with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
        inf = tomli.load(fh).get("infinit") or {}
    rounds = inf.get("steps_per_iter") or []
    return bool(rounds) and int(inf.get("cstep", -1)) >= len(rounds) - 1


def converged(history: List[Dict[str, Any]], tol: float, checks: int, min_reactive: int,
              max_err: Optional[float] = None) -> Optional[str]:
    """Why the checks of this job show a block error that does not move anymore, below max_err, with a skipped
    start that suffices (None: not yet). A check whose skip test has no verdict (skip_ok None) does not block."""
    good = [h for h in history if h.get("production") and h.get("rel_err") is not None
            and h.get("reactive", 0) >= min_reactive]
    if len(good) < checks + 1:
        return None
    last = good[-(checks + 1):]
    for a, b in zip(last, last[1:]):
        if b["paths"] <= a["paths"]:          # no new paths: that is no evidence
            return None
        if abs(b["rel_err"] - a["rel_err"]) > tol * a["rel_err"]:
            return None
    if max_err is not None and last[-1]["rel_err"] > max_err:
        return None
    if last[-1].get("skip_ok") is False:
        return None
    errs = ", ".join(f"{100 * h['rel_err']:.1f} %" for h in last)
    why = (f"the block error of the rate changed by less than {100 * tol:.0f} % in {checks} checks in a row "
           f"({errs}; {last[-1]['paths']} paths, {last[-1]['reactive']} reactive)")
    if max_err is not None:
        why += f", below {100 * max_err:.0f} %"
    if last[-1].get("skip_ok"):
        why += f"; {last[-1].get('skip_text')}"
    return why


def check(tdir: str) -> Dict[str, Any]:
    """One analysis of the run (the RETIS page's inft wham)."""
    from infretis.tools.designer import pages

    with open(os.path.join(project_dir(tdir), "system.json"), encoding="utf-8") as fh:
        system = json.load(fh)
    res = pages.run_wham(system, tdir)
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "production": in_production(tdir), "status": res.get("status"),
             "source": res.get("source"), "paths": int(res.get("n_paths") or 0), "reactive": int(res.get("reactive") or 0),
             "rel_err": (res.get("rel_err") or {}).get("rate"), "rate": (res.get("summary") or {}).get("rate")}
    sc = res.get("skip_check")
    if sc:
        entry.update({"skip_ok": sc.get("ok"), "skip_z": sc.get("z"), "rate_half": sc.get("rate_half"),
                      "skip_text": sc.get("text")})
    return entry


def stop_job(pid: Optional[int]) -> None:
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        subprocess.run(["scancel", job], check=False)
    elif pid:   # run by hand: stop infinit and the infretis it started
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except OSError:
            os.kill(pid, signal.SIGTERM)


def alive(pid: Optional[int]) -> bool:
    if not pid:
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def watch(tdir: str, pid: Optional[int] = None, once: bool = False) -> Optional[str]:
    tdir = logical_abspath(tdir)
    hist_file = os.path.join(tdir, "convergence.json")
    # the checks of this job count (a restarted run needs new stable checks): its SLURM job, or the infinit pid
    job = os.environ.get("SLURM_JOB_ID") or f"pid{pid}"
    try:
        with open(hist_file, encoding="utf-8") as fh:
            saved = json.load(fh)
    except (OSError, ValueError):
        saved = {"checks": []}
    mine: List[Dict[str, Any]] = [c for c in saved.get("checks") or [] if c.get("job") == job]
    while alive(pid):
        s = settings(tdir)
        if not once:
            for _ in range(int(60 * s["converge_every"])):
                if not alive(pid):
                    return None
                time.sleep(1)
        try:
            entry = check(tdir)
        except Exception as exc:  # pylint: disable=broad-except
            entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "status": f"check failed: {exc}"}
        entry.setdefault("time", time.strftime("%Y-%m-%d %H:%M:%S"))
        entry["job"] = job
        mine.append(entry)
        saved["checks"] = (saved.get("checks") or [])[-500:] + [entry]
        saved["settings"] = s
        with open(hist_file, "w", encoding="utf-8") as fh:
            json.dump(saved, fh, indent=1)
        why = converged(mine, s["converge_tol"], s["converge_checks"], s["converge_min_reactive"], s["converge_max_err"])
        if why:
            with open(os.path.join(tdir, "converged.json"), "w", encoding="utf-8") as fh:
                json.dump({"time": entry["time"], "job": job, "reason": why, "checks": mine[-(s["converge_checks"] + 1):]},
                          fh, indent=1)
            print(f"converge: {why}: stopping the run", flush=True)
            stop_job(pid)
            return why
        if once:
            return None
    return None


def enabled(tdir: str) -> bool:
    """The automatic stop applies: [designer] stop_when_converged, and the run was not restarted after such a stop."""
    if os.path.isfile(os.path.join(tdir, "autostop_off")):
        return False
    try:
        with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
            d = tomli.load(fh).get("designer") or {}
    except (OSError, ValueError):
        return False
    return bool(d.get("stop_when_converged", True))


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--enabled" in argv:   # exit code for run.sh
        rest = [a for a in argv if a != "--enabled"]
        return 0 if enabled(rest[0] if rest else ".") else 1
    pid = None
    if "--pid" in argv:
        i = argv.index("--pid")
        pid = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    once = "--once" in argv
    argv = [a for a in argv if a != "--once"]
    watch(argv[0] if argv else ".", pid, once)
    return 0


if __name__ == "__main__":
    sys.exit(main())
