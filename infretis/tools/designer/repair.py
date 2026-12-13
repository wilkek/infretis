"""Check and repair the active paths of a stopped RETIS run (RETIS sheet: "Check paths" / "Repair").

Every (re)start of a run repairs its active paths by itself (infretis.setup.repair_active_paths): an active
path that does not start and end in a state (an MD cut short and accepted by an older version, a failed zero
swap, ...) is replaced by a copy of a valid path of the nearest ensemble, a broken [0^-] path by three stored
frames (minus_path_from). This module does the same on a run that is not running, without starting it:

* ``check(tdir)``  which active paths are broken (read-only);
* ``repair(tdir)`` replace them in restart.toml (backup restart.toml.before_repair_<time>), noted in
  adjustments.log; refused while a job of the run is queued or running.

Command line: ``python -m infretis.tools.designer.repair RUN_DIR [--fix]``.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List

import tomli
import tomli_w


@contextmanager
def _in_dir(path: str) -> Iterator[None]:
    """The run's paths in restart.toml (load_dir) are relative to its folder."""
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def ensembles(config: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """The path ensembles of a run, as infretis builds them (REPEX_state.initiate_ensembles)."""
    sim = config["simulation"]
    intfs = sim["interfaces"]
    lm1 = (sim.get("tis_set") or {}).get("lambda_minus_one", False)
    ens_intfs = [[lm1, (lm1 + intfs[0]) / 2, intfs[0]] if lm1 is not False else [float("-inf"), intfs[0], intfs[0]],
                 [intfs[0], intfs[0], intfs[-1]]]
    for i in range(len(intfs) - 2):
        ens_intfs.append([intfs[0], intfs[i + 1], intfs[-1]])
    moves = sim.get("shooting_moves") or ["sh"] * len(ens_intfs)
    return {i: {"interfaces": tuple(x), "tis_set": sim.get("tis_set") or {}, "ens_name": f"{i:03d}",
                "mc_move": moves[i] if i < len(moves) else "sh",
                "start_cond": (["L", "R"] if lm1 is not False and i == 0 else ("R" if i == 0 else "L"))}
            for i, x in enumerate(ens_intfs)}


def _load(tdir: str):
    from infretis.classes.path import load_paths_from_disk

    with open(os.path.join(tdir, "restart.toml"), "rb") as fh:
        config = tomli.load(fh)
    with _in_dir(tdir):
        paths = load_paths_from_disk(config)
    return config, paths


def check(tdir: str) -> Dict[str, Any]:
    """The broken active paths of a run: [{ensemble, path, problem}] (empty: all fine)."""
    from infretis.core.tis import path_end_problem

    if not os.path.isfile(os.path.join(tdir, "restart.toml")):
        return {"problems": [], "message": "not started: no active paths yet"}
    config, paths = _load(tdir)
    ens = ensembles(config)
    problems = []
    for i, path in enumerate(paths):
        problem = path_end_problem(path, ens[i])
        if problem is None and path.length < 3:
            problem = f"only {path.length} phase points"
        if problem:
            problems.append({"ensemble": f"{i:03d}", "path": int(path.path_number), "problem": problem})
    from infretis.setup import stale_locks

    for lock in stale_locks(config.get("current", {})):
        problems.append({"ensemble": "move", "path": int(lock[1][0]),
                         "problem": f"a move in flight at the stop names path(s) {', '.join(map(str, lock[1]))}, "
                                    "which are not active: a restart cannot pick it"})
    msg = (f"{len(problems)} broken active path(s)" if problems else
           f"all {len(paths)} active paths start and end in a state")
    return {"problems": problems, "message": msg, "cstep": config.get("current", {}).get("cstep")}


def repair(tdir: str) -> Dict[str, Any]:
    """Replace the broken active paths in restart.toml, as a restart would (refused while a job runs)."""
    import logging

    from infretis.setup import repair_active_paths
    from infretis.tools.designer import generate as gen

    job = gen.job_active(tdir)
    if job:
        raise ValueError(f"job {job['job']} of this run is {job['state'].lower()}: stop it first "
                         "(a restart repairs the paths by itself)")
    before = check(tdir)
    if not before["problems"]:
        return {"repaired": [], "message": before["message"]}
    config, paths = _load(tdir)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = os.path.join(tdir, f"restart.toml.before_repair_{stamp}")
    shutil.copy2(os.path.join(tdir, "restart.toml"), backup)
    notes: List[str] = []

    class _Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            notes.append(record.getMessage())

    log = logging.getLogger("main")
    handler = _Keep(logging.WARNING)
    log.addHandler(handler)
    try:
        with _in_dir(tdir):
            repair_active_paths(config, paths, ensembles(config))
    finally:
        log.removeHandler(handler)
    tmp = os.path.join(tdir, "restart.toml.repair_tmp")
    with open(tmp, "wb") as fh:
        tomli_w.dump(config, fh)
    os.replace(tmp, os.path.join(tdir, "restart.toml"))
    with open(os.path.join(tdir, "adjustments.log"), "a", encoding="utf-8") as fh:
        for note in notes:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + f"  repair (Check paths): {note}; backup "
                     f"{os.path.basename(backup)}\n")
    after = check(tdir)
    return {"repaired": before["problems"], "notes": notes, "backup": os.path.basename(backup),
            "remaining": after["problems"],
            "message": f"{len(before['problems'])} broken active path(s) replaced; " + after["message"]}


def main(argv: List[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    tdir = os.path.abspath(argv[0])
    out = repair(tdir) if "--fix" in argv else check(tdir)
    print(out["message"])
    for p in out.get("problems", []) or out.get("repaired", []):
        print(f"  {p['ensemble']}  path {p['path']}: {p['problem']}")
    for note in out.get("notes", []):
        print("  " + note)
    return 1 if out.get("remaining") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
