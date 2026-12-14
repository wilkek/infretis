"""Check and repair the active paths of a stopped RETIS run (RETIS sheet: "Check paths" / "Repair").

Every (re)start of a run repairs its active paths by itself (infretis.setup.repair_active_paths): an active
path that does not start and end in a state (an MD cut short and accepted by an older version, a failed zero
swap, ...) is replaced by a copy of a valid path of the nearest ensemble, a broken [0^-] path by three stored
frames (minus_path_from). This module does the same on a run that is not running, without starting it:

* ``check(tdir)``  which active paths are broken (read-only);
* ``repair(tdir)`` replace them in restart.toml (backup restart.toml.before_repair_<time>), noted in
  adjustments.log; refused while a job of the run is queued or running.

Both also cover the data: a row of infretis_data*.txt whose path is not valid in an ensemble it has weight in
(check_data: first / last order from the packed store's order.txt, interfaces from the file's #intf header)
loses that weight; a row left without weight is removed (backup <file>.before_repair_<time>).

And the rows a restart makes wrong (check_rows / fix_rows; also done by every start of the run, place_interfaces):
a run that stops between writing a row and saving restart.toml (a crash, a full disk: the KeyError of
write_to_pathens until 2026-12-14) repeats that step when it restarts. Rows of paths that restart.toml still lists
as active were written too early (the row is written again when the path leaves); of a path written more than once
only the last row counts (the history the run went on with); a row cut off (no line end, too few columns) is removed.
An active path the packed store lost (a step that was not saved, see infretis.setup.adopt_unsaved_paths) is not
active: its rows stay, and rows of it that an earlier repair removed come back from that repair's backup.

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


def _order_spans(load: str) -> Dict[int, Any]:
    """Path number -> its span in load/order.txt, for every path the packed store ever kept (released ones too:
    order.txt is append-only); aliases (A lines) resolved to their source."""
    spans: Dict[int, Any] = {}
    alias: Dict[int, int] = {}
    with open(os.path.join(load, "index.txt"), encoding="utf-8") as fh:
        for line in fh:
            tok = line.split()
            if len(tok) == 15 and tok[0] == "P":
                spans[int(tok[1])] = (int(tok[5]), int(tok[6]))
            elif len(tok) == 3 and tok[0] == "A":
                alias[int(tok[1])] = int(tok[2])
    for new, old in alias.items():
        for _ in range(len(alias)):          # alias of an alias
            if old in spans or old not in alias:
                break
            old = alias[old]
        if new not in spans and old in spans:
            spans[new] = spans[old]
    return spans


def _first_last(fh, span) -> Any:
    """First and last order parameter of a path's order.txt block (without reading the whole block)."""
    start, end = span
    fh.seek(start)
    head = fh.read(min(4096, end - start)).decode("utf-8", "replace").splitlines()
    tail_from = max(start, end - 4096)
    fh.seek(tail_from)
    tail = fh.read(end - tail_from).decode("utf-8", "replace").splitlines()
    rows = [ln for ln in head if ln.strip() and not ln.lstrip().startswith("#")]
    last = [ln for ln in tail if ln.strip() and not ln.lstrip().startswith("#")]
    if not rows or not last:
        return None
    try:
        return float(rows[0].split()[1]), float(last[-1].split()[1])
    except (IndexError, ValueError):
        return None


def _row_problem(j: int, first: float, last: float, omax: float, intf: List[float], lm1: Any) -> str:
    """Why a path (first / last / max order) cannot have weight in ensemble j (0 = [0-]) of a round with
    interfaces intf, or ''. Values in the files are rounded: borderline cases count as valid."""
    eps = 1e-5
    if j == 0:
        left, right = (float("-inf") if lm1 is False else lm1), intf[0]
        start_cond = ("L", "R") if lm1 is not False else ("R",)
    else:
        left, right = intf[0], intf[-1]
        start_cond = ("L",)

    def side(x: float) -> str:
        return "L" if x <= left + eps else ("R" if x >= right - eps else "")

    if not side(first):
        return f"starts at {first:g}, between the states ({left:g}, {right:g})"
    if not side(last):
        return f"ends at {last:g}, between the states ({left:g}, {right:g})"
    if side(first) not in start_cond:
        return f"starts in {side(first)}, the ensemble starts in {'/'.join(start_cond)}"
    if j >= 1 and omax < intf[j - 1] - eps:
        return f"does not cross its interface {intf[j - 1]:g} (max {omax:g})"
    return ""


def data_files(tdir: str) -> List[str]:
    names = [f for f in os.listdir(tdir) if f.startswith("infretis_data") and f.endswith(".txt")]
    return sorted(names, key=lambda f: int(f[len("infretis_data_"):-4]) if f[len("infretis_data_"):-4].isdigit() else -1)


def check_data(tdir: str) -> List[Dict[str, Any]]:
    """Rows of infretis_data*.txt whose path is not valid in an ensemble it has weight in (e.g. an invalid path
    that sat in an ensemble before infretis checked accepted paths): [{file, line, path, ensembles, problem}].

    Needs the packed store (load/index.txt + order.txt keep the order data of every path ever stored); the
    interfaces of each file are those of its header (#intf), i.e. of its infinit round."""
    load = os.path.join(tdir, "load")
    if not (os.path.isfile(os.path.join(load, "index.txt")) and os.path.isfile(os.path.join(load, "order.txt"))):
        return []
    lm1: Any = False
    for name in ("restart.toml", "infretis.toml"):
        try:
            with open(os.path.join(tdir, name), "rb") as fh:
                lm1 = ((tomli.load(fh).get("simulation") or {}).get("tis_set") or {}).get("lambda_minus_one", False)
            break
        except (OSError, tomli.TOMLDecodeError):
            continue
    spans = _order_spans(load)
    out: List[Dict[str, Any]] = []
    with open(os.path.join(load, "order.txt"), "rb") as order:
        for name in data_files(tdir):
            intf: List[float] = []
            with open(os.path.join(tdir, name), encoding="utf-8") as fh:
                for k, line in enumerate(fh):
                    if line.startswith("#intf:"):
                        intf = [float(x) for x in line.split(":", 1)[1].split(",") if x.strip()]
                        continue
                    if line.startswith("#") or not intf:
                        continue
                    tok = line.rstrip("\n").split("\t")
                    n = len(intf)
                    if len(tok) < 4 + 2 * n:
                        continue
                    try:
                        pn, omax = int(tok[1]), float(tok[3])
                    except ValueError:
                        continue
                    weighted = [j for j in range(n) if tok[4 + j].strip() not in ("----", "")]
                    if not weighted or pn not in spans:
                        continue
                    ends = _first_last(order, spans[pn])
                    if ends is None:
                        continue
                    bad = [(j, why) for j in weighted if (why := _row_problem(j, ends[0], ends[1], omax, intf, lm1))]
                    if bad:
                        out.append({"file": name, "line": k, "path": pn, "ensembles": [f"{j:03d}" for j, _ in bad],
                                    "weight": sum(float(tok[4 + j]) for j, _ in bad), "problem": bad[0][1]})
    return out


def fix_data(tdir: str, stamp: str) -> List[str]:
    """Drop the weights of the rows check_data finds (a row left without weight is removed); every changed file
    is backed up as <file>.before_repair_<stamp>. Returns notes for adjustments.log."""
    found = check_data(tdir)
    notes: List[str] = []
    for name in sorted({f["file"] for f in found}):
        rows = {f["line"]: f for f in found if f["file"] == name}
        path = os.path.join(tdir, name)
        with open(path, encoding="utf-8") as fh:
            lines = fh.readlines()
        intf: List[float] = []
        out = []
        for k, line in enumerate(lines):
            if line.startswith("#intf:"):
                intf = [float(x) for x in line.split(":", 1)[1].split(",") if x.strip()]
            f = rows.get(k)
            if f is None:
                out.append(line)
                continue
            tok = line.rstrip("\n").split("\t")
            n = len(intf)
            for e in f["ensembles"]:
                tok[4 + int(e)] = tok[4 + n + int(e)] = "----"
            if all(t.strip() in ("----", "") for t in tok[4:4 + n]):
                what = "row removed"
            else:
                out.append("\t".join(tok) + "\n")
                what = f"weight in {', '.join(f['ensembles'])} dropped"
            notes.append(f"{name}: path {f['path']} {f['problem']} (weight {f['weight']:g} in "
                         f"{', '.join(f['ensembles'])}): {what}")
        shutil.copy2(path, f"{path}.before_repair_{stamp}")
        tmp = path + ".repair_tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.writelines(out)
        os.replace(tmp, path)
    return notes


def lost_active(tdir: str) -> set:
    """Active paths of restart.toml that the packed store does not hold (lost by a step that was not saved, see
    infretis.setup.adopt_unsaved_paths): they are not active anymore, their rows are their real last rows."""
    try:
        with open(os.path.join(tdir, "restart.toml"), "rb") as fh:
            cfg = tomli.load(fh)
        from infretis.classes.packedstore import path_on_disk, storage_mode

        if storage_mode(cfg) != "packed":
            return set()
        with _in_dir(tdir):
            return {int(x) for x in cfg["current"]["active"] if not path_on_disk(cfg, int(x))}
    except Exception:  # pylint: disable=broad-except
        return set()


def check_rows(tdir: str) -> List[Dict[str, Any]]:
    """Rows of infretis_data*.txt that a restart makes wrong: [{file, line, path, problem}] (see the module doc)."""
    active: set = set()
    try:
        with open(os.path.join(tdir, "restart.toml"), "rb") as fh:
            active = {int(x) for x in (tomli.load(fh).get("current") or {}).get("active") or []}
    except (OSError, tomli.TOMLDecodeError, ValueError, TypeError):
        pass
    active -= lost_active(tdir)
    rows: List[Dict[str, Any]] = []
    for name in data_files(tdir):
        n = 0
        with open(os.path.join(tdir, name), encoding="utf-8", errors="replace") as fh:
            for k, line in enumerate(fh):
                if line.startswith("#intf:"):
                    n = len([x for x in line.split(":", 1)[1].split(",") if x.strip()])
                    continue
                if line.startswith("#") or not line.strip():
                    continue
                tok = line.rstrip("\n").split("\t")
                try:
                    pn = int(tok[1])
                except (IndexError, ValueError):
                    pn = -1
                rows.append({"file": name, "line": k, "path": pn,
                             "cut": not line.endswith("\n") or pn < 0 or (n and len(tok) < 4 + 2 * n)})
    out: List[Dict[str, Any]] = []
    last: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        if r["cut"]:
            out.append(dict(r, problem="row cut off (a full disk while it was written)"))
        elif r["path"] in active:
            out.append(dict(r, problem="its path is still active in restart.toml: written by a step the run did not "
                                       "save (it is written again when the path leaves)"))
        else:
            if r["path"] in last:
                out.append(dict(last[r["path"]], problem="written again later (a step repeated after a restart): "
                                                         "only the last row counts"))
            last[r["path"]] = r
    for r in out:
        r.pop("cut", None)
    return sorted(out, key=lambda r: (data_files(tdir).index(r["file"]), r["line"]))


def fix_rows(tdir: str, stamp: str) -> List[str]:
    """Remove the rows check_rows finds (backup <file>.before_repair_<stamp>). Returns notes for adjustments.log."""
    found = check_rows(tdir)
    notes: List[str] = []
    for name in sorted({r["file"] for r in found}):
        drop = {r["line"]: r for r in found if r["file"] == name}
        path = os.path.join(tdir, name)
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        keep = [line for k, line in enumerate(lines) if k not in drop]
        backup = f"{path}.before_repair_{stamp}"
        if not os.path.exists(backup):
            shutil.copy2(path, backup)
        tmp = path + ".repair_tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.writelines(keep)
        os.replace(tmp, path)
        notes += [f"{name}: row of path {r['path']} (line {k + 1}) removed: {r['problem']}" for k, r in sorted(drop.items())]
    return notes


def restore_lost_rows(tdir: str) -> List[str]:
    """Rows of lost active paths (lost_active) that an earlier repair removed as "still active": the last one comes
    back from that repair's backup (<file>.before_repair_<stamp>), at the end of its file. Returns notes."""
    import glob

    lost = lost_active(tdir)
    if not lost:
        return []
    have = set()
    for name in data_files(tdir):
        with open(os.path.join(tdir, name), encoding="utf-8", errors="replace") as fh:
            for line in fh:
                tok = line.split("\t")
                if not line.startswith("#") and len(tok) > 1 and tok[1].strip().isdigit():
                    have.add(int(tok[1]))
    notes = []
    for pn in sorted(lost - have):
        found = None
        for bak in sorted(glob.glob(os.path.join(tdir, "infretis_data*.txt.before_repair_*")), key=os.path.getmtime):
            with open(bak, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    tok = line.split("\t")
                    if not line.startswith("#") and len(tok) > 1 and tok[1].strip() == str(pn) and line.endswith("\n"):
                        found = (bak, line)
        if not found:
            continue
        bak, line = found
        target = os.path.join(tdir, os.path.basename(bak).split(".before_repair_")[0])
        if not os.path.isfile(target):
            continue
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(line)
        notes.append(f"{os.path.basename(target)}: row of path {pn} restored from {os.path.basename(bak)} (the path "
                     "was lost by a step that was not saved: it is no longer active, its row counts)")
    return notes


def fix_rows_at_start(tdir: str, log=print) -> List[str]:
    """fix_rows when the run (re)starts (place_interfaces, before infinit): noted in adjustments.log."""
    try:
        notes = restore_lost_rows(tdir) + fix_rows(tdir, time.strftime("%Y%m%d_%H%M%S"))
    except OSError as exc:
        log(f"repair: the rows of infretis_data could not be checked ({exc})")
        return []
    if notes:
        with open(os.path.join(tdir, "adjustments.log"), "a", encoding="utf-8") as fh:
            for note in notes:
                fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + f"  repair (start): {note}\n")
        for note in notes:
            log(f"repair: {note}")
    return notes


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
    rows = check_rows(tdir)
    for r in rows:
        problems.append({"ensemble": "data", "path": r["path"], "data": True, "rows": True,
                         "problem": f"{r['file']} line {r['line'] + 1}: {r['problem']} (the repair removes the row)"})
    if rows:
        msg += f"; {len(rows)} row(s) of infretis_data written twice or too early (restarts, full disk)"
    data = check_data(tdir)
    for f in data:
        problems.append({"ensemble": f"{'/'.join(f['ensembles'])} data", "path": f["path"], "data": True,
                         "problem": f"{f['file']}: {f['problem']}, yet it has weight {f['weight']:g} there "
                                    "(the repair drops it from the data)"})
    if data:
        msg += f"; {len(data)} row(s) of infretis_data from invalid paths"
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
    stamp = time.strftime("%Y%m%d_%H%M%S")
    notes: List[str] = []
    backup = ""
    if any(not p.get("data") for p in before["problems"]):
        config, paths = _load(tdir)
        backup = os.path.join(tdir, f"restart.toml.before_repair_{stamp}")
        shutil.copy2(os.path.join(tdir, "restart.toml"), backup)

        class _Keep(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                notes.append(record.getMessage() + f"; backup {os.path.basename(backup)}")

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
    # rows of infretis_data a restart made wrong, then those written by invalid paths (both would bias the rates)
    notes += [n + f"; backup <file>.before_repair_{stamp}" for n in fix_rows(tdir, stamp)]
    notes += [n + f"; backup <file>.before_repair_{stamp}" for n in fix_data(tdir, stamp)]
    with open(os.path.join(tdir, "adjustments.log"), "a", encoding="utf-8") as fh:
        for note in notes:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + f"  repair (Check paths): {note}\n")
    after = check(tdir)
    n_paths = sum(1 for p in before["problems"] if not p.get("data"))
    n_twice = sum(1 for p in before["problems"] if p.get("rows"))
    n_rows = len(before["problems"]) - n_paths - n_twice
    done = ([f"{n_paths} broken active path(s) replaced"] if n_paths else []) + \
           ([f"{n_twice} data row(s) written twice or too early removed"] if n_twice else []) + \
           ([f"{n_rows} data row(s) of invalid paths dropped"] if n_rows else [])
    return {"repaired": before["problems"], "notes": notes, "backup": os.path.basename(backup) if backup else "",
            "remaining": after["problems"], "message": "; ".join(done) + "; " + after["message"]}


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
