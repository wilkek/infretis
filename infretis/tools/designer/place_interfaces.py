"""Place the interfaces of a run from the MD of its states, and pick its starting frame.

Runs at the start of ``run.sh`` (before ``inft infinit``)::

    python -m infretis.tools.designer.place_interfaces RUN_DIR
    python -m infretis.tools.designer.place_interfaces RUN_DIR --stats OUT.json

With ``--stats`` nothing is changed: the run's order parameter on the MD
frames of each of its states (trace, histogram, percentiles) and the
interfaces the 80/20 rule would give are written to OUT.json (InfRETISsimo
shows them in the state and arrow panels).

The run's ``infretis.toml`` names the MD folders of its states in
``[designer] md`` (``a`` = start state, ``b0``, ``b1``, ... = end states;
``md/<state>/`` in the project).  The MD there is either InfRETISsimo's own
(``md.sh``, Run MD: ``md_frames.json``) or trajectory files put into the
folder by hand.  The run's order parameter is evaluated on the frames and

* lambda_A = just above the 80th percentile of the start state, lambda_B =
  the edge of the nearest end state towards A: the furthest its MD gets back
  towards A, so that every frame of that MD is in B (its 20th percentile when
  the MD of B reaches lambda_A, a transition in that MD;
  ``generate.interfaces_for``),
* the starting configuration becomes the start-state frame whose lambda is
  closest to lambda_A.

``infretis.toml`` is rewritten and ``md_interfaces.json`` records what was
found.  Nothing changes for a run that has started (``load/``) or whose
interfaces were set by hand; without MD a run keeps probe-based interfaces
and fails with a message when its interfaces are only provisional.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tomli
import tomli_w

from infretis.tools.designer import generate as gen

MAX_FRAMES = 400   # frames evaluated per state when lambda is not known on every frame (evenly spaced)
PLOT_POINTS = 2000   # points of a lambda trace sent to the page (with the min / max of every bin)


def frame_lambdas(engine, frames: List[Any], mdir: str, exe_dir: str) -> List[float]:
    """The run's order parameter on (a subset of) the MD frames."""
    from infretis.classes.system import System

    step = max(1, len(frames) // MAX_FRAMES)
    picked = frames[::step]
    lam = []
    tmp = os.path.join(exe_dir, "frame" + os.path.splitext(picked[0][0])[1])
    for fname, idx in picked:
        src = os.path.join(mdir, fname)
        engine._extract_frame(src, int(idx), tmp)   # calculate_order reads frame 0 of a file
        system = System()
        system.set_pos((tmp, 0))
        lam.append(float(engine.calculate_order(system)[0]))
    return lam


def all_frame_lambdas(rundir: str, config: Dict[str, Any], mdir: str, frames: List[Any], log=print):
    """The run's lambda on every frame of an MD (md_lambdas), computing it in one pass when it is missing.

    None when that is not possible (then a subset of the frames is evaluated, frame_lambdas).
    """
    from infretis.tools.designer import md_lambdas as ML

    cwd = os.getcwd()
    try:
        col = ML.column(mdir, rundir, len(frames), config)
        if col is None:
            log(f"place_interfaces: lambda of this run on every frame of {os.path.basename(mdir)} (one pass)")
            ML.evaluate(mdir, [rundir], log=log)
            col = ML.column(mdir, rundir, len(frames), config)
        return col
    except Exception as exc:  # pylint: disable=broad-except
        log(f"place_interfaces: lambda on every frame of {mdir} not possible ({exc}); a subset of the frames is used")
        return None
    finally:
        os.chdir(cwd)


def frame_codes(rundir: str, config: Dict[str, Any], mdir: str, frames: List[Any], log=print):
    """The end-state code of the run's order parameter on every frame of an MD (one pass when missing), or None."""
    from infretis.tools.designer import md_lambdas as ML

    cwd = os.getcwd()
    try:
        code = ML.codes(mdir, rundir, len(frames), config)
        if code is None:
            ML.evaluate(mdir, [rundir], log=log, need_codes=True)
            code = ML.codes(mdir, rundir, len(frames), config)
        return code
    except Exception:  # pylint: disable=broad-except
        return None
    finally:
        os.chdir(cwd)


def excursions_of(rundir: str, config: Dict[str, Any], mdir: str, frames: List[Any],
                  log=print) -> Optional[List[Tuple[int, int, int]]]:
    """The stretches [a, b) of an MD's frames outside the state it was set up in, with the end-state code c they go
    to: (a, b, c), by the run's end-state codes (a defect on another site, e.g. one that hopped at a high
    temperature, for good or for a while); they belong to another state and are not used. None when the order
    parameter gives no codes."""
    from infretis.tools.designer import md_lambdas as ML

    code = frame_codes(rundir, config, mdir, frames, log)
    if code is None or not np.isfinite(code).any():
        return None
    return [(a, b, int(code[a])) for a, b in ML.excursions(code)]


def count_exits(ex, n0: int, n_heads: int) -> Tuple[int, int]:
    """(into an end state of the run, into another state) of the excursions that start at frame n0 or later."""
    late = [x for x in ex or [] if x[0] >= n0]
    heads = sum(1 for x in late if len(x) < 3 or 1 <= x[2] <= n_heads)
    return heads, len(late) - heads


def used_frames(n: int, n0: int, ex) -> Tuple[List[int], bool]:
    """(frames used, from_setup): the frames after the skipped start (n0) that are in the state the MD was set up
    in; when fewer than MIN_USED of them are, the frames before it first left (from the setup frame on): the run
    then starts from the setup frame (it equilibrates in the run anyway)."""
    m = np.ones(n, dtype=bool)
    for a, b, *_ in ex or []:
        m[a:b] = False
    idx = [i for i in range(n0, n) if m[i]]
    if ex and len(idx) < MIN_USED:
        return list(range(0, ex[0][0])) or [0], True
    return idx or list(range(n)), False


def first_valley(arr: np.ndarray, direction: int, depth: float = 0.2, rise: float = 2.0, floor: float = 0.002,
                 min_mass: float = 0.01) -> Optional[float]:
    """Lambda of the density minimum between the main peak of ``arr`` and the nearest further cluster in
    ``direction`` (+1: above the peak, -1: below), or None when the density only tails off.

    A valley counts when its (3-bin smoothed) histogram count is at most ``depth`` x the peak, the density
    rises again behind it to at least ``rise`` x the valley and ``floor`` x the peak, and at least
    ``min_mass`` of the frames lie behind it. Example: an oxDNA block whose end pair frays in 25 % of the
    frames has a second peak one open pair above the bound one.
    """
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 50 or arr.max() <= arr.min():
        return None
    nb = int(np.clip(np.sqrt(arr.size), 30, 150))
    cnt, edges = np.histogram(arr, bins=nb)
    sm = np.convolve(cnt, np.ones(3) / 3, mode="same")
    centers = 0.5 * (edges[1:] + edges[:-1])
    top = int(np.argmax(sm))
    peak = sm[top]
    val = None
    for i in (range(top + 1, nb) if direction > 0 else range(top - 1, -1, -1)):
        if val is None or sm[i] < sm[val]:
            val = i
            continue
        if sm[val] <= depth * peak and sm[i] >= max(rise * sm[val], floor * peak):
            split = float(centers[val])
            if (np.mean(arr > split) if direction > 0 else np.mean(arr < split)) >= min_mass:
                return split
    return None


def percentiles(lam: List[float]) -> Dict[str, float]:
    """Percentiles and extremes of lambda in one state's MD, plus those of its main peak alone.

    p80_main / p20_main: the 80th / 20th percentile of the frames on the main peak's side of the nearest
    valley above / below it, given only when the plain percentile lies beyond that valley (it would put
    lambda_A into a side peak, e.g. one frayed base pair, cutting a metastable substate in two).
    min_main / max_main: the valley below / above the main peak when frames lie beyond it (lambda_B at the
    edge of the main peak of the end state, not at a rare excursion).
    """
    arr = np.asarray(lam, dtype=float)
    arr = arr[np.isfinite(arr)] if np.isfinite(arr).any() else arr
    out = {f"p{p}": float(np.percentile(arr, p)) for p in (5, 20, 50, 80, 95)}
    out.update(n=int(arr.size), min=float(arr.min()), max=float(arr.max()), mean=float(arr.mean()),
               std=float(arr.std()))
    up, down = first_valley(arr, +1), first_valley(arr, -1)
    if up is not None:
        if out["p80"] > up:
            out["p80_main"] = float(np.percentile(arr[arr <= up], 80))
        out["max_main"] = up
    if down is not None:
        if out["p20"] < down:
            out["p20_main"] = float(np.percentile(arr[arr >= down], 20))
        out["min_main"] = down
    return out


GUESS_QUANTILES = (0.1, 0.5, 1, 2, 5, 10, 20)   # % of the end state's MD frames below the guess


def lambda_b_guesses(lams_b: List[List[float]], lam_b: float) -> List[float]:
    """Candidates for lambda_B beyond the edge of the end state (infinit moves lambda_B to one of them when the
    paths that reach it are not committed, [infinit] auto_lambda_b): low quantiles of the MD of the nearest end
    state, up to its 20th percentile (the mirror of lambda_A's 80/20 rule): lambdas that B's own MD visits."""
    arrs = [np.asarray(v, float) for v in lams_b if len(v)]
    if not arrs:
        return []
    arr = min(arrs, key=lambda a: float(np.percentile(a, 20)))
    arr = arr[np.isfinite(arr)]
    q = [round(float(np.percentile(arr, x)), 3) for x in GUESS_QUANTILES]
    return sorted({v for v in q if v > lam_b})


def lambda_b_guesses_of(rundir: str, log=print) -> Optional[List[float]]:
    """lambda_b_guesses of a run from the MD of its end states (lambda per frame cached by md_lambdas);
    None when that MD or its lambdas are missing."""
    with open(os.path.join(rundir, "infretis.toml"), "rb") as fh:
        config = tomli.load(fh)
    d = config.get("designer") or {}
    found, missing = md_of_run(rundir, config)
    keys_b = [k for k in (d.get("md") or {}) if k != "a"]
    if missing or not keys_b or any(k not in found for k in keys_b):
        return None
    lams = []
    for k in keys_b:
        mdir, frames = found[k]
        full = all_frame_lambdas(rundir, config, mdir, frames, log)
        if full is None:
            return None
        n0 = int(skip_of(mdir, float(d.get("md_skip", 0.2))) * len(full))
        lams.append(list(full[n0:]) or list(full))
    return lambda_b_guesses(lams, float(config["simulation"]["interfaces"][-1]))


def run_path(rundir: str) -> str:
    """Absolute path of a run folder as the shell sees it. run.sh changes into the run by its path in the project and
    calls this module with "."; when transitions/ is outsourced (a symlink to another disk), $PWD keeps the project
    path but os.getcwd() gives the other disk, from which ../../md/<state> would leave the project."""
    if os.path.isabs(rundir):
        return os.path.normpath(rundir)
    pwd = os.environ.get("PWD")
    try:
        if pwd and os.path.samefile(pwd, os.getcwd()):
            return os.path.normpath(os.path.join(pwd, rundir))
    except OSError:
        pass
    return os.path.abspath(rundir)


def md_dir(rundir: str, rel: str) -> str:
    """The MD folder ``rel`` ([designer] md, e.g. ../../md/<state>) of a run: from the run's path in the project,
    else from its real place (a run folder linked in from elsewhere)."""
    cands = [os.path.normpath(os.path.join(rundir, rel)), os.path.normpath(os.path.join(os.path.realpath(rundir), rel))]
    return next((c for c in cands if os.path.isdir(c)), cands[0])


def md_of_run(rundir: str, config: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Tuple[str, str]]]:
    """MD folders of a run's states: ({key: (mdir, frames)}, [(key, mdir) without MD])."""
    d = config.get("designer") or {}
    engine_class = config["engine"]["class"]
    found: Dict[str, Any] = {}
    missing = []
    for key, rel in (d.get("md") or {}).items():
        mdir = md_dir(rundir, rel)
        fr = gen.md_frames(mdir, engine_class)
        if not fr or not fr.get("frames"):
            missing.append((key, mdir))
        else:
            found[key] = (mdir, fr["frames"])
    return found, missing


def md_signature(rundir: str) -> str:
    """Changes when the MD of a state or the run's order parameter changes (cache key of md_stats.json)."""
    rundir = run_path(rundir)
    with open(os.path.join(rundir, "infretis.toml"), "rb") as fh:
        config = tomli.load(fh)
    h = hashlib.sha1(json.dumps(config.get("orderparameter", {}), sort_keys=True, default=str).encode())
    h.update(STATS_VERSION.encode())   # what the statistics hold (a new field makes the cached ones stale)
    mod = config.get("orderparameter", {}).get("module")
    if mod and os.path.isfile(os.path.join(rundir, mod)):
        h.update(str(os.path.getmtime(os.path.join(rundir, mod))).encode())
    exts = gen.TRAJ_EXT.get(config["engine"]["class"], (".xyz",)) + (".json",)
    for key, rel in sorted(((config.get("designer") or {}).get("md") or {}).items()):
        mdir = md_dir(rundir, rel)
        h.update(key.encode())
        if os.path.isdir(mdir):
            for f in sorted(os.listdir(mdir)):
                # md_skip.json is applied when the cache is read (summarize): dragging the skip line needs no new evaluation;
                # the caches the evaluation writes itself (md_lambdas.*, .md_frames_summary.json) are no change of the MD
                if (f.lower().endswith(exts) and not f.startswith(("probe", ".", "md_lambdas"))
                        and f != "md_skip.json"):
                    st = os.stat(os.path.join(mdir, f))
                    h.update(f"{f}:{st.st_size}:{st.st_mtime}".encode())
    return h.hexdigest()


def skip_of(mdir: str, default: float = 0.2) -> float:
    """Fraction of a state MD skipped at its start (equilibration) before lambda is taken from it:
    md/<state>/md_skip.json (the line dragged in InfRETISsimo), else the project default."""
    try:
        with open(os.path.join(mdir, "md_skip.json"), encoding="utf-8") as fh:
            return min(0.95, max(0.0, float(json.load(fh)["skip"])))
    except (OSError, ValueError, KeyError, TypeError):
        return min(0.95, max(0.0, float(default)))


def main_orderparameter(config: Dict[str, Any]) -> Dict[str, Any]:
    """The run's order parameter without the safeguard (MD frames of the states are evaluated with it)."""
    op = config.get("orderparameter") or {}
    if op.get("class") == "WithCVs":     # the CV columns of the CV library: not part of λ
        op = dict(op.get("op") or {})
        config = {**config, "orderparameter": op}
    if op.get("class") != "ForbiddenStates":
        return config
    main = op.get("main") or {}
    return {**config, "orderparameter": {"class": main["class"], "module": op["module"], **(main.get("kwargs") or {})}}


def make_engine(rundir: str, config: Dict[str, Any]):
    """The run's engine with its order parameter (safeguard off), working in a temporary folder (engine.exe_dir)."""
    from infretis.classes.engines.factory import create_engine
    from infretis.classes.orderparameter import create_orderparameter

    os.chdir(rundir)   # the order parameter module and the engine input are relative to the run
    config = main_orderparameter(config)
    # the engine input is relative to the run (the LAMMPS engine's default exe_path is the folder Python started in)
    config = {**config, "engine": {**config["engine"], "exe_path": os.path.abspath(rundir)}}
    engine = create_engine(config)
    engine.order_function = create_orderparameter(config)
    engine.exe_dir = tempfile.mkdtemp(prefix="designer_lambda_")
    return engine


def histogram(lam: List[float], bins: int = 24) -> Dict[str, Any]:
    arr = np.asarray(lam, dtype=float)
    arr = arr[np.isfinite(arr)] if np.isfinite(arr).any() else np.zeros(1)
    counts, edges = np.histogram(arr, bins=bins)
    return {"counts": [int(c) for c in counts], "edges": [float(e) for e in edges]}


def stats(rundir: str) -> Dict[str, Any]:
    """The run's order parameter on the MD of its states (read-only)."""
    rundir = run_path(rundir)
    sig = md_signature(rundir)
    with open(os.path.join(rundir, "infretis.toml"), "rb") as fh:
        config = tomli.load(fh)
    d = config.get("designer") or {}
    names = {"a": d.get("from", "")}
    names.update({f"b{k}": n for k, n in enumerate(d.get("to") or [])})
    found, missing = md_of_run(rundir, config)
    out: Dict[str, Any] = {"signature": sig, "interfaces": config["simulation"]["interfaces"],
                           "interfaces_source": d.get("interfaces_source", ""), "order_parameter": d.get("order_parameter", ""),
                           "keys": {}, "missing": [k for k, _ in missing]}
    if not found:
        return out
    engine = None
    try:
        for key, (mdir, frames) in found.items():
            full = all_frame_lambdas(rundir, config, mdir, frames, log=lambda *a: None)
            ex = excursions_of(rundir, config, mdir, frames, log=lambda *a: None) if full is not None else None
            if full is not None:
                # every frame: a thinned trace to draw, with the lowest and highest lambda of each bin (exact edges)
                step = max(1, len(full) // PLOT_POINTS)
                nb = len(full) // step
                bins = np.asarray(full[:nb * step], dtype=float).reshape(nb, step)
                with np.errstate(all="ignore"):
                    tmin, tmax = np.nanmin(bins, axis=1), np.nanmax(bins, axis=1)
                out["keys"][key] = {"state": names.get(key, key), "dir": mdir, "frames_total": len(frames), "every": step,
                                    "trace": [float(x) for x in bins[:, 0]], "tmin": [float(x) for x in tmin],
                                    "tmax": [float(x) for x in tmax], "all_frames": True}
                if ex is not None:
                    # frames of the MD outside its state (frame numbers, and as indices of the thinned trace)
                    out["keys"][key].update(excursions=[list(x) for x in ex],
                                            excursions_trace=[[a // step, -(-b // step), c] for a, b, c in ex])
                continue
            if engine is None:
                engine = make_engine(rundir, config)
            lam = frame_lambdas(engine, frames, mdir, engine.exe_dir)
            step = max(1, len(frames) // MAX_FRAMES)
            out["keys"][key] = {"state": names.get(key, key), "dir": mdir, "frames_total": len(frames), "every": step,
                                "trace": lam}
    finally:
        if engine is not None:
            shutil.rmtree(engine.exe_dir, ignore_errors=True)
    return summarize(out, d)


def summarize(out: Dict[str, Any], d: Dict[str, Any]) -> Dict[str, Any]:
    """Percentiles, histogram and the proposed interfaces from the lambda traces, after the skipped start of
    every MD (md_skip.json of its folder, read now: the skip line can be dragged without a new evaluation)."""
    default_skip = float(d.get("md_skip", 0.2))
    for v in (out.get("keys") or {}).values():
        lam = v["trace"]
        v["skip"] = skip_of(v["dir"], default_skip)
        i0 = int(v["skip"] * len(lam))
        # frames outside the state the MD was set up in (a defect on another site) belong to another state
        ex = v.get("excursions_trace")
        idx, v["from_setup"] = used_frames(len(lam), i0, ex)
        if ex is not None:
            v["exits"], v["exits_other"] = count_exits(v.get("excursions"), int(v["skip"] * v["frames_total"]),
                                                       len(d.get("to") or []))
        used = [lam[i] for i in idx]
        v["used"] = idx[0] if idx else 0
        v.update(hist=histogram(used), **percentiles(used))
        if v.get("tmin"):
            # lambda on every frame: the extremes from the bins, not from the thinned trace
            lo, hi = np.asarray([v["tmin"][i] for i in idx]), np.asarray([v["tmax"][i] for i in idx])
            if np.isfinite(lo).any():
                v["min"], v["max"] = float(np.nanmin(lo)), float(np.nanmax(hi))
    for k in ("proposed", "lamres", "too_fast", "proposed_error"):
        out.pop(k, None)
    keys_b = [k for k in (d.get("md") or {}) if k != "a"]
    if "a" in out["keys"] and keys_b and all(k in out["keys"] for k in keys_b):
        pct = out["keys"]
        op = {"lambda_a": pct["a"]["p50"], "lambda_b": min(pct[k]["p50"] for k in keys_b), "label": d.get("order_parameter", "")}
        try:
            la, lb, res = gen.interfaces_for(op, pct, 1, float(d.get("interface_margin", 0.2)), ("a", keys_b),
                                             mirror=d.get("mirror"))
            out["proposed"] = [la, lb]
            out["lamres"] = res
            a = out["keys"]["a"]
            fast = too_fast(dict(a, skip=0, trace=[a["trace"][i] for i in
                                                    used_frames(len(a["trace"]), int(a["skip"] * len(a["trace"])),
                                                                a.get("excursions_trace"))[0]]), lb)
            if fast:
                out["too_fast"] = fast
        except ValueError as exc:
            out["proposed_error"] = str(exc)
            out["too_fast"] = str(exc)
    return out


STATS_VERSION = "excursions-1"   # md_stats.json: the frames of an MD outside its state (excursions)
MIN_USED = 20   # frames after the skipped start (before the defect leaves its state) needed to use the MD frames


def setup_conf(rundir: str, current: str) -> str:
    """The run's setup frame as Generate wrote it (initial.<ext>, the start state's structure)."""
    if not current.startswith("initial_md"):
        return current
    for name in sorted(os.listdir(rundir)):
        if name.startswith("initial.") and os.path.isfile(os.path.join(rundir, name)):
            return name
    return current


TOO_FAST_EXITS = 3   # the start state's MD leaving it this often: the rate can be taken from the MD


def too_fast(a: Dict[str, Any], lam_b: float) -> str:
    """Why RETIS is not needed: the start state's own MD (after the skipped start) leaves it again and again, by the
    end-state codes of the order parameter (TOO_FAST_EXITS: one or two transitions seen in the MD, e.g. a defect
    hopping at a high temperature, do not make RETIS needless); without codes: it reaches lambda_B."""
    if a.get("exits") is not None:
        if int(a["exits"]) >= TOO_FAST_EXITS:
            return (f"the plain MD of the start state reaches an end state of the run {a['exits']} times (after its "
                    "skipped start): the transition is fast compared with the MD, RETIS is not needed (take the rate "
                    "from MD)")
        if int(a.get("exits_other") or 0) >= TOO_FAST_EXITS:
            return (f"the plain MD of the start state goes {a['exits_other']} times into a state this run rejects "
                    "(after its skipped start): the two are not separate states in this MD (e.g. a dimer orientation "
                    "the force field does not hold), RETIS from it is not possible")
        return ""
    lam = [x for x in a["trace"][int(a.get("skip", 0) * len(a["trace"])):]] or a["trace"]
    hits = sum(1 for x in lam if x >= lam_b)
    if hits:
        return (f"the plain MD of the start state reaches lambda_B = {lam_b:.4g} in {hits} of {len(lam)} frames: "
                "the transition is fast compared with the MD, RETIS is not needed (take the rate from MD)")
    return ""


def write_outcome(rundir: str, outcome: str, reason: str) -> None:
    with open(os.path.join(rundir, "outcome.json"), "w", encoding="utf-8") as fh:
        json.dump({"outcome": outcome, "reason": reason}, fh)


def place(rundir: str, log=print) -> int:
    rundir = run_path(rundir)
    toml_file = os.path.join(rundir, "infretis.toml")
    with open(toml_file, "rb") as fh:
        config = tomli.load(fh)
    d = config.get("designer") or {}
    source = d.get("interfaces_source", "margin")
    # the production run is the last infinit round (also for runs generated before InfRETISsimo added it)
    prod = gen.production_steps_of(rundir, config)
    rounds = [int(x) for x in config["infinit"].get("steps_per_iter", [])]
    planned = gen.with_production(rounds, prod)
    if planned != rounds:
        config["infinit"]["steps_per_iter"] = planned
        d["production_steps"] = prod
        config["designer"] = d
        with open(toml_file, "wb") as fh:
            tomli_w.dump(config, fh)
        log(f"place_interfaces: production round of {prod} steps added after the infinit rounds {rounds}")
    if os.path.isfile(os.path.join(rundir, "restart.toml")):
        # rows of infretis_data a stop between a row and restart.toml left behind (written twice or too early)
        from infretis.tools.designer import repair

        repair.fix_rows_at_start(rundir, log=lambda m: log("place_interfaces: " + m))
    if os.path.isdir(os.path.join(rundir, "load")):
        log(f"place_interfaces: the run has started (load/): interfaces kept; infinit continues at round "
            f"{config['infinit'].get('cstep')} of {len(planned)}")
        return 0
    if source == "hand":
        log("place_interfaces: interfaces set by hand: kept")
        return 0
    md: Dict[str, str] = d.get("md") or {}
    if not md:
        log("place_interfaces: no [designer] md entry in infretis.toml: interfaces kept")
        return 0
    found, missing = md_of_run(rundir, config)
    if missing:
        names = ", ".join(f"{k} ({m})" for k, m in missing)
        if source == "probe":
            log(f"place_interfaces: no MD for {names}: the probe-based interfaces are kept")
            return 0
        log(f"place_interfaces: no MD for {names}: run the state MD first (Run MD in InfRETISsimo, md/<state>/md.sh) "
            "or put a trajectory of the state into that folder")
        return 1
    engine = make_engine(rundir, config)
    exe_dir = engine.exe_dir
    default_skip = float(d.get("md_skip", 0.2))
    try:
        # the start of every MD (equilibration) is skipped: md_skip.json of the state, else [designer] md_skip
        # lambda on every frame (md_lambdas: made while the MD ran, else now in one pass through it), after the
        # skipped start; frames[k] belongs to lams[k]
        lams, picked, left, from_setup, n_exits = {}, {}, {}, {}, {}
        for k, (mdir, frames) in list(found.items()):
            n0 = int(skip_of(mdir, default_skip) * len(frames))
            full = all_frame_lambdas(rundir, config, mdir, frames, log)
            if full is not None:
                # the MD's frames in the state it was set up in (not those of a defect on another site)
                ex = excursions_of(rundir, config, mdir, frames, log)
                idx, from_setup[k] = used_frames(len(frames), n0, ex)
                if ex is not None:
                    n_exits[k] = count_exits(ex, n0, len(d.get("to") or []))
                if ex:
                    left[k] = ex[0][0]
                    log(f"place_interfaces: the MD of {os.path.basename(mdir)} leaves its state {len(ex)} time(s), first "
                        f"at frame {ex[0][0]} of {len(frames)}; {len(idx)} frames in the state are used"
                        + (" (from the setup frame: it left before the skipped start ended)" if from_setup[k] else ""))
                lams[k], picked[k] = [float(full[i]) for i in idx], [frames[i] for i in idx]
            else:
                use = frames[n0:] or frames
                step = max(1, len(use) // MAX_FRAMES)
                lams[k], picked[k] = frame_lambdas(engine, use, mdir, exe_dir), use[::step]
            found[k] = (mdir, picked[k])
        pct = {k: percentiles(v) for k, v in lams.items()}
        keys_b = [k for k in md if k != "a"]
        op = {"lambda_a": pct["a"]["p50"], "lambda_b": min(pct[k]["p50"] for k in keys_b),
              "label": d.get("order_parameter", "")}
        try:
            how: Dict[str, Any] = {}
            lam_a, lam_b, lamres = gen.interfaces_for(op, pct, 1, float(d.get("interface_margin", 0.2)), ("a", keys_b),
                                                      info=how, mirror=d.get("mirror"))
        except ValueError as exc:
            if d.get("retis_anyway"):   # chosen by hand: no outcome, but no interfaces either
                log(f"place_interfaces: {exc}\nplace_interfaces: RETIS anyway was chosen, but the MD of the states "
                    "gives no interfaces: set lambda_B of the arrow by hand or check its order parameter")
                return 1
            write_outcome(rundir, "too_fast", f"the MD ranges of the states overlap: {exc}")
            log(f"place_interfaces: {exc}\nplace_interfaces: the transition does not need RETIS (outcome.json); no run")
            return 3
        ea = n_exits.get("a")
        fast = too_fast({"trace": lams["a"], "skip": 0, "exits": ea[0] if ea else None,
                         "exits_other": ea[1] if ea else 0}, lam_b)
        if fast and d.get("retis_anyway"):
            log(f"place_interfaces: {fast}; RETIS anyway (chosen by hand)")
            fast = ""
        if fast:
            write_outcome(rundir, "too_fast", fast)
            log(f"place_interfaces: {fast} (outcome.json); no run")
            return 3
        # starting frame: the start-state frame closest to lambda_A from below (a frame on or above lambda_A
        # is not in state A, and infinit cannot start there)
        mdir_a, frames_a = found["a"]
        la_arr = np.asarray(lams["a"])
        below = np.flatnonzero(la_arr < lam_a)
        if below.size == 0:
            raise ValueError(f"no frame of the start state lies below lambda_A = {lam_a}")
        k = int(below[np.nanargmax(la_arr[below])])
        fname, idx = frames_a[k]
        old = config["infinit"].get("initial_conf", "initial")
        start = "initial_md" + os.path.splitext(fname)[1]
        if from_setup.get("a"):
            # the start state's MD left it before its equilibration ended: the setup frame starts the run
            start = setup_conf(rundir, old)
            config["infinit"]["initial_conf"] = start
            fname, idx = None, -1
            log(f"place_interfaces: the run starts from the setup frame ({start})")
        else:
            try:
                engine._extract_frame(os.path.join(mdir_a, fname), int(idx), os.path.join(rundir, start))
                config["infinit"]["initial_conf"] = start
            except Exception as exc:  # pylint: disable=broad-except
                log(f"place_interfaces: could not extract the starting frame ({exc}): {old} is kept")
                start = old
    finally:
        shutil.rmtree(exe_dir, ignore_errors=True)
    hand_b = d.get("lambda_b_hand")
    if hand_b is not None and float(hand_b) > lam_a:
        log(f"place_interfaces: lambda_B set by hand: {hand_b} (the MD gives {lam_b})")
        lam_b = float(hand_b)
    if how.get("lambda_b_rule") == "mirror":
        # A -> A': the end state's statistics are the start state's, mirrored (B's own MD wanders on)
        la_s, lb_s = (float(v) for v in d["mirror"])
        guesses = lambda_b_guesses([[lb_s - (v - la_s) for v in lams["a"]]], lam_b)
    else:
        guesses = lambda_b_guesses([lams[k] for k in keys_b], lam_b)
    if guesses:
        config["infinit"]["lambda_b_guesses"] = guesses
    config["simulation"]["interfaces"] = [lam_a, lam_b]
    config["infinit"]["lamres"] = lamres
    d["interfaces_source"] = "md"
    config["designer"] = d
    with open(toml_file, "wb") as fh:
        tomli_w.dump(config, fh)
    result = {"interfaces": [lam_a, lam_b], "lamres": lamres, "lambda_b_rule": how.get("lambda_b_rule"),
              "lambda_a_rule": how.get("lambda_a_rule"), "lambda_b_main": how.get("lambda_b_main", False),
              "lambda_b_note": how.get("note", ""), "lambda_b_guesses": guesses,
              "lambda_b_hand": hand_b, "percentiles": pct, "initial_conf": start,
              "initial_frame": [fname, int(idx)], "initial_lambda": lams["a"][k], "left_at": left,
              "md": {k: v[0] for k, v in found.items()}}
    with open(os.path.join(rundir, "md_interfaces.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    where_b = ("at the edge of the main peak of the end state towards A (a side peak / rare excursion beyond a "
               "valley is not B)" if how.get("lambda_b_main") else
               "at the edge of the end state towards A (lowest lambda of its MD)" if how.get("lambda_b_rule") == "edge"
               else "the start state's edge mirrored into its symmetry copy (A -> A': lambda of the end structure minus "
                    "how far the MD of A gets from the start structure towards B)" if how.get("lambda_b_rule") == "mirror"
               else "just below the 20th percentile of the end state")
    where_a = ("just above the 80th percentile of the main peak of the start state (a side peak beyond a valley "
               "held the plain 80th percentile)" if how.get("lambda_a_rule") == "main peak"
               else "just above the 80th percentile of the start state")
    if how.get("note"):
        log(f"place_interfaces: {how['note']}")
    log(f"place_interfaces: lambda_A = {lam_a} ({where_a}), lambda_B = {lam_b} "
        f"({where_b}), lamres = {lamres}; start from {start} (lambda {lams['a'][k]:.4g})")
    for k, p in pct.items():
        log(f"  {k} ({os.path.basename(found[k][0])}): {p['n']} frames, lambda p20 {p['p20']:.4g} p50 {p['p50']:.4g} "
            f"p80 {p['p80']:.4g} (min {p['min']:.4g}, max {p['max']:.4g})")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--stats" in argv:
        i = argv.index("--stats")
        out = argv[i + 1]
        rest = argv[:i] + argv[i + 2:]
        result = stats(rest[0] if rest else ".")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(result, fh)
        return 0
    rundir = argv[0] if argv else "."
    try:
        return place(rundir)
    except ValueError as exc:
        print(f"place_interfaces: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
