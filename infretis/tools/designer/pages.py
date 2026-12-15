"""The inspection pages of InfRETISsimo: the MD of a state and a RETIS run.

MD page: the temperature along the MD (as the engine reported it, or for a
LAMMPS dump without it the translational kinetic temperature from the
velocities) and the frames' order parameters (``md_stats``); the start of the
MD that is skipped before lambda_A / lambda_B are taken (``md_skip.json``).

RETIS page: ``inft wham`` on one round with fixed interfaces (the running
round once it holds at least as many paths as the last completed one, as in
the hand-made rate figures), reduced to ``<run>/inspect.json``: running
averages of the flux, the crossing probability and the rate, P_cross(lambda)
and the block errors. The WHAM folder itself is removed again (one file per
run instead of twenty).
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tomli

from infretis.tools.designer import generate as gen

MAX_POINTS = 400
MIN_ROUND_PATHS = 200   # as the hand-made rate figures: the running round alone from this many paths on


def log_tail(folder: str, n: int = 40) -> Tuple[str, str]:
    """Last lines of the newest slurm-<id>.log of a folder (without the SLURM statistics block): (file, text)."""
    logs = [f for f in os.listdir(folder) if re.fullmatch(r"slurm-\d+\.log", f)] if os.path.isdir(folder) else []
    if not logs:
        return "", ""
    log = max(logs, key=lambda f: int(re.findall(r"\d+", f)[0]))
    with open(os.path.join(folder, log), encoding="utf-8", errors="replace") as fh:
        text = fh.read()[-60000:]
    text = text.split("JOB STATISTICS")[0]
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip() and not ln.startswith("│ ") and not re.fullmatch(r"=+", ln.strip())]
    # infretis writes to the slurm log only while starting (the run logs to sim.log), so its end can be old:
    # say when it was last written
    import time

    mtime = os.path.getmtime(os.path.join(folder, log))
    age = max(0.0, time.time() - mtime)
    ago = f"{age / 60:.0f} min ago" if age < 5400 else f"{age / 3600:.1f} h ago"
    return f"{log} (last written {time.strftime('%H:%M', time.localtime(mtime))}, {ago})", "\n".join(lines[-n:])


def job_script(folder: str, name: str) -> Dict[str, str]:
    """The SLURM input of a folder: its job script (run.sh / md.sh) split into the #SBATCH lines and the rest."""
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    head = [ln for ln in lines if ln.startswith("#SBATCH")]
    rest = [ln for ln in lines if not ln.startswith("#SBATCH")]
    return {"file": name, "header": "\n".join(head), "body": "\n".join(rest)}


def _lambda_edit_values(lambda_b: Any, cap: Any) -> Tuple[Optional[float], Any]:
    lb = None if lambda_b in (None, "") else float(lambda_b)
    if cap in (None, ""):
        return lb, None
    c = str(cap).strip().lower()
    if c in ("auto", "none", "off", "no"):
        return lb, "none" if c != "auto" else "auto"
    return lb, float(cap)


def set_run_lambda(tdir: str, lambda_b: Any = None, interface_cap: Any = None) -> Dict[str, Any]:
    """λ_B and the λ cap of one run, set by hand on the RETIS page.

    A run that has not started: written into its infretis.toml (λ_B stays when place_interfaces puts λ_A from
    the MD). A started run: infinit_edits.toml, which infinit applies at the end of the current short round
    (the paths of a round all have the same λ_B). Not in the production run: it has one λ_B and cap.
    ``lambda_b`` None: unchanged; ``interface_cap`` "auto", "none", a number or None (unchanged).
    """
    gen.refuse_linked(tdir, "set λ_B / λ cap of")
    import time

    import tomli_w

    lb, cap = _lambda_edit_values(lambda_b, interface_cap)
    if lb is None and cap is None:
        raise ValueError("nothing to change: give λ_B and/or the λ cap (auto, none or a number)")
    with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
        cfg = tomli.load(fh)
    intf = cfg["simulation"]["interfaces"]
    if lb is not None and lb <= float(intf[0]):
        raise ValueError(f"λ_B = {lb:g} must lie above λ_A = {intf[0]:g}")
    if cap not in (None, "auto", "none") and lb is not None and cap > lb:
        raise ValueError(f"λ cap {cap:g} above λ_B {lb:g}")
    started = os.path.isdir(os.path.join(tdir, "load"))
    inf = cfg.get("infinit") or {}
    rounds, cstep = inf.get("steps_per_iter") or [], int(inf.get("cstep", -1))
    changes = ([f"lambda_B {lb:g}"] if lb is not None else []) + ([f"lambda cap {cap}"] if cap is not None else [])
    if started:
        if cstep >= len(rounds) - 1:
            raise ValueError("the production run has started: it keeps its λ_B and λ cap (Start anew to change them)")
        f = os.path.join(tdir, "infinit_edits.toml")
        edits: Dict[str, Any] = {}
        if os.path.isfile(f):
            with open(f, "rb") as fh:
                edits = tomli.load(fh)
        if lb is not None:
            edits["lambda_b"] = lb
        if cap is not None:
            edits["interface_cap"] = cap
        part = f + ".tmp"
        with open(part, "wb") as fh:
            tomli_w.dump(edits, fh)
        os.replace(part, f)
        how = f"pending: infinit applies it at the end of round {cstep + 1}"
    else:
        if gen.job_active(tdir):
            raise ValueError("the job is starting (interfaces being placed): wait until it runs, then it applies "
                             "from the next round, or stop it first")
        d = cfg.setdefault("designer", {})
        if lb is not None:
            d["lambda_b_hand"] = lb
            intf[-1] = lb
        tis = cfg["simulation"].setdefault("tis_set", {})
        if cap == "auto":
            inf["auto_cap"] = True
            tis.pop("interface_cap", None)
        elif cap == "none":
            inf["auto_cap"] = False
            tis.pop("interface_cap", None)
        elif cap is not None:
            inf["auto_cap"] = False
            tis["interface_cap"] = cap
        cfg["infinit"] = inf
        with open(os.path.join(tdir, "infretis.toml"), "wb") as fh:
            tomli_w.dump(cfg, fh)
        how = "written into infretis.toml (the run has not started)"
    with open(os.path.join(tdir, "adjustments.log"), "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + "  by hand: " + ", ".join(changes) + f" ({how})\n")
    return {"changes": changes, "how": how}


def lambda_edits(tdir: str) -> Dict[str, Any]:
    """Pending (infinit_edits.toml) and applied (infinit_edits_<k>.applied.toml) changes by hand."""
    out: Dict[str, Any] = {"pending": None, "applied": []}
    f = os.path.join(tdir, "infinit_edits.toml")
    try:
        if os.path.isfile(f):
            with open(f, "rb") as fh:
                out["pending"] = tomli.load(fh)
        for g in sorted(glob.glob(os.path.join(tdir, "infinit_edits_*.applied.toml"))):
            with open(g, "rb") as fh:
                out["applied"].append({"round": int(os.path.basename(g).split("_")[2].split(".")[0]) + 1,
                                       **tomli.load(fh)})
    except (OSError, ValueError):
        pass
    return out


def set_job_header(folder: str, name: str, header: str) -> List[str]:
    """Replace the #SBATCH lines of a folder's job script (the SLURM input box); returns the changed lines.

    Only while no job of the folder is queued or running (a running job keeps the script it started with).
    Every line must be an #SBATCH option, and --output=slurm-%j.log stays (InfRETISsimo finds the job's log
    and state through it). Noted in adjustments.log.
    """
    import time

    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        raise ValueError(f"no {name} in {folder} (Generate writes it)")
    if gen.job_active(folder):
        raise ValueError("a job of this folder is queued or running: stop it first, then change its SLURM input")
    new = [ln.strip() for ln in header.splitlines() if ln.strip()]
    bad = [ln for ln in new if not re.fullmatch(r"#SBATCH\s+-{1,2}[A-Za-z][\w-]*(\s*=?\s*\S.*)?", ln)]
    if bad:
        raise ValueError("only #SBATCH option lines, e.g. '#SBATCH --mem=32G'; not: " + "; ".join(bad))
    if not any(re.fullmatch(r"#SBATCH\s+--output=slurm-%j\.log", ln) for ln in new):
        raise ValueError("keep '#SBATCH --output=slurm-%j.log': InfRETISsimo reads the job's log and state from it")
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    old = [ln for ln in lines if ln.startswith("#SBATCH")]
    first = next((i for i, ln in enumerate(lines) if ln.startswith("#SBATCH")), 1)
    rest = [ln for ln in lines if not ln.startswith("#SBATCH")]
    out = rest[:first] + new + rest[first:]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    changed = [f"{a} -> {b}" for a, b in zip(old, new) if a != b] + [f"+ {b}" for b in new[len(old):]] + \
        [f"- {a}" for a in old[len(new):]]
    if changed:
        with open(os.path.join(folder, "adjustments.log"), "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name} SLURM input: " + "; ".join(changed) + "\n")
    return changed


def mark_inspected(folder: str) -> Optional[int]:
    """Note that the newest failed job of a folder was looked at (the Run button may be pressed again)."""
    info = gen.slurm_info(folder)
    if not info:
        return None
    with open(os.path.join(folder, "inspected.txt"), "a", encoding="utf-8") as fh:
        fh.write(f"{info['job']}\n")
    return int(info["job"])


def _sub(seq: List[Any], every: int) -> List[Any]:
    return list(seq[::every])


def md_temperature(mdir: str, fr: Dict[str, Any], engine: Dict[str, Any]) -> Tuple[Optional[List[float]], str]:
    """Temperature along the MD, sampled like the lambda traces (every n-th frame, at most MAX_POINTS)."""
    every = max(1, int(fr.get("n") or 0) // MAX_POINTS)
    fjson = os.path.join(mdir, "md_frames.json")
    if os.path.isfile(fjson):
        with open(fjson, encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta.get("temp") and any(t is not None for t in meta["temp"]):
            return _sub(meta["temp"], every), "temperature reported by the engine"
    settings = engine.get("settings") or {}
    if engine.get("class") != "lammps" or not fr.get("frames"):
        return None, "no temperature: the engine did not report one for this MD"
    oxdna = str(settings.get("atom_style", "")).lower() == "oxdna"
    if not oxdna and str(settings.get("units", "lj")).lower() != "lj":
        return None, "no temperature: velocities in non-reduced units are not converted"
    from infretis.classes.engines.lammps import read_lammpstrj_full
    from infretis.classes.packedstore import idx_file_of, read_frame_text, zidx_file_of

    mass = float(settings.get("mass", 3.1575 if oxdna else 1.0))
    temps: List[Optional[float]] = []
    natoms: Dict[str, int] = {}
    in_file: Dict[str, int] = {}
    for fname, idx in fr["frames"]:
        in_file[fname] = max(in_file.get(fname, 0), int(idx) + 1)
    for fname, idx in fr["frames"][::every]:
        path = os.path.join(mdir, fname)
        packed = os.path.isfile(idx_file_of(path)) or os.path.isfile(zidx_file_of(path))
        if fname not in natoms:
            if packed:   # a packed chunk (maybe compressed): the header of its first frame
                head = read_frame_text(path, 0, 0).splitlines()[:4]
            else:
                with open(path, encoding="utf-8") as fh:
                    head = [fh.readline() for _ in range(4)]
            natoms[fname] = int(head[3])
        try:
            if packed:   # a packed chunk: one seek through its table
                _, _, vel, _, _ = read_lammpstrj_full(path, int(idx), natoms[fname])
            else:   # a plain dump: never read it from the top for every frame (an 11 GB MD took hours)
                vel = _velocities_near(path, int(idx), in_file[fname], natoms[fname])
            temps.append(float(mass * np.sum(vel ** 2) / (3 * vel.shape[0])))
        except Exception:  # pylint: disable=broad-except
            temps.append(None)
    return temps, f"translational kinetic temperature from the velocities (mass {mass:g}, k_B = 1)"


def _frame_at(fh: Any, start: int, n_atoms: int) -> Tuple[int, List[bytes]]:
    """The first frame (``ITEM: TIMESTEP``) at or after byte ``start`` of an open dump: (its byte offset, its lines)."""
    fh.seek(start)
    if start:
        fh.seek(start - 1)
        if fh.read(1) != b"\n":
            fh.readline()   # the rest of a line cut by the seek
    while True:
        pos = fh.tell()
        line = fh.readline()
        if not line:
            raise IndexError(f"no frame after byte {start}")
        if line.startswith(b"ITEM: TIMESTEP"):
            break
    lines = [line] + [fh.readline() for _ in range(n_atoms + 8)]
    if not lines[-1]:
        raise IndexError(f"frame at byte {pos} is incomplete")
    return pos, lines


def _velocities_near(path: str, idx: int, nframes: int, n_atoms: int) -> np.ndarray:
    """The velocities of frame idx of a plain LAMMPS dump without reading it from the top: a seek to idx / nframes of
    the file, then the time step of the frame found tells which frame it is (steps go up by the dump interval of the
    first two frames) and the seek is corrected; a file whose steps are not regular gives the frame next to idx.
    Atoms sorted by id, columns id type x y z vx vy vz as read_lammpstrj_full."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        _, first = _frame_at(fh, 0, n_atoms)
        step0 = int(first[1])
        try:
            dstep = int(_frame_at(fh, len(b"".join(first)), n_atoms)[1][1]) - step0
        except IndexError:
            dstep = 0
        width = len(b"".join(first))
        pos, lines = _frame_at(fh, min(int(size * idx / max(nframes, 1)), max(size - width, 0)), n_atoms)
        for _ in range(12):
            if dstep <= 0:
                break
            here, rem = divmod(int(lines[1]) - step0, dstep)
            if rem or here == idx:
                break
            width = len(b"".join(lines))
            if 0 < idx - here <= 4:   # a few frames short: walk on
                pos, lines = _frame_at(fh, pos + width, n_atoms)
            else:
                pos, lines = _frame_at(fh, max(0, pos + (idx - here) * width - width // 2), n_atoms)
    data = np.loadtxt([x.decode() for x in lines[9:]], ndmin=2)
    return data[np.argsort(data[:, 0]), 5:8]


_TEMP_CACHE: Dict[Any, Tuple[Optional[List[float]], str]] = {}
_TEMP_LOCKS: Dict[str, Any] = {}   # one computation per MD folder at a time: open pages that ask again wait for it


def cached_md_temperature(mdir: str, fr: Dict[str, Any], engine: Dict[str, Any]) -> Tuple[Optional[List[float]], str]:
    """md_temperature, kept in memory until the MD changes (reading ~400 frames takes seconds): opening an MD
    page again is instant."""
    files = [os.path.join(mdir, "md_frames.json")] + [os.path.join(mdir, f) for f in fr.get("files", [])]
    key = (os.path.abspath(mdir), int(fr.get("n") or 0),
           tuple((os.path.getmtime(f), os.path.getsize(f)) if os.path.isfile(f) else None for f in files),
           json.dumps(engine.get("settings") or {}, sort_keys=True, default=str))
    import threading

    lock = _TEMP_LOCKS.setdefault(key[0], threading.Lock())
    with lock:
        if key not in _TEMP_CACHE:
            if len(_TEMP_CACHE) > 64:
                _TEMP_CACHE.clear()
            _TEMP_CACHE[key] = md_temperature(mdir, fr, engine)
        return _TEMP_CACHE[key]


def md_thermostat(mdir: str) -> Optional[bool]:
    """Whether the LAMMPS input of a state MD (input/*.input / *.in) holds the temperature: a fix of gen.THERMOSTAT_FIXES
    (fix langevin, nvt, nve/dotc/langevin, ...); None when there is no LAMMPS input to read."""
    files = [os.path.join(mdir, "input", f) for f in sorted(os.listdir(os.path.join(mdir, "input")))] \
        if os.path.isdir(os.path.join(mdir, "input")) else []
    files = [f for f in files if f.endswith((".input", ".in")) or os.path.basename(f).startswith("in.")]
    if not files:
        return None
    for f in files:
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                if gen.has_thermostat(fh.read()):
                    return True
        except OSError:
            continue
    return False


def timestep_check(temp: List[Optional[float]], ekin: Optional[List[Optional[float]]], vpot: Optional[List[Optional[float]]],
                   target: Optional[float], skip: float = 0.2, thermostat: Optional[bool] = None) -> Optional[Dict[str, Any]]:
    """Is the time step of the state MD stable, and is the MD at its temperature? From the frames after the skipped
    start (per frame: temperature, and kinetic / potential energy when the engine reported them).

    - blown up: a temperature or energy that is not finite, or a temperature above 3 x the target;
    - energy: without a thermostat (NVE) the total energy is conserved when the time step is stable: its fluctuation
      and its drift over the MD are compared with the fluctuation of the kinetic energy (ratio < 0.05: conserved,
      the time step is stable; above that in a run without a thermostat (``thermostat`` False, from its input):
      0.05 - 0.2 at the edge, more: too large). With a thermostat the total energy is not conserved and only the
      temperature tells (a too large step heats a Langevin run);
    - temperature: the mean after the skip against the target (3 % ok, 10 % warning, more: wrong ensemble).

    Returns {verdict: ok / warn / bad, lines: [[text, ok / warn / bad / info], ...], numbers} or None (no data)."""
    def tail(xs):
        xs = list(xs or [])
        return xs[int(len(xs) * min(max(skip, 0.0), 0.9)):]

    T = tail(temp)
    if len(T) < 10:
        return None
    lines: List[List[str]] = []
    nums: Dict[str, Any] = {}
    unstable: List[str] = []   # the dynamics of the state are not stable (blown up, energy drifting without a thermostat)
    bad_vals = [x for x in T if x is not None and not np.isfinite(x)]
    Tf = np.array([x for x in T if x is not None and np.isfinite(x)], dtype=float)
    if bad_vals:
        lines.append([f"{len(bad_vals)} frames with a temperature that is not finite: the MD blew up (time step too large, or overlapping atoms at the start)", "bad"])
        unstable.append("the MD blew up (temperature not finite)")
    if target and len(Tf) and Tf.max() > 3 * target:
        lines.append([f"temperature up to {Tf.max():.4g} (target {target:g}): the MD blows up in places, a smaller time step is needed", "bad"])
        unstable.append(f"temperature up to {Tf.max():.4g} (target {target:g})")
    conserved = None
    if ekin and vpot and len(ekin) == len(temp) and len(vpot) == len(temp):
        pairs = [(i, a, b) for i, (a, b) in enumerate(zip(tail(ekin), tail(vpot))) if a is not None and b is not None]
        if len(pairs) >= 10:
            idx = np.array([p[0] for p in pairs], dtype=float)
            ek = np.array([p[1] for p in pairs], dtype=float)
            et = ek + np.array([p[2] for p in pairs], dtype=float)
            if np.all(np.isfinite(et)):
                slope = np.polyfit(idx, et, 1)[0] if np.ptp(idx) > 0 else 0.0
                sd_e, sd_k, drift = float(np.std(et)), float(np.std(ek)), float(slope * np.ptp(idx))
                ratio = max(sd_e, abs(drift)) / sd_k if sd_k > 0 else float("inf")
                nums.update(etot_sd=sd_e, etot_drift=drift, ekin_sd=sd_k, ratio=ratio)
                conserved = ratio < 0.05
                if conserved:
                    lines.append([f"total energy conserved (fluctuation {sd_e:.3g}, drift {drift:+.3g} over the MD, against {sd_k:.3g} of the kinetic energy): "
                                  "NVE with a stable time step", "ok"])
                elif thermostat:
                    lines.append([f"total energy not conserved, as expected with the thermostat of the input (fluctuation {sd_e:.3g} against "
                                  f"{sd_k:.3g} of the kinetic energy): the temperature below tells whether the time step is stable", "info"])
                elif thermostat is False:
                    lines.append([f"total energy not conserved without a thermostat (fluctuation {sd_e:.3g}, drift {drift:+.3g} over the MD, "
                                  f"against {sd_k:.3g} of the kinetic energy; ratio {ratio:.2f}): "
                                  + ("the time step is at the edge" if ratio < 0.2 else "the time step is too large (try half)"), "warn" if ratio < 0.2 else "bad"])
                    if ratio >= 0.2:
                        unstable.append(f"total energy drifts without a thermostat (ratio {ratio:.2f}): time step too large")
                else:
                    lines.append([f"total energy not conserved (fluctuation {sd_e:.3g}, drift {drift:+.3g}, kinetic energy {sd_k:.3g}; ratio {ratio:.2f}): "
                                  "fine with a thermostat; without one (NVE) the time step is too large", "info" if ratio < 0.2 else "warn"])
    if target and len(Tf):
        mean = float(Tf.mean())
        dev = mean / target - 1.0
        nums.update(T_mean=mean, T_target=target, T_dev=dev)
        txt = f"mean temperature {mean:.4g} after the skipped start, target {target:g} ({100 * dev:+.1f} %)"
        if abs(dev) < 0.03:
            lines.append([txt, "ok"])
        elif abs(dev) < 0.10:
            lines.append([txt + ": a bit off (a thermostat that is too weak, a short MD, or a time step at the edge)", "warn"])
        elif conserved:
            lines.append([txt + ": NVE without a thermostat does not hold the temperature. The kinetic energy went into the potential energy "
                          "(a minimised start structure takes about half of it), so the state is not sampled at the target temperature, "
                          "and λ_A / λ_B placed from this MD are too narrow. Use a thermostat for the state MD (or equilibrate at T first).", "bad"])
        else:
            lines.append([txt + (": too hot, the time step is too large for the thermostat" if dev > 0 else ": too cold, the thermostat does not hold the temperature"), "bad"])
    if not lines:
        return None
    order = {"ok": 0, "info": 0, "warn": 1, "bad": 2}
    worst = max(order[x[1]] for x in lines)
    return {"verdict": ["ok", "warn", "bad"][worst], "lines": lines, "numbers": nums, "nve": conserved, "unstable": unstable}


def md_stability(system: Dict[str, Any], mdir: str) -> Optional[Dict[str, Any]]:
    """The time step check of a done state MD for its box in the drawing (md_status), cheap: only from the engine's
    per-frame data in md_frames.json (cached until it changes), never from the frames themselves. Returns {verdict,
    unstable: [reasons], T_dev, T_mean, T_target} or None."""
    from infretis.tools.designer.engines import ENGINES
    from infretis.tools.designer.place_interfaces import skip_of

    try:
        vals = {f["key"]: f.get("default") for f in ENGINES[system["engine"]["class"]]["fields"]}
        vals.update(system["engine"].get("settings") or {})
        target: Optional[float] = float(vals.get("temperature"))
    except (TypeError, ValueError, KeyError):
        target = None
    s = {**gen.DEFAULTS, **system.get("settings", {})}
    c = md_timestep_check(mdir, None, target, skip_of(mdir, float(s.get("md_skip", 0.2))))
    if not c:
        return None
    n = c.get("numbers") or {}
    return {"verdict": c["verdict"], "unstable": c.get("unstable") or [], "T_dev": n.get("T_dev"), "T_mean": n.get("T_mean"),
            "T_target": n.get("T_target")}


_CHECK_CACHE: Dict[Any, Optional[Dict[str, Any]]] = {}


def md_timestep_check(mdir: str, temps: Optional[List[Optional[float]]], target: Optional[float],
                      skip: float) -> Optional[Dict[str, Any]]:
    """timestep_check on the full per-frame data of md_frames.json (the engine's temperature and energies), or on the
    sampled temperatures when the engine reported none; kept until md_frames.json changes."""
    fjson = os.path.join(mdir, "md_frames.json")
    try:
        key = (os.path.abspath(mdir), os.path.getmtime(fjson), os.path.getsize(fjson), target, skip,
               None if temps is None else len(temps))
    except OSError:
        return None
    if key not in _CHECK_CACHE:
        if len(_CHECK_CACHE) > 64:
            _CHECK_CACHE.clear()
        try:
            with open(fjson, encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            meta = {}
        thermo = md_thermostat(mdir)
        if meta.get("temp") and any(t is not None for t in meta["temp"]):
            _CHECK_CACHE[key] = timestep_check(meta["temp"], meta.get("ekin"), meta.get("vpot"), target, skip, thermo)
        else:
            _CHECK_CACHE[key] = timestep_check(temps or [], None, None, target, skip, thermo) if temps else None
    return _CHECK_CACHE[key]


def md_page(system: Dict[str, Any], workdir: str, state_id: str) -> Dict[str, Any]:
    """Everything the MD page of a state shows, except the lambda traces (those come from md_stats)."""
    gen.normalize(system)
    state = next((x for x in system["states"] if x["id"] == state_id), None)
    if state is None:
        raise ValueError(f"state {state_id} is no longer in the drawing")
    mdir = gen.md_dir(workdir, state)
    s = {**gen.DEFAULTS, **system.get("settings", {})}
    out: Dict[str, Any] = {"state": state["name"], "id": state_id, "dir": mdir, "exists": os.path.isdir(mdir)}
    from infretis.tools.designer.place_interfaces import skip_of

    out["skip"] = skip_of(mdir, float(s.get("md_skip", 0.2)))
    out["skip_default"] = float(s.get("md_skip", 0.2))
    fr = gen.md_frames(mdir, system["engine"]["class"]) if out["exists"] else None
    if fr:
        out.update(done=True, frames=fr.get("n"), source=fr["source"], files=fr.get("files", []))
        out["temp"], out["temp_source"] = cached_md_temperature(mdir, fr, system["engine"])
        out["every"] = max(1, int(fr.get("n") or 0) // MAX_POINTS)
        try:
            from infretis.tools.designer.engines import ENGINES

            vals = {f["key"]: f.get("default") for f in ENGINES[system["engine"]["class"]]["fields"]}
            vals.update(system["engine"].get("settings") or {})
            out["target_temperature"] = float(vals.get("temperature"))
        except (TypeError, ValueError, KeyError):
            pass
        out["dt_check"] = md_timestep_check(mdir, out.get("temp"), out.get("target_temperature"), float(out["skip"] or 0.0))
    else:
        out["done"] = False
    if out["exists"]:
        out["slurm"] = gen.slurm_info(mdir)
        out["failure"] = gen.failure(mdir)
        out["log"], out["log_tail"] = log_tail(mdir)
        out["script"] = job_script(mdir, "md.sh")
    return out


def set_skip(system: Dict[str, Any], workdir: str, state_id: str, skip: float) -> float:
    """Store the skipped start of a state's MD (the dragged line)."""
    state = next(x for x in system["states"] if x["id"] == state_id)
    mdir = gen.md_dir(workdir, state)
    os.makedirs(mdir, exist_ok=True)
    skip = min(0.95, max(0.0, float(skip)))
    with open(os.path.join(mdir, "md_skip.json"), "w", encoding="utf-8") as fh:
        json.dump({"skip": skip}, fh)
    return skip


# ----------------------------------------------------------------------------- RETIS
def _rows(path: str) -> int:
    with open(path, encoding="utf-8") as fh:
        return sum(1 for ln in fh if ln.strip() and not ln.startswith("#"))


def setup_combination(tdir: str) -> Optional[Dict[str, Any]]:
    """In the setup rounds of infinit: the rounds so far combined, as infinit combines them after each round, but in
    time order (round 0, 1, ..., the running round) instead of infinit's interleaved combo_<cstep>.txt, so that the
    running averages, the block errors and a skipped start follow the order in which the paths were made. Round r
    is infretis_<r+1>.toml + infretis_data_<r+1>.txt; the start of each round is skipped as infinit does ([infinit]
    skip x its paths). Only the rounds since lambda_A / lambda_B last moved (infinit then starts the combination
    anew, so does this). None in production, before the first round and when there is nothing to combine.

    Returns {tomls, datas, skip, what} for inftools' combine_data (keep_order)."""
    cur_toml = os.path.join(tdir, "restart.toml")
    if not os.path.isfile(cur_toml):
        cur_toml = os.path.join(tdir, "infretis.toml")
    with open(cur_toml, "rb") as fh:
        cfg = tomli.load(fh)
    inf = cfg.get("infinit") or {}
    rounds = inf.get("steps_per_iter") or []
    cstep = int(inf.get("cstep", -1))
    if cstep < 0 or not rounds or cstep >= len(rounds) - 1:
        return None                                    # not started, or production: that round alone
    frac = float(inf.get("skip", 0.1))
    ri = (cfg.get("simulation") or {}).get("interfaces") or []
    done = []                                          # (round, toml, data, rows), newest first
    for r in range(cstep - 1, -1, -1):
        rtoml, rdata = os.path.join(tdir, f"infretis_{r + 1}.toml"), os.path.join(tdir, f"infretis_data_{r + 1}.txt")
        if not (os.path.isfile(rtoml) and os.path.isfile(rdata)):
            break
        with open(rtoml, "rb") as fh:
            ci = ((tomli.load(fh).get("simulation") or {}).get("interfaces")) or []
        if len(ci) < 2 or len(ri) < 2 or abs(ci[0] - ri[0]) > 1e-12 or abs(ci[-1] - ri[-1]) > 1e-12:
            break                                      # lambda_A / lambda_B moved: the rounds before do not combine
        n = _rows(rdata)
        if n - int(n * frac) >= 1:
            done.append((r, rtoml, rdata, n))
    done.reverse()
    tomls = [d[1] for d in done]
    datas = [d[2] for d in done]
    skip = [int(d[3] * frac) for d in done]
    parts = [f"round {d[0]}" for d in done]
    data = os.path.join(tdir, (cfg.get("output") or {}).get("data_file", "infretis_data.txt"))
    n_cur = _rows(data) if os.path.isfile(data) else 0
    if n_cur >= 2:
        tomls.append(cur_toml); datas.append(data)
        skip.append(int(int((cfg.get("current") or {}).get("cstep", 0)) * frac))
        parts.append(f"running round {cstep} ({n_cur} paths)")
    if len(tomls) < 2:
        return None                                    # nothing to combine with: the running round alone
    return {"tomls": tomls, "datas": datas, "skip": skip,
            "what": "setup rounds combined in time order: " + ", ".join(parts) + f" of {len(rounds) - 1} setup rounds"}


def wham_input(tdir: str) -> Optional[Tuple[str, str, str]]:
    """(toml, data file, what) of the round analysed: one round with fixed interfaces."""
    cur_toml = os.path.join(tdir, "restart.toml")
    if not os.path.isfile(cur_toml):
        cur_toml = os.path.join(tdir, "infretis.toml")
    with open(cur_toml, "rb") as fh:
        cfg = tomli.load(fh)
    data = os.path.join(tdir, (cfg.get("output") or {}).get("data_file", "infretis_data.txt"))
    n_cur = _rows(data) if os.path.isfile(data) else 0
    k = int((cfg.get("infinit") or {}).get("cstep", 0)) - 1
    prev_data, prev_toml = os.path.join(tdir, f"infretis_data_{k + 1}.txt"), os.path.join(tdir, f"infretis_{k + 1}.toml")
    n_prev = _rows(prev_data) if k >= 0 and os.path.isfile(prev_data) and os.path.isfile(prev_toml) else 0
    rnd = (cfg.get("infinit") or {}).get("cstep", "?")
    if n_cur >= MIN_ROUND_PATHS and n_cur >= n_prev:
        return cur_toml, data, f"running infinit round {rnd} ({n_cur} paths)"
    if n_prev >= 2:
        return prev_toml, prev_data, f"last completed infinit round {k} ({n_prev} paths)"
    if n_cur >= 2:
        return cur_toml, data, f"running infinit round {rnd} ({n_cur} paths, few)"
    return None


def _signature(tdir: str) -> str:
    parts = []
    for f in sorted(glob.glob(os.path.join(tdir, "infretis_data*.txt")) + glob.glob(os.path.join(tdir, "restart.toml"))):
        st = os.stat(f)
        parts.append(f"{os.path.basename(f)}:{st.st_size}:{st.st_mtime}")
    return "|".join(parts)


def _table(path: str) -> np.ndarray:
    try:
        return np.atleast_2d(np.loadtxt(path, comments="#"))
    except (OSError, ValueError):
        return np.zeros((0, 0))


def _thin(arr: np.ndarray, cols: Tuple[int, ...]) -> List[List[float]]:
    if arr.size == 0:
        return []
    every = max(1, arr.shape[0] // MAX_POINTS)
    keep = arr[::every]
    if every > 1 and (arr.shape[0] - 1) % every:
        keep = np.vstack([keep, arr[-1:]])
    return [[float(row[c]) if np.isfinite(row[c]) else None for c in cols] for row in keep]


def _err_avg(path: str) -> List[Optional[float]]:
    try:
        with open(path, encoding="utf-8") as fh:
            first = fh.readline()
        vals = first.split("[")[1].split("]")[0].split(",")
        return [float(v) if v.strip() != "nan" else None for v in vals]
    except (OSError, IndexError, ValueError):
        return []


def retis_page(system: Dict[str, Any], tdir: str, compute: bool = False, fe2d: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The RETIS page of a run: cached inspect.json, recomputed with compute=True when the data changed."""
    cache = os.path.join(tdir, "inspect.json")
    sig = _signature(tdir)
    res = None
    if os.path.isfile(cache):
        with open(cache, encoding="utf-8") as fh:
            res = json.load(fh)
        res["stale"] = res.get("signature") != sig
    # a cached failure is tried again (it may come from older code or a file that was missing for a moment)
    if (res is None or res.get("stale") or res.get("status") != "ok") and compute:
        old2d = (res or {}).get("fe2d") or {}
        res = run_wham(system, tdir)
        res["signature"] = sig
        res["stale"] = False
        ready, why = fe2d_ready(res)
        if ready:   # the 2D free energy follows the rate once that has converged
            res["fe2d"] = run_fe2d(tdir, old2d.get("ycol"))
        elif old2d:
            res["fe2d"] = {**old2d, "outdated": True}
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump(res, fh)
    if fe2d is not None and res is not None and res.get("status") == "ok":
        res["fe2d"] = run_fe2d(tdir, fe2d.get("ycol"))
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump(res, fh)
    res = res or {"status": "not analysed yet"}
    # a failed analysis (inft wham) is part of the page, not a failed request: the page's request helper treats
    # a top-level "error" as one and would show only that instead of the run's page
    if "error" in res:
        res = {**res, "analysis_error": res["error"]}
        del res["error"]
    res["fe2d_ready"] = list(fe2d_ready(res))
    if not (res.get("fe2d") or {}).get("columns"):
        try:
            with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
                cfg_ = tomli.load(fh)
            cols = order_columns(tdir, cfg_)
            res.setdefault("fe2d", {}).update(columns=cols, ycol=res.get("fe2d", {}).get("ycol") or default_ycol(cfg_, cols))
        except (OSError, ValueError, KeyError):
            pass
    try:
        res["diagnosis"] = diagnose(tdir)
    except Exception as exc:  # pylint: disable=broad-except
        res["diagnosis"] = {"error": str(exc), "ensembles": {}, "hints": []}
    res["log"], res["log_tail"] = log_tail(tdir)
    res["script"] = job_script(tdir, gen.run_script(tdir) or "run.sh")
    res["failure"] = gen.failure(tdir)
    res["outcome"] = gen.run_outcome(tdir)
    try:
        with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
            cfg = tomli.load(fh)
        d = cfg.get("designer") or {}
        res["setup"] = {"interfaces": cfg["simulation"]["interfaces"], "safeguard": d.get("safeguard", []),
                        "safeguard_notes": d.get("safeguard_notes", []),
                        "storage": (cfg.get("output") or {}).get("storage", "dirs"), "storage_note": d.get("storage", ""),
                        "order_parameter": d.get("order_parameter", ""), "steps_per_iter": cfg["infinit"].get("steps_per_iter"),
                        "cstep": cfg["infinit"].get("cstep"),
                        # the run's own values (the project's may have changed since it was generated)
                        "timestep": (cfg.get("engine") or {}).get("timestep"), "subcycles": (cfg.get("engine") or {}).get("subcycles"),
                        "maxlength": ((cfg.get("simulation") or {}).get("tis_set") or {}).get("maxlength"),
                        "interface_cap": ((cfg.get("simulation") or {}).get("tis_set") or {}).get("interface_cap"),
                        "auto_cap": bool(cfg["infinit"].get("auto_cap")),
                        "auto_lambda_b": bool(cfg["infinit"].get("auto_lambda_b")),
                        "lambda_b_hand": d.get("lambda_b_hand"),
                        "lambda_b_moves": cfg["infinit"].get("lambda_b_moves") or [],
                        "lambda_b_guesses": cfg["infinit"].get("lambda_b_guesses") or [],
                        "extra_rounds": cfg["infinit"].get("extra_rounds"),
                        "extra_rounds_done": int(cfg["infinit"].get("extra_rounds_done", 0) or 0),
                        "dropped_rounds": cfg["infinit"].get("dropped_rounds") or [],
                        "edits": lambda_edits(tdir), "started": os.path.isdir(os.path.join(tdir, "load"))}
    except (OSError, ValueError, KeyError):
        pass
    return res


def _wham_work(tdir: str, toml: str, data: str, work: str) -> Tuple[Dict[str, Any], int]:
    """all.toml / all.txt in a scratch folder for inft wham; the paths are read from the run's own load/ (read-only)."""
    import tomli_w

    with open(toml, "rb") as fh:
        cfg = tomli.load(fh)
    cfg["simulation"]["load_dir"] = os.path.join(tdir, cfg["simulation"].get("load_dir", "load"))
    with open(os.path.join(work, "all.toml"), "wb") as fh:
        tomli_w.dump(cfg, fh)
    shutil.copy(data, os.path.join(work, "all.txt"))
    return cfg, _rows(os.path.join(work, "all.txt"))


MD_OVERLAY_DF = 1.0      # k_BT: the MD curve is drawn when RETIS and MD differ by more than this ...
MD_OVERLAY_MIN_COUNT = 50   # ... in bins with at least this many MD frames


def md_overlay(tdir: str, fe: List[List[Optional[float]]], lam_a: float) -> Optional[Dict[str, Any]]:
    """F(λ) from the MD of the run's start state on the grid of the RETIS free energy, shifted onto it, when the
    two disagree (more than MD_OVERLAY_DF somewhere both have data, or the RETIS minimum lies above λ_A while
    the MD one lies below); None when they agree or there is no MD column for this run."""
    from infretis.tools.designer import md_lambdas as ML
    from infretis.tools.designer.place_interfaces import skip_of

    pts = [(x, f) for x, f in fe if f is not None]
    if len(pts) < 5:
        return None
    with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
        cfg = tomli.load(fh)
    rel = ((cfg.get("designer") or {}).get("md") or {}).get("a")
    if not rel:
        return None
    mdir = os.path.normpath(os.path.join(tdir, rel))
    meta, _arrays = ML.load(mdir)
    col = ML.column(mdir, tdir, int(meta.get("n") or 0), cfg) if meta else None
    if col is None or len(col) < 100:
        return None
    col = np.asarray(col, dtype=float)
    col = col[int(skip_of(mdir) * len(col)):]
    xs = np.array([x for x, _ in fe], dtype=float)
    dx = float(np.median(np.diff(xs)))
    edges = np.concatenate([xs - dx / 2, xs[-1:] + dx / 2])
    cnt, _ = np.histogram(col, bins=edges)
    fr = np.array([np.nan if f is None else f for _, f in fe], dtype=float)
    fmd = np.full_like(fr, np.nan)
    ok = cnt > 0
    fmd[ok] = -np.log(cnt[ok] / cnt.max())
    both = (cnt >= MD_OVERLAY_MIN_COUNT) & np.isfinite(fr)
    if both.sum() < 6:      # an MD that sits on one value of λ (a flat order parameter in the state): no curve to compare
        return None
    w = cnt[both].astype(float)
    shift = float(np.sum(w * (fr[both] - fmd[both])) / np.sum(w))     # MD onto RETIS where both have data
    fmd += shift
    diff = float(np.max(np.abs(fr[both] - fmd[both])))
    x_r, x_m = float(xs[np.nanargmin(fr)]), float(xs[np.nanargmin(np.where(ok, fmd, np.nan))])
    reasons = []
    if diff > MD_OVERLAY_DF:
        reasons.append(f"RETIS and the MD of the start state differ by up to {diff:.1f} k_BT where both have data")
    if x_r > lam_a + dx and x_m < lam_a:
        reasons.append(f"the RETIS minimum lies above λ_A (at {x_r:.3g}), the MD one below it (at {x_m:.3g})")
    if not reasons:
        return None
    # independent samples of the MD: its length over twice the correlation time (first lag, on a grid of
    # 1, 1.5, 2, 3, 4, 6, ... frames, where the autocorrelation drops below 1/e)
    c = col - col.mean()
    var = float(np.dot(c, c))
    tau, lag = float(len(c)), 1.0
    while var > 0 and lag < len(c) / 2:
        k = int(lag)
        if float(np.dot(c[:-k], c[k:])) / var < np.exp(-1):
            tau = float(k)
            break
        lag *= 1.5 if int(lag * 1.5) > k else 2
    n_ind = len(c) / max(1.0, 2 * tau)
    if n_ind < 50:
        trust = (f"the MD has only ~{n_ind:.0f} independent samples ({len(c)} frames, correlation ~{tau:.0f} frames): "
                 "neither curve is settled; a longer MD or more paths will tell")
    else:
        trust = (f"the MD has ~{n_ind:.0f} independent samples: near and below λ_A trust the MD; the RETIS curve "
                 "there comes from the [0⁻]/[0⁺] paths, which are not converged yet")
    return {"pts": [[float(x), float(f)] for x, f, k in zip(xs, fmd, cnt) if np.isfinite(f) and k >= 5],
            "reason": "; ".join(reasons), "trust": trust, "md": os.path.basename(mdir), "frames": int(len(col))}


def _combo_work(tdir: str, combo: Dict[str, Any], work: str) -> Tuple[Dict[str, Any], int]:
    """all.toml / all.txt in a scratch folder: the setup rounds combined (inftools combine_data, as infinit)."""
    import contextlib
    import io

    import tomli_w
    from inftools.tistools.combine_results import combine_data

    with contextlib.redirect_stdout(io.StringIO()):
        try:   # time order (inftools_packed); older inftools only interleave the rounds
            combine_data(tomls=combo["tomls"], datas=combo["datas"], skip=combo["skip"], out=os.path.join(work, "all"),
                         keep_order=True)
        except TypeError:
            combine_data(tomls=combo["tomls"], datas=combo["datas"], skip=combo["skip"], out=os.path.join(work, "all"))
    with open(os.path.join(work, "all.toml"), "rb") as fh:
        cfg = tomli.load(fh)
    cfg.setdefault("simulation", {})["load_dir"] = os.path.join(tdir, "load")
    with open(os.path.join(work, "all.toml"), "wb") as fh:
        tomli_w.dump(cfg, fh)
    return cfg, _rows(os.path.join(work, "all.txt"))


# ----------------------------------------------------------------------------- 2D free energy
FE2D_MAX_REL_ERR = 0.2     # the 2D free energy is computed by itself once the rate is this well converged ...
FE2D_MIN_REACTIVE = 10     # ... from at least this many reactive paths (the button computes it at any time)

# columns of order.txt (0 = step) written by InfRETISsimo's order parameters
ORDER_COLUMNS = {
    "BlockOpening": ["λ", "open pairs of the block", "segment distance (SU)", "open pairs of the other block",
                     "z of segment 1 (SU)", "max backbone bond", "min backbone bond", "min excluded volume",
                     "max |q|-1", "T of mobile nucleotides"],
}
FE2D_PREFERRED = {"BlockOpening": [4, 3, 2]}


def _op_class(cfg: Dict[str, Any]) -> str:
    op = cfg.get("orderparameter") or {}
    if op.get("class") == "WithCVs":
        op = op.get("op") or {}
    return (op.get("main") or {}).get("class", "") if op.get("class") == "ForbiddenStates" else op.get("class", "")


def order_columns(tdir: str, cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """The columns of the run's order.txt besides lambda: [{col, label}] (empty when it only writes lambda)."""
    if cfg is None:
        with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
            cfg = tomli.load(fh)
    arr = _some_order_arrays(tdir, cfg, 1)
    width = arr[0].shape[1] if arr else 0
    d0 = cfg.get("designer") or {}
    if d0.get("cv_layouts") and arr:
        # the CV columns of the CV library are not fixed columns (they differ between older and newer paths)
        from infretis.tools.designer import cvs as cvlib

        width = min(cvlib.base_width(d0, row) for row in arr[0])
    names = ORDER_COLUMNS.get(_op_class(cfg), [])
    d = cfg.get("designer") or {}
    out = []
    for c in range(2, width):
        label = names[c - 1] if c - 1 < len(names) else f"column {c}"
        if d.get("end_state_column") and c == 1 + int(d["end_state_column"]):
            label = "end state"
        out.append({"col": c, "label": label})
    return out


def _some_order_arrays(tdir: str, cfg: Dict[str, Any], most: int) -> List[np.ndarray]:
    """Order-parameter arrays of up to ``most`` live paths of a run (read-only)."""
    load = os.path.join(tdir, cfg["simulation"].get("load_dir", "load"))
    out: List[np.ndarray] = []
    try:
        from infretis.classes.packedstore import PackedStore

        if PackedStore.is_packed(load):
            store = PackedStore(load, readonly=True)
            for pn in sorted(store.live_paths())[:most]:
                out.append(np.atleast_2d(store.order_array(pn)))
            return out
    except ImportError:
        pass
    for name in sorted(os.listdir(load), key=lambda x: int(x) if x.isdigit() else -1)[:most] if os.path.isdir(load) else []:
        f = os.path.join(load, name, "order.txt")
        if os.path.isfile(f):
            try:
                out.append(np.atleast_2d(np.loadtxt(f, comments="#")))
            except ValueError:
                pass
    return out


def default_ycol(cfg: Dict[str, Any], cols: List[Dict[str, Any]]) -> Optional[int]:
    """The column plotted against lambda unless one is chosen (oxDNA: the other block's open pairs)."""
    have = [c["col"] for c in cols]
    return next((c for c in FE2D_PREFERRED.get(_op_class(cfg), []) if c in have), have[0] if have else None)


def fe2d_ready(res: Dict[str, Any]) -> Tuple[bool, str]:
    """Whether the rate is converged enough for the 2D free energy to be computed by itself, and why not."""
    if res.get("status") != "ok":
        return False, "no WHAM result yet"
    err = (res.get("rel_err") or {}).get("rate")
    if res.get("reactive", 0) < FE2D_MIN_REACTIVE:
        return False, f"{res.get('reactive', 0)} reactive paths (needs {FE2D_MIN_REACTIVE})"
    if err is None or err > FE2D_MAX_REL_ERR:
        return False, "rate not converged yet (block error " + ("unknown" if err is None else f"{100 * err:.0f} %") + f", needs <= {100 * FE2D_MAX_REL_ERR:.0f} %)"
    return True, f"rate converged (block error {100 * err:.0f} %)"


def run_fe2d(tdir: str, ycol: Optional[int] = None) -> Dict[str, Any]:
    """2D free energy F(lambda, y) with inft wham -fener -xcol 1 -ycol y on the round wham_input picks."""
    with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
        cfg0 = tomli.load(fh)
    cols = order_columns(tdir, cfg0)
    if not cols:
        return {"status": "the order parameter writes no second column: nothing to plot against λ", "columns": []}
    if gen.archived_orders(tdir):
        return {"status": "the order.txt files of retired paths are archived (load/paths_archive*.txt.gz): "
                          "no free energy from load/", "columns": cols}
    if not ycol or int(ycol) not in [c["col"] for c in cols]:
        ycol = default_ycol(cfg0, cols)
    ycol = int(ycol)
    label = next((c["label"] for c in cols if c["col"] == ycol), f"column {ycol}")
    picked = wham_input(tdir)
    if not picked:
        return {"status": "too few paths for WHAM yet", "columns": cols, "ycol": ycol}
    toml, data, what = picked
    # the y range from the paths themselves (1st-99th percentile of up to 200 paths)
    sample = _some_order_arrays(tdir, cfg0, 200)
    ys = np.concatenate([a[:, ycol] for a in sample if a.shape[1] > ycol]) if sample else np.zeros(0)
    ys = ys[np.isfinite(ys)]
    if ys.size < 2:
        return {"status": f"no values in column {ycol}", "columns": cols, "ycol": ycol}
    lo, hi = np.percentile(ys, 0.5), np.percentile(ys, 99.5)
    if not hi > lo:
        lo, hi = lo - 0.5, hi + 0.5
    work = tempfile.mkdtemp(prefix="designer_fe2d_")
    try:
        cfg, n = _wham_work(tdir, toml, data, work)
        intf = [float(x) for x in cfg["simulation"]["interfaces"]]
        span = intf[-1] - intf[0]
        args = ["inft", "wham", "-toml", "all.toml", "-data", "all.txt", "-nskip", str(n // 10), "-folder", "wham", "-fener",
                "-xcol", "1", "-nbx", "60", "-minx", f"{intf[0] - 0.3 * span:.6g}", "-maxx", f"{intf[-1] + 0.05 * span:.6g}",
                "-ycol", str(ycol), "-nby", "40", "-miny", f"{lo:.6g}", "-maxy", f"{hi:.6g}"]
        proc = subprocess.run(args, cwd=work, capture_output=True, text=True, timeout=3600)
        w = os.path.join(work, "wham")
        try:
            xs = np.loadtxt(os.path.join(w, "histo_xval.txt"))
            yv = np.loadtxt(os.path.join(w, "histo_yval.txt"))
            fe = np.atleast_2d(np.loadtxt(os.path.join(w, "histo_free_energy.txt")))
        except (OSError, ValueError):
            return {"status": "2D free energy failed", "error": (proc.stderr or proc.stdout)[-1500:], "columns": cols, "ycol": ycol}
        if fe.shape != (len(xs), len(yv)) and fe.T.shape == (len(xs), len(yv)):
            fe = fe.T
        grid = [[float(v) if np.isfinite(v) else None for v in row] for row in fe]
        return {"status": "ok", "source": what, "x": [float(v) for v in xs], "y": [float(v) for v in yv], "f": grid,
                "ycol": ycol, "ylabel": label, "columns": cols, "lambda_a": intf[0], "lambda_b": intf[-1]}
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ----------------------------------------------------------------------------- diagnosis and adjustments
MOVE_RX = re.compile(r"shooted (\w+) in ensembles: ([\d ]+?) with paths")
STATUS_RX = re.compile(r"with status: (\w+) len: (\d+)(?: op: \[([-\d.eE+]+) ([-\d.eE+]+)\])?")
STATUS_TEXT = {"ACC": "accepted", "BTX": "backward part too long (maxlength)", "FTX": "forward part too long (maxlength)",
               "BTL": "backward part longer than this move's random length cap (detailed balance, not maxlength)",
               "FTL": "forward part longer than this move's random length cap (detailed balance, not maxlength)", "NCR": "no crossing of the ensemble's interface",
               "BWI": "backward part ends at the wrong interface", "KOB": "kicked outside", "REJ": "rejected (acceptance)",
               "ERR": "engine error (unphysical frame / LAMMPS failure)", "NEP": "rejected: the path does not end in A or B (an MD that failed or stopped early)", "UNP": "rejected by the order parameter (safeguard)",
               "BTS": "backward part too short", "FTS": "forward part too short", "EXT": "extended", "MCR": "momenta change rejected"}


def diagnose(tdir: str) -> Dict[str, Any]:
    """What the moves of a run did (from sim.log): status counts per ensemble, path lengths against maxlength,
    how far lambda got, and hints on what to change (infinit rounds, maxlength, lambda_A)."""
    out: Dict[str, Any] = {"ensembles": {}, "hints": []}
    try:
        with open(os.path.join(tdir, "restart.toml" if os.path.isfile(os.path.join(tdir, "restart.toml")) else "infretis.toml"), "rb") as fh:
            cfg = tomli.load(fh)
    except (OSError, ValueError):
        return out
    intf = [float(x) for x in cfg["simulation"]["interfaces"]]
    maxlen = int(cfg["simulation"]["tis_set"].get("maxlength", 0) or 0)
    cur = cfg.get("current") or {}
    inf = cfg.get("infinit") or {}
    rounds = [int(x) for x in inf.get("steps_per_iter", [])]
    k = int(inf.get("cstep", 0))
    workers = int((cfg.get("runner") or {}).get("workers", 1) or 1)
    out.update(interfaces=intf, maxlength=maxlen, maxop=cur.get("maxop"), round=k, rounds=rounds, workers=workers,
               moves_in_round=cur.get("cstep"), round_length=rounds[k] if 0 <= k < len(rounds) else None)
    log = os.path.join(tdir, "sim.log")
    moves = []
    if os.path.isfile(log):
        with open(log, encoding="utf-8", errors="replace") as fh:
            fh.seek(max(0, os.path.getsize(log) - 3_000_000))
            pending = None
            for ln in fh:
                m = MOVE_RX.search(ln)
                if m:
                    pending = (m.group(1), int(m.group(2).split()[0]))
                    continue
                m = STATUS_RX.search(ln)
                if m and pending:
                    moves.append((pending[1], pending[0], m.group(1), int(m.group(2)), float(m.group(4)) if m.group(4) else None))
                    pending = None
    moves = moves[-2000:]
    for ens, kind, st, length, mx in moves:
        e = out["ensembles"].setdefault(ens, {"moves": 0, "status": {}, "lengths": [], "maxop": None})
        e["moves"] += 1
        e["status"][st] = e["status"].get(st, 0) + 1
        e["lengths"].append(length)
        if mx is not None:
            e["maxop"] = mx if e["maxop"] is None else max(e["maxop"], mx)
    for ens, e in out["ensembles"].items():
        ls = e.pop("lengths")
        e["mean_length"] = float(np.mean(ls)) if ls else None
        e["max_length"] = int(max(ls)) if ls else None
        e["name"] = "[0-]" if ens == 0 else f"[{ens - 1}+]"
    out["status_text"] = STATUS_TEXT
    # hints
    h = out["hints"]
    tot = sum(e["moves"] for e in out["ensembles"].values())
    # only FTX/BTX hit maxlength; FTL/BTL are the random length cap of the shooting move ((L_old - 2)/u + 2, detailed
    # balance), which rejects some trial paths whatever maxlength is (often about half in [0-] and [0+]): raising
    # maxlength does not change them
    too_long = {ens: sum(e["status"].get(x, 0) for x in ("BTX", "FTX")) for ens, e in out["ensembles"].items()}
    for ens, n_long in too_long.items():
        e = out["ensembles"][ens]
        if e["moves"] >= 10 and n_long / e["moves"] >= 0.3:
            h.append({"key": "maxlength", "text": f"{e['name']}: {n_long} of {e['moves']} trial paths hit maxlength = {maxlen}: raise maxlength"
                      + (" (the [0-] paths have to come back over λ_A from inside the start state; if it rarely leaves the floor of its order parameter they are long)" if ens == 0 else "")})
    errs = sum(e["status"].get("ERR", 0) for e in out["ensembles"].values())
    if tot and errs / tot >= 0.2:
        h.append({"key": "engine", "text": f"{errs} of {tot} trial paths ended in engine errors: check the log (unstable dynamics, time step)"})
    pc = os.path.join(tdir, "last_infretis_pcross.txt")
    if os.path.isfile(pc):
        try:
            p = np.atleast_2d(np.loadtxt(pc))
            pos = p[p[:, 1] > 0]
            if pos.size and pos[-1, 1] >= 1 - 1e-12:
                h.append({"key": "rounds", "text": f"P_cross has not decayed yet (every path that got anywhere stops by λ = {pos[-1, 0]:.4g}): infinit cannot place interfaces from that; give the current round more moves"})
        except ValueError:
            pass
    # only a first round shorter than the default (5 x workers) is worth a note: the default itself is fine
    default_first = gen.auto_rounds(out.get("workers", 1))[0]
    if out["round_length"] is not None and tot and out["round_length"] < default_first and k == 0:
        h.append({"key": "rounds", "text": f"the first infinit round has only {out['round_length']} moves, fewer than the default {default_first} (5 x {out.get('workers', 1)} workers; the default rounds are {gen.auto_rounds(out.get('workers', 1))}, growing, before the production round)"})
    try:
        with open(os.path.join(tdir, "md_interfaces.json"), encoding="utf-8") as fh:
            pa = (json.load(fh).get("percentiles") or {}).get("a") or {}
        if pa and pa.get("p95") is not None and pa["p95"] < intf[0]:
            h.append({"key": "lambda_a", "text": f"the start state's MD is above λ_A = {intf[0]:.4g} in less than 5 % of its frames (p95 {pa['p95']:.4g}, max {pa.get('max', float('nan')):.4g}): crossings of λ_A are rare, so the flux is small and [0-] paths are long. A lower λ_A (finer λ resolution, or set by hand) needs the run started anew"})
    except (OSError, ValueError):
        pass
    return out


def adjust_run(tdir: str, steps_per_iter: Optional[List[int]] = None, maxlength: Optional[int] = None) -> List[str]:
    """Change the infinit rounds still to come and maxlength of a run that is not running (infretis.toml and
    restart.toml; infinit takes them over when it resumes). Returns what changed."""
    import time

    import tomli_w

    # also a linked run: a stopped job takes infretis.toml / restart.toml over when it is started again
    if gen.job_active(tdir):
        raise ValueError("the run has a queued or running job: Stop it first, then adjust")
    files = [f for f in ("infretis.toml", "restart.toml") if os.path.isfile(os.path.join(tdir, f))]
    cfgs = {}
    for f in files:
        with open(os.path.join(tdir, f), "rb") as fh:
            cfgs[f] = tomli.load(fh)
    main = cfgs["infretis.toml"]
    k = int(main["infinit"].get("cstep", 0))
    old_rounds = [int(x) for x in main["infinit"].get("steps_per_iter", [])]
    done_moves = int(((cfgs.get("restart.toml") or {}).get("current") or {}).get("cstep", 0) or 0)
    changes = []
    if steps_per_iter is not None:
        new = [int(x) for x in steps_per_iter]
        if any(x <= 0 for x in new):
            raise ValueError("every infinit round needs at least one move")
        if new[:max(k, 0)] != old_rounds[:max(k, 0)]:
            raise ValueError(f"rounds 1..{k} are done ({old_rounds[:k]}): only the rounds from {k + 1} on can change")
        if len(new) <= k:
            raise ValueError(f"the run is in round {k + 1}: keep at least {k + 1} rounds")
        if k >= 0 and new[k] <= done_moves and (cfgs.get("restart.toml") or {}).get("infinit", {}).get("cstep") == k:
            raise ValueError(f"round {k + 1} already has {done_moves} moves: give it more than that")
        if new != old_rounds:
            for c in cfgs.values():
                c["infinit"]["steps_per_iter"] = new
            changes.append(f"infinit rounds {old_rounds} -> {new}")
            if main.get("designer", {}).get("production_steps") and new[-1] != old_rounds[-1]:
                for c in cfgs.values():
                    c.setdefault("designer", {})["production_steps"] = new[-1]
    if maxlength is not None:
        maxlength = int(maxlength)
        old = int(((main.get("simulation") or {}).get("tis_set") or {}).get("maxlength", 0) or 0)
        if maxlength < 10:
            raise ValueError("maxlength must be at least 10")
        if maxlength != old:
            for c in cfgs.values():
                c.setdefault("simulation", {}).setdefault("tis_set", {})["maxlength"] = maxlength
            changes.append(f"maxlength {old} -> {maxlength}")
    if changes:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f, c in cfgs.items():
            path = os.path.join(tdir, f)
            shutil.copy2(path, f"{path}.before_adjust_{stamp}")   # the old file stays (restart.toml is the run's state)
            with open(path + ".tmp", "wb") as fh:
                tomli_w.dump(c, fh)
            os.replace(path + ".tmp", path)                         # never a half-written toml
        with open(os.path.join(tdir, "adjustments.log"), "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + "  " + "; ".join(changes)
                     + f" (old files: *.toml.before_adjust_{stamp})\n")
    return changes


def run_anew(workdir: str, run: str) -> str:
    """Move a run that is not running to transitions_failed/<run>_<time>; Generate runs then writes it anew."""
    import time

    tdir = os.path.join(workdir, "transitions", run)
    gen.refuse_linked(tdir, "start anew")
    if not os.path.isdir(tdir):
        raise ValueError(f"{run} has no folder (already moved aside or never generated): press Generate to write it anew")
    if gen.job_active(tdir):
        raise ValueError("the run has a queued or running job: stop it first")
    aside = os.path.join(workdir, "transitions_failed", f"{run}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(os.path.dirname(aside), exist_ok=True)
    shutil.move(tdir, aside)
    return aside


SKIP_CHECK = {"min_paths": 200, "skip": 0.5, "z": 2.0}


def skip_verdict(rate: Optional[float], rel: Optional[float], rate_h: Optional[float],
                 rel_h: Optional[float]) -> Dict[str, Any]:
    """Compare the rate without the first 10 % of the paths (the analysis) with the rate of the second half alone.

    If the paths of the start were not yet in equilibrium, dropping more of them moves the rate beyond its
    error. The two are nested (the second half is part of the 90 %), so the spread of their difference is
    sqrt(err_half^2 - err^2), at least half of err_half (block errors are noisy). ok: |z| <= 2; None: no verdict."""
    out: Dict[str, Any] = {"skip": SKIP_CHECK["skip"], "rate_half": rate_h, "rel_err_half": rel_h, "z": None, "ok": None}
    if not rate or rate <= 0 or rel is None:
        out["text"] = "no rate yet"
        return out
    if not rate_h or rate_h <= 0 or rel_h is None:
        out["text"] = "the second half of the paths has no reactive path yet (no verdict)"
        return out
    sig = max(rel_h ** 2 - rel ** 2, 0.25 * rel_h ** 2) ** 0.5
    z = float(np.log(rate_h / rate) / sig)
    out["z"], out["ok"] = z, abs(z) <= SKIP_CHECK["z"]
    head = (f"the second half of the paths alone gives {100 * (rate_h / rate - 1):+.0f} % "
            f"(± {100 * rel_h:.0f} %, z = {z:+.1f})")
    out["text"] = (head + ": the start of the run does not bias the rate" if out["ok"] else
                   head + ": the start of the run still biases the rate; more paths dilute it (10 % are skipped)")
    return out


def _skip_check(work: str, n: int, rate: Optional[float], rel: Optional[float]) -> Dict[str, Any]:
    """skip_verdict from a second inft wham on the same data that skips the first half."""
    proc = subprocess.run(["inft", "wham", "-toml", "all.toml", "-data", "all.txt", "-nskip",
                           str(int(n * SKIP_CHECK["skip"])), "-folder", "wham_half"],
                          cwd=work, capture_output=True, text=True, timeout=1800)
    w = os.path.join(work, "wham_half")
    if proc.returncode != 0 or not os.path.isfile(os.path.join(w, "runav_rate.txt")):
        return {"ok": None, "text": "the check without the first half failed: " + (proc.stderr or proc.stdout)[-300:]}
    r = _table(os.path.join(w, "runav_rate.txt"))
    rate_h = float(r[-1, 2]) if r.size and r.shape[1] > 2 else None
    rel_h = (_err_avg(os.path.join(w, "errRATE.txt")) + [None, None])[1]
    return skip_verdict(rate, rel, rate_h, rel_h)


def run_wham(system: Dict[str, Any], tdir: str) -> Dict[str, Any]:
    """inft wham on the round wham_input picks; the results reduced to plain lists."""
    if not os.path.isdir(os.path.join(tdir, "load")):
        return {"status": "the run has not started"}
    tdir = os.path.abspath(tdir)   # inft wham runs in a scratch folder: load_dir must not be relative
    combo = setup_combination(tdir)
    picked = None if combo else wham_input(tdir)
    if not combo and not picked:
        return {"status": "too few paths for WHAM yet"}
    work = tempfile.mkdtemp(prefix="designer_wham_")
    try:
        if combo:   # setup: every round so far (combo files of infinit + the running round)
            what = combo["what"]
            cfg, n = _combo_work(tdir, combo, work)
        else:       # production (or a single round): that round alone
            toml, data, what = picked
            cfg, n = _wham_work(tdir, toml, data, work)
        intf = [float(x) for x in cfg["simulation"]["interfaces"]]
        lam_b = intf[-1]
        maxop = [float(ln.split()[2]) for ln in open(os.path.join(work, "all.txt"), encoding="utf-8")
                 if ln.strip() and not ln.startswith("#")]
        span = intf[-1] - intf[0]
        archived = gen.archived_orders(tdir)   # retired paths' order.txt archived: rate yes, free energy no
        fe = [] if archived else ["-fener", "-xcol", "1", "-nbx", "120", "-minx", f"{intf[0] - 0.3 * span:.6g}",
                                  "-maxx", f"{intf[-1] + 0.05 * span:.6g}"]
        proc = subprocess.run(["inft", "wham", "-toml", "all.toml", "-data", "all.txt", "-nskip", str(0 if combo else n // 10),
                               "-folder", "wham"] + fe, cwd=work, capture_output=True, text=True, timeout=1800)
        w = os.path.join(work, "wham")
        if proc.returncode != 0 or not os.path.isfile(os.path.join(w, "runav_rate.txt")):
            return {"status": "wham failed", "error": (proc.stderr or proc.stdout)[-1500:], "source": what}
        rate, flux = _table(os.path.join(w, "runav_rate.txt")), _table(os.path.join(w, "runav_flux.txt"))
        pc, rpc = _table(os.path.join(w, "Pcross.txt")), _table(os.path.join(w, "runav_Pcross.txt"))
        out: Dict[str, Any] = {
            "status": "ok", "source": what, "n_paths": n, "reactive": int(sum(m >= lam_b for m in maxop)), "lambda_b": lam_b,
            "rate": _thin(rate, (0, 2)), "flux": _thin(flux, (0, 2)), "pcross": _thin(pc, (0, 1)), "pcross_run": _thin(rpc, (0, 2)),
            "block": {k: _thin(_table(os.path.join(w, f)), (0, c)) for k, f, c in
                      (("rate", "errRATE.txt", 2), ("flux", "errFLUX.txt", 2), ("pcross", "errPtot.txt", 2))},
            "rel_err": {"rate": (_err_avg(os.path.join(w, "errRATE.txt")) + [None, None])[1],
                        "flux": (_err_avg(os.path.join(w, "errFLUX.txt")) + [None, None])[1],
                        "pcross": (_err_avg(os.path.join(w, "errPtot.txt")) + [None, None])[1]},
        }
        if archived:
            out["free_energy_note"] = ("no free energy: the order.txt files of retired paths are archived "
                                       "(load/paths_archive*.txt.gz), not in load/")
        # conditional free energy along lambda (k_B T), from the reweighted path ensemble
        try:
            xs = np.loadtxt(os.path.join(w, "histo_xval.txt"))
            fs = np.loadtxt(os.path.join(w, "histo_free_energy.txt"))
            out["free_energy"] = [[float(x), float(f) if np.isfinite(f) else None] for x, f in zip(xs, fs)]
        except (OSError, ValueError):
            out["free_energy"] = []
        try:   # the MD of the start state, drawn into the plot only where the two disagree (ROADMAP 2d)
            ov = md_overlay(tdir, out["free_energy"], intf[0])
            if ov:
                out["md_overlay"] = ov
        except Exception:  # pylint: disable=broad-except
            pass
        last = lambda a: float(a[-1, 2]) if a.size and a.shape[1] > 2 else None  # noqa: E731
        out["summary"] = {"rate": last(rate), "flux": last(flux),
                          "pcross_b": float(pc[-1, 1]) if pc.size else None}
        if not combo and n >= SKIP_CHECK["min_paths"]:   # does the skipped start (10 %) suffice?
            out["skip_check"] = _skip_check(work, n, out["summary"]["rate"], out["rel_err"]["rate"])
        eng = system["engine"]
        try:
            from infretis.tools.designer.engines import ENGINES

            vals = {f["key"]: f.get("default") for f in ENGINES[eng["class"]]["fields"]}
            vals.update(eng.get("settings") or {})
            dt = float(vals.get("timestep")) * float(vals.get("subcycles"))
            out["dt"] = dt
            out["time_unit"] = gen.TIME_UNITS.get(eng["class"], "time units")
        except (TypeError, ValueError, KeyError):
            pass
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ----------------------------------------------------------------------------- Regenerate (apply updated settings)
# settings applied to a started run in place, as (designer setting, toml path)
INPLACE_TOML = [("zero_momentum", ("simulation", "tis_set", "zero_momentum")),
                ("worker_dir", ("runner", "worker_dir")),
                ("n_jumps", ("simulation", "tis_set", "n_jumps")),
                ("interface_cap", ("simulation", "tis_set", "interface_cap")),
                ("auto_cap", ("infinit", "auto_cap")),
                ("auto_lambda_b", ("infinit", "auto_lambda_b")),
                ("extra_rounds", ("infinit", "extra_rounds")),
                ("converged_tol", ("infinit", "converged_tol")),
                ("pL", ("infinit", "pL")), ("skip", ("infinit", "skip")),
                ("chunk_mib", ("output", "chunk_size")),   # bytes in the toml
                ("delete_old", ("output", "delete_old")),  # setting keep_frames
                ("stop_when_converged", ("designer", "stop_when_converged")),
                ("converge_every", ("designer", "converge_every")), ("converge_tol", ("designer", "converge_tol")),
                ("converge_checks", ("designer", "converge_checks")),
                ("converge_max_err", ("designer", "converge_max_err"))]
KEPT_IN_PLACE = ("kept as they are: workers, seed, storage, order parameter/safeguard and interfaces (Start anew for "
                 "those); the CV columns of the CV library follow the settings (λ does not change)")


def _next_path_number(tdir: str, config: Dict[str, Any]) -> Tuple[int, Optional[Tuple[int, int]]]:
    """(the path number the next new path gets at least, (pn, order-data width) of the newest stored path)."""
    load = os.path.join(tdir, config["simulation"].get("load_dir", "load"))
    try:
        from infretis.classes.packedstore import PackedStore

        if PackedStore.is_packed(load):
            store = PackedStore(load, readonly=True)
            pns = sorted(set(store.records) | set(store.aliases))
            if pns:
                last = max(store.records)
                return pns[-1] + 1, (last, int(np.atleast_2d(store.order_array(last)).shape[1]))
    except (ImportError, OSError, ValueError, KeyError):
        pass
    return 0, None


def _get(c: Dict[str, Any], path: Tuple[str, ...]) -> Any:
    for k in path:
        if not isinstance(c, dict) or k not in c:
            return None
        c = c[k]
    return c


def _set(c: Dict[str, Any], path: Tuple[str, ...], value: Any) -> None:
    for k in path[:-1]:
        c = c.setdefault(k, {})
    if value is None:
        c.pop(path[-1], None)
    else:
        c[path[-1]] = value


def _new_rounds(old: List[int], k: int, done_moves: int, new: List[int]) -> List[int]:
    """Rounds of a started run with the new protocol: the done rounds stay; the current one and later follow the
    new protocol at the same position (the production round stays last); the current round keeps its old
    length when the new one is not longer than the moves it already has."""
    k = max(k, 0)
    if k >= len(old):
        return old
    old_short, new_short = old[:-1], new[:-1]
    if k < len(old_short):
        tail = new_short[k:] + [new[-1]]
    else:                       # in the production round
        tail = [new[-1]]
    if tail[0] <= done_moves:
        tail[0] = old[k]
    return old[:k] + tail


def _regen_run_plan(system: Dict[str, Any], spec: Dict[str, Any], tdir: str, mode: str) -> Dict[str, Any]:
    """What Regenerate does with one run (mode settings: apply settings in place; anew: move aside, write anew)."""
    item: Dict[str, Any] = {"name": spec["name"], "kind": "run", "ok": False, "changes": []}
    if gen.excluded(spec["t"]):
        item["action"] = "does not occur (excluded): no run"
        return item
    if not spec.get("op"):
        item["action"] = "no order parameter: detect one first"
        return item
    if gen.linked_run(tdir):
        item["action"] = f"linked run ({gen.linked_run(tdir)}): never regenerated by InfRETISsimo"
        return item
    active = gen.job_active(tdir) if os.path.isdir(tdir) else None
    if active:
        item["action"] = f"job {active['job']} queued or running: stop it first"
        return item
    if not os.path.isdir(os.path.join(tdir, "load")):
        item.update(ok=True, action="not started: written anew with the current settings")
        return item
    prog = gen.run_progress(tdir)
    if mode == "anew":
        item.update(ok=True, action=("finished; " if prog.get("finished") else "")
                    + "moved to transitions_failed/ and written anew (its paths stay there, unused): it starts from zero")
        return item
    # in place: write the run with the current settings into a scratch folder next to it, compare, merge
    try:
        with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
            main = tomli.load(fh)
    except (OSError, ValueError) as exc:
        item["action"] = f"infretis.toml unreadable ({exc}): Start anew instead"
        return item
    restart = None
    if os.path.isfile(os.path.join(tdir, "restart.toml")):
        with open(os.path.join(tdir, "restart.toml"), "rb") as fh:
            restart = tomli.load(fh)
    workers = int(main["runner"]["workers"])
    sysw = json.loads(json.dumps(system))
    sysw.setdefault("settings", {})["workers"] = workers           # never change the workers of a started run
    # a scratch copy outside the project (only run.sh holds the folder, as an absolute path); same name: the job
    # name comes from the folder
    scratch = tempfile.mkdtemp(prefix="designer_regen_")
    tmp = os.path.join(scratch, os.path.basename(tdir))
    try:
        new = gen.write_transition(sysw, spec, tmp)
        with open(os.path.join(tmp, "run.sh"), encoding="utf-8") as fh:
            run_sh = fh.read().replace(os.path.abspath(tmp), os.path.abspath(tdir))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    with open(os.path.join(tdir, "run.sh"), encoding="utf-8") as fh:
        old_sh = fh.read()
    # a started run keeps its frozen code (codepin): regenerating changes settings, never the code it runs with
    from . import codepin
    run_sh = codepin.keep_pinned(run_sh, old_sh)
    item["_run_sh"] = run_sh if run_sh != old_sh else None
    if item["_run_sh"]:
        diff = [ln for ln in run_sh.splitlines() if ln not in old_sh.splitlines()]
        head = [ln.replace("#SBATCH ", "") for ln in diff if ln.startswith("#SBATCH")]
        item["changes"].append("run.sh: " + ", ".join(head + (["script/environment refreshed"] if len(diff) > len(head) else [])))
    item["_toml"] = {}
    for key, path in INPLACE_TOML:
        a, b = _get(main, path), _get(new, path)
        if key == "interface_cap" and _get(new, ("infinit", "auto_cap")):
            if _get(main, ("infinit", "auto_cap")):
                continue    # automatic: infinit keeps setting it
            b = None        # switched to automatic: infinit sets it at the next round
        if a != b:
            item["_toml"][path] = b
            if key == "chunk_mib":
                item["changes"].append(f"packed chunk size {gen.mib_of(a) if a else a} MiB -> {gen.mib_of(b)} MiB")
            else:
                item["changes"].append(f"{key} {a} -> {b}")
    # the CVs of the CV library: extra order-data columns, λ and the interfaces stay; the paths from the next
    # path number on carry the new set
    from infretis.tools.designer import cvs as cvlib

    old_cvs, new_cvs = cvlib.run_cvs(main), cvlib.run_cvs(new)
    names = lambda cs: ", ".join(c["name"] for c in cs) or "none"   # noqa: E731
    if old_cvs != new_cvs and not cvlib.code_reads_mixed_rows(tdir):
        # its paths would mix rows with and without the new columns, and the code it runs with (frozen copy)
        # cannot reload such a path at a restart
        item["cv_note"] = (f"CV columns stay {names(old_cvs)}: the code this run runs with cannot reload paths that "
                           f"mix order rows of different widths; compute the CVs on the stored frames instead "
                           f"(CV analysis → CV library), or Start anew")
    elif old_cvs != new_cvs:
        own = cvlib.unwrap(main.get("orderparameter") or {})
        next_pn, _sample = _next_path_number(tdir, main)
        lays, lid = cvlib.new_layout(main.get("designer") or {}, [c["name"] for c in new_cvs], next_pn)
        sec = ({"class": "WithCVs", "module": cvlib.MODULE, "op": own, "cvs": new_cvs, "periodic": cvlib.periodic(system),
                "layout_id": lid} if new_cvs else own)
        item["_toml"][("orderparameter",)] = sec
        item["_toml"][("designer", "cv_layouts")] = lays
        item["_files"] = {cvlib.MODULE: cvlib.module_source()} if new_cvs else {}
        item["changes"].append(f"CV columns {names(old_cvs)} -> {names(new_cvs)} (paths from number {next_pn} on)")
    if _get(new, ("infinit", "auto_lambda_b")) and not _get(main, ("infinit", "lambda_b_guesses")):
        try:
            from infretis.tools.designer.place_interfaces import lambda_b_guesses_of
            guesses = lambda_b_guesses_of(tdir, log=lambda *a: None)
        except Exception:   # pylint: disable=broad-except
            guesses = None
        if guesses:
            item["_toml"][("infinit", "lambda_b_guesses")] = guesses
            item["changes"].append("lambda_B guesses from the MD of the end state: " + ", ".join(f"{g:g}" for g in guesses))
    k = int(main["infinit"].get("cstep", 0))
    old_rounds = [int(x) for x in main["infinit"].get("steps_per_iter", [])]
    done_moves = int(((restart or {}).get("current") or {}).get("cstep", 0) or 0)
    if not restart or int((restart.get("infinit") or {}).get("cstep", -9)) != k:
        done_moves = 0
    rounds = _new_rounds(old_rounds, k, done_moves, [int(x) for x in new["infinit"]["steps_per_iter"]])
    if (int(main["infinit"].get("extra_rounds_done", 0) or 0) or main["infinit"].get("dropped_rounds")) and old_rounds:
        # infinit added or dropped setup rounds: keep its rounds, only the production length follows the settings
        rounds = old_rounds[:-1] + [int(new["infinit"]["steps_per_iter"][-1])]
    item["_rounds"] = rounds if rounds != old_rounds else None
    if item["_rounds"]:
        item["changes"].append(f"infinit rounds {old_rounds} -> {rounds} (rounds 1..{max(k, 0)} done)")
    ml = int(new["simulation"]["tis_set"]["maxlength"])
    item["_maxlength"] = ml if ml != int(main["simulation"]["tis_set"].get("maxlength", 0) or 0) else None
    if item["_maxlength"]:
        item["changes"].append(f"maxlength {main['simulation']['tis_set'].get('maxlength')} -> {ml}")
    if prog.get("finished") and not item["_rounds"]:
        item["action"] = "finished: nothing to apply (Start anew to run it again)"
        return item
    item["ok"] = bool(item["changes"])
    item["action"] = ("apply, keeping its paths and progress: " + "; ".join(item["changes"])) if item["ok"] \
        else "settings already applied: nothing to change"
    # a failed last job does not have to be inspected first: applying the settings counts as its inspection (Run
    # RETIS / Restart take the run again), also when the settings are already the current ones
    fail = gen.failure(tdir)
    if fail and not fail["inspected"]:
        item["ok"] = True
        item["action"] += f"; the failed job {fail['job']} ({fail['reason'] or fail['state']}) counts as inspected"
    # stopped as converged under an older rule (block error above converge_max_err): no longer converged
    stale = gen.stale_converged(tdir, _get(new, ("designer", "converge_max_err")))
    if stale:
        item["ok"] = item["_unconverge"] = True
        item["action"] += (f"; its automatic stop no longer counts ({stale}): converged.json is kept as "
                           "converged_<time>.json and Run RETIS continues the run, with the automatic stop")
    item["note"] = KEPT_IN_PLACE + ("; " + item["cv_note"] if item.get("cv_note") else "")
    return item


def _regen_md_plan(system: Dict[str, Any], sid: str, mdir: str) -> Dict[str, Any]:
    st = {s["id"]: s for s in system["states"]}
    item: Dict[str, Any] = {"name": st[sid]["name"], "kind": "md", "id": sid, "ok": False, "changes": []}
    active = gen.job_active(mdir) if os.path.isdir(mdir) else None
    if active:
        item["action"] = f"MD job {active['job']} queued or running: stop it first"
    elif os.path.isfile(os.path.join(mdir, "md_frames.json")):
        item.update(ok=True, action="done: its folder (frames) moved to md_old/ and written anew; Run MD runs it again "
                    "(its skip setting is kept). Runs that have started keep their interfaces; runs that have not "
                    "started take them from the new MD")
    else:
        item.update(ok=True, action="not done: written anew with the current settings")
    return item


def regenerate(system: Dict[str, Any], workdir: str, mode: str, names: Optional[List[str]] = None,
               dry: bool = True) -> Dict[str, Any]:
    """Regenerate runs or state MDs with updated settings. mode: settings (started runs keep their paths and
    progress; the settings that can change on resume are applied), anew (runs start from zero; the old folder
    goes to transitions_failed/), md (state MD folders written anew; a done MD goes to md_old/).
    A folder with a queued or running job is never touched. dry: only the plan."""
    import time

    import tomli_w

    if mode not in ("settings", "anew", "md"):
        raise ValueError(f"unknown regenerate mode {mode}")
    gen.normalize(system)
    items = []
    if mode == "md":
        for sid in gen.states_in_runs(system):
            mdir = gen.md_dir(workdir, gen._states(system)[sid])     # pylint: disable=protected-access
            it = _regen_md_plan(system, sid, mdir)
            it["_dir"] = mdir
            items.append(it)
    else:
        for spec in gen.directions(system):
            tdir = os.path.join(workdir, "transitions", spec["name"])
            it = _regen_run_plan(system, spec, tdir, mode)
            it["_dir"], it["_spec"] = tdir, spec
            items.append(it)
    chosen = [it for it in items if it["ok"] and (names is None or it["name"] in names)]
    if not dry and chosen:
        with open(os.path.join(workdir, "system.json"), "w", encoding="utf-8") as fh:
            json.dump(system, fh, indent=1)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for it in chosen:
            d = it["_dir"]
            if mode == "md":
                skip = None
                if os.path.isfile(os.path.join(d, "md_frames.json")):
                    aside = os.path.join(workdir, "md_old", f"{os.path.basename(d)}_{stamp}")
                    os.makedirs(os.path.dirname(aside), exist_ok=True)
                    shutil.move(d, aside)
                    skip = os.path.join(aside, "md_skip.json")
                    it["done"] = f"moved to {aside}, written anew"
                gen.write_md_dir(system, it["id"], d)
                if skip and os.path.isfile(skip):
                    shutil.copy2(skip, os.path.join(d, "md_skip.json"))
                it.setdefault("done", "written anew")
            elif not os.path.isdir(os.path.join(d, "load")):
                gen.write_transition(system, it["_spec"], d)
                it["done"] = "written anew"
            elif mode == "anew":
                aside = run_anew(workdir, it["name"])
                gen.write_transition(system, it["_spec"], d)
                it["done"] = f"moved to {aside}, written anew"
            else:
                if it.get("_rounds") or it.get("_maxlength"):
                    adjust_run(d, it.get("_rounds"), it.get("_maxlength"))
                files = [f for f in ("infretis.toml", "restart.toml") if os.path.isfile(os.path.join(d, f))]
                if it["_toml"]:
                    for f in files:
                        with open(os.path.join(d, f), "rb") as fh:
                            c = tomli.load(fh)
                        for path, v in it["_toml"].items():
                            _set(c, path, v)
                        with open(os.path.join(d, f), "wb") as fh:
                            tomli_w.dump(c, fh)
                if it.get("_run_sh"):
                    with open(os.path.join(d, "run.sh"), "w", encoding="utf-8") as fh:
                        fh.write(it["_run_sh"])
                for fname, content in (it.get("_files") or {}).items():
                    with open(os.path.join(d, fname), "w", encoding="utf-8") as fh:
                        fh.write(content)
                if it["changes"]:
                    with open(os.path.join(d, "adjustments.log"), "a", encoding="utf-8") as fh:
                        fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + "  regenerate (settings): " + "; ".join(it["changes"]) + "\n")
                it["done"] = ("applied: " + "; ".join(it["changes"])) if it["changes"] else "settings already applied"
                if it.get("_unconverge") and os.path.isfile(os.path.join(d, "converged.json")):
                    kept = f"converged_{stamp}.json"
                    os.replace(os.path.join(d, "converged.json"), os.path.join(d, kept))
                    with open(os.path.join(d, "adjustments.log"), "a", encoding="utf-8") as fh:
                        fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + f"  regenerate (settings): converged.json -> {kept} "
                                 "(stopped above converge_max_err): not converged\n")
                    it["done"] += f"; converged.json kept as {kept}: not converged anymore, Run RETIS continues it"
            # written anew or with new settings: that answers a failed last job (the old log can stay in a folder
            # written anew in place), so Run RETIS / Run MD take it at once, without a separate inspection
            fail = gen.failure(d) if os.path.isdir(d) else None
            if fail and not fail["inspected"]:
                mark_inspected(d)
                it["done"] += f"; failed job {fail['job']} marked as inspected"
    public = [{k: v for k, v in it.items() if not k.startswith("_")} for it in items]
    return {"mode": mode, "items": public, "applied": [] if dry else [it["name"] for it in chosen]}
