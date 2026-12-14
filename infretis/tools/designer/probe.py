"""Short MD from a state's structure to see where lambda lives in that state.

Runs as a subprocess in a generated transition directory (so the engine
input files and the order parameter module are found)::

    python -m infretis.tools.designer.probe DIR CONF NSTEPS OUT.json [SEED] [--keep]

The output holds the lambda values along the run and their percentiles;
InfRETISsimo places lambda_A just above the 80th percentile of the A state
and lambda_B at the edge of the B state towards A (the furthest its MD gets
back towards A; the 20th percentile when it reaches lambda_A).

With ``--keep`` the trajectory is kept: its files are copied into DIR as
``md_<k>.<ext>`` and ``md_frames.json`` lists every phase point as
``[file, index]``.  This is the state MD of InfRETISsimo (``md/<state>/``
in a project): the RETIS runs place their interfaces from these frames
(``place_interfaces``) and start from one of them.

A kept MD that stopped before its end (job failed, time limit, disk full) is
continued, not run again: the complete frames of the unfinished trajectory in
``probe_tmp/`` become ``md_<k>.lammpstrj`` (listed in ``md_parts.json``) and the
MD goes on from the last of them, with its velocities, for the frames still
missing. Only a trajectory of the same setup (infretis.toml and start
structure) is continued; one of another setup is moved to ``md_partial_old/``.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import tomli

from infretis.classes.engines.factory import create_engine
from infretis.classes.orderparameter import create_orderparameter
from infretis.classes.path import Path
from infretis.classes.system import System


PARTS = "md_parts.json"   # pieces of an MD that stopped before its end (continued by the next job)
ARGS = "probe_args.json"  # in probe_tmp/: the setup of the trajectory being written


def setup_signature(tdir: str, conf: str) -> str:
    """sha1 of infretis.toml and the start structure: a partial trajectory is continued only with the same setup."""
    h = hashlib.sha1()
    for f in (os.path.join(tdir, "infretis.toml"), conf):
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def _load_parts(tdir: str) -> Dict[str, Any]:
    try:
        with open(os.path.join(tdir, PARTS), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _save_parts(tdir: str, parts: Dict[str, Any]) -> None:
    tmp = os.path.join(tdir, PARTS + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(parts, fh)
    os.replace(tmp, os.path.join(tdir, PARTS))


def _complete_frames(path: str, n_atoms: int) -> tuple:
    """(number of complete frames, byte length of them) of a LAMMPS dump that may end inside a frame."""
    per = n_atoms + 9
    n_lines, good_bytes, pos = 0, 0, 0
    with open(path, "rb") as fh:
        for line in fh:
            pos += len(line)
            if not line.endswith(b"\n"):
                break
            n_lines += 1
            if n_lines % per == 0:
                good_bytes = pos
    return n_lines // per, good_bytes


def salvage(tdir: str, exe_dir: str, sig: str, n_atoms: int, log=print) -> Dict[str, Any]:
    """Keep the complete frames of an unfinished trajectory in exe_dir as the next md_<k> part (see the module doc)."""
    parts = _load_parts(tdir)
    if parts and parts.get("signature") != sig:
        old = os.path.join(tdir, "md_partial_old")
        os.makedirs(old, exist_ok=True)
        for p in parts.get("parts", []):
            if os.path.isfile(os.path.join(tdir, p["file"])):
                os.replace(os.path.join(tdir, p["file"]), os.path.join(old, p["file"]))
        os.replace(os.path.join(tdir, PARTS), os.path.join(old, PARTS))
        log(f"the MD pieces in {tdir} belong to another setup: moved to md_partial_old/")
        parts = {}
    parts = parts or {"signature": sig, "parts": []}
    trajs = sorted(glob.glob(os.path.join(exe_dir, "*_traj[FB].lammpstrj")))
    if trajs:
        try:
            with open(os.path.join(exe_dir, ARGS), encoding="utf-8") as fh:
                same = json.load(fh).get("signature") == sig
        except (OSError, ValueError):
            # written before probe_args.json existed: the same setup when infretis.toml is not newer than it
            starts = glob.glob(os.path.join(exe_dir, "*_conf.lammpstrj"))
            same = bool(starts) and os.path.getmtime(os.path.join(tdir, "infretis.toml")) <= min(map(os.path.getmtime, starts))
        if not same:
            log(f"{exe_dir} holds a trajectory of another setup: not continued")
        else:
            for traj in trajs:
                n, size = _complete_frames(traj, n_atoms)
                if n < 2:
                    continue
                k = len(parts["parts"])
                dst = os.path.join(tdir, f"md_part{k}.lammpstrj")
                os.replace(traj, dst)
                os.truncate(dst, size)
                parts["parts"].append({"file": os.path.basename(dst), "n": n})
                log(f"kept {n} complete frames of the unfinished MD as {os.path.basename(dst)}")
            _save_parts(tdir, parts)
    shutil.rmtree(exe_dir, ignore_errors=True)
    return parts if parts["parts"] else {}


def last_frame(tdir: str, part: Dict[str, Any], n_atoms: int, out: str) -> str:
    """Write the last frame of a part (positions, velocities, quaternions ...) as a one-frame dump."""
    per = n_atoms + 9
    skip = (int(part["n"]) - 1) * per
    with open(os.path.join(tdir, part["file"]), encoding="utf-8") as fh, open(out, "w", encoding="utf-8") as fo:
        for i, line in enumerate(fh):
            if i >= skip:
                fo.write(line)
    return out


def part_orders(tdir: str, parts: List[Dict[str, Any]], order_function, oxdna: bool, n_atoms: int) -> List[List[float]]:
    """The order parameter(s) of every frame of the kept parts (one pass over each file)."""
    from infretis.tools.designer.md_lambdas import _lammps_frames

    out = []
    for p in parts:
        k = 0
        for pos, vel, box, extra in _lammps_frames(os.path.join(tdir, p["file"]), n_atoms):
            if k >= int(p["n"]):
                break
            system = System()
            system.config = (os.path.join(tdir, p["file"]), k)
            system.pos, system.vel, system.box = pos, vel, box
            if oxdna and extra is not None:
                system.quat, system.angmom = extra[:, :4], extra[:, 4:7]
            try:
                out.append([float(v) for v in order_function.calculate(system)])
            except Exception:  # pylint: disable=broad-except
                out.append([float("nan")])
            k += 1
    return out


def keep_frames(path: Path, tdir: str, first: int = 0, start: int = 0, move_from: Optional[str] = None) -> dict:
    """Copy the trajectory files of ``path`` into ``tdir`` (from phase point ``first`` on, named md_<start>,
    md_<start+1> ...); return the md_frames.json content."""
    files: dict = {}
    frames = []
    for pp in path.phasepoints[first:]:
        src, idx = pp.config
        if src not in files:
            ext = os.path.splitext(src)[1]
            dst = os.path.join(tdir, f"md_{start + len(files)}{ext}")
            if move_from and os.path.dirname(os.path.abspath(src)) == os.path.abspath(move_from):
                os.replace(src, dst)   # probe_tmp is removed afterwards: no second copy of a large file
            else:
                shutil.copy(src, dst)
            files[src] = os.path.basename(dst)
        frames.append([files[src], int(idx)])
    return {"source": "designer", "files": list(files.values()), "n": len(frames), "frames": frames}


def run_probe(tdir: str, conf: str, nsteps: int, seed: int = 0, keep: bool = False) -> dict:
    """Propagate ``nsteps`` phase points from ``conf`` and collect lambda."""
    os.chdir(tdir)
    with open("infretis.toml", "rb") as fh:
        config = tomli.load(fh)
    engine = create_engine(config)
    engine.order_function = create_orderparameter(config)
    exe_dir = os.path.abspath("probe_tmp")
    lammps = config["engine"]["class"] == "lammps"
    sig = setup_signature(tdir, os.path.abspath(conf))
    parts: Dict[str, Any] = {}
    if keep and lammps and os.path.isfile(os.path.abspath(conf)):
        with open(conf, encoding="utf-8") as fh:
            n_atoms = int([fh.readline() for _ in range(4)][3])
        parts = salvage(tdir, exe_dir, sig, n_atoms)
    done = sum(int(p["n"]) for p in parts.get("parts", []))
    os.makedirs(exe_dir, exist_ok=True)
    with open(os.path.join(exe_dir, ARGS), "w", encoding="utf-8") as fh:
        json.dump({"signature": sig}, fh)
    engine.exe_dir = exe_dir
    engine.set_mdrun({"wmdrun": config["runner"]["wmdrun"][0], "exe_dir": exe_dir})
    engine.rgen = np.random.default_rng(seed + len(parts.get("parts", [])))
    tis_set = config["simulation"]["tis_set"]
    system = System()
    if done:
        # go on from the last kept frame with its own velocities: no new ones drawn
        start = last_frame(tdir, parts["parts"][-1], n_atoms, os.path.join(tdir, "md_resume_conf.lammpstrj"))
        system.set_pos((start, 0))
        system.order = engine.calculate_order(system)
        print(f"continuing the MD after {done} of {nsteps} frames")
    else:
        system.set_pos((os.path.abspath(conf), 0))
        system.order = engine.calculate_order(system)
    lam0 = float(system.order[0])
    if not done:
        engine.modify_velocities(system, tis_set)
    # the start of a continuation is the last kept frame: one more phase point, the first is dropped
    path = Path(maxlen=int(nsteps) - done + (1 if done else 0))
    ens_set = {
        "interfaces": (-1e30, 1e30, 1e30),
        "tis_set": tis_set,
        "mc_move": "sh",
        "ens_name": "000",
        "rgen": np.random.default_rng(seed + 1),
        "start_cond": ("R", "L"),
    }
    engine.propagate(path, ens_set, system)
    first = 1 if done else 0
    new_orders = [list(pp.order) for pp in path.phasepoints[first:]]
    old_orders = part_orders(tdir, parts["parts"], engine.order_function, bool(getattr(engine, "oxdna", False)),
                             n_atoms) if done else []
    orders = old_orders + new_orders
    lam = np.array([o[0] if o else float("nan") for o in orders], dtype=float)
    if keep:
        kept = keep_frames(path, tdir, first=first, start=len(parts.get("parts", [])), move_from=exe_dir)
        if done:
            old = [[p["file"], k] for p in parts["parts"] for k in range(int(p["n"]))]
            kept["files"] = [p["file"] for p in parts["parts"]] + kept["files"]
            kept["frames"] = old + kept["frames"]
            kept["n"] = len(kept["frames"])
            kept["continued"] = [{"file": p["file"], "n": p["n"]} for p in parts["parts"]]
        kept["lambda"] = [float(x) for x in lam]
        if not done:   # a continued MD: the MD page takes the temperature from the velocities of all frames alike
            for key in ("temp", "ekin", "vpot"):   # what the engine reports per frame (LAMMPS thermo, ...)
                vals = [getattr(pp, key, None) for pp in path.phasepoints]
                if any(v is not None for v in vals):
                    kept[key] = [None if v is None else float(v) for v in vals]
        with open(os.path.join(tdir, "md_frames.json"), "w", encoding="utf-8") as fh:
            json.dump(kept, fh)
        # lambda of every run attached to the state (md_lambdas.RunOrderParameters): one column per run
        names = getattr(engine.order_function, "run_names", None)
        if names:
            from infretis.tools.designer import md_lambdas as ML

            cols = {}
            for j, (name, osig) in enumerate(zip(names, engine.order_function.signatures)):
                vals = [o[j] if len(o) > j else float("nan") for o in orders]
                cols[name] = (osig, np.asarray(vals, dtype=float))
            ML.save(tdir, len(orders), cols)
    shutil.rmtree(exe_dir, ignore_errors=True)
    if done:
        try:
            os.remove(os.path.join(tdir, "md_resume_conf.lammpstrj"))
        except OSError:
            pass
    pct = {f"p{p}": float(np.nanpercentile(lam, p)) for p in (5, 20, 50, 80, 95)}
    return {
        "lambda0": lam0,
        "n": int(lam.size),
        "min": float(np.nanmin(lam)),
        "max": float(np.nanmax(lam)),
        "mean": float(np.nanmean(lam)),
        **pct,
        "lambda": [float(x) for x in lam[:: max(1, lam.size // 400)]],
    }


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    keep = "--keep" in argv
    argv = [a for a in argv if a != "--keep"]
    tdir, conf, nsteps, out = argv[:4]
    seed = int(argv[4]) if len(argv) > 4 else 0
    result = run_probe(tdir, conf, int(nsteps), seed, keep=keep)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
