"""Lambda of every run (arrow) attached to a state, on every frame of the state's MD.

One column per arrow that starts or ends in the state.  The RETIS runs place
lambda_A and lambda_B from these columns (``place_interfaces``), the MD page
shows them.  They are made in two ways:

* while the MD runs: the MD's order parameter is ``RunOrderParameters``,
  which evaluates the order parameter of every attached run on each frame
  (the first one is lambda of the MD itself); ``probe --keep`` stores the
  columns;
* afterwards, for an MD that ran without them (or a trajectory put there by
  hand, or a run whose order parameter changed): one pass through the
  trajectory (``python -m infretis.tools.designer.md_lambdas MDIR RUNDIR...``).

Stored in the MD folder: ``md_lambdas.npz`` (one array per run, sign of the
run included) and ``md_lambdas.json`` (``{"n": frames, "runs": {name:
{"signature": ..., "key": ...}}}``).  A column is used only while its
signature (the run's order parameter and module) matches the run.

Next to lambda, the pass afterwards keeps the end-state code of every frame (the order parameter's second
value, ``<key>_code``; NaN when it gives none): where a defect leaves the state its MD was set up in
(``left_at``), e.g. a vacancy hopping to another site at a high temperature.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from infretis.classes.orderparameter import OrderParameter, create_orderparameter

NPZ = "md_lambdas.npz"
META = "md_lambdas.json"


def _floats(obj: Any) -> Any:
    """Numbers as floats (1 and 1.0 give the same signature), recursively."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_floats(v) for v in obj]
    return obj


def op_signature(section: Dict[str, Any], module_text: str = "") -> str:
    """Identity of an order parameter: its settings (sign included, module path left out) and module source."""
    sec = {k: v for k, v in section.items() if k != "module"}
    h = hashlib.sha1(json.dumps(_floats(sec), sort_keys=True, default=str).encode())
    h.update(hashlib.sha1(module_text.encode()).hexdigest().encode())
    return h.hexdigest()


def _module_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ""


def run_section(rundir: str, config: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], str]:
    """The run's order parameter without the safeguard (absolute module path) and its signature."""
    import tomli

    from infretis.tools.designer.place_interfaces import main_orderparameter

    rundir = os.path.abspath(rundir)
    if config is None:
        with open(os.path.join(rundir, "infretis.toml"), "rb") as fh:
            config = tomli.load(fh)
    sec = dict(main_orderparameter(config)["orderparameter"])
    mod = sec.get("module")
    text = ""
    if mod:
        path = mod if os.path.isabs(mod) else os.path.join(rundir, mod)
        text = _module_text(path)
        sec["module"] = path
    return sec, op_signature(sec, text)


class RunOrderParameters(OrderParameter):
    """The order parameters of several runs on one frame: [lambda of run 0, lambda of run 1, ...].

    The first is lambda of the MD itself; a later one that fails on a frame gives NaN there (a failing
    first one stops the MD, as any order parameter would).
    """

    def __init__(self, runs: List[Dict[str, Any]]):
        super().__init__(description="lambda of every run attached to the state")
        self.run_names = [r["name"] for r in runs]
        self.signatures = [r.get("signature", "") for r in runs]
        self.ops = [create_orderparameter({"orderparameter": dict(r["orderparameter"])}) for r in runs]

    def calculate(self, system) -> List[float]:
        out = []
        for k, op in enumerate(self.ops):
            try:
                out.append(float(op.calculate(system)[0]))
            except Exception:  # pylint: disable=broad-except
                if k == 0:
                    raise
                out.append(float("nan"))
        return out


def load(mdir: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """(meta, {key: array}) of an MD folder; empty when there are none."""
    try:
        with open(os.path.join(mdir, META), encoding="utf-8") as fh:
            meta = json.load(fh)
        with np.load(os.path.join(mdir, NPZ)) as z:
            arrays = {k: np.asarray(z[k], dtype=float) for k in z.files}
        return meta, arrays
    except (OSError, ValueError, KeyError):
        return {"n": 0, "runs": {}}, {}


def save(mdir: str, n: int, columns: Dict[str, Tuple]) -> None:
    """Merge columns {run: (signature, array[, codes])} into the MD folder's store (other runs' columns are kept).

    Under a lock (md_lambdas.lock): evaluations of different runs on the same MD may finish at the same
    time (several requests of the page, RETIS runs placing their interfaces); each one merges into what
    the others wrote instead of overwriting it.
    """
    import fcntl

    with open(os.path.join(mdir, "md_lambdas.lock"), "a+", encoding="utf-8") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        try:
            meta, arrays = load(mdir)
            if meta.get("n") != n:
                meta, arrays = {"n": n, "runs": {}}, {}
            for name, (sig, arr, *rest) in columns.items():
                if name in meta["runs"] and meta["runs"][name]["key"] in arrays:
                    key = meta["runs"][name]["key"]
                else:
                    key = "c%d" % (len(arrays) + 1)
                    while key in arrays or key + "_code" in arrays:
                        key = "c%d" % (int(key[1:]) + 1)
                arrays[key] = np.asarray(arr, dtype=float)
                arrays.pop(key + "_code", None)          # codes of an older order parameter are not kept
                if rest and rest[0] is not None:
                    arrays[key + "_code"] = np.asarray(rest[0], dtype=float)
                meta["runs"][name] = {"signature": sig, "key": key}
            # the arrays first, then the index that points into them (a reader without the lock sees an old
            # index with new arrays at worst: keys are never reused for another run)
            tmp = os.path.join(mdir, NPZ + ".tmp%d.npz" % os.getpid())
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, os.path.join(mdir, NPZ))
            tmpj = os.path.join(mdir, META + ".tmp%d" % os.getpid())
            with open(tmpj, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=1)
            os.replace(tmpj, os.path.join(mdir, META))
        finally:
            fcntl.lockf(lock, fcntl.LOCK_UN)


def column(mdir: str, rundir: str, n_frames: int, config: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
    """Lambda of the run on every frame of the MD, if stored and still valid (same order parameter and frames)."""
    meta, arrays = load(mdir)
    name = os.path.basename(os.path.abspath(rundir))
    ent = (meta.get("runs") or {}).get(name)
    if not ent or meta.get("n") != n_frames or ent.get("key") not in arrays:
        return None
    if ent.get("signature") != run_section(rundir, config)[1]:
        return None
    return arrays[ent["key"]]


def codes(mdir: str, rundir: str, n_frames: int, config: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
    """The end-state code of the run's order parameter on every frame (NaN where it gives none), if stored and
    still valid; None when not stored (an MD whose columns were made while it ran: evaluate(need_codes=True))."""
    if column(mdir, rundir, n_frames, config) is None:
        return None
    meta, arrays = load(mdir)
    key = meta["runs"][os.path.basename(os.path.abspath(rundir))]["key"] + "_code"
    return arrays.get(key)


def excursions(code: Optional[np.ndarray], settle: int = 10) -> List[Tuple[int, int]]:
    """The stretches [a, b) of frames in which the MD is not in the state it was set up in: from a frame whose
    end-state code is neither that of the first frame (the setup frame) nor 0 (start state or undefined, e.g. in
    transit) until ``settle`` frames in a row are back in it (b = the first of them; the end of the MD when it does
    not come back, e.g. a defect that hopped to another site for good). Empty without codes."""
    if code is None or not len(code) or not np.isfinite(code).any():
        return []
    ref = code[0] if np.isfinite(code[0]) else 0.0
    out: List[Tuple[int, int]] = []
    a, back = None, 0
    for k, c in enumerate(code):
        if not np.isfinite(c):
            continue
        away = c != ref and c != 0
        if a is None:
            if away:
                a, back = k, 0
        elif away:
            back = 0
        else:
            back += 1
            if back >= settle:
                out.append((a, k - settle + 1))
                a = None
    if a is not None:
        out.append((a, len(code)))
    return out


def left_at(code: Optional[np.ndarray]) -> Optional[int]:
    """The first frame on which the MD has left the state it was set up in, or None."""
    ex = excursions(code)
    return ex[0][0] if ex else None


def exits(code: Optional[np.ndarray], n0: int = 0) -> int:
    """How often the MD leaves the state it was set up in, from frame n0 on."""
    return sum(1 for a, _ in excursions(code) if a >= n0)


def inside(n: int, ex: List[Tuple[int, int]]) -> np.ndarray:
    """Mask of the frames in the state the MD was set up in (outside the excursions)."""
    m = np.ones(n, dtype=bool)
    for a, b in ex:
        m[a:b] = False
    return m


# ---------- afterwards: one pass through the trajectory

def _lammps_frames(path: str, n_atoms: int) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Frames of a LAMMPS dump in one pass: (pos, vel, box, extra), sorted by atom id, box bounds shifted to 0."""
    from infretis.classes.engines.lammps import N_OXDNA_EXTRA

    nl = n_atoms + 9
    with open(path, encoding="utf-8") as fh:
        while True:
            lines = [fh.readline() for _ in range(nl)]
            if not lines[0]:
                return
            if not lines[-1]:
                raise ValueError(f"incomplete last frame in {path}")
            box = np.array([[float(x) for x in ln.split()[:2]] for ln in lines[5:8]])
            data = np.array([ln.split() for ln in lines[9:]], dtype=float)
            data = data[np.argsort(data[:, 0])]
            pos, vel = data[:, 2:5] - box[:, 0], data[:, 5:8]
            extra = data[:, 8:8 + N_OXDNA_EXTRA] if data.shape[1] >= 8 + N_OXDNA_EXTRA else None
            yield pos, vel, (box[:, 1] - box[:, 0]).flatten(), extra


def evaluate(mdir: str, rundirs: List[str], log=print, need_codes: bool = False) -> Dict[str, Any]:
    """Lambda (and the end-state code) of the given runs on every frame of the MD in ``mdir`` (only the ones missing
    or out of date; with ``need_codes`` also the ones stored without codes)."""
    import tomli

    from infretis.classes.system import System
    from infretis.tools.designer import generate as gen
    from infretis.tools.designer.place_interfaces import make_engine

    mdir = os.path.abspath(mdir)
    cwd = os.getcwd()
    todo = []
    for rd in rundirs:
        rd = os.path.abspath(rd)
        with open(os.path.join(rd, "infretis.toml"), "rb") as fh:
            config = tomli.load(fh)
        fr = gen.md_frames(mdir, config["engine"]["class"])
        if not fr or not fr.get("frames"):
            raise ValueError(f"no MD frames in {mdir}")
        if column(mdir, rd, len(fr["frames"]), config) is None or (
                need_codes and codes(mdir, rd, len(fr["frames"]), config) is None):
            todo.append((rd, config, fr))
    if not todo:
        return {"computed": []}
    frames = todo[0][2]["frames"]
    n = len(frames)
    ops, sigs, names = [], [], []
    for rd, config, _ in todo:
        sec, sig = run_section(rd, config)
        ops.append(create_orderparameter({"orderparameter": sec}))
        sigs.append(sig)
        names.append(os.path.basename(rd))
    engine = make_engine(todo[0][0], todo[0][1])   # reads the frames; its own order parameter is not used
    out = np.full((len(ops), n), np.nan)
    code = np.full((len(ops), n), np.nan)

    def put(j: int, k: int, vals) -> None:
        out[j, k] = float(vals[0])
        if len(vals) > 1:
            code[j, k] = float(vals[1])

    try:
        oxdna = bool(getattr(engine, "oxdna", False))
        if config["engine"]["class"] == "lammps":
            k = 0
            for fname in dict.fromkeys(f for f, _ in frames):
                for i, (pos, vel, box, extra) in enumerate(_lammps_frames(os.path.join(mdir, fname), engine.n_atoms)):
                    if k >= n:
                        break
                    if frames[k][0] != fname or int(frames[k][1]) != i:
                        continue   # a frame of the file that md_frames does not list (the start of a continued MD)
                    system = System()
                    system.config = (os.path.join(mdir, fname), k)
                    system.pos, system.vel, system.box = pos, vel, box
                    if oxdna and extra is not None:
                        system.quat, system.angmom = extra[:, :4], extra[:, 4:7]
                    for j, op in enumerate(ops):
                        try:
                            put(j, k, op.calculate(system))
                        except Exception:  # pylint: disable=broad-except
                            pass
                    k += 1
                    if k % 5000 == 0:
                        log(f"md_lambdas: {k} of {n} frames")
            if k != n:
                raise ValueError(f"{k} frames read from the trajectory, md_frames lists {n}")
        else:
            # other engines: frame by frame through the engine (slower)
            tmp = os.path.join(engine.exe_dir, "frame" + os.path.splitext(frames[0][0])[1])
            for k, (fname, idx) in enumerate(frames):
                engine._extract_frame(os.path.join(mdir, fname), int(idx), tmp)
                system = System()
                system.set_pos((tmp, 0))
                for j, op in enumerate(ops):
                    engine.order_function = op
                    try:
                        put(j, k, engine.calculate_order(system))
                    except Exception:  # pylint: disable=broad-except
                        pass
    finally:
        import shutil

        shutil.rmtree(engine.exe_dir, ignore_errors=True)
        os.chdir(cwd)
    save(mdir, n, {nm: (sig, out[j], code[j]) for j, (nm, sig) in enumerate(zip(names, sigs))})
    return {"computed": names, "n": n}


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__)
        return 2
    res = evaluate(argv[0], argv[1:])
    print(f"md_lambdas: {len(res['computed'])} run(s) evaluated on every frame of {argv[0]}: "
          + ", ".join(res["computed"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
