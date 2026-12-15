"""CV library of a project (ROADMAP step 4): collective variables for the CV analysis, used by every run.

The CVs are defined once per project (``system["cvs"]``, CV analysis page): from the library (distances,
angles, dihedrals, group distances, coordination numbers, radius of gyration, RMSD to a state) or as an uploaded
Python function. A run gets them in two ways:

* while it samples: its order parameter is wrapped in ``WithCVs`` (``cvs_designer.py``, copied into the run),
  which appends one column per CV to the order data. The order data is kept for every path, also after its
  frames are released, so every path sampled from then on carries the CVs. Generate / Regenerate (apply the
  settings) write it; λ and the interfaces do not change, a started run carries them from its next start on.
* afterwards: ``python -m infretis.tools.designer.cvs RUNDIR`` (the job ``cv.sh``, CV analysis page) evaluates
  them on every stored path whose frames are still on disk (all paths when the run keeps them: setting
  "Keep the frames of every path", [output] delete_old = false), cached in ``cv_values/`` of the run.

The predictive analysis (predictive.py) uses both: the order-data column where a path has it, else the cached
value of the frame.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = "cvs_designer.py"
CACHE = "cv_values"
JOB = "cv.sh"

# what the page offers: kind -> label, inputs (atoms: fixed number of atoms; a/b: groups; numbers), help
KINDS: Dict[str, Dict[str, Any]] = {
    "distance": {"label": "Distance between two atoms", "atoms": 2, "help": "distance between atoms i and j (minimum image in the periodic directions)"},
    "angle": {"label": "Angle (three atoms)", "atoms": 3, "help": "angle i-j-k at atom j, in degrees"},
    "dihedral": {"label": "Dihedral (four atoms)", "atoms": 4, "help": "dihedral angle i-j-k-l, in degrees (-180 to 180)"},
    "com_distance": {"label": "Distance between the centres of two groups", "groups": ["a", "b"], "help": "distance between the geometric centres of group a and group b (each group made whole first)"},
    "min_distance": {"label": "Closest distance between two groups", "groups": ["a", "b"], "help": "smallest distance between an atom of group a and an atom of group b"},
    "distance_sum": {"label": "Sum of distances from a group to several atoms", "groups": ["a", "b"],
                     "help": "sum of the distances from the centre of group a to every atom of group b: e.g. a = the moving atom, b = its old and new bond partners gives the bond-switch sum d1 + d2"},
    "coordination": {"label": "Coordination number of group a with group b", "groups": ["a", "b"], "numbers": {"r0": None, "n": 6, "m": 12},
                     "help": "sum over the pairs (atom of a, atom of b) of (1 - (r/r0)^n) / (1 - (r/r0)^m): about the number of b atoms within r0 of the a atoms (a smooth count)"},
    "rgyr": {"label": "Radius of gyration of a group", "groups": ["a"], "help": "root-mean-square distance of the atoms of group a from their centre"},
    "rmsd": {"label": "RMSD to the structure of a state", "groups": ["a"], "state": True,
             "help": "RMSD of group a to the same atoms in a state's structure, after the optimal superposition (Kabsch)"},
    # velocity CVs: the frame's velocities (the state structures need velocity columns for the check)
    "speed": {"label": "Speed of a group (velocity)", "groups": ["a"], "velocity": True,
              "help": "speed of the centre of group a: |mean velocity of its atoms| (engine velocity units); unchanged when time is reversed"},
    "msq_speed": {"label": "Mean squared speed of a group (velocity)", "groups": ["a"], "velocity": True,
                  "help": "mean of |v|^2 over the atoms of group a: its kinetic energy without the masses (hot spot, local heating); unchanged when time is reversed"},
    "radial_velocity": {"label": "Approach velocity of two groups (velocity)", "groups": ["a", "b"], "velocity": True, "odd": True,
                        "help": "rate of change of the distance between the centres of a and b: (v_b - v_a) along the line a -> b; > 0 moving apart, < 0 approaching; changes sign when time is reversed"},
    "velocity_along": {"label": "Velocity along a direction (velocity)", "groups": ["a"], "velocity": True, "odd": True, "direction": True,
                       "help": "velocity of the centre of group a along a fixed direction: the displacement of group a from one state to another (e.g. the hop A -> B) or a vector x y z; changes sign when time is reversed"},
    "velocity_cos": {"label": "Heading of a group towards another (velocity)", "groups": ["a", "b"], "velocity": True, "odd": True,
                     "help": "cos of the angle between the velocity of group a and the direction from a to b: +1 heading straight at b, -1 straight away; changes sign when time is reversed"},
    "nearest_radial_velocity": {"label": "Velocity of the nearest atom away from a site (velocity)", "groups": ["a", "b"], "velocity": True, "odd": True,
                                "help": "the atom of group b nearest to the centre of group a, picked anew in every frame (e.g. a = the two Pb around a vacancy, b = all Br: the Br that attempts the hop), and its velocity away from that centre (< 0: towards the site, v_r of the CsPbBr3 paper); changes sign when time is reversed"},
    "custom": {"label": "Your own Python function (upload)", "help": "a .py file with a function f(pos, box) -> float, or f(pos, box, vel) -> float for a CV of the velocities: pos and vel are (N, 3) arrays in the engine's units, box the box lengths (0 in a non-periodic direction) or None; numpy is available as np. Every function whose name starts with cv_ becomes a CV."},
}


def _module():
    spec = importlib.util.spec_from_file_location("designer_cvs_module", os.path.join(HERE, "resources", MODULE))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
    return mod


def module_source() -> str:
    with open(os.path.join(HERE, "resources", MODULE), encoding="utf-8") as fh:
        return fh.read()


def parse_group(text: Any) -> List[int]:
    """Atom numbers (from 1) of '1-10, 15 20-22' or a list."""
    if isinstance(text, (list, tuple)):
        return [int(x) for x in text]
    out: List[int] = []
    for tok in re.split(r"[\s,;]+", str(text or "").strip()):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok) or re.fullmatch(r"(\d+)(?:-|:|\.\.)(\d+)", tok)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if b < a:
                a, b = b, a
            out.extend(range(a, b + 1))
        elif tok.isdigit():
            out.append(int(tok))
        else:
            raise ValueError(f"atom numbers: {tok!r} is not a number or a range like 1-10")
    return out


def periodic(system: Dict[str, Any]) -> List[bool]:
    """Periodic directions of the engine (oxDNA with a wall: x and y only)."""
    e = system.get("engine") or {}
    s = e.get("settings") or {}
    cls = e.get("class")
    if cls == "lammps":
        return [True, True, str(s.get("wall", "no")) != "yes"]
    if cls == "ase":
        return [bool(s.get("pbc", False))] * 3
    if cls == "turtlemd":
        try:
            box = json.loads(s.get("box") or "{}") if isinstance(s.get("box"), str) else (s.get("box") or {})
            p = list(box.get("periodic") or [True, True, True])
            return [bool(x) for x in (p + [False, False, False])[:3]]
        except (ValueError, AttributeError):
            return [True, True, True]
    return [True, True, True]


def _state_structure(system: Dict[str, Any], sid: str) -> Optional[Dict[str, Any]]:
    from infretis.tools.designer.xyz import parse_xyz

    st = next((s for s in system.get("states", []) if s["id"] == sid or s.get("name") == sid), None)
    if not st or not st.get("xyz"):
        return None
    return parse_xyz(st["xyz"])


def normalize(system: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The project's CVs in the form the module takes: groups parsed, the RMSD reference taken from the state.
    Raises ValueError with the CV's name for a definition that cannot work."""
    out, seen = [], set()
    for raw in system.get("cvs") or []:
        if raw.get("off"):
            continue
        name = re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(raw.get("name") or "").strip())
        if not name:
            raise ValueError("a CV without a name")
        if name in seen:
            raise ValueError(f"two CVs named {name}")
        seen.add(name)
        kind = raw.get("kind")
        if kind not in KINDS:
            raise ValueError(f"{name}: unknown kind {kind!r}")
        cv: Dict[str, Any] = {"name": name, "kind": kind}
        meta = KINDS[kind]
        if meta.get("atoms"):
            cv["atoms"] = parse_group(raw.get("atoms"))
            if len(cv["atoms"]) != meta["atoms"]:
                raise ValueError(f"{name}: {meta['label'].lower()} needs {meta['atoms']} atom numbers")
        for g in meta.get("groups", []):
            cv[g] = parse_group(raw.get(g))
            if not cv[g]:
                raise ValueError(f"{name}: group {g} is empty")
        for k, default in (meta.get("numbers") or {}).items():
            v = raw.get(k, default)
            if v in (None, ""):
                raise ValueError(f"{name}: {k} is needed")
            cv[k] = float(v) if k == "r0" else int(v)
        if kind == "rmsd":
            ref = _state_structure(system, raw.get("state") or "")
            if ref is None:
                raise ValueError(f"{name}: the state {raw.get('state')!r} has no structure")
            pos = np.asarray(ref["pos"], dtype=float)
            if max(cv["a"]) > len(pos):
                raise ValueError(f"{name}: atom {max(cv['a'])} is beyond the {len(pos)} atoms of the structure")
            cv["ref"] = [[round(float(v), 6) for v in pos[i - 1]] for i in cv["a"]]
            cv["state"] = raw.get("state")
        if meta.get("direction"):
            cv["direction"] = direction_vector(system, raw.get("direction"), cv["a"], name)
            cv["direction_from"] = raw.get("direction")
        if kind == "custom":
            cv["source"], cv["function"] = str(raw.get("source") or ""), str(raw.get("function") or "")
        out.append(cv)
    return out


def direction_vector(system: Dict[str, Any], spec: Any, group: List[int], name: str = "") -> List[float]:
    """Unit vector of a velocity_along CV: 'x y z', [x, y, z], or {"from": state, "to": state} = the
    displacement of the group's centre between the two states' structures (minimum image)."""
    if isinstance(spec, dict):
        sa, sb = _state_structure(system, spec.get("from") or ""), _state_structure(system, spec.get("to") or "")
        if sa is None or sb is None:
            raise ValueError(f"{name}: the direction needs two states with a structure")
        mod = _module()
        box = mod._box(sa.get("box"), periodic(system))                    # pylint: disable=protected-access
        idx = np.asarray(group, dtype=int) - 1
        if idx.max() >= len(sa["pos"]):
            raise ValueError(f"{name}: atom {idx.max() + 1} is beyond the {len(sa['pos'])} atoms of the structure")
        ca = mod._unwrap(np.asarray(sa["pos"], float)[idx], box).mean(0)   # pylint: disable=protected-access
        cb = mod._unwrap(np.asarray(sb["pos"], float)[idx], box).mean(0)   # pylint: disable=protected-access
        d = mod._mic(cb - ca, box)                                          # pylint: disable=protected-access
    else:
        try:
            d = np.asarray([float(x) for x in (spec if isinstance(spec, (list, tuple)) else re.split(r"[\s,;]+", str(spec or "").strip()))], float)
        except ValueError:
            raise ValueError(f"{name}: the direction is two states or three numbers x y z") from None
    if d.shape != (3,) or not np.linalg.norm(d) > 1e-9:
        raise ValueError(f"{name}: the direction is a zero vector (the group does not move between the two states?)")
    return [round(float(x), 6) for x in d / np.linalg.norm(d)]


def odd_names(system: Dict[str, Any]) -> List[str]:
    """CVs of the library that change sign when time is reversed: their order-data values are written for the
    velocities of the frame file, the value of the stored path is that times -1 where the frame is reversed."""
    return [str(c.get("name")) for c in system.get("cvs") or [] if (KINDS.get(c.get("kind")) or {}).get("odd")]


def signature(cv: Dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(cv, sort_keys=True, default=str).encode()).hexdigest()[:16]


def custom_functions(source: str) -> List[str]:
    """Names of the CV functions of an uploaded file (cv_*; else every top-level function)."""
    import ast

    tree = ast.parse(source)
    fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    cvs = [f for f in fns if f.startswith("cv_")]
    return cvs or fns


def check(system: Dict[str, Any]) -> Dict[str, Any]:
    """Every CV on the structure of every state: {cvs: [names], states: [{name, values | error}]}; a CV that
    gives the same value in all states cannot tell them apart."""
    cvs = normalize(system)
    mod = _module()
    per = periodic(system)
    rows = []
    for st in system.get("states", []):
        if not st.get("xyz"):
            continue
        s = _state_structure(system, st["id"])
        if s.get("vel") is None:   # the velocity CVs: from the state's native LAMMPS file when the xyz has none
            from infretis.tools.designer.cv_suggest import _native_velocities

            s["vel"] = _native_velocities(system, st, s)
        vals = []
        for cv in cvs:
            try:
                fn = mod.make_cv(dict(cv))
                vals.append(float(fn(np.asarray(s["pos"], dtype=float), mod._box(s.get("box"), per), s.get("vel"))))   # noqa: SLF001
            except Exception as exc:  # pylint: disable=broad-except
                vals.append(str(exc).split("\n")[0][:160])
        rows.append({"name": st["name"], "values": vals})
    return {"cvs": [c["name"] for c in cvs], "states": rows, "periodic": per}


# ---------- in the run's order parameter

def unwrap(section: Dict[str, Any]) -> Dict[str, Any]:
    """The run's own [orderparameter] (safeguard included) without the CV columns."""
    if (section or {}).get("class") == "WithCVs":
        return dict(section.get("op") or {})
    return section


def wrap(section: Dict[str, Any], system: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """([orderparameter] with the project's CVs appended as order-data columns, files to write)."""
    section = unwrap(section)
    cvs = normalize(system)
    if not cvs:
        return section, {}
    return ({"class": "WithCVs", "module": MODULE, "op": section, "cvs": cvs, "periodic": periodic(system), "layout_id": 0},
            {MODULE: module_source()})


def run_cvs(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The CVs a run's toml writes into its order data."""
    op = config.get("orderparameter") or {}
    return list(op.get("cvs") or []) if op.get("class") == "WithCVs" else []


# Which order-data columns of a row are CVs: a row written by WithCVs ends with the number of its CV set,
# [designer] cv_layouts = [{"id": k, "names": [...], "since_pn": n}] (since_pn: the first path number that could
# carry it, for the page). The columns before the CVs (time and λ included) are the same for every row of a run.

FIXED_MARK = "rows of different widths"   # in packedstore.order_array of code that reads paths with mixed rows


def row_cols(designer: Dict[str, Any], row: Any) -> Dict[str, int]:
    """{CV name: column} of one order-data row (time first, as in order.txt); {} for a row without CVs."""
    vals = [float(v) for v in row if v == v]          # NaN padding (order_array) dropped
    lays = {int(l.get("id", i)): l for i, l in enumerate((designer or {}).get("cv_layouts") or [])}
    if not vals or not lays:
        return {}
    last = vals[-1]
    if last != int(last) or int(last) not in lays:
        return {}
    names = list(lays[int(last)].get("names") or [])
    base = len(vals) - 1 - len(names)
    if base < 2:
        return {}
    return {n: base + i for i, n in enumerate(names)}


def base_width(designer: Dict[str, Any], row: Any) -> int:
    """Columns of a row before its CVs (all of them for a row without CVs)."""
    cols = row_cols(designer, row)
    return min(cols.values()) if cols else len([v for v in row if v == v])


def new_layout(designer: Dict[str, Any], names: List[str], next_pn: int) -> Tuple[List[Dict[str, Any]], int]:
    """(cv_layouts after the CVs changed to ``names``, the id of the new set)."""
    lays = [dict(l, id=int(l.get("id", i))) for i, l in enumerate((designer or {}).get("cv_layouts") or [])]
    new_id = max([l["id"] for l in lays], default=-1) + 1
    lays.append({"id": new_id, "names": list(names), "since_pn": int(next_pn)})
    return lays, new_id


def code_reads_mixed_rows(tdir: str) -> bool:
    """Whether the code a run runs with (run.sh: its frozen copy, or the live checkout) reloads paths whose order
    rows have different widths (packedstore.order_array pads them); older code stops at such a path."""
    roots = []
    try:
        with open(os.path.join(tdir, "run.sh"), encoding="utf-8") as fh:
            for line in fh:   # the last one wins: the code line comes after the environment line
                m = re.search(r"PYTHONPATH=([^\s$]+)", line)
                if m:
                    roots = [r.strip('"') for r in m.group(1).split(":") if r.strip('"')]
    except OSError:
        return False
    if not roots:
        roots = [os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
    for r in roots:
        f = os.path.join(r, "infretis", "classes", "packedstore.py")
        if os.path.isfile(f):
            with open(f, encoding="utf-8") as fh:
                return FIXED_MARK in fh.read().lower()
    return False


# ---------- afterwards: on the stored frames

def _cache_dir(tdir: str) -> str:
    return os.path.join(tdir, CACHE)


def load_cache(tdir: str) -> Dict[str, Dict[str, Any]]:
    """{cv name: {"signature", "values": {pn: array per frame}, "time"}} of the run's evaluations afterwards."""
    out: Dict[str, Dict[str, Any]] = {}
    d = _cache_dir(tdir)
    try:
        with open(os.path.join(d, "index.json"), encoding="utf-8") as fh:
            index = json.load(fh)
    except (OSError, ValueError):
        return out
    for name, ent in (index.get("cvs") or {}).items():
        try:
            with np.load(os.path.join(d, ent["file"])) as z:
                pns, starts, vals = z["pn"], z["start"], z["values"]
        except (OSError, KeyError, ValueError):
            continue
        ends = list(starts[1:]) + [len(vals)]
        out[name] = {"signature": ent.get("signature"), "time": ent.get("time"), "n_paths": int(len(pns)),
                     "values": {int(p): vals[a:b] for p, a, b in zip(pns, starts, ends)}}
    return out


def _save_cache(tdir: str, name: str, sig: str, values: Dict[int, np.ndarray]) -> None:
    d = _cache_dir(tdir)
    os.makedirs(d, exist_ok=True)
    pns = np.array(sorted(values), dtype=np.int64)
    lens = [len(values[int(p)]) for p in pns]
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64) if len(pns) else np.zeros(0, np.int64)
    vals = np.concatenate([values[int(p)] for p in pns]) if len(pns) else np.zeros(0)
    fname = f"{name}.npz"
    tmp = os.path.join(d, f".{name}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, pn=pns, start=starts, values=vals)
    os.replace(tmp, os.path.join(d, fname))
    import fcntl

    with open(os.path.join(d, "index.lock"), "a+", encoding="utf-8") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        try:
            try:
                with open(os.path.join(d, "index.json"), encoding="utf-8") as fh:
                    index = json.load(fh)
            except (OSError, ValueError):
                index = {"cvs": {}}
            index.setdefault("cvs", {})[name] = {"signature": sig, "file": fname, "paths": int(len(pns)),
                                                 "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            tmpj = os.path.join(d, f".index.tmp{os.getpid()}")
            with open(tmpj, "w", encoding="utf-8") as fh:
                json.dump(index, fh, indent=1)
            os.replace(tmpj, os.path.join(d, "index.json"))
        finally:
            fcntl.lockf(lock, fcntl.LOCK_UN)


def stored_paths(tdir: str) -> Dict[str, int]:
    """How many paths of the run are stored, and how many still have their frames."""
    import tomli

    from infretis.classes.packedstore import PackedStore

    with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
        cfg = tomli.load(fh)
    load = os.path.join(tdir, cfg["simulation"].get("load_dir", "load"))
    if not PackedStore.is_packed(load):
        return {"paths": 0, "with_frames": 0}
    store = PackedStore(load, readonly=True)
    listed: Dict[str, set] = {}   # one listing per chunk folder, not an isfile per path (thousands on a slow disk took 25 s)
    with_frames = sum(1 for pn, r in store.records.items() if _has_frames(store, r, listed))
    return {"paths": len(store.records), "with_frames": with_frames,
            "keeps_frames": not bool((cfg.get("output") or {}).get("delete_old", True))}


def _has_frames(store, rec, listed: Optional[Dict[str, set]] = None) -> bool:
    """Whether the chunk with the frames of a path is still on disk; ``listed``: a cache of folder listings."""
    chunk = getattr(rec, "chunk", None)
    if chunk is None:
        return False
    path = store.chunk_file(chunk)
    if listed is None:
        return os.path.isfile(path)
    folder, name = os.path.split(path)
    if folder not in listed:
        try:
            listed[folder] = set(os.listdir(folder))
        except OSError:
            listed[folder] = set()
    return name in listed[folder]


def evaluate(tdir: str, names: Optional[List[str]] = None, system: Optional[Dict[str, Any]] = None,
             log: Callable[[str], None] = print, force: bool = False) -> Dict[str, Any]:
    """The project's CVs on every stored path of the run whose frames are on disk; paths already in the cache
    (same CV definition) are skipped unless force."""
    import tomli

    from infretis.classes.packedstore import PackedStore
    from infretis.tools.designer.place_interfaces import make_engine

    tdir = os.path.abspath(tdir)
    if system is None:
        with open(os.path.join(tdir, "..", "..", "system.json"), encoding="utf-8") as fh:
            system = json.load(fh)
    cvs = [c for c in normalize(system) if not names or c["name"] in names]
    if not cvs:
        raise ValueError("no CVs defined (CV analysis page: CV library)")
    with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
        config = tomli.load(fh)
    load = os.path.join(tdir, config["simulation"].get("load_dir", "load"))
    if not PackedStore.is_packed(load):
        raise ValueError("this run has no packed path store yet")
    store = PackedStore(load, readonly=True)
    mod = _module()
    per = periodic(system)
    cache = load_cache(tdir)
    todo = []
    for cv in cvs:
        sig = signature({k: v for k, v in cv.items()})
        old = cache.get(cv["name"]) or {}
        have = dict(old.get("values") or {}) if old.get("signature") == sig and not force else {}
        todo.append((cv, sig, mod.make_cv(dict(cv)), have))
    pns = [pn for pn, r in sorted(store.records.items()) if _has_frames(store, r)]
    missing = [pn for pn in pns if any(pn not in have for _cv, _s, _f, have in todo)]
    log(f"{len(pns)} of {len(store.records)} stored paths have their frames; {len(missing)} to evaluate "
        f"for {', '.join(c['name'] for c in cvs)}")
    cwd = os.getcwd()
    engine = make_engine(tdir, config)   # reads the frames; its order parameter is not used
    ext = os.path.splitext(store.chunk_file(store.records[pns[0]].chunk))[1] if pns else ".xyz"
    tmp = os.path.join(engine.exe_dir, "frame" + ext)
    t0, last = time.time(), time.time()
    try:
        for j, pn in enumerate(missing):
            vals = np.full((len(todo), len(store.frames(pn))), np.nan)
            for k, (fname, idx, rev) in enumerate(store.frames(pn)):
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write(store.frame_text(fname, idx))
                pos, vel, box, _names = engine._read_configuration(tmp)   # pylint: disable=protected-access
                b = mod._box(box, per)                                     # pylint: disable=protected-access
                pos = np.asarray(pos, dtype=float)
                if vel is not None and np.size(vel) == np.size(pos):
                    vel = -np.asarray(vel, dtype=float) if rev else np.asarray(vel, dtype=float)   # direction of the path
                else:
                    vel = None
                for i, (_cv, _sig, fn, _have) in enumerate(todo):
                    try:
                        vals[i, k] = float(fn(pos, b, vel))
                    except Exception:  # pylint: disable=broad-except
                        pass
            for i, (_cv, _sig, _fn, have) in enumerate(todo):
                have[pn] = vals[i]
            if time.time() - last > 30 or j + 1 == len(missing):
                last = time.time()
                log(f"{j + 1} of {len(missing)} paths ({time.time() - t0:.0f} s)")
                for cv, sig, _fn, have in todo:
                    _save_cache(tdir, cv["name"], sig, have)
    finally:
        os.chdir(cwd)
        import shutil

        shutil.rmtree(engine.exe_dir, ignore_errors=True)
    for cv, sig, _fn, have in todo:
        _save_cache(tdir, cv["name"], sig, have)
    return {"paths": len(pns), "evaluated": len(missing), "cvs": [c["name"] for c in cvs]}


JOB_TEMPLATE = """#!/bin/bash
#SBATCH --job-name=cv_{job}
#SBATCH --output=slurm-%j.log
{partition}#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time={time}
#SBATCH --mem={mem}

# generated by InfRETISsimo: the CVs of the CV library on the stored frames of run {job}
{env}
export PYTHONPATH={pythonpath}${{PYTHONPATH:+:$PYTHONPATH}}
export OMP_NUM_THREADS=1
cd "{rundir}"
python -m infretis.tools.designer.cvs . {names}
"""


def write_job(system: Dict[str, Any], tdir: str, names: Optional[List[str]] = None) -> str:
    """cv.sh in the run's cv_values/ (its log next to it): an analysis job, it runs InfRETISsimo's own code."""
    from infretis.tools.designer import generate as gen

    s = {**gen.DEFAULTS, **(system.get("settings") or {})}
    d = _cache_dir(tdir)
    os.makedirs(d, exist_ok=True)
    roots = gen.code_roots()
    partition = f"#SBATCH --partition={s['slurm_partition']}\n" if s.get("slurm_partition") else ""
    script = os.path.join(d, JOB)
    with open(script, "w", encoding="utf-8") as fh:
        fh.write(JOB_TEMPLATE.format(job=os.path.basename(os.path.abspath(tdir)), partition=partition,
                                     time=s.get("md_time") or s["slurm_time"], mem=gen.slurm_mem(s["slurm_mem"]),
                                     env=s.get("env_line", ""), pythonpath=":".join(roots),
                                     rundir=os.path.abspath(tdir),
                                     names=" ".join("--cv " + n for n in (names or []))))
    os.chmod(script, 0o755)
    return script


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="CVs of the project's CV library on the stored frames of a run")
    p.add_argument("rundir")
    p.add_argument("--cv", action="append", help="only this CV (repeatable)")
    p.add_argument("--force", action="store_true", help="evaluate again also the paths already cached")
    a = p.parse_args(argv)
    r = evaluate(a.rundir, a.cv, force=a.force, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
