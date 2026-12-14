"""CV suggestions and the CV preview of the CV analysis page.

The CVs serve the predictive-power analysis (cv-profet, predictive.py): each one is read where a path first crosses
an interface λ_c and scored by how well it tells the paths that go on to B from those that fall back to A (skill
K). A CV therefore need not tell the states apart; it should describe what may trigger the reaction. The
suggestions follow the mechanism families of the CsPbBr3 predictive-power screen (Wilke et al.):

* kinematics: velocities of the atoms that move (along the hop, towards the new site, the attempting atom picked
  in every frame, local heating);
* bond hand-over: the old bond that breaks and the new one that forms;
* gate: the atoms that stay and flank the way of the moving atoms;
* geometry: the angle old partner - moving atom - new partner;
* environment: compactness, coordination and RMSD of the reactive centre.

The reactive centre comes from the order parameter of the run (its atoms) and from the structures of the states
(the atoms that move between A and B and their neighbours). Everything works on the input frames of the states,
so the CVs can be defined before a run exists; Generate then writes them into the order data of every path.

``suggest(system)`` gives per arrow the atom groups and ready CV definitions (atom numbers from 1, as the CV
library takes them); ``preview(system, cv, state)`` the structure of a state, the CV's value there and the
geometry to draw (atoms, lines, centres, spheres, velocity arrows).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------- small helpers

def compress(atoms: Sequence[int]) -> str:
    """Atom numbers (from 1) as '1-10, 15, 20-22'."""
    xs = sorted({int(a) for a in atoms})
    out: List[str] = []
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(str(xs[i]) if j == i else (f"{xs[i]}, {xs[j]}" if j == i + 1 else f"{xs[i]}-{xs[j]}"))
        i = j + 1
    return ", ".join(out)


def parse_atoms(text: Any) -> List[int]:
    """Atom numbers (from 1) of '1-10, 15 20-22' or a list."""
    if isinstance(text, (list, tuple)):
        return [int(x) for x in text]
    out: List[int] = []
    for tok in re.split(r"[\s,;]+", str(text or "").strip()):
        m = re.fullmatch(r"(\d+)(?:-|:|\.\.)(\d+)", tok)
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            out.extend(range(a, b + 1))
        elif tok.isdigit():
            out.append(int(tok))
    return out


def _box(system: Dict[str, Any], st: Dict[str, Any]) -> Optional[np.ndarray]:
    from infretis.tools.designer import cvs as cvlib

    box = st.get("box")
    if box is None:
        return None
    b = np.asarray(box, dtype=float).ravel()[:3].copy()
    per = cvlib.periodic(system)
    b[~np.asarray(per, dtype=bool)] = 0.0
    return b if np.all(np.isfinite(b)) else None


def _mic(d: np.ndarray, box: Optional[np.ndarray]) -> np.ndarray:
    if box is None:
        return d
    out = np.array(d, dtype=float)
    for k in range(3):
        if box[k] > 0:
            out[..., k] -= box[k] * np.round(out[..., k] / box[k])
    return out


def _unwrap(x: np.ndarray, box: Optional[np.ndarray]) -> np.ndarray:
    return x[0] + _mic(x - x[0], box)


def _structures(system: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    from infretis.tools.designer.xyz import parse_xyz

    out = {}
    for st in system.get("states", []):
        if not st.get("xyz"):
            continue
        try:
            s = parse_xyz(st["xyz"])
        except (ValueError, IndexError):
            continue
        s["id"], s["name"] = st["id"], st.get("name", st["id"])
        s["pbox"] = _box(system, s)
        if s.get("vel") is None:
            s["vel"] = _native_velocities(system, st, s)
        out[st["id"]] = s
    return out


def _native_velocities(system: Dict[str, Any], st: Dict[str, Any], s: Dict[str, Any]) -> Optional[np.ndarray]:
    """Velocities of a state from its native LAMMPS file (dump frame or data file) when its xyz has none: atoms
    sorted by id as in the xyz, used only when the positions agree (minimum image)."""
    text = (st.get("native") or {}).get("content")
    if not text:
        return None
    try:
        from infretis.tools.designer.lammpsio import parse_lammps_state

        r = parse_lammps_state(text, str((system.get("engine") or {}).get("settings", {}).get("atom_style") or "full"))
    except Exception:  # pylint: disable=broad-except
        return None
    if r.get("vel") is None or len(r["vel"]) != len(s["pos"]):
        return None
    order = np.argsort(np.asarray(r["ids"], dtype=int)) if r.get("ids") is not None else np.arange(len(s["pos"]))
    pos = np.asarray(r["pos"], float)[order]
    lengths = [hi - lo for lo, hi in r["box"]] if r.get("box") is not None else None
    d = _mic(pos - np.asarray(s["pos"], float), np.asarray(lengths, float) if lengths else None)
    if not np.abs(d).max() < 1e-3:
        return None
    return np.asarray(r["vel"], float)[order]


def _md_frame(system: Dict[str, Any], st: Dict[str, Any], natoms: int) -> Optional[Dict[str, Any]]:
    """The last frame of the state's MD with velocities (LAMMPS dump of the designer's MD, atoms sorted by id
    as in the xyz): {pos, vel, box, step, file} or None (no MD, another engine, no velocity columns)."""
    import os

    from infretis.tools.designer import generate as gen

    wd = system.get("workdir") or ""
    if not wd or not st.get("name"):
        return None
    try:
        mdir = gen.md_dir(wd, st)
        files = sorted(x for x in os.listdir(mdir) if x.startswith("md_") and x.endswith(".lammpstrj"))
    except OSError:
        return None
    if not files:
        return None
    path = os.path.join(mdir, files[-1])
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            head = fh.read(200000).decode("utf-8", "replace")
            first = head.find("ITEM: TIMESTEP", 1)
            span = first if first > 0 else len(head)
            fh.seek(max(0, size - 3 * span - 4096))
            tail = fh.read().decode("utf-8", "replace")
    except OSError:
        return None
    k = tail.rfind("ITEM: TIMESTEP")
    lines = tail[k:].splitlines()
    try:
        step = int(lines[1].split()[0])
        n = int(lines[3].split()[0])
        lo_hi = [tuple(float(x) for x in lines[5 + i].split()[:2]) for i in range(3)]
        cols = lines[8].split()[2:]
        rows = np.array([ln.split()[:len(cols)] for ln in lines[9:9 + n]], dtype=float)
    except (IndexError, ValueError):
        return None
    if n != natoms or len(rows) != n or not all(c in cols for c in ("id", "vx", "vy", "vz")):
        return None
    x = [c for c in (("x", "y", "z"), ("xu", "yu", "zu"), ("xs", "ys", "zs")) if all(a in cols for a in c)]
    if not x:
        return None
    rows = rows[np.argsort(rows[:, cols.index("id")])]
    pos = rows[:, [cols.index(a) for a in x[0]]]
    lengths = np.array([hi - lo for lo, hi in lo_hi])
    if x[0][0] == "xs":
        pos = pos * lengths + np.array([lo for lo, _ in lo_hi])
    vel = rows[:, [cols.index(a) for a in ("vx", "vy", "vz")]]
    return {"pos": pos, "vel": vel, "box": [float(v) for v in lengths], "step": step, "file": os.path.relpath(path, wd)}


def _op(t: Dict[str, Any]) -> Dict[str, Any]:
    op = t.get("op")
    if isinstance(op, str):
        try:
            op = json.loads(op)
        except ValueError:
            op = {}
    return op if isinstance(op, dict) else {}


def _op_full(system: Dict[str, Any], t: Dict[str, Any]) -> Dict[str, Any]:
    """The arrow's order parameter with the settings a run gets: an own module's section completed as Generate does
    (end states and whatever the class's ``designer_kwargs`` adds from the start structure, e.g. the atoms it follows).
    Unchanged when that fails (no structure, a broken module)."""
    op = _op(t)
    if op.get("kind") != "custom" or not isinstance(op.get("section"), dict):
        return op
    try:
        from infretis.tools.designer import generate as gen
        from infretis.tools.designer import own_op

        spec = {"from": t.get("from"), "targets": list(t.get("targets") or ([t["to"]] if t.get("to") else [])),
                "op": op, "t": t}
        files = own_op.complete(system, spec, gen.custom_op_files(op))
        return dict(op, section=files["section"])
    except Exception:  # pylint: disable=broad-except
        return op


# ---------- the atoms of an order parameter

def op_groups(op: Dict[str, Any], natoms: int) -> List[Dict[str, Any]]:
    """Atom groups of an order parameter: [{label, atoms (0-based), role}].

    The designer's own order parameters (ops.py) count atoms from 0, oxDNA's (op_oxdna.py) nucleotides from 1;
    a custom module (own order parameter) is read from its section: integer entries and *_first/*_last ranges,
    counted from 0 as infretis hands positions to it."""
    groups: List[Dict[str, Any]] = []

    def add(label: str, atoms, role: str, base: int = 0) -> None:
        xs = sorted({int(a) - base for a in atoms if 0 <= int(a) - base < natoms})
        if xs and not any(g["atoms"] == xs for g in groups):
            groups.append({"label": label, "atoms": xs, "role": role})

    sec = op.get("section") if isinstance(op.get("section"), dict) else None
    kind = op.get("kind")
    if sec is None:
        if kind == "distance" and op.get("index"):
            add("the two atoms of the order parameter's distance", op["index"], "mover")
        if kind in ("site", "bipolar", "coordination", "collective") and op.get("atom") is not None:
            add("the moving atom", [op["atom"]], "mover")
        if kind == "site":
            add("its site in B (the atoms around it)", op.get("refs") or [], "site_b")
        if kind == "bipolar":
            add("its site in A", op.get("refs_a") or [], "site_a")
            add("its site in B", op.get("refs_b") or [], "site_b")
        if kind == "collective":
            pairs = op.get("pairs") or []
            if pairs:
                add("the moving atom", [pairs[0][0]], "mover")
                add("the partners whose distances change", [p[1] for p in pairs], "partners")
        if kind == "coordination":
            add("the atoms it coordinates with", op.get("others") or [], "environment")
        if kind == "contacts":
            add("atoms of the contacts that form", [i for p in op.get("formed") or [] for i in p], "new")
            add("atoms of the contacts that break", [i for p in op.get("broken") or [] for i in p], "old")
        return groups
    module = str(sec.get("module") or op.get("module") or "")
    if "oxdna" in module:
        if sec.get("pairs"):
            add("the opening/closing block, strand 1 side", [p[0] for p in sec["pairs"]], "mover", 1)
            add("the opening/closing block, strand 2 side", [p[1] for p in sec["pairs"]], "partner", 1)
        for k, blk in enumerate(sec.get("blocks") or []):
            add(f"block {k + 1}, strand 1 side", [p[0] for p in blk], "mover", 1)
            add(f"block {k + 1}, strand 2 side", [p[1] for p in blk], "partner", 1)
        if sec.get("pairs_other"):
            add("the other block(s), both strands", [i for p in sec["pairs_other"] for i in p], "environment", 1)
        for key in ("segment1", "segment2"):
            seg = sec.get(key)
            if isinstance(seg, (list, tuple)) and len(seg) == 2:
                add("segment " + key[-1], range(int(seg[0]), int(seg[1]) + 1), "segment", 1)
        return groups
    # a custom module: integer entries, lists of integers, *_first/*_last ranges (0-based)
    for key, val in sec.items():
        if key in ("class", "module") or key.endswith("_first") or key.endswith("_last"):
            continue
        if isinstance(val, bool):
            continue
        if isinstance(val, int):
            add(f"{key} (order parameter)", [val], "op")
        elif isinstance(val, (list, tuple)) and val and all(isinstance(x, int) and not isinstance(x, bool) for x in val) and len(val) <= 64:
            add(f"{key} (order parameter)", val, "op")
    for key in sec:
        if key.endswith("_first"):
            stem = key[: -len("_first")]
            last = sec.get(stem + "_last")
            if isinstance(sec[key], int) and isinstance(last, int):
                add(f"all {stem} atoms (order parameter)", range(sec[key], last + 1), "section")
    return groups


# ---------- the reactive centre from the structures

def _nn_cutoff(pos: np.ndarray, box: Optional[np.ndarray]) -> float:
    """1.35 x the median nearest-neighbour distance (unit-free: atoms, coarse-grained beads, nucleotides)."""
    n = len(pos)
    if n < 2:
        return 1.0
    rng = np.random.default_rng(0)
    pick = rng.choice(n, size=min(n, 400), replace=False)
    nn = []
    for i in pick:
        d = np.linalg.norm(_mic(pos - pos[i], box), axis=1)
        d[i] = np.inf
        nn.append(d.min())
    return float(1.35 * np.median(nn))


def _near(pos: np.ndarray, centre_atoms: Sequence[int], box, cutoff: float) -> List[int]:
    if not len(centre_atoms):
        return []
    d = np.linalg.norm(_mic(pos[None, :, :] - pos[list(centre_atoms)][:, None, :], box), axis=2).min(axis=0)
    keep = np.where(d < cutoff)[0]
    return [int(i) for i in keep if int(i) not in set(centre_atoms)]


def _renumbered(pos_a, pos_b, el, d, nn, box) -> bool:
    """Whether B numbers the atoms differently from A: several atoms move far, each onto the old place of
    another atom of its element (a molecule that changes shape moves into free space instead)."""
    far = np.where(d > 1.5 * nn)[0]
    if len(far) <= 3:
        return False
    hits = 0
    for i in far[:200]:
        same = [j for j in range(len(el)) if el[j] == el[i] and j != i]
        if same and np.linalg.norm(_mic(pos_a[same] - pos_b[i], box), axis=1).min() < 0.5 * nn:
            hits += 1
    return hits > 3


def centre(system: Dict[str, Any], t: Dict[str, Any], structs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The reactive centre of an arrow (0-based): the moving atoms, the site atoms, their neighbours in A and in B,
    the bonds that break and form, the cutoff.

    The structures of A and B are compared atom by atom only where they match (no atom moves further than
    1.5 x the neighbour distance except the few that react); states built separately (e.g. a vacancy at another
    site, the atoms numbered anew) do not match, and the order parameter alone gives the centre: its small
    groups of the element it follows are the moving atoms (an interstitial dimer), the others the site (the Pb
    pair of a vacancy), whose nearest atom of the followed element is the one that attempts the hop."""
    sa = structs.get(t.get("from"))
    tbs = [structs[x] for x in (t.get("targets") or []) if x in structs]
    if sa is None:
        return {}
    pos_a, box, el = np.asarray(sa["pos"], float), sa["pbox"], sa["names"]
    n = len(pos_a)
    groups = op_groups(_op_full(system, t), n)
    cut = _nn_cutoff(pos_a, box)
    # atom-by-atom comparison with the end states
    disp, tb, match = np.zeros(n), None, False
    for s in tbs:
        if len(s["pos"]) != n or list(s["names"]) != list(el):
            continue
        d = np.linalg.norm(_mic(np.asarray(s["pos"], float) - pos_a, box), axis=1)
        if _renumbered(pos_a, np.asarray(s["pos"], float), el, d, cut / 1.35, box):
            continue
        if tb is None or d.max() > disp.max():
            tb, disp, match = s, d, True
    sections = [g for g in groups if g["role"] == "section"]
    section = None
    if sections:
        # the element the order parameter follows: the one its label names first (e.g. "d_min of Br", "Br_i flip:
        # dimer angle about Pb-Pb" follows Br), else the largest
        label = str(_op(t).get("label") or "")

        def named_at(g):
            m = re.search(r"(?<![A-Za-z])" + re.escape(el[g["atoms"][0]]) + r"(?![a-z])", label)
            return m.start() if m else None
        named = sorted((g for g in sections if named_at(g) is not None), key=named_at)
        section = (named or sorted(sections, key=lambda g: -len(g["atoms"])))[0]
    small = [g for g in groups if g["role"] in ("op", "mover", "site_a", "site_b", "partners") and len(g["atoms"]) <= 8]
    follow = {el[a] for a in section["atoms"]} if section else set()
    movers: List[int] = [a for g in groups if g["role"] == "mover" for a in g["atoms"]]
    site: List[int] = [a for g in groups if g["role"] in ("site_a",) for a in g["atoms"]]
    for g in small:
        if g["role"] != "op":
            continue
        if follow and all(el[a] in follow for a in g["atoms"]):
            movers += g["atoms"]
        else:
            site += g["atoms"]
    how = "order parameter"
    if not movers and match and disp.max() > 0.25 * cut:
        top = disp.max()
        movers = sorted(np.where(disp >= 0.5 * top)[0].tolist(), key=lambda a: -disp[a])[:8]
        how = "structures"
    if not movers and site and section:
        c = _unwrap(pos_a[site], box).mean(0)
        cand = [a for a in section["atoms"] if a not in site]
        d = np.linalg.norm(_mic(pos_a[cand] - c, box), axis=1)
        movers = [int(cand[int(np.argmin(d))])]
        how = "attempt"
    movers = sorted(set(int(a) for a in movers))
    shell_a = _near(pos_a, movers, box, cut)
    old: List[int] = []
    new: List[int] = []
    bonds: Dict[int, Dict[str, List[int]]] = {}
    shell_b: List[int] = []
    if match and tb is not None and movers:
        pos_b = np.asarray(tb["pos"], float)
        shell_b = _near(pos_b, movers, box, cut)
        # the bonds that change most: lengthen (old) / shorten (new), per moving atom
        for m in movers:
            others = sorted(set(shell_a + shell_b) - set(movers))
            if not others:
                continue
            da = np.linalg.norm(_mic(pos_a[others] - pos_a[m], box), axis=1)
            db = np.linalg.norm(_mic(pos_b[others] - pos_b[m], box), axis=1)
            ch = db - da
            bonds[m] = {"old": [], "new": []}
            if ch.max() > 0.15 * cut:
                bonds[m]["old"] = [others[int(np.argmax(ch))]]
            if ch.min() < -0.15 * cut and others[int(np.argmin(ch))] not in bonds[m]["old"]:
                bonds[m]["new"] = [others[int(np.argmin(ch))]]
            old += bonds[m]["old"]
            new += bonds[m]["new"]
    elif movers:
        # no end structure to compare with: the bonds the moving atoms hold now (nearest neighbours of another
        # element, else of any), which a hop stretches
        for m in movers:
            others = [a for a in shell_a if a not in movers and el[a] != el[m]] or [a for a in shell_a if a not in movers]
            if others:
                d = np.linalg.norm(_mic(pos_a[others] - pos_a[m], box), axis=1)
                bonds[m] = {"old": [others[i] for i in np.argsort(d)[:2]], "new": []}
                old += bonds[m]["old"]
    return {"movers": movers, "site": sorted(set(site)), "shell_a": shell_a, "shell_b": shell_b,
            "old": list(dict.fromkeys(old)), "new": list(dict.fromkeys(new)), "bonds": bonds, "cutoff": cut, "groups": groups,
            "target": tb["id"] if match and tb is not None else None,
            "target_name": tb["name"] if match and tb is not None else None, "match": match, "how": how,
            "section": section["atoms"] if section else [], "disp": disp}


# ---------- suggestions

def _closest(pos, box, a: int, others: Sequence[int]) -> Optional[int]:
    if not len(others):
        return None
    d = np.linalg.norm(_mic(pos[list(others)] - pos[a], box), axis=1)
    return int(list(others)[int(np.argmin(d))])


def suggest(system: Dict[str, Any]) -> Dict[str, Any]:
    """Per arrow: the atom groups worth a CV and ready CV definitions, grouped by mechanism family."""
    from infretis.tools.designer import cvs as cvlib

    structs = _structures(system)
    names = {s["id"]: s.get("name", s["id"]) for s in system.get("states", [])}
    out = []
    for t in system.get("transitions", []):
        sa = structs.get(t.get("from"))
        label = names.get(t.get("from"), t.get("from")) + " → " + " / ".join(names.get(x, x) for x in t.get("targets") or [])
        if sa is None:
            out.append({"id": t["id"], "label": label, "note": "the start state has no structure", "groups": [], "cvs": []})
            continue
        c = centre(system, t, structs)
        pos, box, el = np.asarray(sa["pos"], float), sa["pbox"], sa["names"]
        M, SA, site, old, new = c["movers"], c["shell_a"], c["site"], c["old"], c["new"]
        one = lambda xs: compress([x + 1 for x in xs])   # noqa: E731
        tag = lambda a: f"{el[a]}{a + 1}"                # noqa: E731
        tname = c.get("target_name")
        notes = []
        if not c["match"] and t.get("targets"):
            notes.append("the structures of the start and end states do not match atom by atom (built separately or numbered "
                         "anew), so the reactive centre comes from the order parameter alone")
        if c["how"] == "attempt" and M:
            notes.append(f"{tag(M[0])} is the {el[M[0]]} nearest to the site in the input frame, the one that attempts there; in a path "
                         f"another {el[M[0]]} may attempt: the CVs with fixed atom numbers follow {tag(M[0])}, the 'picked in every frame' "
                         "CV follows whichever attempts")
        groups = [{"label": g["label"], "atoms": one(g["atoms"]), "role": g["role"], "n": len(g["atoms"])} for g in c["groups"]]
        if M:
            groups.append({"label": {"structures": f"atoms that move most from {names.get(t['from'])} to {tname}",
                                     "attempt": "the atom that attempts (nearest to the site in the input frame)"}.get(c["how"], "the moving atoms"),
                           "atoms": one(M), "role": "centre", "n": len(M)})
        if site:
            groups.append({"label": "the site (order parameter)", "atoms": one(site), "role": "site", "n": len(site)})
        if SA:
            groups.append({"label": f"neighbours of the moving atoms in the input frame (within {c['cutoff']:.3g})", "atoms": one(SA), "role": "shell", "n": len(SA)})
        if old:
            groups.append({"label": "bonds that break: partners" + (" (lengthen most towards " + tname + ")" if tname else " held now"), "atoms": one(old), "role": "old", "n": len(old)})
        if new:
            groups.append({"label": f"bonds that form: partners (shorten most towards {tname})", "atoms": one(new), "role": "new", "n": len(new)})
        cvs: List[Dict[str, Any]] = []

        def cv(family: str, name: str, kind: str, why: str, **fields) -> None:
            cvs.append({"family": family, "name": name, "kind": kind, "why": why, **fields})

        segs = [g for g in c["groups"] if g["role"] in ("mover", "partner")]
        oxdna = len(segs) >= 2 and segs[0]["role"] == "mover" and segs[1]["role"] == "partner"
        if oxdna:
            # a block of base pairs: strand-1 side vs strand-2 side
            p1, p2 = segs[0]["atoms"], segs[1]["atoms"]
            a, b = one(p1), one(p2)
            cv("kinematics", "v_r_block", "radial_velocity", "rate at which the two sides of the block separate (> 0) or approach (< 0)", a=a, b=b)
            if tname:
                cv("kinematics", "v_hop_block", "velocity_along", f"velocity of the strand-1 side along its displacement {names.get(t['from'])} → {tname}",
                   a=a, direction={"from": t["from"], "to": c["target"]})
            cv("kinematics", "heat_block", "msq_speed", "mean squared speed of the block's nucleotides: local agitation", a=one(p1 + p2))
            cv("bond hand-over", "d_block", "com_distance", "distance of the centres of the two sides of the block", a=a, b=b)
            cv("bond hand-over", "dmin_block", "min_distance", "closest approach of the two sides (the last pair that holds)", a=a, b=b)
            cv("bond hand-over", "cn_block", "coordination", "smooth count of the pairs still in contact", a=a, b=b, r0=round(c["cutoff"] * 1.2, 3))
            cv("bond hand-over", "d_end_pair_lo", "distance", f"terminal pair {p1[0] + 1}-{p2[-1] + 1}: fraying starts at the ends", atoms=f"{p1[0] + 1} {p2[-1] + 1}")
            cv("bond hand-over", "d_end_pair_hi", "distance", f"terminal pair {p1[-1] + 1}-{p2[0] + 1} at the other end", atoms=f"{p1[-1] + 1} {p2[0] + 1}")
            mid = len(p1) // 2
            cv("bond hand-over", "d_mid_pair", "distance", "the pair in the middle of the block (breaks last when it frays from the ends)", atoms=f"{p1[mid] + 1} {p2[-1 - mid] + 1}")
            cv("environment", "rg_block", "rgyr", "compactness of the block", a=one(p1 + p2))
            if tname:
                cv("environment", "rmsd_block_to_" + re.sub(r"[^A-Za-z0-9]+", "", tname), "rmsd", f"how close the block already is to its arrangement in {tname}",
                   a=one(p1 + p2), state=tname)
        elif not M:
            notes.append("no reactive centre found (the order parameter names no atoms and no end state matches atom by atom): "
                         "click the atoms in the structure on the right to fill the fields")
        else:
            m1 = len(M) == 1
            mtxt = one(M)
            mname = tag(M[0]) if m1 else "movers"
            # kinematics
            if c.get("target"):
                cv("kinematics", f"v_hop_{mname}", "velocity_along", f"velocity of {mtxt if m1 else 'the centre of ' + mtxt} along its displacement "
                   f"{names.get(t['from'])} → {tname}: momentum in the direction of the reaction", a=mtxt, direction={"from": t["from"], "to": c["target"]})
            if site:
                cv("kinematics", f"v_r_site_{mname}", "radial_velocity", "velocity of the moving atoms away from the site (< 0: towards it)", a=one(site), b=mtxt)
                if c["section"] and len(site) <= 8:
                    e = el[M[0]]
                    cv("kinematics", f"v_r_attempt_{e}", "nearest_radial_velocity", f"velocity away from the site of the {e} nearest to it, picked in "
                       f"every frame: the atom that attempts, whichever channel it takes (v_r of the CsPbBr3 paper)", a=one(site), b=one(c["section"]))
            if new:
                cv("kinematics", f"v_r_new_{mname}", "radial_velocity", "approach velocity of the moving atoms to their new partners (< 0: approaching)", a=mtxt, b=one(new))
                cv("kinematics", f"heading_{mname}", "velocity_cos", "whether the moving atoms head for their new partners (+1) or away (-1)", a=mtxt, b=one(new))
            cv("kinematics", f"speed_{mname}", "speed", "speed of the moving atoms (direction-blind)", a=mtxt)
            if SA:
                cv("kinematics", "heat_local", "msq_speed", "mean squared speed of the moving atoms and their neighbours: local heating", a=one(M + SA))
            # bond hand-over
            for m in M[:2]:
                mo = [o for o in c["bonds"].get(m, {}).get("old", []) if o not in M]
                mn = [o for o in c["bonds"].get(m, {}).get("new", []) if o not in M and o not in mo]
                for o in mo[:2]:
                    cv("bond hand-over", f"d_{tag(m)}_{tag(o)}", "distance", f"the bond {tag(m)}-{tag(o)} that a hop stretches", atoms=f"{m + 1} {o + 1}")
                for o in mn[:1]:
                    cv("bond hand-over", f"d_new_{tag(m)}_{tag(o)}", "distance", f"the bond {tag(m)}-{tag(o)} that forms", atoms=f"{m + 1} {o + 1}")
                if len(mo) >= 2 or (mo and mn):
                    pair = mo[:2] if len(mo) >= 2 else [mo[0], mn[0]]
                    cv("bond hand-over", f"sw_{tag(m)}", "distance_sum", f"bond-switch sum d({tag(m)}-{tag(pair[0])}) + d({tag(m)}-{tag(pair[1])})",
                       a=str(m + 1), b=one(pair))
                    cv("geometry", f"ang_{tag(pair[0])}_{tag(m)}_{tag(pair[1])}", "angle", f"angle {tag(pair[0])}-{tag(m)}-{tag(pair[1])} at the moving atom",
                       atoms=f"{pair[0] + 1} {m + 1} {pair[1] + 1}")
            if site:
                cv("bond hand-over", f"r_site_{mname}", "com_distance", "distance of the moving atoms from the centre of the site", a=one(site), b=mtxt)
            if new:
                cv("bond hand-over", f"dmin_new_{mname}", "min_distance", "closest approach of the moving atoms to their new partners", a=mtxt, b=one(new))
            if SA:
                cv("bond hand-over", f"cn_{mname}", "coordination", "how many neighbours hold the moving atoms (smooth count)", a=mtxt, b=one(SA), r0=round(c["cutoff"], 3))
            # gate: the site atoms, else the two staying neighbours closest to the middle of the way
            if len(site) == 2:
                cv("gate", f"gate_{tag(site[0])}_{tag(site[1])}", "distance", "distance of the two site atoms: how wide the gate is", atoms=f"{site[0] + 1} {site[1] + 1}")
            elif c.get("target"):
                stay = [a for a in SA if a in c["shell_b"] and a not in M]
                if len(stay) >= 2:
                    tb = np.asarray(structs[c["target"]]["pos"], float)
                    mid = pos[M].mean(0) + 0.5 * _mic(tb[M].mean(0) - pos[M].mean(0), box)
                    g2 = [stay[i] for i in np.argsort(np.linalg.norm(_mic(pos[stay] - mid, box), axis=1))[:2]]
                    cv("gate", f"gate_{tag(g2[0])}_{tag(g2[1])}", "distance", "distance of the two atoms that stay and flank the way of the moving atoms",
                       atoms=f"{g2[0] + 1} {g2[1] + 1}")
            # environment
            if len(M) + len(SA) >= 3:
                cv("environment", "rg_centre", "rgyr", "compactness of the moving atoms and their neighbours", a=one(M + SA))
            if c.get("target") and len(M) + len(SA) >= 3:
                cv("environment", "rmsd_to_" + re.sub(r"[^A-Za-z0-9]+", "", tname), "rmsd", f"how close the reactive centre already is to its arrangement in {tname}",
                   a=one(M + SA), state=tname)
        seen, have = set(), {str(x.get("name")) for x in system.get("cvs") or []}
        for x in cvs:
            base, k = re.sub(r"[^A-Za-z0-9_.+-]+", "_", x["name"]), 2
            name = base
            while name in seen:
                name, k = f"{base}_{k}", k + 1
            seen.add(name)
            x["name"], x["in_library"] = name, name in have
            x["velocity"] = bool((cvlib.KINDS.get(x["kind"]) or {}).get("velocity"))
        out.append({"id": t["id"], "label": label, "op_label": _op(t).get("label", ""), "groups": groups, "cvs": cvs, "notes": notes,
                    "cutoff": c.get("cutoff"), "target": tname, "has_velocities": sa.get("vel") is not None})
    return {"transitions": out}


# ---------- preview: structure + the CV drawn into it

def _bonds(system: Dict[str, Any], s: Dict[str, Any]) -> List[Tuple[int, int]]:
    """Lines between atoms for the drawing: consecutive beads of a strand (oxDNA), else neighbours closer than
    1.15 x the sum of covalent radii (ASE), or 1.15 x the nearest-neighbour distance for unknown labels."""
    pos, n = np.asarray(s["pos"], float), len(s["pos"])
    eng = system.get("engine") or {}
    if str((eng.get("settings") or {}).get("atom_style", "")).startswith("oxdna"):
        d = np.linalg.norm(pos[1:] - pos[:-1], axis=1)
        lim = 2.5 * float(np.median(d)) if len(d) else 0
        return [(i, i + 1) for i in range(n - 1) if d[i] < lim]
    if n > 6000:
        return []
    from infretis.tools.designer.ops import _radius   # pylint: disable=import-outside-toplevel

    rad = np.array([_radius(x) for x in s["names"]])
    known = np.array([x != 1.2 for x in rad])
    nnc = _nn_cutoff(pos, None) / 1.35 * 1.15
    out = []
    for i in range(n - 1):
        d = np.linalg.norm(pos[i + 1:] - pos[i], axis=1)   # no minimum image: no lines across the box
        lim = np.where(known[i] & known[i + 1:], 1.15 * (rad[i] + rad[i + 1:]), nnc)
        out.extend((i, i + 1 + int(j)) for j in np.where(d < lim)[0])
    return out[:20000]


def preview(system: Dict[str, Any], raw: Dict[str, Any], state: Optional[str] = None) -> Dict[str, Any]:
    """The structure of a state and one CV drawn into it: its value in every state, highlighted atoms, lines,
    centres, spheres and velocity arrows (positions in the engine's units)."""
    from infretis.tools.designer import cvs as cvlib

    structs = _structures(system)
    if not structs:
        raise ValueError("no state has a structure")
    sid = next((k for k, s in structs.items() if state in (k, s["name"])), None) or next(iter(structs))
    s = structs[sid]
    pos, box = np.asarray(s["pos"], float), s["pbox"]
    vel = np.asarray(s["vel"], float) if s.get("vel") is not None else None
    n = len(pos)
    frame_note, md = "", None
    if raw and (cvlib.KINDS.get(raw.get("kind")) or {}).get("velocity") and (vel is None or not np.any(vel)):
        st = next((x for x in system.get("states", []) if x.get("id") == sid), {})
        md = _md_frame(system, st, n)
        if md is not None:
            pos, vel = md["pos"], md["vel"]
            s = dict(s, pos=pos, vel=vel)
            frame_note = (f"positions and velocities: last frame of the state's MD (step {md['step']}, {md['file']}); "
                          "the input frame has no velocities")
    res: Dict[str, Any] = {"state": s["name"], "states": [x["name"] for x in structs.values()], "names": s["names"],
                           "pos": np.round(pos, 4).tolist(), "box": s.get("box"), "periodic": cvlib.periodic(system),
                           "bonds": _bonds(system, s), "has_velocities": vel is not None and bool(np.any(vel != 0)),
                           "velocity_note": "" if vel is not None and np.any(vel != 0) else
                           ("the velocities of this structure are all zero (a relaxed frame); the state's MD gives them once it has run" if vel is not None else "this structure has no velocities; the state's MD gives them once it has run"),
                           "frame_note": frame_note, "groups": {}, "lines": [], "points": [],
                           "spheres": [], "arrows": [], "values": [], "error": None, "nn": _nn_cutoff(pos, box) / 1.35}
    if not raw or not raw.get("kind"):
        return res
    if raw.get("kind") == "op":
        # the order parameter's view of an arrow: its atoms, the reactive centre and the bonds that change
        t = next((x for x in system.get("transitions", []) if x.get("id") == raw.get("transition")), None)
        if t is None:
            res["error"] = "no such arrow"
            return res
        c = centre(system, t, structs)
        ok = lambda xs: [int(i) for i in xs if 0 <= int(i) < n]   # noqa: E731
        res["groups"] = {"atoms": ok(c.get("movers", [])), "b": ok(c.get("site", [])),
                         "highlight": ok(c.get("old", []) + c.get("new", []))}
        small = [g for g in c.get("groups", []) if g["role"] not in ("section", "environment") and len(g["atoms"]) <= 64]
        if not res["groups"]["atoms"] and small:
            res["groups"]["atoms"] = ok(small[0]["atoms"])
        res["op_label"] = _op(t).get("label", "")
        res["op_groups"] = [{"label": g["label"], "atoms": compress([i + 1 for i in g["atoms"]])}
                            for g in (c.get("groups") or op_groups(_op_full(system, t), n))]
        if res["groups"]["atoms"] and res["groups"]["b"]:
            m, site = res["groups"]["atoms"], res["groups"]["b"]
            cs_ = _unwrap(pos[site], box).mean(0)
            for i in m[:4]:
                res["lines"].append({"from": cs_.tolist(), "to": (cs_ + _mic(pos[i] - cs_, box)).tolist(), "label": "", "style": "axis"})
            res["points"].append({"at": cs_.tolist(), "label": "site", "kind": "centre"})
        return res
    one = dict(raw, name=str(raw.get("name") or "preview"), off=False)
    one.pop("off", None)
    try:
        chk = cvlib.check(dict(system, cvs=[one]))
        res["values"] = [{"state": r["name"], "value": r["values"][0]} for r in chk["states"]]
        cv = cvlib.normalize(dict(system, cvs=[one]))[0]
        if res["values"] and all(isinstance(v["value"], str) for v in res["values"]) and not (cvlib.KINDS.get(cv["kind"]) or {}).get("velocity"):
            res["error"] = res["values"][0]["value"]
    except (ValueError, KeyError, IndexError) as exc:
        res["error"] = str(exc)
        return res
    kind = cv["kind"]
    idx = lambda xs: [int(a) - 1 for a in xs if 0 < int(a) <= n]   # noqa: E731
    P = lambda i: pos[i].tolist()                                   # noqa: E731

    def towards(i: int, j: int) -> List[float]:
        return (pos[i] + _mic(pos[j] - pos[i], box)).tolist()

    def centre_of(g: List[int]) -> np.ndarray:
        return _unwrap(pos[g], box).mean(0)

    def line(a, b, label="", style="cv"):
        res["lines"].append({"from": list(map(float, a)), "to": list(map(float, b)), "label": label, "style": style})

    val = next((v["value"] for v in res["values"] if v["state"] == s["name"]), None)
    if md is not None:   # the value on the MD frame shown, not on the input frame
        try:
            mod = cvlib._module()   # noqa: SLF001
            val = float(mod.make_cv(dict(cv))(pos, mod._box(md["box"], cvlib.periodic(system)), vel))   # noqa: SLF001
        except Exception:  # pylint: disable=broad-except
            pass
    vtxt = f"{val:.3g}" if isinstance(val, (int, float)) else ""
    if cv.get("atoms"):
        at = idx(cv["atoms"])
        res["groups"]["atoms"] = at
        if kind == "distance" and len(at) == 2:
            line(P(at[0]), towards(at[0], at[1]), vtxt)
        elif kind == "angle" and len(at) == 3:
            line(P(at[1]), towards(at[1], at[0]))
            line(P(at[1]), towards(at[1], at[2]))
            res["points"].append({"at": P(at[1]), "label": vtxt + "°", "kind": "angle",
                                  "arms": [towards(at[1], at[0]), towards(at[1], at[2])]})
        elif kind == "dihedral" and len(at) == 4:
            p0 = pos[at[0]]
            p1 = p0 + _mic(pos[at[1]] - p0, box)
            p2 = p1 + _mic(pos[at[2]] - p1, box)
            p3 = p2 + _mic(pos[at[3]] - p2, box)
            line(p0, p1)
            line(p1, p2, vtxt + "°", "axis")
            line(p2, p3)
    for g in ("a", "b"):
        if cv.get(g):
            res["groups"][g] = idx(cv[g])
    a, b = res["groups"].get("a"), res["groups"].get("b")
    if kind in ("com_distance", "radial_velocity", "velocity_cos") and a and b:
        ca = centre_of(a)
        cb = ca + _mic(centre_of(b) - ca, box)
        res["points"] += [{"at": ca.tolist(), "label": "centre a", "kind": "centre"}, {"at": cb.tolist(), "label": "centre b", "kind": "centre"}]
        line(ca, cb, vtxt if kind == "com_distance" else "", "cv" if kind == "com_distance" else "axis")
        if kind != "com_distance" and np.linalg.norm(cb - ca) > 0:
            u = (cb - ca) / np.linalg.norm(cb - ca)
            res["arrows"].append({"from": ca.tolist(), "vec": (u * 1.6 * _nn_cutoff(pos, box) / 1.35).tolist(), "style": "dir",
                                  "label": "radial direction" if kind == "radial_velocity" else "axis"})
    if kind == "min_distance" and a and b:
        d = np.linalg.norm(_mic(pos[b][None, :, :] - pos[a][:, None, :], box), axis=2)
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        line(P(a[i]), towards(a[i], b[j]), vtxt)
    if kind == "coordination" and a and b:
        r0, nn, mm = float(cv["r0"]), int(cv.get("n", 6)), int(cv.get("m", 12))
        for i in a[:50]:
            d = np.linalg.norm(_mic(pos[b] - pos[i], box), axis=1)
            for j, r in zip(b, d):
                if j != i and r < 1.5 * r0:
                    x = r / r0
                    w = nn / mm if abs(x - 1) < 1e-9 else (1 - x ** nn) / (1 - x ** mm)
                    res["lines"].append({"from": P(i), "to": towards(i, j), "label": "", "style": "contact", "weight": float(w)})
        if len(a) <= 3:
            res["spheres"] += [{"at": P(i), "r": r0} for i in a]
    if kind in ("rgyr",) and a:
        ca = centre_of(a)
        res["points"].append({"at": ca.tolist(), "label": "centre", "kind": "centre"})
        if isinstance(val, (int, float)):
            res["spheres"].append({"at": ca.tolist(), "r": float(val)})
    if kind == "rmsd" and a:
        ref = np.asarray(cv["ref"], float)
        x = _unwrap(pos[a], box)
        xc, rc = x - x.mean(0), ref - ref.mean(0)
        u, _s, vt = np.linalg.svd(rc.T @ xc)
        dsign = np.sign(np.linalg.det(u @ vt))
        rot = u @ np.diag([1.0, 1.0, dsign]) @ vt
        fit = rc @ rot + x.mean(0)
        res["points"] += [{"at": p.tolist(), "label": "", "kind": "ghost"} for p in fit]
        for i, p in zip(a, fit):
            line(P(i), p, "", "displacement")
    if kind == "nearest_radial_velocity" and a and b:
        ca = centre_of(a)
        d = _mic(pos[b] - ca, box)
        k = int(np.argmin(np.linalg.norm(d, axis=1)))
        res["points"].append({"at": ca.tolist(), "label": "site", "kind": "centre"})
        res["groups"]["picked"] = [b[k]]
        line(ca, ca + d[k], "", "axis")
        if np.linalg.norm(d[k]) > 0:
            res["arrows"].append({"from": P(b[k]), "vec": (d[k] / np.linalg.norm(d[k]) * 1.2 * _nn_cutoff(pos, box) / 1.35).tolist(),
                                  "style": "dir", "label": "radial direction"})
    if kind == "velocity_along" and a:
        ca = centre_of(a)
        dvec = np.asarray(cv["direction"], float)
        res["points"].append({"at": ca.tolist(), "label": "centre", "kind": "centre"})
        res["arrows"].append({"from": ca.tolist(), "vec": (dvec / (np.linalg.norm(dvec) or 1) * 2 * _nn_cutoff(pos, box) / 1.35).tolist(),
                              "style": "dir", "label": "direction"})
    # velocity arrows of the atoms a velocity CV reads
    if (cvlib.KINDS.get(kind) or {}).get("velocity") and vel is not None and np.any(vel):
        atoms = res["groups"].get("picked") or a or []
        for i in atoms[:200]:
            res["arrows"].append({"from": P(i), "vec": vel[i].tolist()})
        if kind in ("speed", "velocity_along", "velocity_cos", "radial_velocity") and a:
            res["arrows"].append({"from": centre_of(a).tolist(), "vec": vel[a].mean(0).tolist(), "style": "mean"})
    res["value"] = val
    return res
