"""LAMMPS data files and dump frames for the designer.

A state of a LAMMPS system can be given as an xyz file, as one frame of
a dump (``ITEM: ATOMS id type x y z ...``) or as a data file.  The
oxDNA mode of the LAMMPS engine needs the orientation (quaternion) and
the angular momentum of every nucleotide, which only a dump frame with
the extra columns or a data file with an ``Ellipsoids`` section carry.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np

from infretis.tools.designer.xyz import write_xyz

OXDNA_NAMES = {1: "A", 2: "C", 3: "G", 4: "T"}
OXDNA_EXTRA = ["c_quat[1]", "c_quat[2]", "c_quat[3]", "c_quat[4]", "angmomx", "angmomy", "angmomz"]


def looks_like_data(text: str) -> bool:
    return bool(re.search(r"xlo\s+xhi", text)) and "Atoms" in text and "ITEM: ATOMS" not in text


def looks_like_dump(text: str) -> bool:
    return "ITEM: ATOMS" in text


def _sections(lines: List[str]) -> Dict[str, List[str]]:
    names = ("Masses", "Atoms", "Velocities", "Ellipsoids", "Bonds", "Angles", "Dihedrals", "Impropers")
    out: Dict[str, List[str]] = {}
    i = 0
    while i < len(lines):
        spl = lines[i].split()
        if spl and spl[0] in names:
            name = spl[0]
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            body = []
            while j < len(lines) and lines[j].strip():
                body.append(lines[j])
                j += 1
            out[name] = body
            i = j
        else:
            i += 1
    return out


def parse_data(text: str, atom_style: str = "full") -> Dict[str, Any]:
    """Read a LAMMPS data file.

    Returns ids (sorted), types, pos, vel, mol, quat (None without
    Ellipsoids), angmom, bonds (pairs of ids), box ([lo, hi] x 3),
    masses {type: mass}.
    """
    lines = text.splitlines()
    box = []
    for axis in "xyz":
        m = re.search(rf"([-\d.eE+]+)\s+([-\d.eE+]+)\s+{axis}lo\s+{axis}hi", text)
        if not m:
            raise ValueError(f"data file: no {axis}lo {axis}hi line")
        box.append([float(m.group(1)), float(m.group(2))])
    sec = _sections(lines)
    if "Atoms" not in sec:
        raise ValueError("data file: no Atoms section")
    style = atom_style.lower()
    header = lines[[k for k, ln in enumerate(lines) if ln.split() and ln.split()[0] == "Atoms"][0]]
    if "#" in header:
        style = header.split("#", 1)[1].strip().split()[0].lower() or style
    # column of the type and of x: atom_style full/molecular: id mol type x y z;
    # atomic: id type x y z; charge: id type q x y z; hybrid (oxdna): id type x y z ...
    if style in ("full", "molecular"):
        c_type, c_x, c_mol = 2, 3, 1
    elif style == "charge":
        c_type, c_x, c_mol = 1, 3, None
    elif style in ("atomic", "oxdna", "hybrid", "ellipsoid", "bond"):
        c_type, c_x, c_mol = 1, 2, None
    else:
        c_type, c_x, c_mol = 1, 2, None
    rows = []
    for ln in sec["Atoms"]:
        f = ln.split("#")[0].split()
        rows.append((int(f[0]), int(f[c_type]), [float(v) for v in f[c_x:c_x + 3]], int(f[c_mol]) if c_mol is not None else 1))
    rows.sort()
    ids = [r[0] for r in rows]
    index = {i: k for k, i in enumerate(ids)}
    n = len(ids)
    types = np.array([r[1] for r in rows], dtype=int)
    pos = np.array([r[2] for r in rows], dtype=float)
    mol = np.array([r[3] for r in rows], dtype=int)
    vel = np.zeros((n, 3))
    angmom = np.zeros((n, 3))
    for ln in sec.get("Velocities", []):
        f = ln.split("#")[0].split()
        k = index[int(f[0])]
        vel[k] = [float(v) for v in f[1:4]]
        if len(f) >= 7:
            angmom[k] = [float(v) for v in f[4:7]]
    quat = None
    if "Ellipsoids" in sec:
        quat = np.zeros((n, 4))
        quat[:, 0] = 1.0
        for ln in sec["Ellipsoids"]:
            f = ln.split("#")[0].split()
            quat[index[int(f[0])]] = [float(v) for v in f[4:8]]
    bonds = []
    for ln in sec.get("Bonds", []):
        f = ln.split("#")[0].split()
        bonds.append((int(f[2]), int(f[3])))
    masses = {}
    for ln in sec.get("Masses", []):
        f = ln.split("#")[0].split()
        masses[int(f[0])] = float(f[1])
    return {"ids": ids, "types": types, "pos": pos, "vel": vel, "mol": mol, "quat": quat, "angmom": angmom,
            "bonds": bonds, "box": box, "masses": masses, "style": style}


def parse_dump_frame(text: str, frame: int = 0) -> Dict[str, Any]:
    """Read one frame of a dump: ids (sorted), types, pos, vel, box, quat, angmom, columns."""
    lines = text.splitlines()
    starts = [k for k, ln in enumerate(lines) if ln.startswith("ITEM: TIMESTEP")]
    if not starts:
        raise ValueError("not a LAMMPS dump")
    s = starts[frame]
    n = int(lines[s + 3])
    box = []
    for k in range(3):
        lo, hi = lines[s + 5 + k].split()[:2]
        box.append([float(lo), float(hi)])
    cols = lines[s + 8].split()[2:]
    data = np.array([ln.split() for ln in lines[s + 9:s + 9 + n]], dtype=float)
    col = {c: k for k, c in enumerate(cols)}
    order = np.argsort(data[:, col["id"]])
    data = data[order]
    def take(names, default=0.0):
        if all(c in col for c in names):
            return data[:, [col[c] for c in names]]
        return None
    pos = take(["x", "y", "z"])
    if pos is None:
        pos = take(["xu", "yu", "zu"])
    if pos is None:
        raise ValueError("dump frame without x y z columns")
    vel = take(["vx", "vy", "vz"])
    quat = take(OXDNA_EXTRA[:4])
    angmom = take(OXDNA_EXTRA[4:])
    return {"ids": data[:, col["id"]].astype(int).tolist(), "types": data[:, col["type"]].astype(int), "pos": pos,
            "vel": vel if vel is not None else np.zeros_like(pos), "quat": quat,
            "angmom": angmom if angmom is not None else np.zeros_like(pos), "box": box, "columns": cols}


def parse_lammps_state(text: str, atom_style: str = "full") -> Dict[str, Any]:
    """Data file or dump frame -> the common structure dict."""
    if looks_like_dump(text):
        return parse_dump_frame(text)
    if looks_like_data(text):
        return parse_data(text, atom_style)
    raise ValueError("neither a LAMMPS dump frame nor a data file")


def type_names(types: np.ndarray, atom_style: str, type_map: Optional[Dict[str, int]] = None) -> List[str]:
    """Element-like names of atom types for the xyz representation."""
    inv = {v: k for k, v in (type_map or {}).items()}
    out = []
    for t in types:
        t = int(t)
        if t in inv:
            out.append(inv[t])
        elif atom_style.lower() == "oxdna" and t in OXDNA_NAMES:
            out.append(OXDNA_NAMES[t])
        else:
            out.append(f"X{t}")
    return out


def dump_frame_text(types: np.ndarray, pos: np.ndarray, vel: np.ndarray, box: List[List[float]],
                    quat: Optional[np.ndarray] = None, angmom: Optional[np.ndarray] = None,
                    periodic: str = "pp pp pp") -> str:
    """One dump frame in the layout the infretis LAMMPS engine reads (id first and last)."""
    n = len(types)
    cols = "id type x y z vx vy vz"
    if quat is not None:
        cols += " " + " ".join(OXDNA_EXTRA)
        if angmom is None:
            angmom = np.zeros((n, 3))
    lines = ["ITEM: TIMESTEP", "0", "ITEM: NUMBER OF ATOMS", str(n), f"ITEM: BOX BOUNDS {periodic}"]
    for lo, hi in box:
        lines.append(f"{lo:.10g} {hi:.10g}")
    lines.append("ITEM: ATOMS " + cols + " id")
    for i in range(n):
        vals = [str(i + 1), str(int(types[i]))] + [f"{v:.10g}" for v in pos[i]] + [f"{v:.10g}" for v in vel[i]]
        if quat is not None:
            vals += [f"{v:.10g}" for v in quat[i]] + [f"{v:.10g}" for v in angmom[i]]
        vals.append(str(i + 1))
        lines.append(" ".join(vals))
    return "\n".join(lines) + "\n"


def state_from_lammps(text: str, atom_style: str = "full", type_map: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """What the page needs for a state uploaded as a LAMMPS file: xyz text, natoms, box."""
    st = parse_lammps_state(text, atom_style)
    names = type_names(st["types"], atom_style, type_map)
    box = [hi - lo for lo, hi in st["box"]]
    return {"xyz": write_xyz(names, st["pos"], box), "natoms": len(names), "box": box,
            "has_orientations": st.get("quat") is not None, "kind": "dump" if looks_like_dump(text) else "data"}
