"""Minimal xyz reading and writing for InfRETISsimo."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np


def parse_xyz(text: str) -> Dict[str, Any]:
    """Parse the first frame of an xyz file.

    Returns names, positions (n, 3), velocities (n, 3) when the file has
    six or more columns, and the box (3 lengths) if the comment line
    carries an extended-xyz ``Lattice`` or an infretis ``Box:`` entry.
    """
    lines = text.strip().splitlines()
    if len(lines) < 3:
        raise ValueError("xyz file too short")
    natoms = int(lines[0].split()[0])
    comment = lines[1]
    names: List[str] = []
    pos = []
    vel = []
    for line in lines[2 : 2 + natoms]:
        tok = line.split()
        if len(tok) < 4:
            raise ValueError(f"bad xyz line: {line!r}")
        names.append(tok[0])
        pos.append([float(x) for x in tok[1:4]])
        if len(tok) >= 7:
            vel.append([float(x) for x in tok[4:7]])
    if len(pos) != natoms:
        raise ValueError(f"xyz: expected {natoms} atoms, found {len(pos)}")
    box: Optional[List[float]] = None
    match = re.search(r'Lattice="([^"]+)"', comment)
    if match:
        lat = np.array([float(x) for x in match.group(1).split()]).reshape(3, 3)
        box = [float(np.linalg.norm(v)) for v in lat]
    else:
        match = re.search(r"Box:\s*([-\d.eE+ ]+)", comment)
        if match:
            vals = [float(x) for x in match.group(1).split()]
            if len(vals) >= 3:
                box = vals[:3]
    return {
        "names": names,
        "pos": np.array(pos, dtype=float),
        "vel": np.array(vel, dtype=float) if len(vel) == natoms else None,
        "box": box,
        "comment": comment,
    }


def write_xyz(
    names: List[str],
    pos: np.ndarray,
    box: Optional[List[float]] = None,
    vel: Optional[np.ndarray] = None,
    comment: str = "",
) -> str:
    """Write one xyz frame (infretis style: ``# Box: ...`` comment)."""
    header = "#"
    if box is not None:
        header += " Box: " + " ".join(f"{b:9.4f}" for b in box)
    if comment:
        header += " " + comment
    out = [str(len(names)), header]
    for i, name in enumerate(names):
        line = f"{name:5s} " + " ".join(f"{x:15.9f}" for x in pos[i])
        if vel is not None:
            line += " " + " ".join(f"{v:15.9f}" for v in vel[i])
        out.append(line)
    return "\n".join(out) + "\n"
