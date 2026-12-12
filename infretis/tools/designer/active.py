"""The current active paths of a RETIS run: lambda(t) per ensemble and exports for viewers.

``active_paths`` only reads (restart.toml, the path store); ``export_path`` writes into
``<run>/exports/``:

* ``path_<pn>.extxyz``: extended XYZ for ``ase gui`` (one atom per nucleotide or particle,
  lambda of every frame in its info line, strand as tag);
* ``path_<pn>.dat`` + ``path_<pn>.top`` (LAMMPS oxDNA runs): oxDNA trajectory and topology
  for oxView or oxDNA's own tools.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tomli

ELEMENT_OF_STRAND = ["C", "N", "O", "S", "P", "F", "B", "Cl"]
BASE_OF_TYPE = {1: "A", 2: "C", 3: "G", 4: "T"}
MAX_POINTS = 600


def _toml(tdir: str) -> Dict[str, Any]:
    for name in ("restart.toml", "infretis.toml"):
        f = os.path.join(tdir, name)
        if os.path.isfile(f):
            with open(f, "rb") as fh:
                cfg = tomli.load(fh)
            if "current" in cfg:
                cfg["_from"] = name
                return cfg
    raise ValueError("no restart.toml or infretis.toml with [current] in the run yet")


def ens_name(i: int) -> str:
    return "[0-]" if i == 0 else ("[0+]" if i == 1 else f"[{i - 1}+]")


class _Paths:
    """Order parameters and frames of paths, from the packed store or the folder per path."""

    def __init__(self, tdir: str, cfg: Dict[str, Any]):
        self.load = os.path.join(tdir, cfg["simulation"].get("load_dir", "load"))
        self.store = None
        try:
            from infretis.classes.packedstore import PackedStore

            if PackedStore.is_packed(self.load):
                self.store = PackedStore(self.load, readonly=True)
        except ImportError:
            pass
        self._legacy_cache: Dict[str, List[str]] = {}

    @property
    def storage(self) -> str:
        return "packed" if self.store is not None else "folders"

    def order(self, pn: int) -> np.ndarray:
        if self.store is not None:
            return np.atleast_2d(self.store.order_array(pn))
        return np.atleast_2d(np.loadtxt(os.path.join(self.load, str(pn), "order.txt"), comments="#"))

    def frames(self, pn: int) -> List[Tuple[str, int, bool]]:
        if self.store is not None:
            if pn in self.store.released:
                raise ValueError(f"the frames of path {pn} were released")
            return self.store.frames(pn)
        out = []
        acc = os.path.join(self.load, str(pn), "accepted")
        with open(os.path.join(self.load, str(pn), "traj.txt"), encoding="utf-8") as fh:
            for ln in fh:
                tok = ln.split()
                if not tok or tok[0].startswith("#"):
                    continue
                out.append((os.path.join(acc, tok[1]), int(tok[2]), int(tok[3]) == -1))
        return out

    def frame_text(self, fname: str, idx: int) -> str:
        if self.store is not None:
            return self.store.frame_text(fname, idx)
        if fname not in self._legacy_cache:
            with open(fname, encoding="utf-8") as fh:
                text = fh.read()
            parts = text.split("ITEM: TIMESTEP")
            self._legacy_cache[fname] = ["ITEM: TIMESTEP" + p for p in parts[1:]]
        return self._legacy_cache[fname][idx]


def _thin(t: np.ndarray, lam: np.ndarray, most: int = MAX_POINTS) -> Tuple[List[float], List[float]]:
    n = len(lam)
    if n <= most:
        keep = np.arange(n)
    else:
        keep = np.unique(np.concatenate([np.linspace(0, n - 1, most).round().astype(int),
                                         [int(np.argmax(lam)), int(np.argmin(lam))]]))
    return [float(x) for x in t[keep]], [round(float(x), 6) for x in lam[keep]]


def active_paths(tdir: str) -> Dict[str, Any]:
    """lambda(t) of the active path of every ensemble (thinned to a few hundred points each)."""
    cfg = _toml(tdir)
    cur = cfg["current"]
    intf = [float(x) for x in cfg["simulation"]["interfaces"]]
    locked = {}
    for ens, pns in cur.get("locked", []) or []:
        for e, p in zip(ens, pns):
            locked[int(e)] = int(p)
    paths = _Paths(tdir, cfg)
    sub = (cfg.get("engine") or {}).get("subcycles")
    rows = []
    for i, pn in enumerate(cur.get("active", [])):
        pn = int(pn)
        row: Dict[str, Any] = {"ens": i, "name": ens_name(i), "pn": pn, "locked": i in locked,
                               "interface": intf[max(i - 1, 0)] if intf else None}
        try:
            arr = paths.order(pn)
            lam = arr[:, 1]
            t, l = _thin(arr[:, 0], lam)
            row.update(length=int(len(lam)), lmin=float(lam.min()), lmax=float(lam.max()), t=t, l=l,
                       start=float(lam[0]), end=float(lam[-1]))
            if paths.store is not None:
                row["frames"] = pn not in paths.store.released
        except (OSError, KeyError, ValueError, IndexError) as exc:
            row["error"] = str(exc)
        rows.append(row)
    return {"interfaces": intf, "ensembles": rows, "cstep": cur.get("cstep"), "from": cfg["_from"],
            "storage": paths.storage, "subcycles": sub, "exports": _existing_exports(tdir)}


def _existing_exports(tdir: str) -> List[str]:
    d = os.path.join(tdir, "exports")
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


# ---------------------------------------------------------------- exports


def _topology(tdir: str, cfg: Dict[str, Any], n: int) -> Dict[str, Any]:
    """Types, bonds and strands from the run's LAMMPS data file (empty when there is none)."""
    from infretis.tools.designer.lammpsio import parse_data

    eng = cfg.get("engine") or {}
    data = os.path.join(tdir, eng.get("input_path", "input"), "lammps.data")
    if not os.path.isfile(data):
        return {"bonds": [], "strand": np.ones(n, int)}
    with open(data, encoding="utf-8") as fh:
        topo = parse_data(fh.read(), eng.get("atom_style", "full"))
    if len(topo["ids"]) != n:
        return {"bonds": [], "strand": np.ones(n, int)}
    ids = {a: k for k, a in enumerate(topo["ids"])}
    bonds = [(ids[a], ids[b]) for a, b in topo["bonds"] if a in ids and b in ids]
    # strands = connected components of the bond graph, numbered from 1 in atom order
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in bonds:
        parent[root(a)] = root(b)
    label: Dict[int, int] = {}
    strand = np.array([label.setdefault(root(i), len(label) + 1) for i in range(n)], int)
    return {"bonds": bonds, "strand": strand, "types": np.asarray(topo["types"], int)}


def _unwrap(pos: np.ndarray, box: np.ndarray, periodic: List[bool], bonds: List[Tuple[int, int]],
            strand: np.ndarray) -> np.ndarray:
    """Make every strand whole along its bonds, then put each strand next to the first one."""
    pos = pos.copy()
    L = np.where(periodic, box, 0.0)
    if not bonds or not np.any(L > 0):
        return pos

    def mic(d: np.ndarray) -> np.ndarray:
        out = d.copy()
        for k in range(3):
            if L[k] > 0:
                out[..., k] -= L[k] * np.round(out[..., k] / L[k])
        return out

    nb: Dict[int, List[int]] = {}
    for a, b in bonds:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    seen = np.zeros(len(pos), bool)
    for start in range(len(pos)):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        while stack:
            i = stack.pop()
            for j in nb.get(i, []):
                if not seen[j]:
                    pos[j] = pos[i] + mic(pos[j] - pos[i])
                    seen[j] = True
                    stack.append(j)
    first = strand == strand[0]
    c0 = pos[first].mean(axis=0)
    for s in np.unique(strand):
        sel = strand == s
        c = pos[sel].mean(axis=0)
        pos[sel] += (c0 + mic(c - c0)) - c
    return pos


def _rot(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """a1 and a3 (first and third column of the rotation matrix) of quaternions (w, x, y, z)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    a1 = np.stack([w * w + x * x - y * y - z * z, 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=1)
    a3 = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), w * w - x * x - y * y + z * z], axis=1)
    return a1, a3


def export_path(tdir: str, pn: int, every: int = 1, formats: Optional[List[str]] = None) -> Dict[str, Any]:
    """Write the frames of path ``pn`` to ``<run>/exports/`` (see the module docstring)."""
    from infretis.tools.designer.lammpsio import parse_dump_frame

    cfg = _toml(tdir)
    eng = cfg.get("engine") or {}
    if eng.get("class") != "lammps":
        raise ValueError(f"export is written for the LAMMPS engine, this run uses {eng.get('class')}")
    paths = _Paths(tdir, cfg)
    pn = int(pn)
    frames = paths.frames(pn)
    lam = paths.order(pn)
    if len(frames) != len(lam):
        raise ValueError(f"path {pn}: {len(frames)} frames but {len(lam)} order-parameter rows")
    every = max(1, int(every))
    sel = list(range(0, len(frames), every))
    if sel[-1] != len(frames) - 1:
        sel.append(len(frames) - 1)
    oxdna = eng.get("atom_style") == "oxdna"
    formats = formats or (["extxyz", "oxdna"] if oxdna else ["extxyz"])
    out_dir = os.path.join(tdir, "exports")
    os.makedirs(out_dir, exist_ok=True)
    sub = int(eng.get("subcycles", 1) or 1)

    first = parse_dump_frame(paths.frame_text(*frames[0][:2]))
    n = len(first["ids"])
    topo = _topology(tdir, cfg, n)
    strand = topo["strand"]
    types = topo.get("types", np.asarray(first["types"], int))
    xyz_lines: List[str] = []
    dat_lines: List[str] = []
    for k in sel:
        fname, idx, rev = frames[k]
        fr = parse_dump_frame(paths.frame_text(fname, idx))
        box_lohi = np.array(fr["box"], float)
        box = box_lohi[:, 1] - box_lohi[:, 0]
        periodic = [True, True, not oxdna]  # the oxDNA setups have a wall (ff) in z
        pos = _unwrap(np.asarray(fr["pos"], float), box, periodic, topo["bonds"], strand)
        vel = np.asarray(fr["vel"], float) * (-1 if rev else 1)
        step = int(round(lam[k, 0])) * sub
        if "extxyz" in formats:
            xyz_lines.append(str(n))
            xyz_lines.append(f'Lattice="{box[0]} 0 0 0 {box[1]} 0 0 0 {box[2]}" '
                             f'Properties=species:S:1:pos:R:3:strand:I:1:base:S:1 pbc="T T {"F" if oxdna else "T"}" '
                             f"lambda={lam[k, 1]:.6f} step={step} frame={k} path={pn}")
            for i in range(n):
                el = ELEMENT_OF_STRAND[(strand[i] - 1) % len(ELEMENT_OF_STRAND)]
                xyz_lines.append(f"{el} {pos[i, 0]:.6f} {pos[i, 1]:.6f} {pos[i, 2]:.6f} {strand[i]} "
                                 f"{BASE_OF_TYPE.get(int(types[i]), 'X')}")
        if "oxdna" in formats:
            if fr.get("quat") is None:
                raise ValueError("the frames carry no quaternions (c_quat columns): no oxDNA export")
            a1, a3 = _rot(np.asarray(fr["quat"], float))
            angm = np.asarray(fr["angmom"], float) * (-1 if rev else 1)
            dat_lines.append(f"t = {step}")
            dat_lines.append(f"b = {box[0]} {box[1]} {box[2]}")
            dat_lines.append(f"E = 0 0 0")
            for i in range(n):
                vals = list(pos[i]) + list(a1[i]) + list(a3[i]) + list(vel[i]) + list(angm[i])
                dat_lines.append(" ".join(f"{v:.8g}" for v in vals))
    files = []
    base = os.path.join(out_dir, f"path_{pn}")
    if "extxyz" in formats:
        with open(base + ".extxyz", "w", encoding="utf-8") as fh:
            fh.write("\n".join(xyz_lines) + "\n")
        files.append(base + ".extxyz")
    if "oxdna" in formats:
        with open(base + ".dat", "w", encoding="utf-8") as fh:
            fh.write("\n".join(dat_lines) + "\n")
        # topology, LAMMPS order is 3' -> 5' along a strand: the bond (a, b) makes a the 3' neighbour of b
        n3 = [-1] * n
        n5 = [-1] * n
        for a, b in topo["bonds"]:
            a, b = min(a, b), max(a, b)
            n5[a] = b
            n3[b] = a
        with open(base + ".top", "w", encoding="utf-8") as fh:
            fh.write(f"{n} {len(set(strand.tolist()))}\n")
            for i in range(n):
                fh.write(f"{strand[i]} {BASE_OF_TYPE.get(int(types[i]), 'A')} {n3[i]} {n5[i]}\n")
        files += [base + ".dat", base + ".top"]
    lam_sel = lam[sel, 1]
    return {"files": files, "frames": len(sel), "of": len(frames), "every": every,
            "lmin": float(lam_sel.min()), "lmax": float(lam_sel.max()), "pn": pn}
