"""Order parameters for oxDNA complexes (LAMMPS engine, ``atom_style = "oxdna"``).

The order parameters live in the bundled ``resources/op_oxdna.py``
(BlockOpening, AnyBlockBinding, EitherBlockOpening): the opening of a
base-paired block, measured by the H-bond site distances of its pairs,
plus a separation term.  This module finds the paired blocks of the
uploaded states and proposes the order parameter of a transition:

* one target state: the block whose pairing differs between A and B
  (``BlockOpening``, sign +1 when it opens, -1 when it closes);
* two target states: ``AnyBlockBinding`` (either block binds, from the
  free strand) or ``EitherBlockOpening`` (either block opens, from the
  fully bound complex); the n_open columns of order.txt tell which end
  state a path reached.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from infretis.tools.designer.lammpsio import parse_data, parse_lammps_state

RESOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "op_oxdna.py")
COMPLEMENT = {1: 4, 4: 1, 2: 3, 3: 2}  # oxDNA types A C G T = 1 2 3 4
D_HB = 0.4


def module_source() -> str:
    with open(RESOURCE, encoding="utf-8") as fh:
        return fh.read()


def _module():
    spec = importlib.util.spec_from_file_location("op_oxdna_designer", RESOURCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def structure(state: Dict[str, Any], engine: Dict[str, Any]) -> Dict[str, Any]:
    """Positions, quaternions, types, bonds, box and strands of a state.

    The state must carry a native LAMMPS file (dump frame with the quaternion
    columns, or a data file with Ellipsoids); bonds and types come from the
    engine's data file when the state is a dump frame.
    """
    native = (state.get("native") or {}).get("content")
    if not native:
        raise ValueError(f"state '{state.get('name')}': oxDNA needs a dump frame or data file with orientations, not only an xyz")
    st = parse_lammps_state(native, "oxdna")
    if st.get("quat") is None:
        raise ValueError(f"state '{state.get('name')}': the file has no quaternions (c_quat columns or Ellipsoids)")
    data_text = engine.get("files", {}).get("lammps.data")
    if st.get("bonds") is None or not st.get("bonds"):
        if not data_text:
            raise ValueError("oxDNA: upload the LAMMPS data file (topology) under Engine")
        topo = parse_data(data_text, "oxdna")
        if len(topo["ids"]) != len(st["ids"]):
            raise ValueError(f"state '{state.get('name')}' has {len(st['ids'])} nucleotides but the LAMMPS data file under Engine has "
                             f"{len(topo['ids'])}: upload the data file of this construct (drop it on the engine file line)")
        st["bonds"] = topo["bonds"]
        st["types"] = topo["types"]
    box = [hi - lo for lo, hi in st["box"]]
    return {"pos": np.asarray(st["pos"], float), "quat": np.asarray(st["quat"], float), "types": np.asarray(st["types"], int),
            "bonds": list(st["bonds"]), "box": box, "strands": strands_from_bonds(len(st["ids"]), st["bonds"])}


def strands_from_bonds(n: int, bonds: Sequence[Tuple[int, int]]) -> List[List[int]]:
    """Strands as [first, last] atom-id ranges (1-based) from the bond graph."""
    nb: Dict[int, List[int]] = {i: [] for i in range(1, n + 1)}
    for a, b in bonds:
        nb[a].append(b)
        nb[b].append(a)
    seen, strands = set(), []
    for start in range(1, n + 1):
        if start in seen or len(nb[start]) > 1:
            continue
        chain, cur, prev = [start], start, None
        while True:
            nxt = [x for x in nb[cur] if x != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            chain.append(cur)
        seen.update(chain)
        strands.append(chain)
    for i in range(1, n + 1):  # isolated nucleotides
        if i not in seen:
            strands.append([i])
    out = []
    for s in strands:
        s = sorted(s)
        if s != list(range(s[0], s[0] + len(s))):
            raise ValueError(f"strand {s[0]}..{s[-1]} has non-contiguous atom ids")
        out.append([s[0], s[-1]])
    return sorted(out)


def _a1(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([w * w + x * x - y * y - z * z, 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=1)


def _pbc_xy(d: np.ndarray, box: Sequence[float]) -> np.ndarray:
    d = d.copy()
    for k in range(2):
        if box[k] > 0:
            d[..., k] -= box[k] * np.round(d[..., k] / box[k])
    return d


def site_distance(s: Dict[str, Any], i: int, j: int) -> float:
    """H-bond site distance of atoms i, j (1-based)."""
    sites = s["pos"] + D_HB * _a1(s["quat"])
    return float(np.linalg.norm(_pbc_xy(sites[j - 1] - sites[i - 1], s["box"])))


def paired_blocks(s: Dict[str, Any], r_cut: float = 0.6, min_len: int = 3) -> List[List[Tuple[int, int]]]:
    """Runs of >= min_len complementary pairs between different strands with site distance < r_cut."""
    sites = s["pos"] + D_HB * _a1(s["quat"])
    strand_of = {}
    for k, (a, b) in enumerate(s["strands"]):
        for i in range(a, b + 1):
            strand_of[i] = k
    n = len(s["pos"])
    pairs = set()
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            if strand_of[i] == strand_of[j]:
                continue
            if COMPLEMENT.get(int(s["types"][i - 1])) != int(s["types"][j - 1]):
                continue
            d = np.linalg.norm(_pbc_xy(sites[j - 1] - sites[i - 1], s["box"]))
            if d < r_cut:
                pairs.add((i, j))
    blocks, used = [], set()
    for i, j in sorted(pairs):
        if (i, j) in used:
            continue
        run = [(i, j)]
        while (run[-1][0] + 1, run[-1][1] - 1) in pairs:
            run.append((run[-1][0] + 1, run[-1][1] - 1))
        used.update(run)
        if len(run) >= min_len:
            blocks.append(run)
    # a frayed terminal pair still belongs to the block
    for run in blocks:
        def ok(i, j):
            return (1 <= i < j <= n and strand_of[i] != strand_of[j]
                    and COMPLEMENT.get(int(s["types"][i - 1])) == int(s["types"][j - 1])
                    and not any((i, j) in r for r in blocks))
        while ok(run[0][0] - 1, run[0][1] + 1):
            run.insert(0, (run[0][0] - 1, run[0][1] + 1))
        while ok(run[-1][0] + 1, run[-1][1] - 1):
            run.append((run[-1][0] + 1, run[-1][1] - 1))
    return blocks


def _merge_blocks(blocks_per_state: List[List[List[Tuple[int, int]]]]) -> List[List[Tuple[int, int]]]:
    """Union of the blocks of several states; overlapping runs are merged into the longer one."""
    out: List[List[Tuple[int, int]]] = []
    for blocks in blocks_per_state:
        for blk in blocks:
            merged = False
            for k, o in enumerate(out):
                if set(blk) & set(o):
                    out[k] = sorted(set(blk) | set(o))
                    merged = True
                    break
            if not merged:
                out.append(sorted(blk))
    return out


def n_open(s: Dict[str, Any], block: Sequence[Tuple[int, int]], r_lo=0.6, r_hi=1.4, tail=0.1) -> float:
    vals = []
    for i, j in block:
        r = site_distance(s, i, j)
        f = min(1.0, max(0.0, (r - r_lo) / (r_hi - r_lo))) + tail * max(0.0, r - r_hi)
        vals.append(f)
    return float(sum(vals))


def paired_fraction(s: Dict[str, Any], block: Sequence[Tuple[int, int]]) -> float:
    return 1.0 - n_open(s, block, tail=0.0) / len(block)


def strand_min_distance(s: Dict[str, Any], st1: Sequence[int], st2: Sequence[int]) -> float:
    a = s["pos"][st1[0] - 1:st1[1]]
    b = s["pos"][st2[0] - 1:st2[1]]
    d = _pbc_xy(a[:, None, :] - b[None, :, :], s["box"])
    return float(np.linalg.norm(d, axis=2).min())


def _segments(block: Sequence[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    i = [p[0] for p in block]
    j = [p[1] for p in block]
    return [min(i), max(i)], [min(j), max(j)]


def _label(block: Sequence[Tuple[int, int]]) -> str:
    s1, s2 = _segments(block)
    return f"{s1[0]}-{s1[1]}:{s2[0]}-{s2[1]} ({len(block)} bp)"


def _section(cls: str, block, other, strands, settings: Dict[str, Any], sign: float, separation: str, d_c: float) -> Dict[str, Any]:
    s1, s2 = _segments(block)
    sec = {
        "class": cls, "module": "op_oxdna.py",
        "pairs": [list(p) for p in block], "pairs_other": [list(p) for p in other] if other else [list(p) for p in block],
        "segment1": s1, "segment2": s2,
        # r_lo 0.4: inside the range of H-bond distances of bonded pairs (0.36-0.50 SU), so lambda fluctuates continuously in
        # the bonded state; with 0.6 it sits exactly at 0 in most frames there (stepwise, lambda_A crossings rare)
        "r_lo": float(settings.get("r_lo", 0.4)), "r_hi": 1.4, "tail": 0.1, "d_c": d_c, "scale": 1.0,
        "sign": float(sign), "separation": separation, "strands": [list(x) for x in strands],
        "frozen": [int(x) for x in settings.get("frozen", [])], "guard": True,
        "temperature": float(settings.get("temperature", 0.1)),
    }
    return sec


class _Sys:
    def __init__(self, s):
        self.pos, self.quat, self.box = s["pos"], s["quat"], s["box"]
        self.vel = None


def evaluate(section: Dict[str, Any], s: Dict[str, Any]) -> List[float]:
    """Value of the order parameter (all columns) in a structure, guard off."""
    mod = _module()
    kwargs = {k: v for k, v in section.items() if k not in ("class", "module")}
    kwargs["guard"] = False
    op = getattr(mod, section["class"])(**kwargs)
    return [float(x) for x in op.calculate(_Sys(s))]


def candidates(sa: Dict[str, Any], targets, sb2=None, settings: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Order-parameter candidates for A -> B (one target) or A -> B_1 or ... B_N.

    ``targets`` is one structure or a list of structures (``sb2`` is accepted
    for compatibility and appended).
    """
    settings = settings or {}
    tbs = list(targets) if isinstance(targets, list) else [targets]
    if sb2 is not None:
        tbs.append(sb2)
    states = [sa] + tbs
    blocks = _merge_blocks([paired_blocks(s) for s in states])
    if not blocks:
        raise ValueError("no base-paired block (>= 3 complementary pairs with site distance < 0.6 SU) in any state")
    strands = sa["strands"]
    if len(strands) < 2:
        raise ValueError("oxDNA order parameters need two strands")
    paired = [[paired_fraction(s, blk) for blk in blocks] for s in states]  # [state][block]
    # separation term: the strands part when they are far apart in some state
    two = strands[:2]
    sep_far = max(strand_min_distance(s, two[0], two[1]) for s in states) > 2.0
    separation, d_c = ("strands", 1.5) if sep_far else ("segment", 1.2)
    out: List[Dict[str, Any]] = []

    def finish(cand: Dict[str, Any], tgts) -> Dict[str, Any]:
        va = evaluate(cand["section"], sa)
        vbs = [evaluate(cand["section"], t)[0] for t in tgts]
        cand["lambda_a"], cand["lambda_b"] = va[0], min(vbs)
        cand["lambda_bs"] = vbs
        cand["score"] = cand["lambda_b"] - cand["lambda_a"]
        cand["kind"] = "oxdna"
        cand["module"] = "op_oxdna.py"
        return cand

    if len(tbs) == 1:
        sb = tbs[0]
        for k, blk in enumerate(blocks):
            other = [p for m, b in enumerate(blocks) if m != k for p in b]
            change = paired[1][k] - paired[0][k]
            if abs(change) < 0.3:
                continue
            sign = 1.0 if change < 0 else -1.0  # opens in B: +1, closes in B: -1
            cand = {"label": ("opening" if sign > 0 else "closing") + " of block " + _label(blk),
                    "section": _section("BlockOpening", blk, other, strands, settings, sign, separation, d_c),
                    "end_state_columns": None}
            out.append(finish(cand, [sb]))
        if not out:
            raise ValueError("no block changes its pairing between the two states")
        out.sort(key=lambda c: -c["score"])
        return out

    # several end states: the block that differs between A and each target
    chosen = []
    for ti in range(1, len(states)):
        diff = [m for m in range(len(blocks)) if abs(paired[ti][m] - paired[0][m]) >= 0.3]
        if not diff:
            raise ValueError(f"end state {ti} does not differ from the start state in any block")
        chosen.append(diff[0])
    if len(set(chosen)) < len(chosen):
        raise ValueError("two end states change the same block; every end state needs its own block")
    binding = paired[1][chosen[0]] > paired[0][chosen[0]]
    sign = -1.0 if binding else 1.0
    bl = [blocks[m] for m in chosen]
    label = ("binding" if binding else "opening") + " of any block " + " / ".join(_label(b) for b in bl)
    if len(bl) == 2:
        cls = "AnyBlockBinding" if binding else "EitherBlockOpening"
        section = _section(cls, bl[0], bl[1], strands, settings, sign, separation, d_c)
        cols, rule = [2, 4], ("min" if binding else "max")
    else:
        section = _section("MultiBlockOpening", bl[0], [p for b in bl[1:] for p in b], strands, settings, sign, separation, d_c)
        section["blocks"] = [[list(p) for p in b] for b in bl]
        section["mode"] = "min" if binding else "max"
        for key in ("pairs", "pairs_other", "segment1", "segment2"):
            section.pop(key, None)
        cols, rule = list(range(2, len(bl) + 2)), ("min" if binding else "max")
    cand = {"label": label, "section": section, "end_state_column": 1, "end_state_columns": cols,
            "end_state_rule": rule, "parts": []}
    # the single-block order parameters of the reverse runs (B_k -> A)
    for k, blk in enumerate(bl):
        other = [p for m, b in enumerate(bl) if m != k for p in b]
        part = {"label": ("closing" if binding else "opening") + " of block " + _label(blk),
                "section": _section("BlockOpening", blk, other, strands, settings, sign, separation, d_c),
                "end_state_columns": None}
        cand["parts"].append(finish(part, [tbs[k]]))
    out.append(finish(cand, tbs))
    return out


def op_files(cand: Dict[str, Any]) -> Dict[str, Any]:
    return {"section": dict(cand["section"]), "files": {"op_oxdna.py": module_source()}}
