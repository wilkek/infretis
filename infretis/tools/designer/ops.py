"""Order parameter detection from two structures (states A and B).

Three families of candidates are proposed:

* ``distance``: the distance between one atom pair, for the pairs whose
  distance changes most between A and B (bond breaking/forming).
* ``contacts``: contacts formed minus contacts broken between A and B,
  smoothly switched, so lambda goes from about -n_broken (A) to about
  +n_formed (B).
* ``projection``: the projection of the configuration on the A -> B
  displacement (0 at A, 1 at B), after optional rigid-body alignment.

Every candidate carries the values of lambda at A and B; lambda always
increases from A to B (a sign is applied where needed).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

try:
    from ase.data import atomic_numbers, covalent_radii
except ImportError:  # pragma: no cover
    atomic_numbers, covalent_radii = {}, None


def _radius(name: str) -> float:
    """Covalent radius of an element name (1.2 for unknown labels)."""
    if covalent_radii is None:
        return 1.2
    sym = "".join(c for c in name if c.isalpha())
    sym = sym[:1].upper() + sym[1:2].lower() if sym else ""
    num = atomic_numbers.get(sym)
    return float(covalent_radii[num]) if num else 1.2


def _pair_distances(pos: np.ndarray, box: Optional[List[float]]) -> np.ndarray:
    delta = pos[:, None, :] - pos[None, :, :]
    if box is not None:
        b = np.asarray(box, dtype=float)
        delta -= b * np.round(delta / b)
    return np.sqrt((delta**2).sum(axis=-1))


def kabsch_align(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Rotate/translate ``x`` onto ``ref`` (both centred), return moved x."""
    xc = x - x.mean(axis=0)
    rc = ref - ref.mean(axis=0)
    h = xc.T @ rc
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    corr = np.diag([1.0, 1.0, d])
    rot = vt.T @ corr @ u.T
    return xc @ rot.T + ref.mean(axis=0)


def projection_value(x: np.ndarray, xa: np.ndarray, xb: np.ndarray, align: bool) -> float:
    """lambda of the projection order parameter."""
    if align:
        x = kabsch_align(x, xa)
    d = xb - xa
    return float(((x - xa) * d).sum() / (d * d).sum())


def contacts_value(
    dist: np.ndarray, formed: List[List[int]], broken: List[List[int]], rc: np.ndarray, width: float
) -> float:
    """lambda of the contacts order parameter from a distance matrix."""
    val = 0.0
    for k, (i, j) in enumerate(formed):
        val += 1.0 / (1.0 + np.exp((dist[i, j] - rc[k]) / width))
    nf = len(formed)
    for k, (i, j) in enumerate(broken):
        val -= 1.0 / (1.0 + np.exp((dist[i, j] - rc[nf + k]) / width))
    return float(val)


def _pbc_delta(delta: np.ndarray, box: Optional[List[float]]) -> np.ndarray:
    if box is None:
        return delta
    b = np.asarray(box[:3], dtype=float)
    return delta - b * np.round(delta / b)


def site_centre(pos: np.ndarray, refs: List[int], box: Optional[List[float]]) -> np.ndarray:
    """Centre of a lattice site: centroid of its reference atoms (minimum image around the first)."""
    anchor = pos[refs[0]]
    return anchor + _pbc_delta(pos[refs] - anchor, box).mean(axis=0)


def site_distance(pos: np.ndarray, atom: int, refs: List[int], box: Optional[List[float]]) -> float:
    d = _pbc_delta(pos[atom] - site_centre(pos, refs, box), box)
    return float(np.sqrt(np.dot(d, d)))


def coordination_value(pos: np.ndarray, atom: int, others: List[int], r0: float, box: Optional[List[float]],
                       n: int = 6, m: int = 12) -> float:
    """Smooth coordination number sum_j (1-(r/r0)^n)/(1-(r/r0)^m)."""
    d = _pbc_delta(pos[others] - pos[atom], box)
    r = np.sqrt((d**2).sum(axis=1)) / r0
    r = np.where(np.abs(r - 1.0) < 1e-6, 1.0 + 1e-6, r)
    return float(((1 - r**n) / (1 - r**m)).sum())


def migration_candidates(
    a: Dict[str, Any], b: Dict[str, Any], da: np.ndarray, db: np.ndarray, box: Optional[List[float]],
    contact_scale: float = 1.3, min_move: float = 0.5,
) -> List[Dict[str, Any]]:
    """Order parameters for one atom that moves between lattice sites (defect hop, ion migration):
    distance to its site in B, the bipolar distance d(A-site) - d(B-site), the collective sum of its
    changing bonds (bond-switch sum) and its coordination number with the site atoms."""
    names = a["names"]
    n = len(names)
    if n < 4:
        return []
    disp = np.sqrt((_pbc_delta(b["pos"] - a["pos"], box) ** 2).sum(axis=1))
    mv = int(np.argmax(disp))
    if disp[mv] < min_move:
        return []
    still = disp < 0.5 * disp[mv]          # atoms that stay: they define the sites
    radii = np.array([_radius(x) for x in names])
    use_pbc = box is not None

    def neighbours(dist: np.ndarray) -> List[int]:
        rc = contact_scale * (radii[mv] + radii)
        close = [j for j in range(n) if j != mv and still[j] and dist[mv, j] < rc[j]]
        if len(close) < 2:
            order = [j for j in np.argsort(dist[mv]) if j != mv and still[j]]
            close = [int(j) for j in order[:4]]
        return sorted(int(j) for j in close)

    refs_a, refs_b = neighbours(da), neighbours(db)
    out: List[Dict[str, Any]] = []
    tag = f"{names[mv]}{mv}"
    if len(refs_b) >= 2:
        d_a, d_b = site_distance(a["pos"], mv, refs_b, box), site_distance(b["pos"], mv, refs_b, box)
        if d_a - d_b > 0.1:
            out.append({"kind": "site", "label": f"distance of {tag} to its site in B (centre of {len(refs_b)} atoms), negated",
                        "atom": mv, "refs": refs_b, "sign": -1, "periodic": use_pbc,
                        "lambda_a": -d_a, "lambda_b": -d_b, "score": float(d_a - d_b), "unit": "length"})
    if len(refs_a) >= 2 and len(refs_b) >= 2 and refs_a != refs_b:
        va = site_distance(a["pos"], mv, refs_a, box) - site_distance(a["pos"], mv, refs_b, box)
        vb = site_distance(b["pos"], mv, refs_a, box) - site_distance(b["pos"], mv, refs_b, box)
        if vb - va > 0.1:
            out.append({"kind": "bipolar", "label": f"bipolar distance of {tag}: d(to A-site) - d(to B-site)",
                        "atom": mv, "refs_a": refs_a, "refs_b": refs_b, "sign": 1, "periodic": use_pbc,
                        "lambda_a": float(va), "lambda_b": float(vb), "score": float(vb - va), "unit": "length"})
    # collective: the bonds of the moving atom that change most, each with the sign of its change
    change = db[mv] - da[mv]
    change[mv] = 0.0
    order = [int(j) for j in np.argsort(-np.abs(change)) if still[j]]
    top = [j for j in order[:4] if abs(change[j]) > 0.25 * abs(change[order[0]])] if order else []
    if len(top) >= 2:
        pairs = [[mv, j, 1 if change[j] > 0 else -1] for j in top]
        va = float(np.mean([sg * da[i, j] for i, j, sg in pairs]))
        vb = float(np.mean([sg * db[i, j] for i, j, sg in pairs]))
        out.append({"kind": "collective", "label": f"collective: mean of {len(pairs)} signed distances of {tag} ("
                    + ", ".join(("+" if sg > 0 else "-") + f"d({names[j]}{j})" for _, j, sg in pairs) + ")",
                    "pairs": pairs, "sign": 1, "periodic": use_pbc,
                    "lambda_a": va, "lambda_b": vb, "score": float(vb - va), "unit": "length"})
    # coordination number of the moving atom with the element of its site atoms
    elems = [names[j] for j in refs_a + refs_b]
    if elems:
        elem = max(set(elems), key=elems.count)
        others = [j for j in range(n) if j != mv and names[j] == elem]
        r0 = float(contact_scale * (radii[mv] + _radius(elem)))
        ca, cb = coordination_value(a["pos"], mv, others, r0, box), coordination_value(b["pos"], mv, others, r0, box)
        if abs(cb - ca) > 0.3:
            sign = 1 if cb > ca else -1
            out.append({"kind": "coordination", "label": f"coordination number of {tag} with {elem} (r0 {r0:.2f})"
                        + (" (negated)" if sign < 0 else ""), "atom": mv, "others": others, "r0": r0, "n": 6, "m": 12,
                        "sign": sign, "periodic": use_pbc, "lambda_a": sign * ca, "lambda_b": sign * cb,
                        "score": float(abs(cb - ca)), "unit": "count"})
    return out


def candidates(
    a: Dict[str, Any],
    b: Dict[str, Any],
    max_pairs: int = 10,
    contact_scale: float = 1.3,
    contact_cutoff: Optional[float] = None,
    periodic: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Propose order parameters connecting structures ``a`` and ``b``."""
    names = a["names"]
    if len(names) != len(b["names"]):
        raise ValueError("The two structures have different numbers of atoms")
    if names != b["names"]:
        raise ValueError("The two structures have different atom names or order")
    box = a.get("box") if periodic is not False else None
    use_pbc = box is not None
    da = _pair_distances(a["pos"], box)
    db = _pair_distances(b["pos"], box)
    n = len(names)
    iu = np.triu_indices(n, k=1)
    change = np.abs(db[iu] - da[iu])
    # largest change first; ties: the shorter pair (a bond that breaks or
    # forms) before a far-away pair, then lowest indices
    shortest = np.minimum(da[iu], db[iu])
    order = sorted(
        range(len(change)),
        key=lambda k: (-round(float(change[k]), 6), float(shortest[k]), k),
    )
    out: List[Dict[str, Any]] = []
    for k in order[:max_pairs]:
        i, j = int(iu[0][k]), int(iu[1][k])
        d_a, d_b = float(da[i, j]), float(db[i, j])
        if change[k] <= 0:
            break
        sign = 1 if d_b > d_a else -1
        out.append(
            {
                "kind": "distance",
                "label": f"d({names[i]}{i}-{names[j]}{j})" + (" (negated)" if sign < 0 else ""),
                "index": [i, j],
                "sign": sign,
                "periodic": use_pbc,
                "lambda_a": sign * d_a,
                "lambda_b": sign * d_b,
                "score": float(change[k]),
                "unit": "length",
            }
        )
    out.extend(migration_candidates(a, b, da, db, box, contact_scale=contact_scale))
    # contacts
    if contact_cutoff is None:
        radii = np.array([_radius(x) for x in names])
        rc_all = contact_scale * (radii[:, None] + radii[None, :])
    else:
        rc_all = np.full((n, n), float(contact_cutoff))
    in_a = da < rc_all
    in_b = db < rc_all
    formed = [[int(i), int(j)] for i, j in zip(*np.where(np.triu(in_b & ~in_a, 1)))]
    broken = [[int(i), int(j)] for i, j in zip(*np.where(np.triu(in_a & ~in_b, 1)))]
    if formed or broken:
        rc = np.array([rc_all[i, j] for i, j in formed] + [rc_all[i, j] for i, j in broken])
        width = float(0.1 * rc.mean())
        out.append(
            {
                "kind": "contacts",
                "label": f"contacts: {len(formed)} formed, {len(broken)} broken",
                "formed": formed,
                "broken": broken,
                "rc": [float(x) for x in rc],
                "width": width,
                "periodic": use_pbc,
                "lambda_a": contacts_value(da, formed, broken, rc, width),
                "lambda_b": contacts_value(db, formed, broken, rc, width),
                "score": float(len(formed) + len(broken)),
                "unit": "count",
            }
        )
    # projection (always available)
    disp = float(np.sqrt(((b["pos"] - a["pos"]) ** 2).sum()))
    for align in (True, False):
        xa, xb = a["pos"], b["pos"]
        if align:
            xb = kabsch_align(xb, xa)
        out.append(
            {
                "kind": "projection",
                "label": "projection on A->B displacement" + (" (aligned)" if align else ""),
                "align": align,
                "lambda_a": projection_value(a["pos"], xa, xb, align),
                "lambda_b": projection_value(b["pos"], xa, xb, align),
                "score": disp,
                "unit": "fraction",
            }
        )
    return out


def choose(cands: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Autonomous choice: a clearly changing distance, else contacts,
    else the aligned projection."""
    dist = [c for c in cands if c["kind"] == "distance"]
    if dist:
        best = dist[0]
        small = min(abs(best["lambda_a"]), abs(best["lambda_b"]))
        if best["score"] > 1.0 and best["score"] > 0.3 * max(small, 1e-9):
            return best
    for kind in ("bipolar", "site", "collective"):
        hit = [c for c in cands if c["kind"] == kind]
        if hit and hit[0]["score"] > 1.0:
            return hit[0]
    cont = [c for c in cands if c["kind"] == "contacts"]
    if cont and cont[0]["score"] >= 2:
        return cont[0]
    proj = [c for c in cands if c["kind"] == "projection" and c.get("align")]
    return proj[0] if proj else cands[-1]


MODULE_SOURCE = '''"""Order parameters generated by the infretis designer."""

import json
import os

import numpy as np

from infretis.classes.orderparameter import OrderParameter

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(spec):
    if isinstance(spec, str):
        with open(os.path.join(HERE, spec), encoding="utf-8") as fh:
            return json.load(fh)
    return spec


def _pbc(delta, box):
    if box is None:
        return delta
    b = np.asarray(box[:3], dtype=float)
    return delta - b * np.round(delta / b)


class SignedDistance(OrderParameter):
    """Distance between two atoms times a sign (+1 or -1)."""

    def __init__(self, index, sign=1, periodic=True):
        super().__init__(description=f"distance {index} * {sign}", velocity=False)
        self.index = tuple(int(i) for i in index)
        self.sign = float(sign)
        self.periodic = periodic

    def calculate(self, system):
        delta = system.pos[self.index[1]] - system.pos[self.index[0]]
        if self.periodic and system.box is not None:
            delta = _pbc(delta, system.box)
        return [self.sign * float(np.sqrt(np.dot(delta, delta)))]


class Contacts(OrderParameter):
    """Smooth count of contacts formed minus contacts broken (A -> B)."""

    def __init__(self, spec="op_spec.json", periodic=True, sign=1):
        super().__init__(description="contacts formed - broken", velocity=False)
        self.sign = float(sign)
        spec = _load(spec)
        self.pairs = np.array(spec["formed"] + spec["broken"], dtype=int)
        self.signs = np.array([1.0] * len(spec["formed"]) + [-1.0] * len(spec["broken"]))
        self.rc = np.array(spec["rc"], dtype=float)
        self.width = float(spec["width"])
        self.periodic = periodic

    def calculate(self, system):
        delta = system.pos[self.pairs[:, 1]] - system.pos[self.pairs[:, 0]]
        if self.periodic and system.box is not None:
            delta = _pbc(delta, system.box)
        dist = np.sqrt((delta**2).sum(axis=1))
        switch = 1.0 / (1.0 + np.exp((dist - self.rc) / self.width))
        return [self.sign * float((self.signs * switch).sum())]


class Projection(OrderParameter):
    """Projection of the configuration on the A -> B displacement."""

    def __init__(self, spec="op_spec.json", align=True, sign=1):
        super().__init__(description="projection on A->B", velocity=False)
        self.sign = float(sign)
        spec = _load(spec)
        self.xa = np.array(spec["xa"], dtype=float)
        self.xb = np.array(spec["xb"], dtype=float)
        self.align = align
        self.d = self.xb - self.xa
        self.norm = float((self.d * self.d).sum())

    def calculate(self, system):
        x = np.asarray(system.pos, dtype=float)
        if self.align:
            xc = x - x.mean(axis=0)
            rc = self.xa - self.xa.mean(axis=0)
            u, _, vt = np.linalg.svd(xc.T @ rc)
            dsign = np.sign(np.linalg.det(vt.T @ u.T))
            rot = vt.T @ np.diag([1.0, 1.0, dsign]) @ u.T
            x = xc @ rot.T + self.xa.mean(axis=0)
        return [self.sign * float(((x - self.xa) * self.d).sum() / self.norm)]


def _centre(pos, refs, box):
    anchor = pos[refs[0]]
    return anchor + _pbc(pos[refs] - anchor, box).mean(axis=0)


def _site_dist(pos, atom, refs, box):
    d = _pbc(pos[atom] - _centre(pos, refs, box), box)
    return float(np.sqrt(np.dot(d, d)))


class SiteDistance(OrderParameter):
    """Distance of one atom to a lattice site (centroid of reference atoms) times a sign."""

    def __init__(self, spec="op_spec.json", sign=-1, periodic=True):
        super().__init__(description="distance to site", velocity=False)
        s = _load(spec); self.atom = int(s["atom"]); self.refs = [int(x) for x in s["refs"]]
        self.sign = float(sign); self.periodic = periodic

    def calculate(self, system):
        box = system.box if self.periodic else None
        return [self.sign * _site_dist(np.asarray(system.pos, dtype=float), self.atom, self.refs, box)]


class Bipolar(OrderParameter):
    """d(atom, A-site) - d(atom, B-site): negative in A, positive in B."""

    def __init__(self, spec="op_spec.json", sign=1, periodic=True):
        super().__init__(description="bipolar site distance", velocity=False)
        s = _load(spec); self.atom = int(s["atom"]); self.refs_a = [int(x) for x in s["refs_a"]]; self.refs_b = [int(x) for x in s["refs_b"]]
        self.sign = float(sign); self.periodic = periodic

    def calculate(self, system):
        box = system.box if self.periodic else None
        pos = np.asarray(system.pos, dtype=float)
        return [self.sign * (_site_dist(pos, self.atom, self.refs_a, box) - _site_dist(pos, self.atom, self.refs_b, box))]


class Collective(OrderParameter):
    """Mean of signed interatomic distances (bonds that stretch count +, bonds that form count -)."""

    def __init__(self, spec="op_spec.json", sign=1, periodic=True):
        super().__init__(description="collective distances", velocity=False)
        s = _load(spec); p = np.array(s["pairs"], dtype=float)
        self.i = p[:, 0].astype(int); self.j = p[:, 1].astype(int); self.signs = p[:, 2]
        self.sign = float(sign); self.periodic = periodic

    def calculate(self, system):
        pos = np.asarray(system.pos, dtype=float)
        delta = pos[self.j] - pos[self.i]
        if self.periodic and system.box is not None:
            delta = _pbc(delta, system.box)
        return [self.sign * float((self.signs * np.sqrt((delta**2).sum(axis=1))).mean())]


class Coordination(OrderParameter):
    """Smooth coordination number of one atom with a set of atoms: sum (1-(r/r0)^n)/(1-(r/r0)^m)."""

    def __init__(self, spec="op_spec.json", sign=1, periodic=True):
        super().__init__(description="coordination number", velocity=False)
        s = _load(spec); self.atom = int(s["atom"]); self.others = [int(x) for x in s["others"]]
        self.r0 = float(s["r0"]); self.n = int(s.get("n", 6)); self.m = int(s.get("m", 12))
        self.sign = float(sign); self.periodic = periodic

    def calculate(self, system):
        pos = np.asarray(system.pos, dtype=float)
        delta = pos[self.others] - pos[self.atom]
        if self.periodic and system.box is not None:
            delta = _pbc(delta, system.box)
        r = np.sqrt((delta**2).sum(axis=1)) / self.r0
        r = np.where(np.abs(r - 1.0) < 1e-6, 1.0 + 1e-6, r)
        return [self.sign * float(((1 - r**self.n) / (1 - r**self.m)).sum())]


class Combined(OrderParameter):
    """Several end states: lambda = max of the normalised order parameters of A -> B_k.

    Each part is rescaled so that its value in A is 0 and in its end state 1.
    Columns written to order.txt: [lambda, end_state, part_1, ..., part_N].
    end_state is the second parameter next to lambda: the number k (1-based)
    of the end state the frame belongs to, i.e. the part with the largest
    value when that value is at least ``in_state`` (default 0.5, half-way
    between A and B_k), else 0.  The end state of a reactive path is the
    value in its last frame; the rates k(A -> B_k) follow from the weighted
    share of each k among the reactive paths.
    """

    def __init__(self, spec="op_spec.json", sign=1, in_state=0.5):
        super().__init__(description="combined order parameter (several end states)", velocity=False)
        s = _load(spec)
        self.parts = []
        for p in s["parts"]:
            cls = globals()[p["class"]]
            self.parts.append((cls(**p["kwargs"]), float(p["lambda_a"]), float(p["lambda_b"])))
        self.sign = sign
        self.in_state = float(in_state)

    def calculate(self, system):
        vals = [(op.calculate(system)[0] - la) / (lb - la) for op, la, lb in self.parts]
        k = int(np.argmax(vals))
        end_state = float(k + 1) if vals[k] >= self.in_state else 0.0
        return [self.sign * max(vals), end_state] + vals


class ForbiddenState(RuntimeError):
    """A frame entered another state of the rate scheme: the trial is rejected (status UNP), the run goes on."""

    reject = True


class ForbiddenStates(OrderParameter):
    """The order parameter of a run plus the safeguard of InfRETISsimo.

    Every frame is also checked against the other states of the rate scheme
    (neither the start state nor an end state of this run): ``forbidden`` is a
    list of {"state", "class", "kwargs", "threshold"}, an order parameter that
    reaches ``threshold`` only in that state. A frame there raises
    ForbiddenState, which rejects the trial path: a run free -> mono7 thus never
    counts a path that binds the other block (free -> mono9) instead.
    The output is the one of the main order parameter (all its columns).
    """

    def __init__(self, main, forbidden=None):
        kwargs = dict(main.get("kwargs") or {})
        self.main = globals()[main["class"]](**kwargs)
        super().__init__(description=getattr(self.main, "description", main["class"]) + " + safeguard",
                         velocity=getattr(self.main, "velocity_dependent", False))
        self.forbidden = []
        for f in forbidden or []:
            kw = dict(f.get("kwargs") or {})
            self.forbidden.append((f["state"], globals()[f["class"]](**kw), float(f["threshold"])))

    def calculate(self, system):
        out = self.main.calculate(system)
        hits = []
        for name, op, threshold in self.forbidden:
            value = float(op.calculate(system)[0])
            if value >= threshold:
                hits.append(f"{name} ({value:.4g} >= {threshold:.4g})")
        if hits:
            raise ForbiddenState("entered another state of the scheme: " + " or ".join(hits))
        return out
'''


def op_files(cand: Dict[str, Any], a: Dict[str, Any], b: Dict[str, Any],
             bs: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Return the [orderparameter] section and the files to write."""
    files: Dict[str, str] = {"op_designer.py": MODULE_SOURCE}
    kind = cand["kind"]
    if kind == "combined":
        import json

        parts = []
        for part, target in zip(cand["parts"], [b] + list(bs or [])):
            sub = op_files(part, a, target)
            sec = sub["section"]
            kwargs = {k: v for k, v in sec.items() if k not in ("class", "module")}
            if "spec" in kwargs:  # inline the json of the part
                kwargs["spec"] = json.loads(sub["files"]["op_spec.json"])
            parts.append({"class": sec["class"], "kwargs": kwargs,
                          "lambda_a": part["lambda_a"], "lambda_b": part["lambda_b"]})
        files["op_spec.json"] = json.dumps({"parts": parts})
        return {"section": {"class": "Combined", "module": "op_designer.py", "spec": "op_spec.json", "sign": 1,
                            "in_state": float(cand.get("in_state", 0.5))},
                "files": files}
    if kind == "distance":
        section = {
            "class": "SignedDistance",
            "module": "op_designer.py",
            "index": cand["index"],
            "sign": cand["sign"],
            "periodic": bool(cand.get("periodic", False)),
        }
    elif kind == "contacts":
        import json

        spec = {k: cand[k] for k in ("formed", "broken", "rc", "width")}
        files["op_spec.json"] = json.dumps(spec)
        section = {
            "class": "Contacts",
            "module": "op_designer.py",
            "spec": "op_spec.json",
            "periodic": bool(cand.get("periodic", False)),
            "sign": 1,
        }
    elif kind in ("site", "bipolar", "collective", "coordination"):
        import json

        keys = {"site": ("atom", "refs"), "bipolar": ("atom", "refs_a", "refs_b"), "collective": ("pairs",),
                "coordination": ("atom", "others", "r0", "n", "m")}[kind]
        files["op_spec.json"] = json.dumps({k: cand[k] for k in keys})
        section = {
            "class": {"site": "SiteDistance", "bipolar": "Bipolar", "collective": "Collective", "coordination": "Coordination"}[kind],
            "module": "op_designer.py",
            "spec": "op_spec.json",
            "sign": cand.get("sign", 1),
            "periodic": bool(cand.get("periodic", False)),
        }
    elif kind == "projection":
        import json

        xb = b["pos"]
        if cand.get("align", True):
            xb = kabsch_align(xb, a["pos"])
        spec = {"xa": a["pos"].tolist(), "xb": xb.tolist()}
        files["op_spec.json"] = json.dumps(spec)
        section = {
            "class": "Projection",
            "module": "op_designer.py",
            "spec": "op_spec.json",
            "align": bool(cand.get("align", True)),
            "sign": 1,
        }
    else:
        raise ValueError(f"unknown order parameter kind {kind}")
    return {"section": section, "files": files}


def multi_candidates(a: Dict[str, Any], bs: List[Dict[str, Any]], **kw) -> List[Dict[str, Any]]:
    """Candidates for a transition with several end states: the automatic
    choice of every A -> B_k combined by the max of the normalised values
    (class Combined); a second candidate takes the best distance of each."""
    per = [candidates(a, b, **kw) for b in bs]
    out = []
    seen = set()
    for pick in ("auto", "distance", "contacts", "projection"):
        parts = []
        for c in per:
            if pick == "auto":
                parts.append(choose(c))
            else:
                hit = [x for x in c if x["kind"] == pick and (pick != "projection" or x.get("align"))]
                if not hit:
                    parts = []
                    break
                parts.append(hit[0])
        if not parts:
            continue
        key = tuple(p["label"] for p in parts)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "kind": "combined",
            "label": "max of normalised [" + "] [".join(p["label"] for p in parts) + "]",
            "parts": parts,
            "lambda_a": 0.0,
            "lambda_b": 1.0,
            "lambda_bs": [1.0] * len(parts),
            "score": min(p["score"] for p in parts),
            "end_state_column": 1,
            "end_state_columns": list(range(2, len(parts) + 2)),
            "end_state_rule": "max",
        })
    return out


def pair_candidates(a: Dict[str, Any], b1: Dict[str, Any], b2: Dict[str, Any], **kw) -> List[Dict[str, Any]]:
    """Two end states (kept for compatibility): see multi_candidates."""
    return multi_candidates(a, [b1, b2], **kw)
