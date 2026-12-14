"""Collective variables of the designer's CV library (infretis order-parameter module, copied into a run).

``WithCVs`` wraps the run's order parameter and appends one column per CV to the order data, so every path
sampled from then on carries them (the order data is kept for every path, also after its frames are released).
``evaluate`` computes the same CVs afterwards on stored frames (``python -m infretis.tools.designer.cvs``).

A CV is a dict {"name", "kind", ...}:

* distance  atoms [i, j]              distance between two atoms
* angle     atoms [i, j, k]           angle at j, degrees
* dihedral  atoms [i, j, k, l]        dihedral angle, degrees (-180..180)
* com_distance  a, b (groups)         distance between the geometric centres of two groups
* min_distance  a, b (groups)         smallest distance between an atom of a and an atom of b
* coordination  a, b, r0, n, m        sum over pairs of (1 - (r/r0)^n) / (1 - (r/r0)^m)
* distance_sum  a, b                  sum of the distances from the centre of a to every atom of b (bond-switch sum)
* rgyr      a (group)                 radius of gyration
* rmsd      a (group), ref            RMSD to a reference structure after optimal superposition (Kabsch)
* custom    source, function          your own Python function f(pos, box) -> float, or f(pos, box, vel)

Velocity CVs (the frame's velocities, the direction of time included):

* speed           a                   speed of the centre of group a (mean velocity of its atoms)
* msq_speed       a                   mean squared speed of the atoms of a (kinetic energy without masses)
* radial_velocity a, b                rate of change of the distance between the centres of a and b (> 0: apart)
* velocity_along  a, direction        velocity of the centre of a along a fixed unit vector (e.g. A -> B of the hop)
* velocity_cos    a, b                cos of the angle between the velocity of a and the direction from a to b
* nearest_radial_velocity  a, b       the atom of b nearest to the centre of a (picked in every frame, e.g. the
                                      halide that attempts to fill a vacancy): its velocity away from that centre

speed and msq_speed do not change when time is reversed; the other three change sign ("odd" CVs). The order data
of a path that infretis reverses (time reversal, high-acceptance weighting) is copied, not computed again, so
``WithCVs`` writes an odd CV for the velocities as they stand in the frame file: the value of the path as it is
stored is that number times -1 for a frame whose reversal flag (traj.txt, last column) is -1 (``ODD_KINDS``).

Atoms are numbered from 1, as in the structure file; a group is a list of atom numbers. Distances use the
minimum image in the periodic directions (``periodic``, three booleans) of the box (lengths).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

try:
    from infretis.classes.orderparameter import OrderParameter
except ImportError:  # evaluated outside infretis (tests, the designer's check)
    OrderParameter = object  # type: ignore


def _box(box, periodic) -> Optional[np.ndarray]:
    if box is None:
        return None
    b = np.asarray(box, dtype=float).ravel()
    if b.size == 9:
        b = np.diag(b.reshape(3, 3))
    if b.size < 3 or not np.all(np.isfinite(b[:3])):
        return None
    b = b[:3].copy()
    per = np.asarray(periodic if periodic is not None else [True, True, True], dtype=bool)
    b[~per] = 0.0
    return b


def _mic(d: np.ndarray, box: Optional[np.ndarray]) -> np.ndarray:
    """Minimum image of difference vectors (last axis 3); directions with box length 0 are not periodic."""
    if box is None:
        return d
    out = np.array(d, dtype=float)
    for k in range(3):
        if box[k] > 0:
            out[..., k] -= box[k] * np.round(out[..., k] / box[k])
    return out


def _unwrap(x: np.ndarray, box: Optional[np.ndarray]) -> np.ndarray:
    """A group made whole around its first atom (for centres, radii, RMSD)."""
    return x[0] + _mic(x - x[0], box)


def _idx(atoms: Sequence[int]) -> np.ndarray:
    return np.asarray([int(a) - 1 for a in atoms], dtype=int)


def _dist(pos, box, i, j) -> float:
    return float(np.linalg.norm(_mic(pos[j] - pos[i], box)))


def _angle(pos, box, i, j, k) -> float:
    a, b = _mic(pos[i] - pos[j], box), _mic(pos[k] - pos[j], box)
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _dihedral(pos, box, i, j, k, l) -> float:
    b0, b1, b2 = _mic(pos[i] - pos[j], box), _mic(pos[k] - pos[j], box), _mic(pos[l] - pos[k], box)
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1n, v), w), np.dot(v, w))))


def _kabsch_rmsd(x: np.ndarray, ref: np.ndarray) -> float:
    xc, rc = x - x.mean(axis=0), ref - ref.mean(axis=0)
    u, _s, vt = np.linalg.svd(xc.T @ rc)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(np.mean(np.sum((xc @ rot - rc) ** 2, axis=1))))


VELOCITY_KINDS = ("speed", "msq_speed", "radial_velocity", "velocity_along", "velocity_cos", "nearest_radial_velocity")
ODD_KINDS = ("radial_velocity", "velocity_along", "velocity_cos", "nearest_radial_velocity")   # change sign when time is reversed


def _need_vel(vel, name):
    if vel is None:
        raise ValueError(f"{name}: the frame has no velocities")
    return np.asarray(vel, dtype=float)


def _velocity_cv(cv: Dict[str, Any]) -> Callable[..., float]:
    kind, name = cv["kind"], cv["name"]
    a = _idx(cv["a"])
    if kind == "speed":
        return lambda pos, box, vel: float(np.linalg.norm(_need_vel(vel, name)[a].mean(0)))
    if kind == "msq_speed":
        return lambda pos, box, vel: float(np.mean(np.sum(_need_vel(vel, name)[a] ** 2, axis=1)))
    if kind == "velocity_along":
        d = np.asarray(cv["direction"], dtype=float)
        if d.shape != (3,) or not np.linalg.norm(d) > 0:
            raise ValueError(f"{name}: the direction must be a non-zero vector")
        d = d / np.linalg.norm(d)
        return lambda pos, box, vel: float(np.dot(_need_vel(vel, name)[a].mean(0), d))
    b = _idx(cv["b"])
    if kind == "nearest_radial_velocity":
        def nrv(pos, box, vel):
            v = _need_vel(vel, name)
            c = _unwrap(pos[a], box).mean(0)
            d = _mic(pos[b] - c, box)
            r = np.linalg.norm(d, axis=1)
            k = int(np.argmin(r))
            return float(np.dot(v[b[k]], d[k] / r[k])) if r[k] > 0 else 0.0
        return nrv

    def axis(pos, box):
        r = _mic(_unwrap(pos[b], box).mean(0) - _unwrap(pos[a], box).mean(0), box)
        n = np.linalg.norm(r)
        if not n > 0:
            raise ValueError(f"{name}: the centres of a and b coincide")
        return r / n
    if kind == "radial_velocity":
        return lambda pos, box, vel: float(np.dot(_need_vel(vel, name)[b].mean(0) - _need_vel(vel, name)[a].mean(0), axis(pos, box)))
    if kind == "velocity_cos":
        def vcos(pos, box, vel):
            v = _need_vel(vel, name)[a].mean(0)
            s = np.linalg.norm(v)
            return float(np.dot(v, axis(pos, box)) / s) if s > 0 else 0.0
        return vcos
    raise ValueError(f"{name}: unknown velocity CV {kind!r}")


def make_cv(cv: Dict[str, Any]) -> Callable[..., float]:
    """The function f(pos, box, vel=None) of one CV (box: lengths, 0 in non-periodic directions, or None;
    vel: the velocities the CV sees, needed by the velocity CVs only)."""
    if cv["kind"] in VELOCITY_KINDS:
        fn = _velocity_cv(cv)
        return lambda pos, box, vel=None: fn(pos, box, vel)
    inner = _position_cv(cv)
    if cv.get("_takes_vel"):
        return inner
    return lambda pos, box, vel=None: inner(pos, box)


def _position_cv(cv: Dict[str, Any]) -> Callable[..., float]:
    kind = cv["kind"]
    if kind in ("distance", "angle", "dihedral"):
        at = _idx(cv["atoms"])
        need = {"distance": 2, "angle": 3, "dihedral": 4}[kind]
        if len(at) != need:
            raise ValueError(f"{cv['name']}: {kind} needs {need} atoms, got {len(at)}")
        fn = {"distance": _dist, "angle": _angle, "dihedral": _dihedral}[kind]
        return lambda pos, box: fn(pos, box, *at)
    if kind in ("com_distance", "min_distance", "coordination", "distance_sum"):
        a, b = _idx(cv["a"]), _idx(cv["b"])
        if kind == "com_distance":
            return lambda pos, box: float(np.linalg.norm(_mic(_unwrap(pos[b], box).mean(0) - _unwrap(pos[a], box).mean(0), box)))
        if kind == "distance_sum":
            return lambda pos, box: float(np.sum(np.linalg.norm(_mic(pos[b] - _unwrap(pos[a], box).mean(0), box), axis=1)))
        if kind == "min_distance":
            return lambda pos, box: float(np.min(np.linalg.norm(_mic(pos[b][None, :, :] - pos[a][:, None, :], box), axis=2)))
        r0, n, m = float(cv["r0"]), int(cv.get("n", 6)), int(cv.get("m", 12))

        def coord(pos, box):
            r = np.linalg.norm(_mic(pos[b][None, :, :] - pos[a][:, None, :], box), axis=2)
            same = a[:, None] == b[None, :]
            x = r / r0
            near = np.isclose(x, 1.0)
            s = np.where(near, n / m, (1 - x ** n) / np.where(near, 1.0, 1 - x ** m))
            return float(np.sum(np.where(same, 0.0, s)))
        return coord
    if kind == "rgyr":
        a = _idx(cv["a"])

        def rgyr(pos, box):
            x = _unwrap(pos[a], box)
            return float(np.sqrt(np.mean(np.sum((x - x.mean(0)) ** 2, axis=1))))
        return rgyr
    if kind == "rmsd":
        a = _idx(cv["a"])
        ref = np.asarray(cv["ref"], dtype=float)
        if ref.shape != (len(a), 3):
            raise ValueError(f"{cv['name']}: the reference has {ref.shape[0]} atoms, the group {len(a)}")
        return lambda pos, box: _kabsch_rmsd(_unwrap(pos[a], box), ref)
    if kind == "custom":
        space: Dict[str, Any] = {"np": np, "numpy": np, "__name__": "cv_custom_" + str(cv["name"])}
        exec(compile(cv["source"], "<cv " + str(cv["name"]) + ">", "exec"), space)  # noqa: S102 - the user's own CV
        fn = space.get(cv.get("function") or "")
        if not callable(fn):
            raise ValueError(f"{cv['name']}: no function {cv.get('function')!r} in its source")
        import inspect

        try:
            takes_vel = len(inspect.signature(fn).parameters) >= 3
        except (TypeError, ValueError):
            takes_vel = False
        if takes_vel:
            cv["_takes_vel"] = True
            return lambda pos, box, vel=None: float(fn(pos, box, vel))
        return lambda pos, box: float(fn(pos, box))
    raise ValueError(f"{cv.get('name')}: unknown CV kind {kind!r}")


class CVSet:
    """The CVs of a run, evaluated on one frame: [value per CV] (NaN where one fails)."""

    def __init__(self, cvs: List[Dict[str, Any]], periodic=None):
        self.names = [str(c["name"]) for c in cvs]
        self.fns = [make_cv(dict(c)) for c in cvs]
        self.odd = [c.get("kind") in ODD_KINDS for c in cvs]
        self.periodic = periodic

    def values(self, pos, box, vel=None, vel_rev: bool = False) -> List[float]:
        """vel: the velocities in the direction of time of the path (as infretis hands them to the order
        parameter); an odd CV is written for the velocities of the frame file (times -1 when vel_rev)."""
        pos = np.asarray(pos, dtype=float)
        vel = None if vel is None else np.asarray(vel, dtype=float)
        b = _box(box, self.periodic)
        out = []
        for fn, odd in zip(self.fns, self.odd):
            try:
                x = float(fn(pos, b, vel))
                out.append(-x if odd and vel_rev else x)
            except Exception:  # pylint: disable=broad-except - a CV never stops a run
                out.append(float("nan"))
        return out


class WithCVs(OrderParameter):
    """The run's order parameter (``op``, any [orderparameter] section) plus one column per CV.

    The output is the one of ``op`` (λ first, its own columns) followed by the CVs and the number of this CV set
    (``layout_id``, [designer] cv_layouts of the run), so λ and the columns that were there before keep their
    places, and every row says which CVs it carries (a path can mix rows of several CV sets: the moves reuse
    pieces of older paths); the interfaces and the moves see only λ.
    """

    def __init__(self, op: Dict[str, Any], cvs: Optional[List[Dict[str, Any]]] = None, periodic=None,
                 layout_id: int = 0):
        from infretis.classes.orderparameter import create_orderparameter

        self.op = create_orderparameter({"orderparameter": dict(op)})
        self.cvset = CVSet(cvs or [], periodic)
        self.layout_id = float(layout_id)
        super().__init__(description=getattr(self.op, "description", "order parameter") + " + CVs "
                         + ", ".join(self.cvset.names),
                         velocity=getattr(self.op, "velocity_dependent", False))

    def calculate(self, system) -> List[float]:
        out = list(self.op.calculate(system))
        vel = getattr(system, "vel", None)
        vel = vel if vel is not None and np.size(vel) == np.size(system.pos) else None
        return out + self.cvset.values(system.pos, getattr(system, "box", None), vel,
                                       bool(getattr(system, "vel_rev", False))) + [self.layout_id]
