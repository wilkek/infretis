"""Order parameters for oxDNA complexes (infretis).

BlockOpening (used for bivalent -> monovalent): opening of one base-paired
block, continuous per-pair ramp plus the separation of the two segments.
NativeBasePairs (earlier, full dissociation): near-step count of broken pairs
plus the minimum strand distance.

NativeBasePairs:

lambda = (number of broken native base pairs, smooth) + scale * max(0, d_min - d_c)

* A native base pair (i, j) counts as formed with weight
  s = 0.5 * (1 - tanh((r_ij - r_c) / width)), where r_ij is the distance
  between the hydrogen-bonding sites of the two nucleotides. In oxDNA2 the
  site sits at r_com + 0.4 * a1, with a1 the first body axis of the
  nucleotide (from its quaternion, provided by the infretis LAMMPS engine in
  oxDNA mode as `system.quat`). Without quaternions the centre-of-mass
  distance is used with (r_c_com, width_com) instead; on the B7N11B9 data
  the two criteria agree for 99.8 % of the frames.
* d_min is the smallest centre-of-mass distance between any nucleotide of
  group1 and any of group2 (minimum image in x and y). The second term is
  zero while the strands are in contact and grows with their separation
  once all native pairs are broken, so that the dissociated state B can be
  defined by a separation and not only by the absence of base pairs.

The order parameter returns [lambda, n_broken, d_min, n_broken_all, z_com1]
where n_broken_all counts all `pairs_all` (e.g. both blocks of a two-block
complex) and z_com1 is the height of group1 above the wall.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from infretis.classes.orderparameter import OrderParameter

D_HB = 0.4  # oxDNA2 H-bond site offset along a1 (SU)


def quat_to_a1(q: np.ndarray) -> np.ndarray:
    """First body axis from quaternions (w, i, j, k), shape (N, 4)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack(
        [w * w + x * x - y * y - z * z, 2 * (x * y + w * z), 2 * (x * z - w * y)],
        axis=1,
    )


def _pbc_xy(delta: np.ndarray, box: Optional[Sequence[float]]) -> np.ndarray:
    if box is None:
        return delta
    box = np.asarray(box, dtype=float).flatten()[:3]
    for k in range(2):  # x and y periodic, z is a wall
        if box[k] > 0:
            delta[..., k] -= box[k] * np.round(delta[..., k] / box[k])
    return delta


class NativeBasePairs(OrderParameter):
    """Smooth count of broken native base pairs plus strand separation."""

    def __init__(
        self,
        pairs: Sequence[Sequence[int]],
        group1: Sequence[int],
        group2: Sequence[int],
        pairs_all: Optional[Sequence[Sequence[int]]] = None,
        r_c: float = 0.65,
        width: float = 0.08,
        r_c_com: float = 1.35,
        width_com: float = 0.1,
        d_c: float = 1.5,
        scale: float = 1.0,
        description: str = "Broken native base pairs + separation",
    ):
        """Initialise.

        Args:
            pairs: Native base pairs as LAMMPS atom ids (1-based), e.g.
                [[1, 46], [2, 45], ...]; these define lambda.
            group1, group2: [first, last] atom ids (1-based, inclusive)
                of the two strands, for the separation term.
            pairs_all: Optional larger list of native pairs that is only
                reported (fourth column).
            r_c, width: Switching distance and width for the H-bond sites.
            r_c_com, width_com: The same for centre-of-mass distances
                (fallback without quaternions).
            d_c: Separation term starts when d_min exceeds this (SU).
            scale: Weight of the separation term (lambda per SU).
        """
        super().__init__(description=description, velocity=False)
        self.pairs = np.array(pairs, dtype=int) - 1
        self.pairs_all = (
            np.array(pairs_all, dtype=int) - 1 if pairs_all is not None else self.pairs
        )
        self.g1 = np.arange(int(group1[0]) - 1, int(group1[1]))
        self.g2 = np.arange(int(group2[0]) - 1, int(group2[1]))
        self.r_c, self.width = r_c, width
        self.r_c_com, self.width_com = r_c_com, width_com
        self.d_c, self.scale = d_c, scale

    def _sites(self, system) -> tuple[np.ndarray, float, float]:
        pos = np.asarray(system.pos, dtype=float)
        quat = getattr(system, "quat", None)
        if quat is not None and len(quat) == len(pos):
            return pos + D_HB * quat_to_a1(np.asarray(quat, float)), self.r_c, self.width
        return pos, self.r_c_com, self.width_com

    def pair_distances(self, system, pairs: np.ndarray) -> np.ndarray:
        sites, _, _ = self._sites(system)
        delta = _pbc_xy(sites[pairs[:, 1]] - sites[pairs[:, 0]], system.box)
        return np.linalg.norm(delta, axis=1)

    def calculate(self, system) -> List[float]:
        """Calculate the order parameter."""
        sites, r_c, width = self._sites(system)
        pos = np.asarray(system.pos, dtype=float)

        def broken(pairs):
            delta = _pbc_xy(sites[pairs[:, 1]] - sites[pairs[:, 0]], system.box)
            r = np.linalg.norm(delta, axis=1)
            return float(np.sum(0.5 * (1.0 + np.tanh((r - r_c) / width))))

        n_broken = broken(self.pairs)
        n_broken_all = broken(self.pairs_all)
        delta = _pbc_xy(pos[self.g1][:, None, :] - pos[self.g2][None, :, :], system.box)
        d_min = float(np.linalg.norm(delta, axis=2).min())
        lam = n_broken + self.scale * max(0.0, d_min - self.d_c)
        z1 = float(pos[self.g1, 2].mean())
        return [lam, n_broken, d_min, n_broken_all, z1]

class UnphysicalFrame(RuntimeError):
    """Raised by the order parameter's guard when a frame violates a physical limit."""


def quat_axes(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and second body axes from quaternions (w, i, j, k), shape (N, 4)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    a1 = np.stack([w * w + x * x - y * y - z * z, 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=1)
    a2 = np.stack([2 * (x * y - w * z), w * w - x * x + y * y - z * z, 2 * (y * z + w * x)], axis=1)
    return a1, a2


# oxDNA2 excluded-volume diameters (SU) of the site pairs
EXCV_SIGMA = {"bb": 0.70, "base": 0.33, "bb_base": 0.515}


def _min_dist(a: np.ndarray, b: np.ndarray, box, mask: np.ndarray) -> float:
    """Smallest distance between sites a[i] and b[j] over the pairs where mask is True."""
    delta = a[:, None, :] - b[None, :, :]
    if box is not None:
        delta = _pbc_xy(delta.reshape(-1, 3), box).reshape(delta.shape)
    r = np.linalg.norm(delta, axis=2)
    r[~mask] = np.inf
    return float(r.min())


def ramp(r: np.ndarray, r_lo: float, r_hi: float, tail: float = 0.0) -> np.ndarray:
    """0 for r <= r_lo, 1 at r_hi, linear in between, slope `tail` beyond r_hi.

    The tail (per SU of distance beyond r_hi) keeps lambda growing while an
    open base swings further away; without it a frayed pair gives a plateau
    at exactly 1 (17 % of the bivalent frames of B7N11B9 sit there).
    """
    return np.clip((r - r_lo) / (r_hi - r_lo), 0.0, 1.0) + tail * np.clip(r - r_hi, 0.0, None)


class BlockOpening(OrderParameter):
    """Opening of one base-paired block of a multivalent complex.

    lambda = sum_pairs f(r_ij) + scale * max(0, d_seg - d_c)
    f(r) = ramp(r; r_lo, r_hi) + tail * max(0, r - r_hi)

    * r_ij is the H-bond site distance of native pair (i, j) of the block
      (centre-of-mass distance with (r_lo_com, r_hi_com) when no
      quaternions are available). The linear ramp from r_lo to r_hi makes
      every pair contribute continuously (0 = paired, 1 = open) instead of
      the near-step count of NativeBasePairs: with r_lo = 0.6, r_hi = 1.4
      a pair never moves by more than ~0.05 per 1000 steps (3 tau) while
      paired, and ~0.1 per 200 steps while opening. The weak tail beyond
      r_hi removes the plateau at lambda = 1 of a frayed terminal pair
      (r = 1.5-3 SU) so the order parameter keeps growing continuously.
    * d_seg is the distance between the centres of mass of the two
      segments that form the block (segment1 on one strand, segment2 on
      the other). Bivalent B7N11B9: 0.7-1.0 SU while the B7 block is
      paired, median 3.3 SU (5-95 %: 1.3-7.3) when it is open. The second
      term starts at d_c and makes the open state (B) a separation, not
      only the absence of pairs.

    Returns [lambda, n_open(block), d_seg, n_open(pairs_other), z_com(segment1)]
    and, when `strands` is given, the guard columns
    [max backbone bond, min backbone bond, min excluded-volume ratio,
    max | |q| - 1 |, T_trans of the mobile nucleotides]:
    backbone sites r - 0.34 a1 + 0.3408 a2 of consecutive nucleotides of a
    strand must stay inside the FENE range (0.7564 +- 0.25 SU), no two
    interaction sites may overlap (site distance / oxDNA2 excluded-volume
    sigma: 0.70 backbone-backbone of non-bonded nucleotides, 0.33 base-base,
    0.515 backbone-base; healthy frames never go below 0.98), quaternions
    must be normalised, and the kinetic temperature must be near the
    thermostat. With guard = True a violating frame raises UnphysicalFrame
    (the run stops instead of accepting a broken path); otherwise the
    columns are only recorded in order.txt.
    """

    def __init__(
        self,
        pairs: Sequence[Sequence[int]],
        segment1: Sequence[int],
        segment2: Sequence[int],
        pairs_other: Optional[Sequence[Sequence[int]]] = None,
        r_lo: float = 0.6,
        r_hi: float = 1.4,
        tail: float = 0.1,
        r_lo_com: float = 1.3,
        r_hi_com: float = 2.1,
        d_c: float = 1.2,
        scale: float = 1.0,
        strands: Optional[Sequence[Sequence[int]]] = None,
        frozen: Optional[Sequence[int]] = None,
        guard: bool = False,
        guard_bond: float = 1.0,
        guard_bond_min: float = 0.5,
        guard_excv: float = 0.85,
        guard_quat: float = 1e-6,
        guard_temp: Optional[Sequence[float]] = None,
        temperature: float = 0.1,
        mass: float = 3.1575,
        sign: float = 1.0,
        separation: str = "segment",
        description: str = "Opening of a base-paired block + segment separation",
    ):
        """Initialise.

        Args:
            pairs: Native pairs of the block, LAMMPS atom ids (1-based).
            segment1, segment2: [first, last] atom ids (1-based, inclusive)
                of the two segments forming the block.
            pairs_other: Pairs of the other block(s), only reported.
            r_lo, r_hi: Ramp limits for the H-bond site distance (SU).
            tail: Slope of f beyond r_hi (per SU), removes plateaus.
            r_lo_com, r_hi_com: Ramp limits for the centre-of-mass distance
                (fallback without quaternions; paired COM distance is 1.2).
            d_c: The separation term starts at d_seg = d_c (SU).
            scale: Weight of the separation term (lambda per SU).
            strands: [first, last] atom ids of each strand (1-based); enables
                the guard columns.
            frozen: Atom ids (1-based) excluded from the temperature.
            guard: Raise UnphysicalFrame when a limit is violated.
            guard_bond: Longest allowed backbone bond (SU); FENE breaks at 1.0064.
            guard_bond_min: Shortest allowed backbone bond (SU); FENE breaks at 0.5064.
            guard_excv: Smallest allowed site distance / excluded-volume sigma.
            guard_quat: Largest allowed | |q| - 1 |.
            guard_temp: [min, max] allowed kinetic temperature of a frame
                (default [0.2, 3] x temperature; one frame of 56 nucleotides
                fluctuates by about 10 %).
            temperature, mass: Thermostat temperature and nucleotide mass.
            sign: Multiplies lambda; -1 turns the opening coordinate into a
                closing coordinate (RETIS from the open state).
            separation: "segment" uses the centre-of-mass distance of the two
                segments; "strands" uses the smallest nucleotide-nucleotide
                centre distance between the two strands (full dissociation).
        """
        super().__init__(description=description, velocity=False)
        self.pairs = np.array(pairs, dtype=int) - 1
        self.pairs_other = (
            np.array(pairs_other, dtype=int) - 1 if pairs_other is not None else self.pairs
        )
        self.s1 = np.arange(int(segment1[0]) - 1, int(segment1[1]))
        self.s2 = np.arange(int(segment2[0]) - 1, int(segment2[1]))
        self.r_lo, self.r_hi, self.tail = r_lo, r_hi, tail
        self.r_lo_com, self.r_hi_com = r_lo_com, r_hi_com
        self.d_c, self.scale = d_c, scale
        self.strands = (
            [np.arange(int(a) - 1, int(b)) for a, b in strands] if strands else None
        )
        self.frozen = [int(i) - 1 for i in frozen] if frozen else []
        self.guard, self.guard_bond, self.guard_quat = guard, guard_bond, guard_quat
        self.guard_bond_min, self.guard_excv = guard_bond_min, guard_excv
        self.guard_temp = (
            list(guard_temp) if guard_temp else [0.2 * temperature, 3.0 * temperature]
        )
        self.temperature, self.mass = temperature, mass
        self.sign = float(sign)
        if separation not in ("segment", "strands"):
            raise ValueError("separation must be 'segment' or 'strands'")
        if separation == "strands" and not strands:
            raise ValueError("separation = 'strands' needs the strands")
        self.separation = separation

    def _sites(self, system) -> tuple[np.ndarray, float, float]:
        pos = np.asarray(system.pos, dtype=float)
        quat = getattr(system, "quat", None)
        if quat is not None and len(quat) == len(pos):
            return pos + D_HB * quat_to_a1(np.asarray(quat, float)), self.r_lo, self.r_hi
        return pos, self.r_lo_com, self.r_hi_com

    def pair_distances(self, system, pairs: np.ndarray) -> np.ndarray:
        sites, _, _ = self._sites(system)
        delta = _pbc_xy(sites[pairs[:, 1]] - sites[pairs[:, 0]], system.box)
        return np.linalg.norm(delta, axis=1)

    def guard_values(self, system) -> List[float]:
        """[max bond, min bond, min excv ratio, max | |q| - 1 |, T_trans] (nan if unavailable)."""
        pos = np.asarray(system.pos, dtype=float)
        quat = getattr(system, "quat", None)
        vel = getattr(system, "vel", None)
        bond_max = bond_min = excv = quat_dev = temp = float("nan")
        if quat is not None and len(quat) == len(pos):
            quat = np.asarray(quat, float)
            quat_dev = float(np.abs(np.linalg.norm(quat, axis=1) - 1).max())
            a1, a2 = quat_axes(quat)
            site = pos - 0.34 * a1 + 0.3408 * a2
            base = pos + D_HB * a1
            bond_max, bond_min = 0.0, np.inf
            bonded = np.zeros((len(pos), len(pos)), dtype=bool)
            for st in self.strands:
                d = np.linalg.norm(_pbc_xy(site[st[1:]] - site[st[:-1]], system.box), axis=1)
                bond_max, bond_min = max(bond_max, float(d.max())), min(bond_min, float(d.min()))
                bonded[st[1:], st[:-1]] = bonded[st[:-1], st[1:]] = True
            off = ~np.eye(len(pos), dtype=bool)
            excv = min(
                _min_dist(site, site, system.box, off & ~bonded) / EXCV_SIGMA["bb"],
                _min_dist(base, base, system.box, off) / EXCV_SIGMA["base"],
                _min_dist(site, base, system.box, off) / EXCV_SIGMA["bb_base"],
            )
        if vel is not None and len(vel) == len(pos):
            mobile = [i for i in range(len(pos)) if i not in self.frozen]
            v = np.asarray(vel, float)[mobile]
            temp = float(self.mass * np.sum(v * v) / (3 * len(mobile)))
        return [bond_max, bond_min, excv, quat_dev, temp]

    def check_guard(self, values: List[float], system) -> None:
        """Raise UnphysicalFrame if a guard value is outside its limit."""
        bond_max, bond_min, excv, quat_dev, temp = values
        problems = []
        if bond_max == bond_max and bond_max > self.guard_bond:
            problems.append(f"backbone bond {bond_max:.3f} SU > {self.guard_bond}")
        if bond_min == bond_min and bond_min < self.guard_bond_min:
            problems.append(f"backbone bond {bond_min:.3f} SU < {self.guard_bond_min}")
        if excv == excv and excv < self.guard_excv:
            problems.append(f"site overlap: distance/sigma {excv:.3f} < {self.guard_excv}")
        if quat_dev == quat_dev and quat_dev > self.guard_quat:
            problems.append(f"quaternion norm deviates by {quat_dev:.2e} > {self.guard_quat}")
        if temp == temp and not (self.guard_temp[0] <= temp <= self.guard_temp[1]):
            problems.append(f"kinetic temperature {temp:.3f} outside {self.guard_temp}")
        if problems:
            where = getattr(system, "config", None)
            raise UnphysicalFrame(
                "unphysical frame " + str(where) + ": " + "; ".join(problems)
            )

    def separation_distance(self, pos: np.ndarray, box) -> float:
        """Segment centre-of-mass distance, or the smallest inter-strand centre distance."""
        if self.separation == "strands":
            a, b = self.strands[0], self.strands[1]
            mask = np.ones((len(a), len(b)), dtype=bool)
            return _min_dist(pos[a], pos[b], box, mask)
        return float(np.linalg.norm(_pbc_xy(pos[self.s1].mean(0) - pos[self.s2].mean(0), box)))

    def combine(self, n_block: float, n_other: float) -> float:
        """Pair term of lambda: the opening of the block."""
        return n_block

    def calculate(self, system) -> List[float]:
        """Calculate the order parameter."""
        sites, r_lo, r_hi = self._sites(system)
        pos = np.asarray(system.pos, dtype=float)

        def n_open(pairs):
            delta = _pbc_xy(sites[pairs[:, 1]] - sites[pairs[:, 0]], system.box)
            return float(ramp(np.linalg.norm(delta, axis=1), r_lo, r_hi, self.tail).sum())

        n_block = n_open(self.pairs)
        n_other = n_open(self.pairs_other)
        d_seg = self.separation_distance(pos, system.box)
        lam = self.sign * (self.combine(n_block, n_other) + self.scale * max(0.0, d_seg - self.d_c))
        z1 = float(pos[self.s1, 2].mean())
        out = [lam, n_block, d_seg, n_other, z1]
        if self.strands is not None:
            gv = self.guard_values(system)
            if self.guard:
                self.check_guard(gv, system)
            out += gv
        return out


def _end_state(n_open, lengths, mode, threshold):
    """Which block defines the end state of a frame (1-based), 0 if none.

    mode "min" (binding): the block with the fewest open pairs when it has
    at most ``threshold`` open pairs; mode "max" (opening): the block with the
    most open pairs when at least ``threshold`` of its pairs are open
    (threshold as a fraction of the block when < 1, else in pairs).
    """
    if mode == "min":
        k = int(np.argmin(n_open))
        lim = threshold * lengths[k] if threshold < 1.0 else threshold
        return float(k + 1) if n_open[k] <= lim else 0.0
    k = int(np.argmax(n_open))
    lim = threshold * lengths[k] if threshold < 1.0 else threshold
    return float(k + 1) if n_open[k] >= lim else 0.0


class AnyBlockBinding(BlockOpening):
    """Binding of either block: lambda = sign * [min(n_open(pairs), n_open(pairs_other)) + separation term].

    With sign = -1 lambda grows while the free strand approaches and one of the
    blocks pairs up; state B (one block bound) is lambda >= -0.8, state A (free
    strand) is set from an equilibrium MD of the unbound strand. Use it with
    separation = "strands" so that the approach of the strands is part of lambda.
    Returns [lambda, end_state, n_open(pairs), d_sep, n_open(pairs_other), z1, guards]:
    end_state = 1 when `pairs` is the bound block, 2 when `pairs_other` is, 0 when
    neither has at most `end_threshold` open pairs (default 1.0).
    """

    mode = "min"

    def __init__(
        self,
        pairs: Sequence[Sequence[int]],
        segment1: Sequence[int],
        segment2: Sequence[int],
        pairs_other: Optional[Sequence[Sequence[int]]] = None,
        r_lo: float = 0.6,
        r_hi: float = 1.4,
        tail: float = 0.1,
        r_lo_com: float = 1.3,
        r_hi_com: float = 2.1,
        d_c: float = 1.2,
        scale: float = 1.0,
        strands: Optional[Sequence[Sequence[int]]] = None,
        frozen: Optional[Sequence[int]] = None,
        guard: bool = False,
        guard_bond: float = 1.0,
        guard_bond_min: float = 0.5,
        guard_excv: float = 0.85,
        guard_quat: float = 1e-6,
        guard_temp: Optional[Sequence[float]] = None,
        temperature: float = 0.1,
        mass: float = 3.1575,
        sign: float = 1.0,
        separation: str = "segment",
        description: str = "Binding of either block + strand separation",
        end_threshold: float = 1.0,
    ):
        # explicit arguments: infretis picks the constructor arguments out of the
        # toml by name (``*args, **kwargs`` would get none)
        super().__init__(
            pairs, segment1, segment2, pairs_other=pairs_other, r_lo=r_lo, r_hi=r_hi, tail=tail,
            r_lo_com=r_lo_com, r_hi_com=r_hi_com, d_c=d_c, scale=scale, strands=strands, frozen=frozen,
            guard=guard, guard_bond=guard_bond, guard_bond_min=guard_bond_min, guard_excv=guard_excv,
            guard_quat=guard_quat, guard_temp=guard_temp, temperature=temperature, mass=mass, sign=sign,
            separation=separation, description=description,
        )
        self.end_threshold = float(end_threshold)

    def combine(self, n_block: float, n_other: float) -> float:
        return min(n_block, n_other)

    def calculate(self, system) -> List[float]:
        out = super().calculate(system)
        n_open = [out[1], out[3]]
        end = _end_state(n_open, [len(self.pairs), len(self.pairs_other)], self.mode, self.end_threshold)
        return [out[0], end] + out[1:]


class EitherBlockOpening(AnyBlockBinding):
    """Opening of either block: lambda = sign * [max(n_open(pairs), n_open(pairs_other)) + separation term].

    The counterpart of AnyBlockBinding for a run with two end states that
    starts from the fully bound complex: lambda grows as soon as one of the
    two blocks opens. end_state = 1 when `pairs` opened, 2 when `pairs_other`
    did (at least `end_threshold` of its pairs open, default 0.8).
    """

    mode = "max"

    def __init__(
        self,
        pairs: Sequence[Sequence[int]],
        segment1: Sequence[int],
        segment2: Sequence[int],
        pairs_other: Optional[Sequence[Sequence[int]]] = None,
        r_lo: float = 0.6,
        r_hi: float = 1.4,
        tail: float = 0.1,
        r_lo_com: float = 1.3,
        r_hi_com: float = 2.1,
        d_c: float = 1.2,
        scale: float = 1.0,
        strands: Optional[Sequence[Sequence[int]]] = None,
        frozen: Optional[Sequence[int]] = None,
        guard: bool = False,
        guard_bond: float = 1.0,
        guard_bond_min: float = 0.5,
        guard_excv: float = 0.85,
        guard_quat: float = 1e-6,
        guard_temp: Optional[Sequence[float]] = None,
        temperature: float = 0.1,
        mass: float = 3.1575,
        sign: float = 1.0,
        separation: str = "segment",
        description: str = "Opening of either block + segment separation",
        end_threshold: float = 0.8,
    ):
        # explicit arguments: infretis picks the constructor arguments out of the
        # toml by name (``*args, **kwargs`` would get none)
        super().__init__(
            pairs, segment1, segment2, pairs_other=pairs_other, r_lo=r_lo, r_hi=r_hi, tail=tail,
            r_lo_com=r_lo_com, r_hi_com=r_hi_com, d_c=d_c, scale=scale, strands=strands, frozen=frozen,
            guard=guard, guard_bond=guard_bond, guard_bond_min=guard_bond_min, guard_excv=guard_excv,
            guard_quat=guard_quat, guard_temp=guard_temp, temperature=temperature, mass=mass, sign=sign,
            separation=separation, description=description,
        )
        self.end_threshold = float(end_threshold)

    def combine(self, n_block: float, n_other: float) -> float:
        return max(n_block, n_other)


class MultiBlockOpening(BlockOpening):
    """Several blocks at once (a run with many end states).

    lambda = sign * [combine_k n_open(block_k) + separation term], with
    combine = min ("binding of any block", use sign = -1 from the free
    strand) or max ("opening of any block", sign = +1 from the bound
    complex).  Returns [lambda, end_state, n_open(block_1), ...,
    n_open(block_N), d_sep, z_com(segment1 of block_1)] plus the guard
    columns; end_state (1-based block number, 0 = none) tells which end
    state a frame belongs to, see `_end_state` and `end_threshold`.
    """

    def __init__(self, blocks, mode="min", end_threshold=None, **kwargs):
        kwargs.setdefault("pairs", blocks[0])
        kwargs.setdefault("segment1", [min(p[0] for p in blocks[0]), max(p[0] for p in blocks[0])])
        kwargs.setdefault("segment2", [min(p[1] for p in blocks[0]), max(p[1] for p in blocks[0])])
        super().__init__(**kwargs)
        self.blocks = [np.array(b, dtype=int) - 1 for b in blocks]
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.mode = mode
        self.end_threshold = float(end_threshold if end_threshold is not None else (1.0 if mode == "min" else 0.8))

    def calculate(self, system) -> List[float]:
        sites, r_lo, r_hi = self._sites(system)
        pos = np.asarray(system.pos, dtype=float)
        n_open = []
        for pairs in self.blocks:
            delta = _pbc_xy(sites[pairs[:, 1]] - sites[pairs[:, 0]], system.box)
            n_open.append(float(ramp(np.linalg.norm(delta, axis=1), r_lo, r_hi, self.tail).sum()))
        d_seg = self.separation_distance(pos, system.box)
        pair_term = min(n_open) if self.mode == "min" else max(n_open)
        lam = self.sign * (pair_term + self.scale * max(0.0, d_seg - self.d_c))
        end = _end_state(n_open, [len(b) for b in self.blocks], self.mode, self.end_threshold)
        out = [lam, end] + n_open + [d_seg, float(pos[self.s1, 2].mean())]
        if self.strands is not None:
            gv = self.guard_values(system)
            if self.guard:
                self.check_guard(gv, system)
            out += gv
        return out


class ForbiddenState(RuntimeError):
    """A frame entered another state of the rate scheme: the trial is rejected (status UNP), the run goes on."""

    reject = True


class ForbiddenStates(OrderParameter):
    """The order parameter of a run plus the safeguard of the designer.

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
