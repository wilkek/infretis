"""Order parameter for the dissociation of an oxDNA duplex (infretis).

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
