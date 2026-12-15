"""Full-cell MTK NPT integrator for exact NPT path sampling with ASE.

Plain ``ase.md.nose_hoover_chain.MTKNPT`` (ASE 3.29) inside the
ase_external engine has two problems. Both are fixed by ``ExactMTKNPT``,
which the engine selects with ``integrator = "exact-mtk"``.

1. Barostat degrees of freedom. ASE's full-cell barostat thermostats the
   cell momentum p_g as 9 degrees of freedom (chain force
   sum(p_g^2)/W - 9 kT). But p_g starts at zero and its force is
   symmetric, so p_g stays symmetric and has 6 independent components.
   The chain then drives sum(p_g^2)/W towards 9 kT instead of the 6 kT of
   equipartition: the cell shape and volume fluctuate too hot and no
   extended canonical density is stationary. ``ExactMTKNPT`` counts 6
   (``_cell_dof`` and the first chain mass R_0 = 6 kT pdamp^2).

2. State reset. Every MD segment creates a new integrator with
   p_g = p_eta = p_xi = 0, so shooting points are not drawn from the
   stationary density and a segment continued from a stored frame restarts
   the barostat. Here the extended momenta travel with every frame in
   ``atoms.info`` (``mtk_p_g`` 9 values, ``mtk_p_eta``, ``mtk_p_xi``).
   They are drawn from their Gaussians at a shooting point (``draw_state``)
   together with the Maxwell-Boltzmann particle velocities, and negated
   with the velocities when a frame is reversed. A segment that starts
   from a frame without the keys (e.g. initial paths from plain MD) draws
   them.

With these, rho ~ exp(-beta [K + U + P V + sum(p_g^2)/2W
+ sum p_eta^2/2Q + sum p_xi^2/2R]) is the stationary density of the
extended momenta (the chain positions eta, xi do not enter the dynamics
and are set to 0), and the shooting move satisfies detailed balance with
the standard acceptance rule.

MTK assumes 3N particle degrees of freedom (no centre-of-mass constraint):
use ``zero_momentum = false`` in ``[simulation.tis_set]``.
"""

from typing import Any, Dict

import numpy as np
from ase import units
from ase.md.nose_hoover_chain import MTKNPT

KEYS = ("mtk_p_g", "mtk_p_eta", "mtk_p_xi")
DAMP_KEYS = ("mtk_tdamp_fs", "mtk_pdamp_fs")


class ExactMTKNPT(MTKNPT):
    """MTKNPT with a symmetric (6 DOF) cell momentum and a carried state.

    The extended state is read from ``atoms.info`` when it is there and
    belongs to these damping times, otherwise it is drawn. Call
    ``export_state(atoms)`` before a frame is written.
    """

    def __init__(self, atoms, rng=None, **kwargs):
        super().__init__(atoms, **kwargs)
        baro = self._barostat
        if not hasattr(baro, "_cell_dof") or getattr(self, "mask", None):
            raise RuntimeError(
                "ExactMTKNPT relies on the internals of the full-cell "
                "MTKNPT of ASE 3.29, which this ASE version does not have."
            )
        baro._cell_dof = 6
        baro._R[0] = 6 * baro._kT * baro._pdamp**2
        self.state_source = "info"
        state = state_from_info(atoms.info, self)
        if state is None:
            state = draw_state(self, rng)
            self.state_source = "drawn"
        self.set_state(state)

    def set_state(self, state: Dict[str, Any]) -> None:
        """Set the extended momenta; the chain positions are set to 0."""
        self._p_g = np.array(state["mtk_p_g"], float).reshape(3, 3)
        self._thermostat._p_eta = np.array(state["mtk_p_eta"], float)
        self._barostat._p_xi = np.array(state["mtk_p_xi"], float)
        self._thermostat._eta = np.zeros(self._thermostat._tchain)
        self._barostat._xi = np.zeros(self._barostat._pchain)

    def get_state(self) -> Dict[str, Any]:
        """Return the extended momenta and the damping times."""
        return {
            "mtk_p_g": self._p_g.ravel().tolist(),
            "mtk_p_eta": self._thermostat._p_eta.tolist(),
            "mtk_p_xi": self._barostat._p_xi.tolist(),
            "mtk_tdamp_fs": self._thermostat._tdamp / units.fs,
            "mtk_pdamp_fs": self._barostat._pdamp / units.fs,
        }

    def export_state(self, atoms) -> None:
        """Write the extended state into atoms.info."""
        atoms.info.update(self.get_state())


def state_from_info(info: Dict[str, Any], dyn: ExactMTKNPT):
    """Return the extended state stored in info, or None if it must be drawn.

    A state drawn for other chain lengths or other damping times (other
    chain and cell masses) does not belong to this dynamics.
    """
    if not all(key in info for key in KEYS):
        return None
    state = {key: np.atleast_1d(np.asarray(info[key], float)) for key in KEYS}
    if (
        state["mtk_p_g"].size != 9
        or state["mtk_p_eta"].size != dyn._thermostat._tchain
        or state["mtk_p_xi"].size != dyn._barostat._pchain
    ):
        return None
    for key, tau in zip(
        DAMP_KEYS, (dyn._thermostat._tdamp, dyn._barostat._pdamp)
    ):
        tau_fs = tau / units.fs
        if key not in info or abs(float(info[key]) - tau_fs) > 1e-6 * tau_fs:
            return None
    return state


def draw_state(dyn: ExactMTKNPT, rng=None) -> Dict[str, Any]:
    """Draw the extended momenta from their stationary Gaussians.

    p_g is symmetric: variance W kT on the diagonal and W kT / 2 for each
    off-diagonal pair; p_eta_j has variance Q_j kT and p_xi_j R_j kT.
    """
    rng = rng or np.random.default_rng()
    kT, W = dyn._kT, dyn._barostat.W
    p_g = rng.normal(0.0, np.sqrt(W * kT / 2), (3, 3))
    p_g = np.triu(p_g, 1)
    p_g = p_g + p_g.T
    p_g[np.diag_indices(3)] = rng.normal(0.0, np.sqrt(W * kT), 3)
    return {
        "mtk_p_g": p_g.ravel(),
        "mtk_p_eta": rng.normal(0.0, np.sqrt(dyn._thermostat._Q * kT)),
        "mtk_p_xi": rng.normal(0.0, np.sqrt(dyn._barostat._R * kT)),
    }


def redraw_state(atoms, settings: Dict[str, Any], rng=None) -> None:
    """Write a freshly drawn extended state into atoms.info."""
    for key in KEYS + DAMP_KEYS:
        atoms.info.pop(key, None)
    dyn = ExactMTKNPT(atoms, rng=rng, **settings)
    dyn.export_state(atoms)


def negate_state(info: Dict[str, Any]) -> None:
    """Negate the extended momenta in info (time reversal of a frame)."""
    for key in KEYS:
        if key in info:
            info[key] = (-np.asarray(info[key], float)).tolist()
