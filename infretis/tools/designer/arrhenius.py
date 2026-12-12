"""Arrhenius analysis of a temperature series (see ROADMAP.md, section 3).

All energies in eV, temperatures in K, rates in any unit (the prefactor gets the same unit).

- ``fit``: weighted least squares of ln k = ln k₀ − E_a/(k_B T); weights from the 1σ of the rates
  (σ_ln k = σ_k / k), or equal weights without errors. Returns E_a, ln k₀ with their covariance, R²
  and the reduced χ²; with ``scale_by_chi2`` (default) the covariance is scaled by χ²_red when it
  exceeds 1 (scatter larger than the error bars).
- ``predict``: rate and its 1σ (log-normal, from the covariance) at any temperature, e.g. the
  "fit" entry of the Rates page's temperature selector or the extrapolation into another phase.
- ``branching_pooled`` / ``branching_fit``: the two treatments of branching fractions of the SI:
  one inverse-variance pooled value per window, or ln[π/(1−π)] = c − ΔE/(k_B T).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

KB = 8.617333262145e-5      # eV/K


def _wls(x: np.ndarray, y: np.ndarray, sy: Optional[np.ndarray], scale_by_chi2: bool) -> Dict[str, Any]:
    """y = a + b x, weighted; returns a, b, covariance, R², chi2_red."""
    n = len(x)
    if n < 2:
        raise ValueError("need at least two temperatures")
    if len(set(np.round(x, 15))) < 2:
        raise ValueError("need at least two different temperatures")
    w = np.ones(n) if sy is None else 1.0 / np.asarray(sy, dtype=float) ** 2
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("errors must be finite and > 0")
    X = np.vstack([np.ones(n), x]).T
    A = X.T @ (w[:, None] * X)
    cov = np.linalg.inv(A)
    a, b = cov @ (X.T @ (w * y))
    res = y - (a + b * x)
    dof = n - 2
    chi2 = float(np.sum(w * res**2))
    chi2_red = chi2 / dof if dof > 0 else float("nan")
    if sy is None:
        # no error bars: the scatter is the only error estimate
        cov = cov * (chi2_red if dof > 0 else np.nan)
    elif scale_by_chi2 and dof > 0 and chi2_red > 1:
        cov = cov * chi2_red
    ybar = np.sum(w * y) / np.sum(w)
    ss_tot = float(np.sum(w * (y - ybar) ** 2))
    r2 = 1 - chi2 / ss_tot if ss_tot > 0 else float("nan")
    return {"a": float(a), "b": float(b), "cov": cov, "r2": float(r2), "chi2_red": chi2_red, "n": n}


def fit(T: Sequence[float], k: Sequence[float], sigma: Optional[Sequence[Optional[float]]] = None,
        scale_by_chi2: bool = True, kb: float = KB) -> Dict[str, Any]:
    """Arrhenius fit of rates k(T) with optional absolute 1σ errors. Rates must be > 0.
    ``kb``: Boltzmann constant in energy / temperature unit (default eV/K; 1 for reduced units, then E_a is
    E_a/k_B in the temperature unit)."""
    T = np.asarray(T, dtype=float)
    k = np.asarray(k, dtype=float)
    if np.any(k <= 0) or np.any(T <= 0):
        raise ValueError("rates and temperatures must be > 0")
    sy = None
    if sigma is not None and all(s is not None and s > 0 for s in sigma):
        sy = np.asarray(sigma, dtype=float) / k
    r = _wls(1.0 / (kb * T), np.log(k), sy, scale_by_chi2)
    cov = r["cov"]
    return {"Ea": -r["b"], "Ea_err": float(np.sqrt(cov[1, 1])), "lnk0": r["a"], "lnk0_err": float(np.sqrt(cov[0, 0])),
            "k0": float(np.exp(r["a"])), "cov_lnk0_Ea": float(-cov[0, 1]), "r2": r["r2"], "chi2_red": r["chi2_red"],
            "n": r["n"], "T_range": [float(T.min()), float(T.max())], "weighted": sy is not None, "kb": kb,
            "_cov": cov.tolist()}


def predict(f: Dict[str, Any], T: float) -> Dict[str, Any]:
    """Rate at temperature T from a fit, with log-normal 1σ band and whether T is an extrapolation."""
    x = 1.0 / (f.get("kb", KB) * float(T))
    lnk = f["lnk0"] - f["Ea"] * x
    cov = np.asarray(f["_cov"])
    J = np.array([1.0, x])                 # d lnk / d(a, b), b = −E_a
    s = float(np.sqrt(J @ cov @ J)) if np.all(np.isfinite(cov)) else float("nan")
    lo, hi = f["T_range"]
    return {"T": float(T), "k": float(np.exp(lnk)), "k_lo": float(np.exp(lnk - s)), "k_hi": float(np.exp(lnk + s)),
            "sigma_lnk": s, "extrapolated": not (lo <= T <= hi)}


def branching_pooled(pi: Sequence[float], sigma: Sequence[float]) -> Dict[str, float]:
    """Inverse-variance weighted mean of branching fractions over a temperature window."""
    pi = np.asarray(pi, dtype=float)
    w = 1.0 / np.asarray(sigma, dtype=float) ** 2
    m = float(np.sum(w * pi) / np.sum(w))
    return {"pi": m, "pi_err": float(np.sqrt(1.0 / np.sum(w))),
            "chi2_red": float(np.sum(w * (pi - m) ** 2) / (len(pi) - 1)) if len(pi) > 1 else float("nan")}


def branching_fit(T: Sequence[float], pi: Sequence[float], sigma: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """ln[π/(1−π)] = c − ΔE/(k_B T): ΔE = barrier of the channel minus that of the competing one(s).
    ΔE compatible with 0 means: one branching fraction for the whole window."""
    T = np.asarray(T, dtype=float)
    pi = np.asarray(pi, dtype=float)
    if np.any((pi <= 0) | (pi >= 1)):
        raise ValueError("branching fractions must lie strictly between 0 and 1")
    y = np.log(pi / (1 - pi))
    sy = None if sigma is None else np.asarray(sigma, dtype=float) / (pi * (1 - pi))
    r = _wls(1.0 / (KB * T), y, sy, True)
    dE, dE_err = -r["b"], float(np.sqrt(r["cov"][1, 1]))
    return {"dE": dE, "dE_err": dE_err, "c": r["a"], "r2": r["r2"], "chi2_red": r["chi2_red"],
            "zero_within_error": bool(abs(dE) <= dE_err)}
