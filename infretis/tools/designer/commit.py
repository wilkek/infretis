"""λ_B check: do the paths that reach λ_B get committed before they get there?

The step between infinit's short rounds and the production round. λ_B is the
edge of state B toward A (the lowest λ of B's own MD), so B's MD came back to B
from every value beyond it. The check asks whether the paths that come from A are
committed there as well, from the crossing probability of the rounds before
production (the P_cross infinit placed the production interfaces from):

    P(λ_B | λ) = P_cross(λ_B) / P_cross(λ)

is the share of the paths crossing λ that go on to λ_B before they return to A.
λ_90 is the lowest λ from which this is at least 90 %. When λ_90 lies well below
λ_B, the paths are committed before they reach λ_B and the rate does not depend
on where exactly λ_B lies. When P_cross still falls right up to λ_B, the paths
that reach λ_B only just make it: λ_B lies on the barrier.

During the short rounds the check uses the P_cross of the rounds so far
(last_infretis_pcross.txt); from the production round on, the one the production
interfaces were placed from (combo_<n-1>_pcross.txt, kept by infinit; for a run
whose infinit did not keep it, computed once from combo_<n-1>.toml/.txt).
Nothing here changes λ_B.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from typing import Any, Dict, Optional, Tuple

import numpy as np
import tomli

LEVEL = 0.9          # P(λ_B | λ) that counts as committed
# λ_B - λ_90 compared with what a P_cross that falls evenly (exponentially) from λ_A to λ_B would give:
# ln(1/LEVEL) / ln(1/P(λ_B)) of the λ range. That many times more: the paths are committed before λ_B
FLAT_OK = 5.0        # committed
FLAT_MIN = 1.5       # below: P_cross falls at λ_B as fast as on average (not committed)


def check(x, p, lam_a: float, lam_b: float, level: float = LEVEL) -> Dict[str, Any]:
    """The check on one P_cross curve (x ascending, p = P_cross(x), λ oriented from A to B)."""
    x, p = np.asarray(x, float), np.asarray(p, float)
    keep = p > 0
    x, p = x[keep], p[keep]
    span = abs(lam_b - lam_a) or 1.0
    out: Dict[str, Any] = {"lambda_a": lam_a, "lambda_b": lam_b, "level": level}
    if not len(x):
        return {**out, "verdict": "no data", "text": "no crossing probability yet"}
    out["lambda_max"] = float(x[-1])
    if x[-1] < lam_b - 1e-9:
        return {**out, "verdict": "not reached",
                "text": f"no path got to λ_B = {lam_b:g} yet (furthest λ {x[-1]:.3f}): nothing to check yet"}
    p_b = float(np.interp(lam_b, x, p))
    out["p_b"] = p_b

    def lam_at(f: float) -> float:
        # P_cross does not increase: the lowest λ from which P(λ_B | λ) = p_b / P(λ) >= f
        ok = p <= p_b / f * (1 + 1e-12)
        return float(x[int(np.argmax(ok))]) if ok.any() else lam_b

    l90, l50 = lam_at(level), lam_at(0.5)
    margin = (lam_b - l90) / span
    p_a = float(np.interp(lam_a, x, p)) if x[0] <= lam_a else 1.0
    even = np.log(1.0 / level) / max(np.log(max(p_a, p_b) / p_b), 1e-12)   # margin of an even decay
    flat = margin / even if even > 0 else float("inf")
    out.update({"lambda_90": l90, "lambda_50": l50, "margin": margin, "flattening": flat})
    if p_b >= p_a * level:
        out["verdict"] = "no decay"
        out["text"] = "P_cross has not decayed between λ_A and λ_B: nothing to check"
        return out
    if flat >= FLAT_OK:
        out["verdict"] = "committed"
        out["text"] = (f"from λ = {l90:.3f} on, ≥ {level:.0%} of the paths go on to λ_B (50 % from {l50:.3f}): "
                       f"they are committed {100 * margin:.0f} % of the λ range before λ_B, "
                       f"{flat:.0f} × further than with an even decay of P_cross")
    elif flat >= FLAT_MIN:
        out["verdict"] = "borderline"
        out["text"] = (f"P(λ_B | λ) reaches {level:.0%} only at λ = {l90:.3f}, just before λ_B = {lam_b:g} "
                       f"(50 % from {l50:.3f}): λ_B lies near the end of the barrier")
    else:
        out["verdict"] = "not committed"
        out["text"] = (f"P_cross still falls right up to λ_B = {lam_b:g} (half of the paths crossing λ = {l50:.3f} "
                       f"get there): the paths that reach λ_B only just make it, so the rate depends on where λ_B lies")
    return out


def _read(path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    try:
        a = np.loadtxt(path, ndmin=2)
    except (OSError, ValueError):
        return None
    return (a[:, 0], a[:, 1]) if a.size and a.shape[1] >= 2 else None


def pre_production_pcross(tdir: str, n_rounds: int) -> Optional[str]:
    """combo_<n-1>_pcross.txt: P_cross of the rounds before production (computed once if infinit did not keep it)."""
    k = n_rounds - 1
    keep = os.path.join(tdir, f"combo_{k}_pcross.txt")
    if os.path.isfile(keep):
        return keep
    toml, data = os.path.join(tdir, f"combo_{k}.toml"), os.path.join(tdir, f"combo_{k}.txt")
    if not (os.path.isfile(toml) and os.path.isfile(data)):
        return None
    from inftools.tistools.path_weights import get_path_weights

    with tempfile.TemporaryDirectory() as tmp:
        outp = os.path.join(tmp, "pcross.txt")
        get_path_weights(toml=toml, data=data, out=os.path.join(tmp, "w.txt"), nskip=0, plotP=False,
                         outP=outp, overw=True)
        part = keep + f".{os.getpid()}.tmp"
        shutil.copyfile(outp, part)
        os.replace(part, keep)
    return keep


def run_check(tdir: str, cfg: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The λ_B check of a run directory (None: no crossing probability yet)."""
    if cfg is None:
        with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
            cfg = tomli.load(fh)
    inf = cfg.get("infinit") or {}
    rounds = inf.get("steps_per_iter") or []
    cstep = int(inf.get("cstep", -1))
    intf = (cfg.get("simulation") or {}).get("interfaces") or []
    if len(intf) < 2:
        return None
    production = len(rounds) > 1 and cstep >= len(rounds) - 1
    path, stage = None, f"rounds so far ({max(cstep, 0)} of {max(len(rounds) - 1, 0)} short rounds done)"
    if production:
        try:
            path = pre_production_pcross(tdir, len(rounds))
        except Exception as exc:   # an analysis must not break the status
            return {"verdict": "error", "text": f"could not compute the P_cross before production: {exc}"}
        stage = "before production"
    if path is None:
        path = os.path.join(tdir, "last_infretis_pcross.txt")
        if production:
            stage = "production (no P_cross of the rounds before it: the current one)"
    xp = _read(path)
    if xp is None:
        return None
    res = check(xp[0], xp[1], float(intf[0]), float(intf[-1]))
    res.update({"stage": stage, "source": os.path.basename(path), "final": production and path.endswith("_pcross.txt")})
    return res
