"""Predictive power of collective variables in a RETIS run (ROADMAP steps 4/5), scored with cv-profet.

For an interface λ_c, every path that crosses it contributes its CV values at the frame where it first crosses
λ_c, its WHAM path weight and whether it is reactive (its maximum reaches λ_r, by default λ_B). cv-profet's
``compute_predictive_capacity`` turns the weighted reactive / unreactive distributions of a CV into its
predictive capacity T_A = 1 - overlap (1: the CV value at λ_c tells which paths will react). A CV that knows
nothing still scores T_A ≈ P_A (the weighted fraction of reactive paths at λ_c), so the page ranks by the skill
K = (T_A - P_A) / (1 - P_A): 0 for a useless CV and 1 for a perfect one at every λ_c. The noise level per λ_c is
T_A of the best CV with the reactive flags shuffled (finite-sample overfitting of the smoothing).

CVs: the columns of the run's order data besides λ (InfRETISsimo's order parameters write the open pairs of
both blocks, the segment distance, a height and guard values for oxDNA). These are stored for every path of the
run, also after its frames were released, so the analysis covers all paths ever sampled.

The paths and weights are the ones of the rate analysis (pages.run_wham): in the setup rounds all rounds so far
combined, in production the production round. cv-profet is found through [settings] cv_profet_dir, the
environment variable CV_PROFET_ROOT, or next to InfRETISsimo's checkout (``../cv-profet``).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

RESULT = "predictive.json"
MAX_PROFILE = 200        # points of a reactive / unreactive density sent to the page
N_SHUFFLE = 3            # shuffles of the outcomes for the noise level of T_A


def cv_profet_dir(system: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Folder of the cv-profet checkout (the one with ppa/), or None."""
    cands = [((system or {}).get("settings") or {}).get("cv_profet_dir"), os.environ.get("CV_PROFET_ROOT")]
    here = os.path.dirname(os.path.abspath(__file__))
    # <checkout>/infretis/tools/designer -> <checkout>/.. /cv-profet
    cands.append(os.path.normpath(os.path.join(here, "..", "..", "..", "..", "cv-profet")))
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "ppa", "core.py")):
            return os.path.abspath(c)
    return None


def _ppa(system: Optional[Dict[str, Any]] = None):
    root = cv_profet_dir(system)
    if root is None:
        raise RuntimeError("cv-profet not found: set [settings] cv_profet_dir or CV_PROFET_ROOT to its checkout "
                           "(https://github.com/wilkek/cv-profet)")
    if root not in sys.path:
        sys.path.insert(0, root)
    from ppa.core import compute_predictive_capacity  # pylint: disable=import-error,import-outside-toplevel

    return compute_predictive_capacity


def crossing_rows(store, pn: int, thresholds: List[float], order_file, with_index: bool = False) -> Dict[int, Any]:
    """{index of threshold: the order-data row (λ first) where path pn first reaches it}, with_index: (row, number
    of that phase point in the path); reads the path's block only as far as needed."""
    beg, end = store.record(pn).order
    order_file.seek(beg)
    todo = sorted(range(len(thresholds)), key=lambda i: thresholds[i])
    out: Dict[int, List[float]] = {}
    k = 0
    frame = 0
    pos = beg
    while pos < end and k < len(todo):
        line = order_file.readline()
        if not line:
            break
        pos += len(line)
        if line.startswith(b"#"):
            continue
        tok = line.split()
        if len(tok) < 2:
            continue
        lam = float(tok[1])
        while k < len(todo) and lam >= thresholds[todo[k]]:
            row = [float(t) for t in tok[1:]]
            out[todo[k]] = (row, frame) if with_index else row
            k += 1
        frame += 1
    return out


def _weights(work: str, toml: str, data: str) -> np.ndarray:
    """(path number, max λ, weight) of the plus-ensemble paths (inftools get_path_weights)."""
    from inftools.tistools.path_weights import get_path_weights

    out = os.path.join(work, "path_weights.txt")
    with contextlib.redirect_stdout(io.StringIO()):
        get_path_weights(toml=toml, data=data, out=out, nskip=0, overw=True)
    return np.atleast_2d(np.loadtxt(out))


PPA_DEFAULTS = {"sg_window_frac": 1.0 / 25.0, "sg_polyorder": 2, "sg_grid": 1200, "n_hist_bins": 50,
                "grid_expand_factor": 1.5, "max_unique": 50}
PPA_HELP = {
    "sg_window_frac": "Savitzky-Golay window as a fraction of the grid (cv-profet sg_window_frac, default 1/25 = 0.04): "
                      "wider smooths the reactive and unreactive distributions more (less noise, less detail).",
    "sg_polyorder": "Polynomial order of the Savitzky-Golay filter (cv-profet sg_polyorder, default 2).",
    "sg_grid": "Grid points of the smoothed distributions (cv-profet sg_grid, default 1200).",
    "n_hist_bins": "Bins of the raw histograms (cv-profet n_hist_bins, default 50; shown for comparison only).",
    "grid_expand_factor": "The grid spans this factor times the range of the CV values (cv-profet grid_expand_factor, default 1.5).",
    "max_unique": "A CV with at most this many different whole-number values counts as discrete (exact sum instead of "
                  "smoothing; cv-profet max_unique, default 50).",
}


def ppa_kwargs(ppa: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """cv-profet's keyword arguments from the page's settings (empty or invalid: the defaults)."""
    out = {}
    for k, d in PPA_DEFAULTS.items():
        v = (ppa or {}).get(k)
        if v in (None, ""):
            continue
        try:
            v = type(d)(float(v)) if isinstance(d, int) else float(v)
        except (TypeError, ValueError):
            continue
        if v > 0:
            out[k] = v
    return out


def pcross_curve(pw: np.ndarray, lam_a: float) -> Tuple[np.ndarray, np.ndarray]:
    """P_cross(λ) from the WHAM weights of the paths: the weighted share of the paths from λ_A whose maximum
    reaches λ (decreasing step function at the path maxima)."""
    mx, w = pw[:, 1], pw[:, 2]
    keep = mx >= lam_a
    mx, w = mx[keep], w[keep]
    if not len(mx) or w.sum() <= 0:
        return np.zeros(0), np.zeros(0)
    order = np.argsort(mx)
    mx, w = mx[order], w[order]
    p = np.cumsum(w[::-1])[::-1] / w.sum()      # p[i] = P(max >= mx[i])
    return mx, p


def resolve_lambda(spec: Any, curve: Tuple[np.ndarray, np.ndarray]) -> Tuple[float, Optional[float], str]:
    """(λ, P_cross at λ, how it was given) of a λ_c / λ_r spec: a number (λ, rounded to 3 decimals) or
    {"p": crossing probability} (the largest λ that the paths still reach with at least that probability)."""
    lam, p = curve
    if isinstance(spec, dict) and spec.get("p") not in (None, ""):
        q = float(spec["p"])
        if not 0 < q <= 1:
            raise ValueError(f"crossing probability {q}: between 0 and 1")
        ok = np.nonzero(p >= q)[0]
        if not len(ok):
            raise ValueError(f"no λ is crossed with probability {q:g}")
        x = float(lam[ok[-1]])
        return round(x, 3), float(p[ok[-1]]), f"P_cross = {q:g}"
    x = round(float(spec["lambda"] if isinstance(spec, dict) else spec), 3)
    i = np.searchsorted(lam, x, side="left")
    return x, (float(p[i]) if i < len(p) else 0.0), "λ"


def analyse(system: Dict[str, Any], tdir: str, lambda_r: Any = None, lambda_c: Optional[List[Any]] = None,
            ppa: Optional[Dict[str, Any]] = None, progress: Callable[[str], None] = lambda s: None,
            write: bool = True) -> Dict[str, Any]:
    """T_A of every CV at every λ_c (paths crossing it) for reaching λ_r; writes predictive.json in the run.

    lambda_c: list of λ values or {"p": crossing probability} (default: the run's current interfaces below λ_r);
    lambda_r: one such value (default λ_B). CVs: the run's order-data columns, the CV-library columns where a
    path has them, and the values cached by the evaluation afterwards (cvs.py) for the paths it covered.
    """
    import tomli

    from infretis.classes.packedstore import PackedStore
    from infretis.tools.designer import cvs as cvlib
    from infretis.tools.designer import pages

    compute = _ppa(system)
    kw = ppa_kwargs(ppa)
    t0 = time.time()
    tdir = os.path.abspath(tdir)   # the WHAM input is written to a scratch folder: load_dir must not be relative
    combo = pages.setup_combination(tdir)
    picked = None if combo else pages.wham_input(tdir)
    if not combo and not picked:
        raise ValueError("too few paths for an analysis yet")
    work = tempfile.mkdtemp(prefix="designer_ppa_")
    try:
        if combo:
            what = combo["what"]
            cfg, _n = pages._combo_work(tdir, combo, work)   # pylint: disable=protected-access
        else:
            toml, data, what = picked
            cfg, _n = pages._wham_work(tdir, toml, data, work)   # pylint: disable=protected-access
        intf = [float(x) for x in cfg["simulation"]["interfaces"]]
        progress("path weights (WHAM)")
        pw = _weights(work, os.path.join(work, "all.toml"), os.path.join(work, "all.txt"))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    pw = pw[pw[:, 2] > 0]
    curve = pcross_curve(pw, intf[0])
    if lambda_r in (None, "", {}):
        lam_r, p_r, how_r = intf[-1], (resolve_lambda(intf[-1], curve)[1] if len(curve[0]) else None), "λ_B"
    else:
        lam_r, p_r, how_r = resolve_lambda(lambda_r, curve)
    with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
        run_cfg = tomli.load(fh)
    designer = run_cfg.get("designer") or {}
    cols = pages.order_columns(tdir, run_cfg)
    load = os.path.join(tdir, run_cfg["simulation"].get("load_dir", "load"))
    store = PackedStore(load, readonly=True)
    if lambda_c:
        lam_c, lam_c_p, lam_c_how = [], [], []
        for spec in lambda_c:
            x, pc, how = resolve_lambda(spec, curve)
            if x < lam_r and x not in lam_c:
                lam_c.append(x)
                lam_c_p.append(pc)
                lam_c_how.append(how)
        order = np.argsort(lam_c)
        lam_c = [lam_c[i] for i in order]
        lam_c_p = [lam_c_p[i] for i in order]
        lam_c_how = [lam_c_how[i] for i in order]
    else:
        # the interfaces the run uses now (the combined setup rounds have the union of all their interfaces)
        cur = os.path.join(tdir, "restart.toml") if os.path.isfile(os.path.join(tdir, "restart.toml")) else os.path.join(tdir, "infretis.toml")
        with open(cur, "rb") as fh:
            now = [float(x) for x in tomli.load(fh)["simulation"]["interfaces"]]
        lam_c = [c for c in now[:-1] if intf[0] - 1e-12 <= c < lam_r]
        lam_c_p = [resolve_lambda(c, curve)[1] if len(curve[0]) else None for c in lam_c]
        lam_c_how = ["interface"] * len(lam_c)
    if not lam_c:
        raise ValueError(f"no λ_c below λ_r = {lam_r:g}")
    # the CVs: fixed order-data columns, the CV-library columns (per path), the cached evaluations afterwards
    feats = [c["label"] for c in cols]
    cache = cvlib.load_cache(tdir)
    lib = [c["name"] for c in cvlib.normalize(system)] if system.get("cvs") else []
    for name in lib + [n for n in cache if n not in lib]:
        if name not in feats:
            feats.append(name)
    if not feats:
        raise ValueError("no CVs: the order data has no columns besides λ and the CV library is empty")
    fidx = {f: i for i, f in enumerate(feats)}
    odd = set(cvlib.odd_names(system))   # order-data values for the frame file's velocities: sign of the stored path below
    per = {i: {"x": [], "w": [], "r": []} for i in range(len(lam_c))}
    src = {f: {"order": 0, "cache": 0} for f in feats}
    n = len(pw)
    missing = 0
    with open(store.order_file, "rb") as of:
        for j, (pn, mx, w) in enumerate(pw):
            if j % 200 == 0:
                progress(f"reading the order data of the paths: {j} of {n}")
            pn = int(pn)
            real = store.aliases.get(pn, pn)
            if real not in store.records:   # order data kept also after a release
                missing += 1
                continue
            need = [c for c in lam_c if mx >= c]
            if not need:
                continue
            rows = crossing_rows(store, pn, need, of, with_index=True)
            for i, c in enumerate(lam_c):
                k = need.index(c) if c in need else None
                if k is None or k not in rows:
                    continue
                row, frame = rows[k]
                full = [0.0] + list(row)                  # as in order.txt: the time first
                x = np.full(len(feats), np.nan)
                lay = cvlib.row_cols(designer, full) if designer.get("cv_layouts") else {}
                base = min(lay.values()) if lay else len(full)
                for col in cols:
                    if col["col"] < base:
                        x[fidx[col["label"]]] = row[col["col"] - 1]
                flip = None
                for name, col in lay.items():
                    if name in fidx:
                        x[fidx[name]] = row[col - 1]
                        if name in odd:
                            if flip is None:
                                fr = store.frames(real)
                                flip = -1.0 if frame < len(fr) and fr[frame][2] else 1.0
                            x[fidx[name]] *= flip
                        src[name]["order"] += 1
                for name, ent in cache.items():
                    vals = ent["values"].get(real)
                    if vals is not None and frame < len(vals) and not np.isfinite(x[fidx[name]]):
                        x[fidx[name]] = vals[frame]
                        src[name]["cache"] += 1
                per[i]["x"].append(x)
                per[i]["w"].append(float(w))
                per[i]["r"].append(bool(mx >= lam_r))
    progress("scoring the CVs (cv-profet)")
    res: Dict[str, Any] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": what, "lambda_c": lam_c,
                           "lambda_c_p": lam_c_p, "lambda_c_how": lam_c_how, "lambda_r": lam_r, "lambda_r_p": p_r,
                           "lambda_r_how": how_r, "interfaces": intf, "cvs": feats, "n_paths": int(n), "missing": int(missing),
                           "ppa": {**PPA_DEFAULTS, **kw}, "levels": [],
                           "pcross": [[float(a), float(b)] for a, b in zip(*_thin_curve(curve))]}
    for i, c in enumerate(lam_c):
        X = np.array(per[i]["x"], dtype=float).reshape(-1, len(feats))
        W = np.array(per[i]["w"], dtype=float)
        R = np.array(per[i]["r"], dtype=bool)
        lvl: Dict[str, Any] = {"lambda_c": c, "p_cross": lam_c_p[i], "how": lam_c_how[i], "paths": int(len(W)),
                               "reactive": int(R.sum()), "scores": []}
        if len(W) < 10 or R.sum() < 2 or (~R).sum() < 2:
            lvl["note"] = "too few reactive or unreactive paths crossing this λ_c"
            res["levels"].append(lvl)
            continue
        for k, name in enumerate(feats):
            ok = np.isfinite(X[:, k])
            v, w, r = X[ok, k], W[ok], R[ok]
            if len(w) < 10 or r.sum() < 2 or (~r).sum() < 2 or np.ptp(v) == 0:
                continue
            w = w / w.sum()
            with contextlib.redirect_stdout(io.StringIO()):
                T, P, dbg = compute(v, w, r, **kw)
            entry = {"cv": name, "col": k + 2, "T": float(T), "P_A": float(P), "K": skill(T, P),
                     "mode": dbg.get("mode", "continuous"), "paths": int(len(w)), "reactive": int(r.sum())}
            entry["profile"] = _profile(dbg)
            lvl["scores"].append(entry)
        lvl["scores"].sort(key=lambda e: -(e["K"] if e["K"] is not None else -9))
        lvl["P_A"] = lvl["scores"][0]["P_A"] if lvl["scores"] else None
        if lvl["scores"]:   # noise level: the best CV with the outcomes shuffled (same weights)
            k = fidx[lvl["scores"][0]["cv"]]
            ok = np.isfinite(X[:, k])
            best, w, r = X[ok, k], W[ok] / W[ok].sum(), R[ok]
            rng = np.random.default_rng(N_SHUFFLE)
            tn = []
            for _ in range(N_SHUFFLE):
                perm = rng.permutation(len(r))
                with contextlib.redirect_stdout(io.StringIO()):
                    tn.append(float(compute(best, w[perm], r[perm], **kw)[0]))
            lvl["T_noise"] = float(np.mean(tn))
            lvl["K_noise"] = skill(lvl["T_noise"], lvl["P_A"])
        res["levels"].append(lvl)
    res["sources"] = src
    res["seconds"] = round(time.time() - t0, 1)
    if write:
        with open(os.path.join(tdir, RESULT), "w", encoding="utf-8") as fh:
            json.dump(res, fh)
    return res


def _thin_curve(curve, most: int = 300):
    lam, p = curve
    if len(lam) <= most:
        return lam, p
    idx = np.unique(np.linspace(0, len(lam) - 1, most).astype(int))
    return lam[idx], p[idx]


def skill(T: float, P_A: float) -> Optional[float]:
    """K = (T_A - P_A) / (1 - P_A): how much of what the outcome leaves open the CV decides (0 none, 1 all)."""
    T, P_A = float(T), float(P_A)
    return None if P_A >= 1 else (T - P_A) / (1 - P_A)


def _profile(dbg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Reactive / unreactive densities of cv-profet's debug output as its OVERLAP plot shows them: shape only, each
    scaled to area 1 (r / P_A and u / (1 - P_A)), so a rare outcome is as visible as the common one; with the
    overlap integrand q = r u / (r + u) / P_A, whose area is S_A = 1 - T_A, and P(reactive | CV). Thinned for the
    page."""
    def thin(a, scale=1.0):
        a = np.asarray(a, dtype=float) * scale
        step = max(1, len(a) // MAX_PROFILE)
        return [None if not np.isfinite(v) else round(float(v), 6) for v in a[::step]]
    p_a = float(dbg.get("P_A") or 0.0)
    r_s, u_s = 1.0 / max(p_a, 1e-16), 1.0 / max(1.0 - p_a, 1e-16)
    if "x_grid" in dbg and "r_sg" in dbg and "u_sg" in dbg:
        out = {"x": thin(dbg["x_grid"]), "reactive": thin(dbg["r_sg"], r_s), "unreactive": thin(dbg["u_sg"], u_s),
               "shape": True}
        n = len(np.atleast_1d(dbg["x_grid"]))
        if "overlap_q" in dbg and len(np.atleast_1d(dbg["overlap_q"])) == n:
            out["overlap"] = thin(dbg["overlap_q"])
        if "P_PP" in dbg and len(np.atleast_1d(dbg["P_PP"])) == n:
            out["p_reactive"] = thin(dbg["P_PP"])
        return out
    if all(k in dbg for k in ("x_vals", "r_pmf", "u_pmf")):
        out = {"x": [float(v) for v in dbg["x_vals"]], "reactive": [float(v) * r_s for v in dbg["r_pmf"]],
               "unreactive": [float(v) * u_s for v in dbg["u_pmf"]], "discrete": True, "shape": True}
        if "P_PP" in dbg:
            out["p_reactive"] = [float(v) for v in dbg["P_PP"]]
        return out
    return None


def load_result(tdir: str) -> Optional[Dict[str, Any]]:
    try:
        with open(os.path.join(tdir, RESULT), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None
