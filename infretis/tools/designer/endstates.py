"""Rates of a run with several end states.

    python -m infretis.tools.designer.endstates RUN_DIR [--nskip N]

A branching run A -> B_1 or ... B_N gives one RETIS rate k(A -> any B).
Its order parameter writes a second column next to lambda, ``end_state``
(the number of the end state a frame belongs to, 0 = none), see the
``[designer]`` section of infretis.toml.  The share of each end state among
the reactive paths (max lambda >= lambda_B), weighted like the project's
T7 analysis by the path's weight in the top ensemble (last column of
infretis_data.txt), splits the rate:  k(A -> B_k) = k(A -> any B) * f_k.
The rate itself is read from an existing WHAM result (``wham/runav_rate.txt``
in the run directory or under the newest ``combo_*`` folder), when there is
one.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tomli


def _wfloat(x: str) -> float:
    try:
        return float(x)
    except ValueError:
        return 0.0


def reactive_rows(tdir: str, lam_b: float, nskip: int = 0) -> List[Tuple[int, float, float]]:
    """(path number, max lambda, weight in the top ensemble) of the reactive paths of every round."""
    files = sorted((f for f in os.listdir(tdir) if re.fullmatch(r"infretis_data(_\d+)?\.txt", f)),
                   key=lambda f: int(re.findall(r"\d+", f)[0]) if re.findall(r"\d+", f) else -1)
    rows = []
    for fname in files:
        with open(os.path.join(tdir, fname), encoding="utf-8") as fh:
            lines = [ln.split() for ln in fh if ln.strip() and not ln.startswith("#")]
        for tok in lines[nskip:]:
            pn, maxop, w = int(tok[0]), float(tok[2]), _wfloat(tok[-1])
            if maxop >= lam_b:
                rows.append((pn, maxop, w))
    return rows


def last_frames(tdir: str, pns: List[int]) -> Dict[int, np.ndarray]:
    """The last order.txt line of every path (packed store or classic load dirs)."""
    load = os.path.join(tdir, "load")
    out: Dict[int, np.ndarray] = {}
    if os.path.isfile(os.path.join(load, "index.txt")):
        from infretis.classes.packedstore import PackedStore

        store = PackedStore(load, readonly=True)
        for pn in pns:
            try:
                arr = store.order_array(pn)
            except Exception:  # pylint: disable=broad-except
                continue
            if arr.size:
                out[pn] = arr[-1]
        return out
    for pn in pns:
        fname = os.path.join(load, str(pn), "order.txt")
        if os.path.isfile(fname):
            try:
                arr = np.loadtxt(fname, ndmin=2)
            except Exception:  # pylint: disable=broad-except
                continue
            if arr.size:
                out[pn] = arr[-1]
    return out


def wham_rate(tdir: str) -> Optional[Dict[str, float]]:
    """Rate (per phase point) of a run: the newest of the designer's analysis (``inspect.json``, Analyse
    on the RETIS / Rates page), the last check of the automatic stop (``convergence.json``, the same analysis
    made by the run's job every half hour) and a WHAM result run by hand (``wham/runav_rate.txt``, also in combo*/)."""
    found = []
    conv = os.path.join(tdir, "convergence.json")
    if os.path.isfile(conv):
        try:
            with open(conv, encoding="utf-8") as fh:
                checks = [c for c in (json.load(fh).get("checks") or [])
                          if c.get("status") == "ok" and c.get("rate") is not None]
            if checks:
                c = checks[-1]
                found.append((os.path.getmtime(conv), {"rate_per_phase_point": float(c["rate"]),
                                                        "source": f"{conv} (check of {c.get('time')}, {c.get('paths')} paths)",
                                                        "rel_err": c.get("rel_err")}))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    cache = os.path.join(tdir, "inspect.json")
    if os.path.isfile(cache):
        try:
            with open(cache, encoding="utf-8") as fh:
                res = json.load(fh)
            rate = (res.get("summary") or {}).get("rate") if res.get("status") == "ok" else None
            if rate is not None:
                found.append((os.path.getmtime(cache), {"rate_per_phase_point": float(rate), "source": cache,
                                                         "rel_err": (res.get("rel_err") or {}).get("rate")}))
        except (OSError, ValueError, TypeError):
            pass
    cands = [os.path.join(tdir, "wham", "runav_rate.txt")]
    for d in sorted(glob.glob(os.path.join(tdir, "combo*")), reverse=True):
        cands.append(os.path.join(d, "wham", "runav_rate.txt"))
    for f in cands:
        if os.path.isfile(f):
            try:
                ra = np.loadtxt(f, ndmin=2)
            except Exception:  # pylint: disable=broad-except
                continue
            if ra.size:
                found.append((os.path.getmtime(f), {"rate_per_phase_point": float(ra[-1, 2]), "source": f}))
                break
    return max(found, key=lambda x: x[0])[1] if found else None


def analyse(tdir: str, nskip: int = 0) -> Optional[Dict[str, Any]]:
    """End-state split of a branching run; None when the run is not one."""
    toml = os.path.join(tdir, "infretis.toml")
    if not os.path.isfile(toml):
        return None
    with open(toml, "rb") as fh:
        cfg = tomli.load(fh)
    des = cfg.get("designer", {})
    names = des.get("to", [])
    if len(names) < 2:
        return None
    col = int(des.get("end_state_column", 1))
    lam_b = float(cfg["simulation"]["interfaces"][-1])
    rows = reactive_rows(tdir, lam_b, nskip)
    frames = last_frames(tdir, [pn for pn, _, _ in rows])
    counts = {n: 0 for n in names}
    wsum = {n: 0.0 for n in names}
    unclear, missing = 0, 0
    for pn, _, w in rows:
        fr = frames.get(pn)
        if fr is None:
            missing += 1
            continue
        # column 0 of order.txt is the frame index, the order parameter starts at 1
        k = int(round(fr[col + 1])) if fr.size > col + 1 else 0
        if 1 <= k <= len(names):
            counts[names[k - 1]] += 1
            wsum[names[k - 1]] += w
        else:
            unclear += 1
    tot = sum(wsum.values())
    fractions = {n: (wsum[n] / tot if tot > 0 else None) for n in names}
    out: Dict[str, Any] = {"end_states": names, "lambda_B": lam_b, "reactive_paths": len(rows), "counts": counts,
                           "weighted_fractions": fractions, "unclear": unclear, "missing_frames": missing}
    rate = wham_rate(tdir)
    if rate:
        out["rate_total_per_phase_point"] = rate["rate_per_phase_point"]
        out["rate_source"] = rate["source"]
        out["rates_per_phase_point"] = {n: (rate["rate_per_phase_point"] * f if f is not None else None)
                                        for n, f in fractions.items()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--nskip", type=int, default=0, help="paths skipped at the start of every round")
    a = ap.parse_args(argv)
    res = analyse(a.run_dir, a.nskip)
    if res is None:
        print("not a branching run (no [designer] section with several end states)")
        return 1
    print(f"reactive paths (max lambda >= {res['lambda_B']}): {res['reactive_paths']}  "
          f"(unclear end state: {res['unclear']}, without frames: {res['missing_frames']})")
    print(f"{'end state':20s} {'paths':>6s} {'weighted share':>15s} {'rate / phase point':>20s}")
    for n in res["end_states"]:
        f = res["weighted_fractions"][n]
        r = res.get("rates_per_phase_point", {}).get(n)
        print(f"{n:20s} {res['counts'][n]:6d} {'' if f is None else f'{f:15.3f}':>15s} {'' if r is None else f'{r:20.4e}':>20s}")
    if "rate_total_per_phase_point" in res:
        print(f"total rate {res['rate_total_per_phase_point']:.4e} per phase point from {res['rate_source']}")
    else:
        print("no WHAM result yet: run `inft wham` (e.g. on combo_N.toml/.txt) to get the total rate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
