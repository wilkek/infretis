"""Arrhenius figure of a temperature series (``temperature.series``) as files: PDF + PNG + CSV.

One panel per arrow (its rates with error bars and the fit; with ``components`` also the direction components
of the arrows that have hop vectors) and, with components, one panel per start state for its escape rate (all
arrows out of it with hop vectors, total and per direction). x axis: 1000/T in 1/K for kelvin, else 1/T;
y axis: k on a log scale. A prediction temperature is marked by a vertical line, the fit lines reach it.

Files go to ``<project>/plots/arrhenius_<date-time>.{pdf,png,csv}`` of the series' base project.
"""
from __future__ import annotations

import csv
import math
import os
import time
from typing import Any, Dict, List, Optional

COLORS = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2", "#ca8a04", "#db2777", "#4b5563"]
MARKERS = ["o", "s", "^", "v", "D", "P", "X", "<", ">"]


def _inv1000(x):
    import numpy as np
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x == 0, np.inf, 1000.0 / np.where(x == 0, 1.0, x))


def _x(T: float, kel: bool) -> float:
    return 1000.0 / T if kel else 1.0 / T


def _ea_text(f: Optional[Dict[str, Any]], kel: bool) -> str:
    if not f:
        return "no fit"
    if kel:
        return f"$E_a$ = {1e3 * f['Ea_eV']:.0f} ± {1e3 * f['Ea_eV_err']:.0f} meV"
    return f"$E_a/k_B$ = {f['Ea_over_kB']:.3g} ± {f['Ea_over_kB_err']:.2g}"


def _line(ax, i: int, label: str, points: List[Dict[str, Any]], fit: Optional[Dict[str, Any]], kel: bool,
          x_extra: List[float]) -> None:
    c, m = COLORS[i % len(COLORS)], MARKERS[i % len(MARKERS)]
    pts = [p for p in points if p["k"] and p["k"] > 0]
    if not pts:
        return
    xs = [_x(p["T"], kel) for p in pts]
    ks = [p["k"] for p in pts]
    lo = [min(p["sigma"], 0.95 * p["k"]) if p.get("sigma") else 0.0 for p in pts]
    hi = [p["sigma"] if p.get("sigma") else 0.0 for p in pts]
    ax.errorbar(xs, ks, yerr=[lo, hi], fmt=m, color=c, ms=4.5, capsize=2.5, lw=1,
                label=f"{label}: {_ea_text(fit, kel)}")
    if fit:
        span = xs + x_extra
        a, b = min(span), max(span)
        pad = 0.04 * ((b - a) or b)
        grid = [a - pad + (b - a + 2 * pad) * j / 40 for j in range(41)]
        # x = 1000/T (kelvin) or 1/T; the fit is ln k = ln k0 − (E_a/k_B) / T
        inv = [x / 1000.0 if kel else x for x in grid]
        ax.plot(grid, [math.exp(fit["lnk0"] - fit["Ea_over_kB"] * v) for v in inv], "--", color=c, lw=1)


def figure(ts: Dict[str, Any], at: Optional[float] = None):
    """The matplotlib figure of a series result (with or without components)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kel = ts.get("kelvin", False)
    comps = ts.get("components") or []
    panels = []
    for a in ts.get("arrows", []):
        lines = [("k", a["points"], a.get("fit"))]
        for c in a.get("components") or []:
            lines.append((f"$k_{{{c['name']}}}$" if len(c["name"]) <= 2 else f"k along {c['name']}", c["points"], c["fit"]))
        title = f"{a['source']} → {a['target']}"
        if comps and not a.get("hops"):
            title += " (no hop vector: no components)"
        panels.append((title, lines))
    for e in ts.get("escape") or []:
        lines = [("all directions" if ln["name"] == "all" else
                  (f"$k_{{{ln['name']}}}$" if len(ln["name"]) <= 2 else f"along {ln['name']}"), ln["points"], ln["fit"])
                 for ln in e["lines"]]
        title = f"escape rate of {e['source']} (to {', '.join(e['arrows'])})"
        panels.append((title, lines))
    n = max(1, len(panels))
    ncol = 1 if n == 1 else 2
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.6 * nrow), squeeze=False)
    x_extra = [_x(at, kel)] if at else []
    unit = ts.get("rate_unit") or ""
    for ax, (title, lines) in zip(axes.flat, panels):
        for i, (label, pts, fit) in enumerate(lines):
            _line(ax, i, label, pts, fit, kel, x_extra)
        if at:
            ax.axvline(_x(at, kel), color="0.5", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("1000 / T (1/K)" if kel else "1 / T (reduced units)")
        ax.set_ylabel(f"k (1/{unit})" if unit else "k")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7.5, frameon=False)
        if kel:   # temperatures on top
            sec = ax.secondary_xaxis("top", functions=(_inv1000, _inv1000))
            sec.set_xlabel("T (K)", fontsize=8)
            sec.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    if not panels:
        axes.flat[0].text(0.5, 0.5, "no rates yet", ha="center", va="center")
    fig.tight_layout()
    return fig


def _csv(ts: Dict[str, Any], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "line", "T", "k", "sigma", "Ea_over_kB", "Ea_over_kB_err", "Ea_eV", "Ea_eV_err", "k0", "lnk0_err", "r2"])

        def rows(panel, line, pts, f):
            for p in pts:
                fit = [f.get("Ea_over_kB"), f.get("Ea_over_kB_err"), f.get("Ea_eV"), f.get("Ea_eV_err"), f.get("k0"),
                       f.get("lnk0_err"), f.get("r2")] if f else [""] * 7
                w.writerow([panel, line, p["T"], p["k"], p.get("sigma") if p.get("sigma") is not None else "", *fit])

        for a in ts.get("arrows", []):
            panel = f"{a['source']} -> {a['target']}"
            rows(panel, "k", a["points"], a.get("fit"))
            for c in a.get("components") or []:
                rows(panel, f"k_{c['name']} (weight {c['weight']:.4g})", c["points"], c["fit"])
        for e in ts.get("escape") or []:
            for ln in e["lines"]:
                rows(f"escape {e['source']}", ln["name"], ln["points"], ln["fit"])


def save(ts: Dict[str, Any], base: str, at: Optional[float] = None) -> Dict[str, Any]:
    """Write the figure (PDF, PNG) and the numbers (CSV) into <base>/plots/; returns the file names."""
    out_dir = os.path.join(base, "plots")
    os.makedirs(out_dir, exist_ok=True)
    stem = "arrhenius_" + time.strftime("%Y%m%d-%H%M%S")
    if ts.get("components"):
        stem += "_" + "_".join(c.replace(" ", "").replace("[", "").replace("]", "").replace("⊥", "perp")
                               for c in ts["components"])[:60]
    fig = figure(ts, at)
    files = []
    for ext, kw in (("pdf", {}), ("png", {"dpi": 150})):
        p = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(p, **kw)
        files.append(p)
    import matplotlib.pyplot as plt
    plt.close(fig)
    p = os.path.join(out_dir, f"{stem}.csv")
    _csv(ts, p)
    files.append(p)
    return {"folder": out_dir, "files": [os.path.basename(f) for f in files], "png": f"{stem}.png"}
