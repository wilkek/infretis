"""Temperature series of a project (module ``temperature``; ROADMAP.md, step 3b).

Every extra temperature is a complete designer project of its own in ``<project>/temperatures/T<value>/``:
a copy of the project's ``system.json`` with only the engine temperature changed (and ``temperature_of``
pointing back to the project). It gets its own state MDs, its own λ_A and interfaces and its own runs: nothing
is copied between temperatures, and every page and button of InfRETISsimo works on it unchanged. The project
itself is the first member of its series (its own temperature).

``series`` collects the rates of all members (Status, as on the Rates page; a branching run split over its end
states) and fits ln k = ln k₀ − E_a / (k_B T) per arrow with ``arrhenius.fit`` (weights from the rate errors).
At any typed-in temperature it predicts every rate (with a 1σ band) and the free energies of the states from them.

Direction components (``components``): an arrow can carry hop vectors Δr per end state (``hops`` in the
drawing: one vector per equivalent channel, equal shares). The component of its rate along a unit axis n is
k_n = k · ⟨(Δr̂·n)²⟩ (mean over the channels), in a plane with unit normal m it is k − k_m, so that
k = k_x + k_y + k_z and k_xy = k_x + k_y. The geometric factor does not depend on T: per arrow a component has
the E_a of the arrow and only k₀ changes. The sum over all arrows out of a state (its escape rate along n)
mixes channels with different barriers, so its E_a does depend on the direction; ``series`` gives both.

Units: temperatures as in the engine (K, or reduced units for oxDNA / turtlemd with k_B = 1). E_a is given as
E_a / k_B in the temperature unit, as E_a / (k_B T_base) and, for kelvin, in eV.
"""

from __future__ import annotations

import copy
import glob
import json
import os
from typing import Any, Dict, List, Optional

from infretis.tools.designer import arrhenius as A
from infretis.tools.designer import generate as gen
from infretis.tools.designer import state_network as SN
from infretis.tools.designer.engines import ENGINES

MEMBERS = "temperatures"


def fmt_T(T: float) -> str:
    return f"{float(T):g}"


def _load(workdir: str) -> Dict[str, Any]:
    with open(os.path.join(workdir, "system.json"), encoding="utf-8") as fh:
        return json.load(fh)


def engine_T(system: Dict[str, Any]) -> float:
    eng = system.get("engine") or {}
    val = (eng.get("settings") or {}).get("temperature")
    if val in (None, ""):
        val = next((f.get("default") for f in ENGINES.get(eng.get("class"), {}).get("fields", [])
                    if f["key"] == "temperature"), None)
    if val in (None, ""):
        raise ValueError("the engine has no temperature setting")
    return float(val)


def kelvin(system: Dict[str, Any]) -> bool:
    """Temperatures in kelvin (else reduced units with k_B = 1: oxDNA, turtlemd, LAMMPS lj)."""
    eng = system.get("engine") or {}
    st = eng.get("settings") or {}
    if eng.get("class") == "turtlemd":
        return False
    if eng.get("class") == "lammps":
        return str(st.get("atom_style", "")) != "oxdna" and str(st.get("units", "")).lower() != "lj"
    return True


def base_of(workdir: str) -> str:
    """The project a member belongs to (the workdir itself when it is no member)."""
    try:
        sysd = _load(workdir)
    except (OSError, ValueError):
        return os.path.abspath(workdir)
    base = sysd.get("temperature_of")
    return os.path.abspath(base) if base and os.path.isfile(os.path.join(base, "system.json")) else os.path.abspath(workdir)


def members(base: str) -> List[Dict[str, Any]]:
    """The project and its temperature members, by temperature."""
    base = os.path.abspath(base)
    out = [{"T": engine_T(_load(base)), "workdir": base, "base": True, "name": os.path.basename(base)}]
    for f in sorted(glob.glob(os.path.join(base, MEMBERS, "*", "system.json"))):
        d = os.path.dirname(f)
        try:
            out.append({"T": engine_T(_load(d)), "workdir": d, "base": False, "name": os.path.basename(d)})
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda m: m["T"])


def add_members(base: str, temperatures: List[float]) -> List[Dict[str, Any]]:
    """New members at these temperatures (copies of the project's drawing and settings, only T changed).
    Temperatures the series has already are refused."""
    base = os.path.abspath(base)
    base_sys = _load(base)
    if base_sys.get("temperature_of"):
        raise ValueError("this is a temperature member: add temperatures in its project " + base_sys["temperature_of"])
    have = [m["T"] for m in members(base)]
    made = []
    for T in temperatures:
        T = float(T)
        if not T > 0:
            raise ValueError(f"temperature {T:g} must be > 0")
        if any(abs(T - h) <= 1e-9 * max(abs(h), 1.0) for h in have):
            raise ValueError(f"the series has T = {fmt_T(T)} already")
        d = os.path.join(base, MEMBERS, "T" + fmt_T(T))
        if os.path.exists(d):
            raise ValueError(f"{d} exists already")
        m = copy.deepcopy(base_sys)
        m["engine"].setdefault("settings", {})["temperature"] = T
        m["workdir"] = d
        m["name"] = os.path.basename(base) + "_T" + fmt_T(T)
        m["temperature_of"] = base
        os.makedirs(d)
        with open(os.path.join(d, "system.json"), "w", encoding="utf-8") as fh:
            json.dump(m, fh, indent=1)
        have.append(T)
        made.append({"T": T, "workdir": d, "name": os.path.basename(d)})
    mods = list(base_sys.get("modules") or [])
    if made and "temperature" not in mods:
        base_sys["modules"] = mods + ["temperature"]
        with open(os.path.join(base, "system.json"), "w", encoding="utf-8") as fh:
            json.dump(base_sys, fh, indent=1)
    return made


def _fit_entry(points: List[Dict[str, Any]], kel: bool, T_base: float) -> Optional[Dict[str, Any]]:
    pts = [p for p in points if p["k"] and p["k"] > 0]
    if len({round(p["T"], 12) for p in pts}) < 2:
        return None
    sig = [p.get("sigma") for p in pts]
    f = A.fit([p["T"] for p in pts], [p["k"] for p in pts], sig if all(s for s in sig) else None, kb=1.0)
    f["Ea_over_kB"], f["Ea_over_kB_err"] = f["Ea"], f["Ea_err"]
    f["Ea_kTbase"], f["Ea_kTbase_err"] = f["Ea"] / T_base, f["Ea_err"] / T_base
    if kel:
        f["Ea_eV"], f["Ea_eV_err"] = f["Ea"] * A.KB, f["Ea_err"] * A.KB
    return f


AXES = {"x": ("axis", (1, 0, 0)), "y": ("axis", (0, 1, 0)), "z": ("axis", (0, 0, 1)),
        "xy": ("plane", (0, 0, 1)), "xz": ("plane", (0, 1, 0)), "yz": ("plane", (1, 0, 0))}


def _vec(text: str) -> List[float]:
    v = [float(x) for x in text.replace(",", " ").split()]
    if len(v) != 3:
        raise ValueError(f"a vector needs three numbers: {text!r}")
    return v


def parse_hops(value: Any) -> List[List[float]]:
    """Hop vectors of one arrow head: "x y z; x y z" (or a list of triples); zero vectors are refused."""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        vecs = [_vec(part) for part in value.split(";") if part.strip()]
    else:
        vecs = [[float(c) for c in v] for v in value]
    for v in vecs:
        if len(v) != 3 or sum(c * c for c in v) == 0:
            raise ValueError(f"hop vector {v}: three numbers, not all zero")
    return vecs


def parse_component(spec: str) -> Dict[str, Any]:
    """'x', 'y', 'z', 'xy', 'xz', 'yz', 'axis a b c' or 'plane a b c' (plane given by its normal)."""
    s = str(spec).strip()
    if s in AXES:
        kind, n = AXES[s]
        return {"name": s, "kind": kind, "n": list(n)}
    for kind in ("axis", "plane"):
        if s.startswith(kind):
            n = _vec(s[len(kind):].strip(" :=[]()"))
            if sum(c * c for c in n) == 0:
                raise ValueError(f"{s}: the vector must not be zero")
            label = " ".join(f"{c:g}" for c in n)
            return {"name": f"[{label}]" if kind == "axis" else f"⊥[{label}]", "kind": kind, "n": n}
    raise ValueError(f"unknown component {spec!r}: x, y, z, xy, xz, yz, 'axis a b c' or 'plane a b c'")


def weight(vectors: List[List[float]], comp: Dict[str, Any]) -> float:
    """Share of the rate along an axis (mean cos² over the channels) or in a plane (1 − that of its normal)."""
    n = comp["n"]
    nn = sum(c * c for c in n) ** 0.5
    cos2 = []
    for v in vectors:
        vv = sum(c * c for c in v) ** 0.5
        cos2.append((sum(a * b for a, b in zip(v, n)) / (vv * nn)) ** 2)
    w = sum(cos2) / len(cos2)
    return w if comp["kind"] == "axis" else 1.0 - w


def hops_by_arrow(system: Dict[str, Any]) -> Dict[tuple, List[List[float]]]:
    """(source name, target name) -> hop vectors, from the ``hops`` of the arrows of a drawing."""
    names = {s["id"]: s.get("name") or s["id"] for s in system.get("states", [])}
    out = {}
    for t in system.get("transitions", []):
        for target, val in (t.get("hops") or {}).items():
            vecs = parse_hops(val)
            if vecs and t["from"] in names and target in names:
                out[(names[t["from"]], names[target])] = vecs
    return out


def _scaled(points: List[Dict[str, Any]], w: float) -> List[Dict[str, Any]]:
    return [{**p, "k": p["k"] * w, "sigma": p["sigma"] * w if p.get("sigma") is not None else None} for p in points]


def add_components(out: Dict[str, Any], hops: Dict[tuple, List[List[float]]], comps: List[Dict[str, Any]],
                   kel: bool, T_base: float) -> None:
    """Direction components per arrow and per start state (escape rate) into a ``series`` result."""
    out["components"] = [c["name"] for c in comps]
    by_source: Dict[str, List[Dict[str, Any]]] = {}
    for a in out["arrows"]:
        vecs = hops.get((a["source"], a["target"]))
        a["hops"] = vecs
        if not vecs:
            continue
        a["components"] = []
        for c in comps:
            w = weight(vecs, c)
            pts = _scaled(a["points"], w)
            a["components"].append({"name": c["name"], "weight": w, "points": pts,
                                    "fit": None if out.get("problem") or w <= 1e-12 else _fit_entry(pts, kel, T_base)})
        by_source.setdefault(a["source"], []).append(a)
    out["escape"] = []
    for src, arrs in sorted(by_source.items()):
        Ts = sorted(set.intersection(*[{p["T"] for p in a["points"]} for a in arrs]))
        lines = []
        for name, idx in [("all", None)] + [(c["name"], i) for i, c in enumerate(comps)]:
            pts = []
            for T in Ts:
                k, var, ok = 0.0, 0.0, True
                for a in arrs:
                    p = next(q for q in a["points"] if q["T"] == T)
                    w = 1.0 if idx is None else a["components"][idx]["weight"]
                    k += p["k"] * w
                    if p.get("sigma") is None:
                        ok = False
                    else:
                        var += (p["sigma"] * w) ** 2
                pts.append({"T": T, "k": k, "sigma": var ** 0.5 if ok else None})
            lines.append({"name": name, "points": pts,
                          "fit": None if out.get("problem") or not any(p["k"] > 0 for p in pts) else _fit_entry(pts, kel, T_base)})
        no_hops = [f"{a['source']} → {a['target']}" for a in out["arrows"] if a["source"] == src and not a.get("hops")]
        out["escape"].append({"source": src, "arrows": [a["target"] for a in arrs], "lines": lines,
                              "without_hops": no_hops})


def series(base: str, at: Optional[float] = None, status_fn=None,
           components: Optional[List[str]] = None) -> Dict[str, Any]:
    """Rates of every arrow at every temperature, their Arrhenius fits, free energies of the states per
    temperature, and (``at``) the rates and free energies predicted at another temperature. ``components``
    (e.g. ["x", "y", "z", "xy", "axis 1 1 0"]): direction components of the arrows with hop vectors and of the
    escape rates of their start states."""
    status_fn = status_fn or gen.status
    ms = members(base)
    base_sys = gen.normalize(_load(base))
    kel, T_base = kelvin(base_sys), engine_T(base_sys)
    states = SN._state_names(base_sys)            # pylint: disable=protected-access
    arrows: Dict[tuple, Dict[str, Any]] = {}
    fe, units, info = {}, set(), []
    for m in ms:
        sysm = gen.normalize(_load(m["workdir"]))
        st = status_fn(sysm, m["workdir"])
        edges, missing, unit = SN.edges_from_status(sysm, st)
        if edges:   # a temperature without any rate yet has no unit to compare
            units.add(unit)
        info.append({**m, "runs": len(st), "rated": len(edges), "missing": len(missing)})
        fe[fmt_T(m["T"])] = SN.analyse_edges(states, edges, missing, unit)
        for e in edges:
            a = arrows.setdefault((e["source"], e["target"]), {"source": e["source"], "target": e["target"], "points": []})
            a["points"].append({"T": m["T"], "k": e["rate"], "sigma": e.get("sigma"), "run": e["run"]})
    out: Dict[str, Any] = {"members": info, "kelvin": kel, "T_unit": "K" if kel else "reduced units (k_B = 1)",
                           "T_base": T_base, "rate_unit": next(iter(units)) if len(units) == 1 else None, "fe": fe}
    if len(units) > 1:
        out["problem"] = "the temperatures use different rate units (per time vs per phase point): no fits"
    for a in arrows.values():
        a["points"].sort(key=lambda p: p["T"])
        a["fit"] = None if out.get("problem") else _fit_entry(a["points"], kel, T_base)
    out["arrows"] = sorted(arrows.values(), key=lambda a: (a["source"], a["target"]))
    if components:
        add_components(out, hops_by_arrow(base_sys), [parse_component(c) for c in components], kel, T_base)
    if at is not None:
        at = float(at)
        pred, pred_edges = [], []
        for a in out["arrows"]:
            if a["fit"]:
                p = A.predict(a["fit"], at)
                pred.append({"source": a["source"], "target": a["target"], **p})
                pred_edges.append({"source": a["source"], "target": a["target"], "rate": p["k"],
                                   "sigma": p["k"] * p["sigma_lnk"] if p["sigma_lnk"] == p["sigma_lnk"] else None})
        missing = [{"arrow": f"{a['source']} → {a['target']}", "reason": "rates at fewer than two temperatures"}
                   for a in out["arrows"] if not a["fit"]]
        out["at"] = {"T": at, "rates": pred, "fe": SN.analyse_edges(states, pred_edges, missing, out["rate_unit"] or "")}
    return out
