"""Free energies of the states from the rates of the runs (Rates page; ROADMAP.md, step 2b).

The rates of the arrows (Status: the analysis of every run, a branching run split over its end states by
the weighted share of its reactive paths) form a rate network. With every state reachable from every other
one, its stationary populations give the free energy of each state, F_i = -k_BT ln p_i (minimum 0), with
errors from resampling the rates within their errors (log-normal, ``network.bootstrap`` style).

Until every arrow has a rate the network falls apart into groups of states that reach each other (strongly
connected components): F is then given within each group of two or more states, and for every pair of states
with rates in both directions also from that pair alone, ΔF = -k_BT ln(k_ab / k_ba) (detailed balance of a
two-state system). ``missing`` lists the arrows that still lack a rate, with the reason.

Symmetry copies: a state with ``equivalent_to`` (the id of another state, e.g. "V_Br P1 other site" -> "V_Br P1",
the vacancy on a neighbouring site of the same kind) is one population state with that one. Its rates count for the
representative: an arrow into it becomes a loop (a hop that does not change the populations), and it is not listed
as a state of its own.

Units: k_BT at the simulation temperature. Rates per time when every rate has one (same time step), else per
phase point; populations and F do not depend on the time unit as long as all rates share it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from infretis.tools.designer import network as N

N_BOOT = 400


def _representatives(system: Dict[str, Any]) -> Dict[str, str]:
    """State name -> name of its representative (``equivalent_to`` followed to its end; itself without one)."""
    st = {s["id"]: s for s in system.get("states", [])}
    out = {}
    for s in st.values():
        cur, seen = s, set()
        while cur.get("equivalent_to") in st and cur["id"] not in seen:
            seen.add(cur["id"])
            cur = st[cur["equivalent_to"]]
        out[s.get("name") or s["id"]] = cur.get("name") or cur["id"]
    return out


def _state_names(system: Dict[str, Any]) -> List[str]:
    rep = _representatives(system)
    return [s.get("name") or s["id"] for s in system.get("states", []) if rep.get(s.get("name") or s["id"]) == (s.get("name") or s["id"])]


def _arrow_label(frm: str, to: List[str]) -> str:
    return frm + " → " + " or ".join(to)


def edges_from_status(system: Dict[str, Any], status: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """(edges with a rate, arrows without one, unit). One edge per (run, end state)."""
    trans = {t["id"]: t for t in system.get("transitions", [])}
    runs = list(status.items())
    per_time = all(((v.get("rate") or {}).get("per_time") is not None) for _, v in runs if (v.get("rate") or {}))
    key, unit = ("per_time", None) if per_time else ("per_phase_point", "phase point")
    edges, missing = [], []
    rep = _representatives(system)
    for name, v in runs:
        t = trans.get(v.get("transition"), {})
        frm, to = v.get("from"), list(v.get("to") or [])
        if not frm or not to:
            continue
        label = _arrow_label(frm, to)
        if t.get("exclude") or v.get("excluded") or v.get("outcome"):
            continue                                   # does not occur: a rate of zero, nothing missing
        r = v.get("rate") or {}
        if unit is None and r.get("time_unit"):
            unit = r["time_unit"]
        k = r.get(key)
        why = None
        if not v.get("exists"):
            why = "no run generated"
        elif not v.get("started"):
            why = "not started"
        elif k is None:
            why = "not analysed yet (Analyse all runs)"
        elif k <= 0:
            why = "no path has reached λ_B yet"
        if why:
            missing.append({"run": name, "arrow": label, "reason": why})
            continue
        rel = r.get("rel_err")
        if len(to) == 1:
            shares = {to[0]: 1.0}
        else:
            es = v.get("end_states") or {}
            shares = es.get("weighted_fractions") or {}
            if not shares:
                missing.append({"run": name, "arrow": label, "reason": "end-state split not known yet"})
                continue
        # heads of one run that are copies of one state are distinct channels into it: their shares add up (one
        # edge per run and representative); the same entry from different runs is averaged (merge_parallel)
        per: Dict[str, List[Any]] = {}
        for tgt in to:
            f = shares.get(tgt)
            if not f:
                missing.append({"run": name, "arrow": f"{frm} → {tgt}",
                                "reason": f"no reactive path of {name} ends in {tgt} yet"})
                continue
            into = rep.get(tgt, tgt)
            per.setdefault(into, [0.0, []])
            per[into][0] += float(f)
            per[into][1].append(tgt)
        for into, (f, heads) in per.items():
            e = {"source": rep.get(frm, frm), "target": into, "rate": float(k) * f, "run": name}
            if heads != [into] or e["source"] != frm:
                e["arrow"] = f"{frm} → " + " + ".join(heads)
            if rel is not None and np.isfinite(rel) and rel > 0:
                e["sigma"] = e["rate"] * float(rel)
            edges.append(e)
    return merge_parallel(edges), missing, unit or "phase point"


def merge_parallel(edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One edge per (source, target): two runs that estimate the same arrow (e.g. free -> mono9 directly and as the
    mono9 share of a free -> mono7 or mono9 run) are two measurements of one rate, not two channels. They are combined
    by inverse-variance weighting of ln k (log-normal errors); without errors the plain mean of ln k is used."""
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for e in edges:
        groups.setdefault((e["source"], e["target"]), []).append(e)
    out = []
    for (src, tgt), grp in groups.items():
        if len(grp) == 1:
            out.append(grp[0])
            continue
        logs = [np.log(float(e["rate"])) for e in grp]
        if all(e.get("sigma") for e in grp):
            sl = [np.sqrt(np.log1p((float(e["sigma"]) / float(e["rate"])) ** 2)) for e in grp]
            w = [1.0 / x**2 for x in sl]
            mu = float(np.dot(w, logs) / np.sum(w))
            s_log = float(1.0 / np.sqrt(np.sum(w)))
            rate = float(np.exp(mu))
            m = {"source": src, "target": tgt, "rate": rate, "sigma": rate * float(np.sqrt(np.expm1(s_log**2)))}
        else:
            m = {"source": src, "target": tgt, "rate": float(np.exp(np.mean(logs)))}
        m["run"] = " + ".join(e["run"] for e in grp)
        m["combined"] = [{"run": e["run"], "rate": e["rate"], "sigma": e.get("sigma")} for e in grp]
        out.append(m)
    return out


def _sub(states: List[str], edges: List[Dict[str, Any]], members: List[str]):
    keep = set(members)
    return [s for s in states if s in keep], [e for e in edges if e["source"] in keep and e["target"] in keep]


def _boot_F(states: List[str], edges: List[Dict[str, Any]], n: int = N_BOOT, seed: int = 0) -> Optional[np.ndarray]:
    """1σ of F (k_BT) from log-normal resampling of the rates with their sigma; None without any sigma."""
    if not any(e.get("sigma") for e in edges):
        return None
    rng = np.random.default_rng(seed)
    Fs = []
    for _ in range(n):
        smp = []
        for e in edges:
            e2 = dict(e)
            s, k = e.get("sigma"), float(e["rate"])
            if s and k > 0:
                sl = np.sqrt(np.log1p((float(s) / k) ** 2))
                e2["rate"] = k * np.exp(rng.normal(-0.5 * sl**2, sl))
            smp.append(e2)
        p = N.populations(N.generator(states, smp))
        Fs.append(N.free_energies(p))
    return np.std(Fs, axis=0)


def _group(states: List[str], edges: List[Dict[str, Any]]) -> Dict[str, Any]:
    res = N.analyse(states, edges, kT=1.0)
    err = _boot_F(states, edges)
    out = {"states": states, "populations": res["populations"], "F": res["free_energy"],
           "F_err": {s: float(x) for s, x in zip(states, err)} if err is not None else None,
           "detailed_balance": [d for d in res["detailed_balance"] if d.get("flux_ratio") is not None]}
    return out


def pair_differences(edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """ΔF = F_b - F_a = -ln(k_ab / k_ba) (k_BT) for every pair with rates in both directions."""
    k: Dict[Tuple[str, str], float] = {}
    s2: Dict[Tuple[str, str], float] = {}
    for e in edges:
        if e["source"] == e["target"]:
            continue
        key = (e["source"], e["target"])
        k[key] = k.get(key, 0.0) + e["rate"]
        s2[key] = s2.get(key, 0.0) + (e.get("sigma") or 0.0) ** 2
    out = []
    for (a, b), kab in sorted(k.items()):
        if a < b and (b, a) in k:
            kba = k[(b, a)]
            ra = np.sqrt(s2[(a, b)]) / kab if s2[(a, b)] else None
            rb = np.sqrt(s2[(b, a)]) / kba if s2[(b, a)] else None
            err = float(np.sqrt((ra or 0) ** 2 + (rb or 0) ** 2)) if (ra or rb) else None
            out.append({"a": a, "b": b, "k_ab": kab, "k_ba": kba, "dF": float(-np.log(kab / kba)), "dF_err": err})
    return out


def analyse_states(system: Dict[str, Any], status: Dict[str, Any]) -> Dict[str, Any]:
    """Everything the Rates page shows about the free energies of the states (JSON-ready)."""
    edges, missing, unit = edges_from_status(system, status)
    return analyse_edges(_state_names(system), edges, missing, unit)


def analyse_edges(states: List[str], edges: List[Dict[str, Any]], missing: List[Dict[str, Any]],
                  unit: str) -> Dict[str, Any]:
    """As analyse_states, from edges given directly (e.g. rates predicted at another temperature)."""
    out: Dict[str, Any] = {"states": states, "unit_F": "k_BT", "rate_unit": unit, "missing": missing,
                           "edges": [{k: e[k] for k in ("source", "target", "rate", "run") if k in e} | {"sigma": e.get("sigma")}
                                     for e in edges],
                           "pairs": pair_differences(edges), "groups": [], "complete": False}
    if len(states) < 2:
        from infretis.tools.designer import balance
        out["balance"] = balance.check(edges, missing, [])
        out["note"] = "a free energy of the states needs at least two states"
        return out
    K = N.generator(states, edges)
    comp = N.components(K)
    groups = [[states[i] for i in m] for m in comp["members"]]
    out["isolated"] = [g[0] for g in groups if len(g) == 1]
    if len(groups) == 1:
        out["complete"] = True
        out["groups"] = [_group(states, edges)]
    else:
        for g in groups:
            if len(g) > 1:
                sub_s, sub_e = _sub(states, edges, g)
                out["groups"].append(_group(sub_s, sub_e))
    from infretis.tools.designer import balance
    out["balance"] = balance.check(edges, missing, out["groups"])
    return out
