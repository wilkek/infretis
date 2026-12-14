"""Detailed balance of the rate network: which transitions fulfil it and which do not (Rates page).

In equilibrium every pair of states has as much flux one way as the other, p_a k_ab = p_b k_ba. Whether the measured
rates allow that is decided by the cycles of the network (Kolmogorov's criterion): around every closed loop of states
the product of the rates one way equals the product the other way, ln(prod k_fwd / prod k_bwd) = 0. A pair of states
on no cycle cannot violate it (its two rates alone set the free-energy difference of the pair), so only pairs on a
cycle are tested; their verdict is that of the worst cycle through them.

Each test compares the log ratio with its error (relative errors of the rates as log-normal widths, added in
quadrature): |z| <= 2 holds within the errors, 2 < |z| <= 3 marginal, |z| > 3 violated. Without errors the size alone
decides (|ln ratio| < 0.1 holds, < 0.5 marginal). Also listed: pairs with a rate in one direction only (the reason
the other one is missing), and symmetry copies (A -> A' and A' -> A must have the same rate) measured more than once.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

Z_OK, Z_BAD = 2.0, 3.0
LN_OK, LN_BAD = 0.1, 0.5
ORDER = {"violated": 3, "marginal": 2, "holds": 1}


def _sl(rate: float, sigma: Optional[float]) -> Optional[float]:
    """Log-normal width of a rate with absolute error sigma."""
    if not sigma or not rate or rate <= 0:
        return None
    return math.sqrt(math.log1p((float(sigma) / float(rate)) ** 2))


def verdict(ln_ratio: float, ln_err: Optional[float]) -> Tuple[str, Optional[float]]:
    """(holds / marginal / violated, z)."""
    if ln_err:
        z = ln_ratio / ln_err
        return ("holds" if abs(z) <= Z_OK else "marginal" if abs(z) <= Z_BAD else "violated"), z
    a = abs(ln_ratio)
    return ("holds" if a < LN_OK else "marginal" if a < LN_BAD else "violated"), None


def _rates(edges: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """(source, target) -> rate, log width (None without error), runs; loops left out."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for e in edges:
        a, b = e["source"], e["target"]
        if a == b or not e.get("rate") or e["rate"] <= 0:
            continue
        cur = out.setdefault((a, b), {"rate": 0.0, "var": 0.0, "all_err": True, "runs": []})
        cur["rate"] += float(e["rate"])
        s = _sl(e["rate"], e.get("sigma"))
        if s is None:
            cur["all_err"] = False
        else:
            cur["var"] += (s * float(e["rate"])) ** 2   # absolute variances of parallel channels add
        cur["runs"].append(e.get("run", ""))
    for v in out.values():
        v["sl"] = (math.sqrt(v["var"]) / v["rate"]) if v["all_err"] and v["var"] > 0 else None
    return out


def _cycles(nodes: List[str], pairs: List[Tuple[str, str]]) -> List[List[str]]:
    """A cycle basis (fundamental cycles of a spanning forest) of the undirected graph of two-way pairs; each cycle
    as its states in order."""
    adj: Dict[str, List[str]] = {n: [] for n in nodes}
    for a, b in pairs:
        adj[a].append(b)
        adj[b].append(a)
    parent: Dict[str, Optional[str]] = {}
    depth: Dict[str, int] = {}
    tree = set()
    for root in nodes:
        if root in parent:
            continue
        parent[root], depth[root] = None, 0
        queue = [root]
        while queue:
            u = queue.pop(0)
            for v in sorted(adj[u]):
                if v not in parent:
                    parent[v], depth[v] = u, depth[u] + 1
                    tree.add(frozenset((u, v)))
                    queue.append(v)
    cycles = []
    for a, b in pairs:
        if frozenset((a, b)) in tree:
            continue
        pa, pb = [a], [b]                       # paths up to the common ancestor
        x, y = a, b
        while depth[x] > depth[y]:
            x = parent[x]; pa.append(x)         # noqa: E702
        while depth[y] > depth[x]:
            y = parent[y]; pb.append(y)         # noqa: E702
        while x != y:
            x, y = parent[x], parent[y]
            pa.append(x); pb.append(y)          # noqa: E702
        cycles.append(pa + pb[-2::-1])          # a ... ancestor ... b, then back to a by the pair (b, a)
    return cycles


def check(edges: Sequence[Dict[str, Any]], missing: Sequence[Dict[str, Any]] = (),
          groups: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """Detailed balance per pair, per cycle and per symmetry copy (JSON-ready)."""
    k = _rates(edges)
    two_way = sorted({tuple(sorted(p)) for p in k if (p[1], p[0]) in k})
    nodes = sorted({s for p in two_way for s in p})
    cycles_out = []
    pair_worst: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for cyc in _cycles(nodes, two_way):
        steps = list(zip(cyc, cyc[1:] + cyc[:1]))
        ln = sum(math.log(k[(a, b)]["rate"]) - math.log(k[(b, a)]["rate"]) for a, b in steps)
        sls = [k[s]["sl"] for a, b in steps for s in ((a, b), (b, a))]
        err = math.sqrt(sum(x * x for x in sls)) if all(x is not None for x in sls) else None
        v, z = verdict(ln, err)
        arrows = [(a, b) for a, b in steps] + [(b, a) for a, b in steps]
        weakest = max(arrows, key=lambda s: k[s]["sl"] or 0.0) if err else None
        c = {"states": cyc, "ln_ratio": ln, "ln_err": err, "ratio": math.exp(ln), "z": z, "verdict": v,
             "runs": sorted({r for s in arrows for r in k[s]["runs"]}),
             "weakest": ({"arrow": f"{weakest[0]} → {weakest[1]}", "runs": k[weakest]["runs"],
                          "rel_err": k[weakest]["sl"]} if weakest else None)}
        cycles_out.append(c)
        for a, b in steps:
            key = tuple(sorted((a, b)))
            if key not in pair_worst or ORDER[v] > ORDER[pair_worst[key]["verdict"]]:
                pair_worst[key] = c
    F = {}
    for g in groups or []:
        for s in g.get("states", []):
            F[s] = (g.get("F") or {}).get(s), id(g)
    pairs_out = []
    for a, b in two_way:
        kab, kba = k[(a, b)], k[(b, a)]
        dF = -math.log(kab["rate"] / kba["rate"])
        err = math.hypot(kab["sl"], kba["sl"]) if kab["sl"] is not None and kba["sl"] is not None else None
        net = None
        if a in F and b in F and F[a][1] == F[b][1] and F[a][0] is not None and F[b][0] is not None:
            net = F[b][0] - F[a][0]
        cyc = pair_worst.get((a, b))
        p = {"a": a, "b": b, "k_ab": kab["rate"], "k_ba": kba["rate"], "rel_ab": kab["sl"], "rel_ba": kba["sl"],
             "runs_ab": kab["runs"], "runs_ba": kba["runs"], "dF_pair": dF, "dF_pair_err": err, "dF_network": net,
             "flux_ratio": math.exp(net - dF) if net is not None else None}
        if cyc is None:
            p.update(verdict="no cycle", note="on no cycle: its two rates alone set ΔF of the pair, nothing to test")
        else:
            p.update(verdict=cyc["verdict"], z=cyc["z"], cycle=cyc["states"])
        pairs_out.append(p)
    # pairs with one direction only: why the other one is missing
    open_out = []
    for (a, b), v in sorted(k.items()):
        if (b, a) in k:
            continue
        why = next((m.get("reason") for m in missing or []
                    if str(m.get("arrow", "")).split(" → ")[0].strip() == b and a in str(m.get("arrow", ""))), None)
        open_out.append({"a": a, "b": b, "k_ab": v["rate"], "runs_ab": v["runs"],
                         "reason": why or f"no arrow {b} → {a} with a rate (draw it, or mark it 'does not occur')"})
    # symmetry copies: A -> A' measured more than once (A -> A' and A' -> A, or two runs) must agree
    sym_out = []
    for e in edges:
        if e["source"] != e["target"]:
            continue
        comb = [c for c in (e.get("combined") or []) if c.get("rate")]
        if len(comb) < 2:
            sym_out.append({"state": e["source"], "runs": [e.get("run", "")], "verdict": "one run",
                            "note": "one measurement: the hop into a symmetry copy and back is the same rate by symmetry"})
            continue
        lo, hi = min(comb, key=lambda c: c["rate"]), max(comb, key=lambda c: c["rate"])
        ln = math.log(hi["rate"] / lo["rate"])
        sl = [_sl(c["rate"], c.get("sigma")) for c in (lo, hi)]
        err = math.hypot(*sl) if all(x is not None for x in sl) else None
        v, z = verdict(ln, err)
        sym_out.append({"state": e["source"], "runs": [c["run"] for c in comb], "rates": [c["rate"] for c in comb],
                        "ln_ratio": ln, "ln_err": err, "z": z, "verdict": v})
    counts: Dict[str, int] = {}
    for p in pairs_out:
        counts[p["verdict"]] = counts.get(p["verdict"], 0) + 1
    return {"pairs": pairs_out, "cycles": cycles_out, "open": open_out, "symmetric": sym_out, "counts": counts,
            "n_open": len(open_out), "thresholds": {"z_ok": Z_OK, "z_bad": Z_BAD, "ln_ok": LN_OK, "ln_bad": LN_BAD}}
