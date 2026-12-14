"""Detailed balance investigator (balance.py): cycles, pairs, open pairs, symmetry copies."""
import math

from infretis.tools.designer import balance as B
from infretis.tools.designer import state_network as SN


def E(a, b, k, rel=0.1, run=None):
    return {"source": a, "target": b, "rate": k, "sigma": k * rel, "run": run or f"{a}_{b}"}


def test_consistent_cycle_holds_and_broken_one_is_violated():
    # F: A 0, B 1, C 2 (k_BT): k_ab / k_ba = e^-1 etc., consistent around A-B-C
    good = [E("A", "B", math.exp(-1)), E("B", "A", 1.0), E("B", "C", math.exp(-1)), E("C", "B", 1.0),
            E("A", "C", math.exp(-2)), E("C", "A", 1.0)]
    r = B.check(good)
    assert len(r["cycles"]) == 1 and r["cycles"][0]["verdict"] == "holds" and abs(r["cycles"][0]["ln_ratio"]) < 1e-12
    assert {p["verdict"] for p in r["pairs"]} == {"holds"}
    bad = good[:4] + [E("A", "C", math.exp(-2) * 5), E("C", "A", 1.0)]     # ln 5 = 1.6, error ~0.24: z ~ 6.6
    r = B.check(bad)
    c = r["cycles"][0]
    assert c["verdict"] == "violated" and abs(c["ln_ratio"] - math.log(5)) < 1e-9 and c["z"] > 3
    assert set(c["states"]) == {"A", "B", "C"} and c["weakest"] is not None
    assert all(p["verdict"] == "violated" for p in r["pairs"])
    # large errors: the same mismatch is within them
    r = B.check([dict(e, sigma=e["rate"] * 2) for e in bad])
    assert r["cycles"][0]["verdict"] == "holds"


def test_pairs_without_a_cycle_and_open_pairs():
    r = B.check([E("A", "B", 0.5), E("B", "A", 1.0), E("B", "C", 0.2)],
                missing=[{"run": "C_B", "arrow": "C → B", "reason": "not started"}])
    assert r["cycles"] == [] and r["pairs"][0]["verdict"] == "no cycle"
    assert abs(r["pairs"][0]["dF_pair"] - math.log(2)) < 1e-12
    assert r["open"] == [{"a": "B", "b": "C", "k_ab": 0.2, "runs_ab": ["B_C"], "reason": "not started"}]


def test_symmetry_copies_measured_twice():
    e = {"source": "A", "target": "A", "rate": 1.0, "run": "x + y",
         "combined": [{"run": "x", "rate": 1.0, "sigma": 0.1}, {"run": "y", "rate": 3.0, "sigma": 0.3}]}
    s = B.check([e])["symmetric"][0]
    assert s["verdict"] == "violated" and abs(s["ln_ratio"] - math.log(3)) < 1e-12
    s = B.check([{"source": "A", "target": "A", "rate": 1.0, "run": "x"}])["symmetric"][0]
    assert s["verdict"] == "one run"


def test_state_network_carries_the_balance_and_network_dF():
    edges = [E("A", "B", math.exp(-1)), E("B", "A", 1.0), E("B", "C", math.exp(-1)), E("C", "B", 1.0),
             E("A", "C", math.exp(-2)), E("C", "A", 1.0)]
    out = SN.analyse_edges(["A", "B", "C"], edges, [], "fs")
    p = next(x for x in out["balance"]["pairs"] if (x["a"], x["b"]) == ("A", "C"))
    assert abs(p["dF_network"] - 2.0) < 1e-6 and abs(p["flux_ratio"] - 1.0) < 1e-6
