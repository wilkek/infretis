"""A -> A' (the end state a symmetry copy of the start state, equivalent_to): lambda_B from the start state's own
MD statistics, mirrored into the copy (generate.mirror_of, interfaces_for(mirror=...))."""
from infretis.tools.designer import generate as G
from test_designer import system


def _pct(p50, p80, mx, mn):
    return {"p5": mn, "p20": p50 - 0.1, "p50": p50, "p80": p80, "p95": mx - 0.01, "min": mn, "max": mx, "n": 100}


def test_mirror_only_for_symmetry_copies():
    s = system()
    spec = G.directions(s)[0]
    assert G.mirror_of(s, spec) is None                       # two different states
    s["states"][1]["equivalent_to"] = s["states"][0]["id"]
    m = G.mirror_of(s, G.directions(s)[0])
    assert m is not None and m[0] < m[1]


def test_interfaces_for_mirrors_the_edge_of_a():
    # A: structure at 1.8, MD up to 2.25 (main peak); B's structure at 5.2; B's own MD wandered back to 3.9
    pct = {"a": dict(_pct(1.93, 2.10, 2.35, 1.6), max_main=2.25), "b0": _pct(5.5, 6.4, 7.5, 3.9)}
    op = {"lambda_a": 1.93, "lambda_b": 5.5}
    how = {}
    la, lb, _ = G.interfaces_for(op, pct, 1, 0.2, ("a", ["b0"]), info=how)
    assert how["lambda_b_rule"] == "edge" and abs(lb - 3.9) < 1e-9
    how = {}
    la, lb, _ = G.interfaces_for(op, pct, 1, 0.2, ("a", ["b0"]), info=how, mirror=[1.8, 5.2])
    assert how["lambda_b_rule"] == "mirror" and abs(lb - (5.2 - (2.25 - 1.8))) < 1e-9 and la < lb
    # a mirror that does not clear lambda_A: the usual rule
    how = {}
    _, lb, _ = G.interfaces_for(op, pct, 1, 0.2, ("a", ["b0"]), info=how, mirror=[1.8, 2.3])
    assert how["lambda_b_rule"] == "edge" and "mirrored" in how["note"]
