"""Own order parameters that name end states (own_op.py): several heads, the split, the safeguard, the
crossover check on the state MDs and symmetry copies (equivalent_to) on the Rates page."""

import copy
import os

import numpy as np
import pytest
import tomli

from infretis.tools.designer import endstates as E
from infretis.tools.designer import generate as G
from infretis.tools.designer import own_op as OO
from infretis.tools.designer import server as S
from infretis.tools.designer import state_network as SN

TOY = '''import numpy as np
from infretis.classes.orderparameter import OrderParameter


class Slide(OrderParameter):
    """lambda = max(|x|, |y|) of atom 0; end states east (x > 2), west (x < -2), north (y > 2)"""

    END_STATES = ["east", "west", "north"]

    def __init__(self, end_states=None, start=None, blind_north=False, atom=0):
        super().__init__(description="toy slide")
        self.end_states, self.start, self.blind, self.atom = list(end_states or []), list(start or []), blind_north, atom

    def calculate(self, system):
        x, y = np.asarray(system.pos)[self.atom][:2]
        lab = "east" if x > 2 else "west" if x < -2 else ((None if self.blind else "north") if y > 2 else None)
        code = self.end_states.index(lab) + 1 if lab in self.end_states else 0
        return [float(max(abs(x), abs(y))), float(code)]
'''


def xyz(x, y):
    return f"3\nBox: 20 20 20\nH {x} {y} 0\nH 5 5 5\nH -5 5 5\n"


def toy_system(workdir="", north=True, copy_of_east=False):
    states = [{"id": "a", "name": "start", "x": 0, "y": 0, "xyz": xyz(0, 0), "natoms": 3},
              {"id": "e", "name": "east site", "x": 1, "y": 0, "xyz": xyz(3, 0), "natoms": 3},
              {"id": "w", "name": "west site", "x": -1, "y": 0, "xyz": xyz(-3, 0), "natoms": 3}]
    trans = [{"id": "t1", "from": "a", "targets": ["e", "w"], "op": None, "candidates": [], "probe": {}, "lambda_b": 2.5}]
    if north:
        states.append({"id": "n", "name": "north site", "x": 0, "y": 1, "xyz": xyz(0, 3), "natoms": 3})
        trans.append({"id": "t2", "from": "a", "targets": ["n"], "op": None, "candidates": [], "probe": {}})
    if copy_of_east:
        states.append({"id": "e2", "name": "east site copy", "x": 2, "y": 0, "xyz": xyz(3.2, 0), "natoms": 3,
                       "equivalent_to": "e"})
    return {"name": "toy", "workdir": workdir, "engine": {"class": "turtlemd", "settings": {}, "files": {}},
            "settings": {"workers": 1, "steps_per_iter": [10, 20], "auto_probe": "no"},
            "states": states, "transitions": trans}


def own(**kw):
    return {"label": "slide", "section": {"class": "Slide", "module": "op_toy.py", **kw}, "source": TOY}


class _Sys:
    def __init__(self, x, y):
        self.pos = np.array([[x, y, 0.0], [5, 5, 5], [-5, 5, 5]])
        self.box = np.array([20.0, 20.0, 20.0])
        self.vel = None


def test_labels_are_words_of_the_state_name():
    labels = ["P1", "P1f", "P2x", "P2y"]
    assert OO.label_of("Br_i P1f other site", labels) == "P1f"
    assert OO.label_of("Br_i P1 other site", labels) == "P1"
    assert OO.label_of("Br_i P2y", labels) == "P2y"
    assert OO.label_of("V_Br P12", labels) is None


def test_complete_fills_heads_start_and_rejected_states():
    s = toy_system()
    spec = {"t": s["transitions"][0], "op": own(), "from": "a", "targets": ["e", "w"]}
    files = OO.complete(s, spec, G.custom_op_files(own()))
    assert files["section"]["end_states"] == ["east", "west", "north"]
    assert files["end_states"]["forbidden"] == [{"label": "north", "code": 3, "states": ["north site"]}]
    # a class without END_STATES is left alone
    plain = {"section": {"class": "X", "module": "m.py"}, "files": {"m.py": "class X:\n    pass\n"}}
    assert OO.complete(s, spec, plain) is plain


def test_several_heads_evaluate_generate_and_guard(tmp_path):
    s = toy_system(workdir=str(tmp_path))
    cand = S.api_custom_op({"system": copy.deepcopy(s), "transition": "t1", "op": own()})["candidate"]
    assert cand["lambda_bs"] == [pytest.approx(3.0), pytest.approx(3.0)] and cand["end_state_codes"] == [1, 2]
    assert cand["end_state_labels"] == ["east", "west"] and cand["rejected_states"]
    assert not [w for w in cand["warnings"] if "end-state code" in w], cand["warnings"]
    s["transitions"][0]["op"] = cand
    s["transitions"][1]["op"] = S.api_custom_op({"system": copy.deepcopy(s), "transition": "t2", "op": own()})["candidate"]
    G.generate(s, str(tmp_path))
    tdir = tmp_path / "transitions" / "start_to_east_site_or_west_site"
    cfg = tomli.load(open(tdir / "infretis.toml", "rb"))
    des = cfg["designer"]
    assert des["end_state_column"] == 1 and des["end_state_codes"] == [1, 2] and des["end_state_labels"] == ["east", "west"]
    op = cfg["orderparameter"]
    assert op["class"] == "ForbiddenStates" and op["module"] == OO.GUARD_MODULE
    assert op["forbidden"] == [{"state": "north site", "code": 3}] and op["main"]["class"] == "Slide"
    assert (tdir / "op_guard.py").is_file() and (tdir / "op_toy.py").read_text() == TOY
    from infretis.classes.orderparameter import create_orderparameter
    from infretis.tools.designer.place_interfaces import main_orderparameter

    cwd = os.getcwd()
    try:
        os.chdir(tdir)
        guarded = create_orderparameter(cfg)
        assert guarded.calculate(_Sys(3, 0)) == [3.0, 1.0] and guarded.calculate(_Sys(-3, 0)) == [3.0, 2.0]
        with pytest.raises(RuntimeError, match="entered another state of the scheme: north site") as err:
            guarded.calculate(_Sys(0, 3))
        assert err.value.reject is True
        # the state MDs and place_interfaces evaluate it without the safeguard
        bare = create_orderparameter(main_orderparameter(cfg))
        assert type(bare).__name__ == "Slide" and bare.calculate(_Sys(0, 3)) == [3.0, 3.0]
    finally:
        os.chdir(cwd)
    # the arrow with one head gets the safeguard too: east and west are other states of the scheme there
    rev = tomli.load(open(tmp_path / "transitions" / "start_to_north_site" / "infretis.toml", "rb"))
    assert {f["state"] for f in rev["orderparameter"]["forbidden"]} == {"east site", "west site"}
    assert "end_state_column" not in rev["designer"]


def test_split_from_the_end_state_column(tmp_path):
    """endstates.analyse: WHAM-weighted share of the end-state codes in the last frame of the reactive paths."""
    tdir = tmp_path / "run"
    (tdir / "wham").mkdir(parents=True)
    (tdir / "infretis.toml").write_text('[simulation]\ninterfaces = [0.5, 2.5]\n\n[designer]\nto = ["east site", "west site"]\n'
                                        'end_state_column = 1\nend_state_codes = [1, 2]\n')
    rows = [(1, 3.0, 1, 2.0), (2, 3.1, 2, 1.0), (3, 1.0, 0, 5.0), (4, 2.9, 1, 1.0), (5, 2.7, 0, 1.0)]
    (tdir / "infretis_data.txt").write_text("".join(f"{pn} 10 {mx} 0.5 {w}\n" for pn, mx, _, w in rows))
    for pn, mx, code, _ in rows:
        (tdir / "load" / str(pn)).mkdir(parents=True)
        (tdir / "load" / str(pn) / "order.txt").write_text(f"0 0.1 0\n1 {mx} {code}\n")
    (tdir / "wham" / "runav_rate.txt").write_text("1 0.1 0.004\n")
    res = E.analyse(str(tdir))
    assert res["reactive_paths"] == 4 and res["counts"] == {"east site": 2, "west site": 1} and res["unclear"] == 1
    assert res["weighted_fractions"]["east site"] == pytest.approx(3.0 / 4.0)
    assert res["rates_per_phase_point"]["west site"] == pytest.approx(0.004 / 4.0)


def _write_md(workdir, name, points):
    mdir = os.path.join(workdir, "md", G.slug(name))
    os.makedirs(mdir, exist_ok=True)
    with open(os.path.join(mdir, "md_0.lammpstrj"), "w", encoding="utf-8") as fh:
        for k, (x, y) in enumerate(points):
            fh.write(f"ITEM: TIMESTEP\n{k}\nITEM: NUMBER OF ATOMS\n3\nITEM: BOX BOUNDS pp pp pp\n-10 10\n-10 10\n-10 10\n"
                     f"ITEM: ATOMS id type x y z\n2 1 5 5 5\n1 1 {x} {y} 0\n3 1 -5 5 5\n")
    import json

    with open(os.path.join(mdir, "md_frames.json"), "w", encoding="utf-8") as fh:
        json.dump({"source": "designer", "n": len(points), "frames": [["md_0.lammpstrj", k] for k in range(len(points))]}, fh)


def test_crossover_check_on_the_state_mds(tmp_path):
    s = toy_system(workdir=str(tmp_path))
    rng = np.random.default_rng(1)
    jitter = lambda x, y, n=60: [(x + 0.3 * a, y + 0.3 * b) for a, b in rng.normal(size=(n, 2))]  # noqa: E731
    _write_md(str(tmp_path), "start", jitter(0, 0))
    _write_md(str(tmp_path), "east site", jitter(3, 0))
    _write_md(str(tmp_path), "west site", jitter(-3, 0))
    _write_md(str(tmp_path), "north site", jitter(0, 3))
    t = s["transitions"][0]
    spec = {"t": t, "op": own(), "from": "a", "targets": ["e", "w"]}
    ok = OO.crossover(s, t, OO.complete(s, spec, G.custom_op_files(own())), 2.5)
    assert ok["passed"], ok["warnings"]
    north = next(r for r in ok["states"] if r["state"] == "north site")
    assert north["role"] == "rejected (other state)" and north["at_lambda_b"] > 0.9 and north["flagged"] == 0
    assert all(x["gap"] > 1 for x in ok["separation"] if "gap" in x)
    # an order parameter blind to north: north reaches lambda_B unrejected (crossover)
    bad = OO.crossover(s, t, OO.complete(s, spec, G.custom_op_files(own(blind_north=True))), 2.5)
    assert not bad["passed"] and any(w.startswith("crossover") and "north site" in w for w in bad["warnings"])
    # the evaluation of the arrow reports it as well
    cand = S.api_custom_op({"system": copy.deepcopy(s), "transition": "t1", "op": own(blind_north=True)})["candidate"]
    assert cand["crossover"]["passed"] is False and any("crossover" in w for w in cand["warnings"])


def test_copy_of_a_state_is_one_population_state():
    s = toy_system(north=False, copy_of_east=True)
    spec = {"t": s["transitions"][0], "op": own(), "from": "a", "targets": ["e", "w"]}
    assert OO.root_of(s, "e2") == "e" and OO.equivalents(s, "e") == ["e2"]
    files = OO.complete(s, spec, G.custom_op_files(own()))
    assert files["end_states"]["forbidden"] == []     # same label as a head: nothing to reject
    status = {"run": {"transition": "t1", "from": "start", "to": ["east site copy", "west site"], "exists": True,
                      "started": True, "rate": {"per_phase_point": 0.01, "rel_err": 0.1},
                      "end_states": {"weighted_fractions": {"east site copy": 0.75, "west site": 0.25}}}}
    edges, missing, _ = SN.edges_from_status(s, status)
    assert not missing and {(e["source"], e["target"]) for e in edges} == {("start", "east site"), ("start", "west site")}
    assert SN._state_names(s) == ["start", "east site", "west site"]   # pylint: disable=protected-access


def test_copies_among_the_heads_add_up_and_runs_of_one_entry_average():
    """Two heads of one run that are copies of one state are two channels (their shares add); two runs that
    measure the same matrix entry are two estimates of one rate (averaged, never added)."""
    s = toy_system(north=False, copy_of_east=True)
    s["transitions"][0]["targets"] = ["e", "e2", "w"]
    s["transitions"].append({"id": "t3", "from": "a", "targets": ["e"], "op": None, "candidates": [], "probe": {}})
    run = lambda tid, to, k, fr: {"transition": tid, "from": "start", "to": to, "exists": True, "started": True,  # noqa: E731
                                  "rate": {"per_phase_point": k}, "end_states": {"weighted_fractions": fr}}
    status = {"r1": run("t1", ["east site", "east site copy", "west site"], 0.01,
                        {"east site": 0.25, "east site copy": 0.25, "west site": 0.5})}
    edges, _, _ = SN.edges_from_status(s, status)
    k = {(e["source"], e["target"]): e["rate"] for e in edges}
    assert k[("start", "east site")] == pytest.approx(0.005) and k[("start", "west site")] == pytest.approx(0.005)
    if not hasattr(SN, "merge_parallel"):
        pytest.skip("runs of one entry are combined by state_network.merge_parallel (not in this checkout)")
    status["r3"] = run("t3", ["east site"], 0.005 * 4, {})
    edges, _, _ = SN.edges_from_status(s, status)
    e = next(x for x in edges if x["target"] == "east site")
    assert e["rate"] == pytest.approx(0.01)        # geometric mean of 0.005 and 0.02, not their sum
    K = SN.N.generator(SN._state_names(s), edges)  # pylint: disable=protected-access
    assert K.shape == (3, 3) and K[1, 0] == pytest.approx(0.01)
