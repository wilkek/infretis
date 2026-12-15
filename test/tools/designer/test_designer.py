"""Tests of the graphical rate-system designer (backend)."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from infretis.tools.designer import engines as E
from infretis.tools.designer import generate as G
from infretis.tools.designer import server as S
from infretis.tools.designer.ops import candidates, choose, op_files
from infretis.tools.designer.xyz import parse_xyz, write_xyz

XA = "3\nstate A\nH 0 0 0\nH 0.74 0 0\nH 5 0 0\n"
XB = "3\nstate B\nH 0 0 0\nH 3.0 0 0\nH 5 0 0\n"
EXAMPLES = os.path.join(os.path.dirname(E.__file__), "..", "..", "..", "examples")


class FakeSystem:
    def __init__(self, st):
        self.pos = np.array(st["pos"])
        self.vel = np.zeros_like(self.pos)
        self.box = st["box"]


def system(engine="turtlemd", settings=None, files=None, workdir="", both=True):
    """A two-state system; with ``both`` the opposite arrow (its own run) is drawn too."""
    c = candidates(parse_xyz(XA), parse_xyz(XB))
    cr = candidates(parse_xyz(XB), parse_xyz(XA))
    return {
        "name": "h3",
        "workdir": workdir,
        "engine": {"class": engine, "settings": settings or {}, "files": files or {}},
        "settings": {"workers": 1, "steps_per_iter": [10, 20], "auto_probe": "no"},
        "states": [
            {"id": "s1", "name": "bound", "x": 0, "y": 0, "xyz": XA, "natoms": 3},
            {"id": "s2", "name": "free", "x": 1, "y": 0, "xyz": XB, "natoms": 3},
        ],
        "transitions": [{"id": "t1", "from": "s1", "targets": ["s2"], "op": choose(c), "candidates": c, "probe": {}}]
        + ([{"id": "t2", "from": "s2", "targets": ["s1"], "op": choose(cr), "candidates": cr, "probe": {}}] if both else []),
    }


def test_parse_xyz_box_and_roundtrip():
    text = '2\nLattice="10 0 0 0 10 0 0 0 10" pbc="T T T"\nH 0 0 0\nH 1 0 0\n'
    st = parse_xyz(text)
    assert st["names"] == ["H", "H"] and st["box"] == [10.0, 10.0, 10.0]
    back = parse_xyz(write_xyz(st["names"], st["pos"], st["box"]))
    assert np.allclose(back["pos"], st["pos"]) and back["box"] == st["box"]
    assert parse_xyz(XA)["box"] is None


def test_candidates_and_auto_choice():
    c = candidates(parse_xyz(XA), parse_xyz(XB))
    kinds = {x["kind"] for x in c}
    assert kinds == {"distance", "contacts", "projection"}
    auto = choose(c)
    assert auto["kind"] == "distance" and auto["index"] == [0, 1] and auto["sign"] == 1
    for x in c:
        assert x["lambda_b"] > x["lambda_a"]  # lambda increases from A to B


@pytest.mark.parametrize("kind", ["distance", "contacts", "projection"])
def test_generated_module_reproduces_lambda(tmp_path, kind):
    a, b = parse_xyz(XA), parse_xyz(XB)
    cand = next(x for x in candidates(a, b) if x["kind"] == kind)
    files = op_files(cand, a, b)
    for name, content in files["files"].items():
        (tmp_path / name).write_text(content)
    spec = importlib.util.spec_from_file_location("op_designer", tmp_path / "op_designer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sec = dict(files["section"])
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        op = getattr(mod, sec["class"])(**{k: v for k, v in sec.items() if k not in ("class", "module")})
        la = op.calculate(FakeSystem(a))[0]
        lb = op.calculate(FakeSystem(b))[0]
    finally:
        os.chdir(cwd)
    assert la == pytest.approx(cand["lambda_a"], abs=1e-6)
    assert lb == pytest.approx(cand["lambda_b"], abs=1e-6)


def test_engine_section_ase_builtin_calculator(tmp_path):
    eng = {"class": "ase", "settings": {"calculator_settings.class": "EMT", "builtin_module": "ase.calculators.emt"}, "files": {}}
    sec = E.engine_section(eng)
    assert sec["calculator_settings"] == {"class": "EMT", "module": "input/calculator.py"}
    E.write_engine_files(eng, str(tmp_path / "input"))
    text = (tmp_path / "input" / "calculator.py").read_text()
    assert "from ase.calculators.emt import EMT" in text


def test_write_native_conf_formats(tmp_path):
    st = {"xyz": XA, "name": "bound"}
    out = E.write_native_conf({"class": "ase", "settings": {"cell": "20 20 20"}, "files": {}}, st, str(tmp_path), basename="c")
    from ase.io import read

    atoms = read(out)
    assert len(atoms) == 3 and np.allclose(atoms.cell.lengths(), 20)
    out = E.write_native_conf({"class": "turtlemd", "settings": {}, "files": {}}, st, str(tmp_path), basename="c")
    assert out.endswith(".xyz") and open(out).readline().strip() == "3"
    with pytest.raises(ValueError):  # no box anywhere
        E.write_native_conf({"class": "lammps", "settings": {}, "files": {}}, st, str(tmp_path), basename="c")
    boxed = {"xyz": '3\nLattice="10 0 0 0 10 0 0 0 10"\nH 0 0 0\nH 0.74 0 0\nH 5 0 0\n', "name": "bound"}
    out = E.write_native_conf({"class": "lammps", "settings": {}, "files": {}}, boxed, str(tmp_path), basename="c")
    text = open(out).read()
    assert out.endswith(".lammpstrj") and "ITEM: ATOMS" in text and "\n0 10\n" in text
    with pytest.raises(ValueError):
        E.write_native_conf({"class": "gromacs", "settings": {}, "files": {}}, st, str(tmp_path), basename="c")


def test_interfaces_from_margin_and_probe():
    op = {"lambda_a": 0.0, "lambda_b": 10.0}
    la, lb, res = G.interfaces_for(op, {}, 1, 0.2)
    assert la == pytest.approx(2.0, abs=res) and lb == pytest.approx(8.0, abs=res) and res > 0
    la, lb, _ = G.interfaces_for(op, {}, -1, 0.2)
    assert la == pytest.approx(-8.0, abs=res) and lb == pytest.approx(-2.0, abs=res)
    probe = {"a": {"p80": 1.0, "p20": 0.0}, "b0": {"p20": 9.0, "p80": 10.0}}
    la, lb, _ = G.interfaces_for(op, probe, 1, 0.2)
    assert la == pytest.approx(1.0 + res) and lb == pytest.approx(9.0 - res)
    la, lb, _ = G.interfaces_for(op, probe, -1, 0.2, ("b0", ["a"]))
    assert la == pytest.approx(-9.0 + res) and lb == pytest.approx(-1.0 - res)
    la, lb, _ = G.interfaces_for(op, probe, 1, 0.2, override=[3.0, 7.0])
    assert la == pytest.approx(3.0, abs=res) and lb == pytest.approx(7.0, abs=res)
    # two end states: the nearest end state sets lambda_B
    probe["b1"] = {"p20": 6.0, "p80": 9.5}
    la, lb, res2 = G.interfaces_for({**op, "lambda_bs": [10.0, 9.0]}, probe, 1, 0.2, ("a", ["b0", "b1"]))
    assert lb == pytest.approx(6.0 - res2)
    with pytest.raises(ValueError):
        G.interfaces_for({"lambda_a": 1.0, "lambda_b": 1.0}, {}, 1, 0.2)
    # from an MD: strictly above the 80th percentile of A and strictly below the 20th of B, also when the
    # order parameter sits at a floor (most frames of A exactly at 0) or on the lamres grid
    la, lb, res = G.interfaces_for(op, {"a": {"p80": 0.0, "p20": 0.0}, "b0": {"p20": 9.0, "p80": 10.0}}, 1, 0.2)
    assert la > 0.0 and la == pytest.approx(res) and lb < 9.0 and lb == pytest.approx(9.0 - res)


def test_lambda_b_at_the_edge_of_the_end_state():
    """lambda_B: the furthest the MD of B gets back towards A (every frame of B is B); its 20th percentile when
    the MD of B reaches lambda_A (a transition in that MD). Interfaces on a 0.001 grid."""
    op = {"label": "x", "lambda_a": 0.0, "lambda_b": 20.0}
    a = {"p20": 0.0, "p80": 1.013, "min": 0.0, "max": 2.09}
    b = {"p20": 10.85, "p80": 15.0, "min": 7.0554, "max": 23.8}
    info = {}
    la, lb, res = G.interfaces_for(op, {"a": a, "b0": b}, 1, 0.2, info=info)
    assert res == 0.001 and la == pytest.approx(1.014) and lb == pytest.approx(7.055) and info["lambda_b_rule"] == "edge"
    # reversed (B -> A of the same order parameter): the edge of the new end state (a) towards the new start (b)
    la, lb, _ = G.interfaces_for(op, {"a": b, "b0": a}, -1, 0.2, ("a", ["b0"]), info=info)
    assert la == pytest.approx(-10.849) and lb == pytest.approx(-2.09) and info["lambda_b_rule"] == "edge"
    # several end states: the nearest edge
    la, lb, _ = G.interfaces_for({**op, "lambda_bs": [20.0, 18.0]}, {"a": a, "b0": b, "b1": {**b, "min": 5.5}}, 1, 0.2,
                                 ("a", ["b0", "b1"]))
    assert lb == pytest.approx(5.5)
    # the MD of B reaches back to lambda_A: a transition already, the 20th percentile instead
    info = {}
    la, lb, _ = G.interfaces_for(op, {"a": a, "b0": {**b, "min": 0.4}}, 1, 0.2, info=info)
    assert info["lambda_b_rule"] == "p20" and "transition" in info["note"] and lb == pytest.approx(10.849)
    # probes without min/max (older version): the 20th percentile
    la, lb, _ = G.interfaces_for(op, {"a": a, "b0": {"p20": 10.85, "p80": 15.0}}, 1, 0.2, info=info)
    assert info["lambda_b_rule"] == "p20" and lb == pytest.approx(10.849)


def test_directions_one_run_per_arrow():
    """Every arrow is one run; an arrow with several heads is one run with several end states."""
    s = system()
    s["states"].append({"id": "s3", "name": "third", "x": 2, "y": 0, "xyz": XB, "natoms": 3})
    s["transitions"][0]["targets"] = ["s2", "s3"]
    s["transitions"][0]["op"] = {"label": "combo", "kind": "combined", "lambda_a": 0, "lambda_b": 1, "lambda_bs": [1, 1],
                                 "parts": [{"label": "p1"}, {"label": "p2"}], "end_state_columns": [2, 3]}
    s["transitions"][1]["interfaces"] = [0.1, 0.9]
    specs = G.directions(s)
    assert [x["name"] for x in specs] == ["bound_to_free_or_third", "free_to_bound"]
    assert specs[0]["targets"] == ["s2", "s3"] and specs[0]["sign"] == 1 and specs[0]["probe_keys"] == ("a", ["b0", "b1"])
    assert specs[1]["override"] == [0.1, 0.9] and specs[0]["override"] is None
    # an old design with to/to2 and "both directions" is normalised: one arrow per direction
    old = {"states": s["states"], "transitions": [{"id": "x", "from": "s1", "to": "s2", "to2": "s3", "both": True,
                                                   "probe": {"b": {"p20": 1}, "b2": {"p20": 2}}, "interfaces_rev": {"0": [1, 2]}}]}
    G.normalize(old)
    t0 = old["transitions"][0]
    assert t0["targets"] == ["s2", "s3"] and t0["probe"] == {"b0": {"p20": 1}, "b1": {"p20": 2}}
    assert "both" not in t0 and "interfaces_rev" not in t0
    assert [(t["from"], t["targets"]) for t in old["transitions"][1:]] == [("s2", ["s1"]), ("s3", ["s1"])]
    assert all(t["op"] is None for t in old["transitions"][1:])
    assert [x["name"] for x in G.directions(old)] == ["bound_to_free_or_third", "free_to_bound", "third_to_bound"]


def test_generate_turtlemd_both_directions(tmp_path):
    """Two arrows, one per direction, each with its own order parameter."""
    s = system(workdir=str(tmp_path))
    made = G.generate(s, str(tmp_path))
    # the MD folder of every state comes first, then one run directory per arrow
    assert [os.path.basename(m) for m in made] == ["bound", "free", "bound_to_free", "free_to_bound"]
    assert os.access(tmp_path / "md" / "bound" / "md.sh", os.X_OK) and (tmp_path / "md" / "free" / "conf.xyz").is_file()
    assert "--keep" in open(tmp_path / "md" / "bound" / "md.sh").read()
    assert "place_interfaces" in open(tmp_path / "transitions" / "bound_to_free" / "run.sh").read()
    import tomli

    specs = G.directions(s)
    assert [x["name"] for x in specs] == ["bound_to_free", "free_to_bound"] and specs[1]["sign"] == 1
    assert specs[1]["op"]["sign"] == -1 and "negated" in specs[1]["op"]["label"]

    fwd = tomli.load(open(tmp_path / "transitions" / "bound_to_free" / "infretis.toml", "rb"))
    rev = tomli.load(open(tmp_path / "transitions" / "free_to_bound" / "infretis.toml", "rb"))
    assert fwd["orderparameter"]["sign"] == 1 and rev["orderparameter"]["sign"] == -1
    assert fwd["output"]["storage"] == "packed" and fwd["infinit"]["cstep"] == -1
    # the production run (simulation.steps, default 10000) is the last infinit round
    assert fwd["infinit"]["steps_per_iter"] == [10, 20, 10000] and fwd["designer"]["production_steps"] == 10000
    assert G.with_production([40, 4000, 150000], 4000) == [40, 4000, 150000]
    assert fwd["simulation"]["interfaces"][0] < fwd["simulation"]["interfaces"][1]
    assert fwd["engine"]["particles"]["name"] == ["H", "H", "H"]
    assert fwd["designer"]["from"] == "bound" and fwd["designer"]["to"] == ["free"]
    assert fwd["designer"]["md"] == {"a": "../../md/bound", "b0": "../../md/free"} and fwd["designer"]["interfaces_source"] == "margin"
    assert (tmp_path / "transitions" / "bound_to_free" / "op_designer.py").is_file()
    assert (tmp_path / "transitions" / "bound_to_free" / "initial.xyz").is_file()
    assert os.access(tmp_path / "transitions" / "bound_to_free" / "run.sh", os.X_OK)
    assert (tmp_path / "system.json").is_file() and (tmp_path / "README.md").is_file()
    st = G.status(s, str(tmp_path))
    assert st["bound_to_free"]["exists"] and not st["bound_to_free"]["started"]
    # a started run (past its zero paths: cstep >= 0) is not overwritten
    (tmp_path / "transitions" / "bound_to_free" / "load").mkdir()
    c = tomli.load(open(tmp_path / "transitions" / "bound_to_free" / "infretis.toml", "rb"))
    c["infinit"]["cstep"] = 0
    import tomli_w
    tomli_w.dump(c, open(tmp_path / "transitions" / "bound_to_free" / "infretis.toml", "wb"))
    made = [os.path.basename(m) for m in G.generate(s, str(tmp_path))]
    assert made == ["bound", "free", "bound_to_free (exists, skipped)", "free_to_bound"]
    assert G.status(s, str(tmp_path))["bound_to_free"]["started"]


def test_server_handlers(tmp_path):
    s = system(workdir=str(tmp_path))
    r = S.api_detect({"xyz_a": XA, "xyz_b": XB})
    assert r["auto"]["label"] == "d(H0-H1)" and r["natoms"] == 3
    s["transitions"][0]["op"] = None
    r = S.api_auto(s)
    assert r["chosen"] == ["t1"] and r["system"]["transitions"][0]["op"]["kind"] == "distance"
    r = S.api_system_save(s, str(tmp_path))
    assert json.load(open(r["saved"]))["name"] == "h3"
    assert S.api_system_load(str(tmp_path))["system"]["name"] == "h3"
    r = S.api_generate(s, str(tmp_path))
    assert len(r["made"]) == 4 and set(r["md"]) == {"bound", "free"}


@pytest.mark.skipif(importlib.util.find_spec("turtlemd") is None, reason="turtlemd not installed")
def test_probe_turtlemd(tmp_path):
    s = system(settings={"timestep": 0.0002, "subcycles": 2}, workdir=str(tmp_path))
    r = S.api_probe({"system": s, "transition": "t1", "state": "a", "nsteps": 20, "timeout": 300}, str(tmp_path))
    assert r["n"] == 20 and r["p20"] <= r["p50"] <= r["p80"]
    assert len(r["lambda"]) == 20


@pytest.mark.skipif(importlib.util.find_spec("ase") is None, reason="ase not installed")
def test_probe_ase_lj(tmp_path):
    calc = open(os.path.join(EXAMPLES, "ase", "H2", "H2-calc.py")).read()
    xa = '2\nLattice="30 0 0 0 30 0 0 0 30"\nH 0 0 0\nH 3.4 0 0\n'
    xb = '2\nLattice="30 0 0 0 30 0 0 0 30"\nH 0 0 0\nH 11.0 0 0\n'
    s = system("ase", {"timestep": 0.2, "subcycles": 5, "calculator_settings.class": "LennardJonesCalc",
                       "calculator_settings.extra": '{"sigma": 3.0, "epsilon": 0.2591, "rc": 12.0, "smooth": false}', "pbc": True},
               {"calculator.py": calc}, workdir=str(tmp_path))
    s["states"][0]["xyz"], s["states"][1]["xyz"] = xa, xb
    c = candidates(parse_xyz(xa), parse_xyz(xb))
    s["transitions"][0]["op"], s["transitions"][0]["candidates"] = choose(c), c
    r = S.api_probe({"system": s, "transition": "t1", "state": "a", "nsteps": 30, "timeout": 600}, str(tmp_path))
    assert r["n"] == 30 and 2.5 < r["p50"] < 4.5


def test_generate_combined_three_end_states(tmp_path):
    from infretis.tools.designer.ops import multi_candidates

    xb2 = "3\nstate C\nH 0 0 0\nH 0.74 0 0\nH 8 0 0\n"
    xb3 = "3\nstate D\nH 0 0 0\nH 2.0 0 0\nH 8 0 0\n"
    s = system(workdir=str(tmp_path))
    s["states"] += [{"id": "s3", "name": "far", "x": 2, "y": 0, "xyz": xb2, "natoms": 3},
                    {"id": "s4", "name": "both", "x": 3, "y": 0, "xyz": xb3, "natoms": 3}]
    t = s["transitions"][0]
    t["targets"] = ["s2", "s3", "s4"]
    # the opposite direction of the last head: its own arrow with its own order parameter
    cr = candidates(parse_xyz(xb3), parse_xyz(XA))
    s["transitions"][1] = {"id": "t2", "from": "s4", "targets": ["s1"], "op": choose(cr), "candidates": cr, "probe": {}}
    c = multi_candidates(parse_xyz(XA), parse_xyz(XB), parse_xyz(xb2), parse_xyz(xb3)) if False else \
        multi_candidates(parse_xyz(XA), [parse_xyz(XB), parse_xyz(xb2), parse_xyz(xb3)])
    t["op"], t["candidates"] = c[0], c
    assert t["op"]["kind"] == "combined" and t["op"]["end_state_columns"] == [2, 3, 4] and len(t["op"]["parts"]) == 3
    made = G.generate(s, str(tmp_path))
    names = [os.path.basename(m) for m in made]
    assert names == ["bound", "free", "far", "both", "bound_to_free_or_far_or_both", "both_to_bound"]
    import tomli

    tdir = tmp_path / "transitions" / "bound_to_free_or_far_or_both"
    cfg = tomli.load(open(tdir / "infretis.toml", "rb"))
    assert cfg["orderparameter"]["class"] == "Combined" and cfg["designer"]["to"] == ["free", "far", "both"]
    assert cfg["designer"]["end_state_column"] == 1 and cfg["designer"]["end_state_columns"] == [2, 3, 4]
    spec = json.load(open(tdir / "op_spec.json"))
    assert len(spec["parts"]) == 3
    # the generated module gives [lambda, end_state, part1, part2, part3]: 0 in A, 1 in each end state;
    # end_state (column 1) is the number of the part that is >= 0.5, 0 in A
    mspec = importlib.util.spec_from_file_location("op_designer", tdir / "op_designer.py")
    mod = importlib.util.module_from_spec(mspec)
    mspec.loader.exec_module(mod)
    cwd = os.getcwd()
    os.chdir(tdir)
    try:
        op = mod.Combined(spec="op_spec.json")
        va = op.calculate(FakeSystem(parse_xyz(XA)))
        ends = [op.calculate(FakeSystem(parse_xyz(x))) for x in (XB, xb2, xb3)]
    finally:
        os.chdir(cwd)
    assert va[0] == pytest.approx(0.0, abs=1e-9) and len(va) == 5 and va[1] == 0.0
    for k, v in enumerate(ends):
        assert v[0] == pytest.approx(1.0, abs=1e-9) and int(np.argmax(v[2:])) == k and v[1] == float(k + 1)
    rev = tomli.load(open(tmp_path / "transitions" / "both_to_bound" / "infretis.toml", "rb"))
    assert rev["orderparameter"]["class"] != "Combined" and rev["orderparameter"]["sign"] == -1


def test_conditional_engine_fields():
    lammps = E.ENGINES["lammps"]
    shown = lambda values: [f["key"] for f in lammps["fields"] if E.field_active(f, values, lammps)]
    assert "wall" not in shown({"atom_style": "full"}) and "type_map" in shown({"atom_style": "full"})
    assert "wall" in shown({"atom_style": "oxdna"}) and "type_map" not in shown({"atom_style": "oxdna"})
    assert "lmp_args" not in shown({"library": "executable"})
    # inactive fields do not reach the toml
    sec = E.engine_section({"class": "lammps", "settings": {"atom_style": "full", "wall": "yes", "salt": 1.0}, "files": {}})
    assert "wall" not in sec and "salt" not in sec and sec["atom_style"] == "full"
    ase = E.ENGINES["ase"]
    keys = [f["key"] for f in ase["fields"] if E.field_active(f, {"integrator": "velocityverlet"}, ase)]
    assert "langevin_friction" not in keys
    sec = E.engine_section({"class": "ase", "settings": {"integrator": "velocityverlet"}, "files": {}})
    assert "langevin_friction" not in sec and sec["integrator"] == "velocityverlet"


def test_end_state_rates(tmp_path):
    """Weighted end-state split of a branching run and the rate per end state."""
    import tomli_w

    from infretis.tools.designer import endstates as ES

    tdir = tmp_path / "run"
    (tdir / "load").mkdir(parents=True)
    cfg = {"simulation": {"interfaces": [0.0, 0.5, 1.0]}, "engine": {"class": "turtlemd", "timestep": 0.01, "subcycles": 5},
           "designer": {"from": "A", "to": ["B", "C"], "end_state_column": 1, "end_state_columns": [2, 3]}}
    with open(tdir / "infretis.toml", "wb") as fh:
        tomli_w.dump(cfg, fh)
    # path 1 ends in B (end state 1), 2 and 3 in C, 4 is not reactive, 5 ends in B but unclear (0)
    last = {1: 1, 2: 2, 3: 2, 4: 0, 5: 0}
    for pn, k in last.items():
        d = tdir / "load" / str(pn)
        d.mkdir()
        lam = 1.2 if pn != 4 else 0.3
        (d / "order.txt").write_text(f"0 0.0 0 0 0\n1 {lam} {k} 0 0\n")
    # pn len max_op frac... weight...: the last column is the weight in the top ensemble
    (tdir / "infretis_data.txt").write_text("# header\n1 10 1.2 1 1 0.5 1.0\n2 10 1.3 1 1 0.5 2.0\n")
    (tdir / "infretis_data_1.txt").write_text("3 10 1.1 1 1 ---- 1.0\n4 10 0.3 1 1 1.0 ----\n5 10 1.5 1 1 1.0 4.0\n")
    res = ES.analyse(str(tdir))
    assert res["reactive_paths"] == 4 and res["unclear"] == 1 and res["counts"] == {"B": 1, "C": 2}
    assert res["weighted_fractions"]["B"] == pytest.approx(1.0 / 4.0) and res["weighted_fractions"]["C"] == pytest.approx(3.0 / 4.0)
    assert "rates_per_phase_point" not in res
    (tdir / "wham").mkdir()
    (tdir / "wham" / "runav_rate.txt").write_text("# \n10 0.1 2.0e-5\n20 0.1 1.0e-5\n")
    res = ES.analyse(str(tdir))
    assert res["rates_per_phase_point"]["C"] == pytest.approx(7.5e-6)
    # status of a system: rate per phase point and per time (timestep x subcycles)
    s = system(workdir=str(tmp_path))
    s["engine"]["settings"] = {"timestep": 0.01, "subcycles": 5}
    ri = G.rate_info(s, str(tdir))
    assert ri["per_phase_point"] == pytest.approx(1.0e-5) and ri["per_time"] == pytest.approx(1.0e-5 / 0.05)
    out = subprocess.run([sys.executable, "-m", "infretis.tools.designer.endstates", str(tdir)], capture_output=True, text=True, check=True)
    assert "C" in out.stdout and "7.5000e-06" in out.stdout


def test_status_setup_and_probe_subcycles(tmp_path):
    """Status carries the setup of every run; the probe has its own output frequency."""
    s = system(workdir=str(tmp_path))
    s["settings"]["probe_subcycles"] = 30      # coarser than the engine's 10 (never finer)
    G.generate(s, str(tmp_path))
    st = G.status(s, str(tmp_path))
    v = st["bound_to_free"]
    assert v["exists"] and not v["started"] and v["from"] == "bound" and v["to"] == ["free"]
    assert v["interfaces"] and v["subcycles"] == 10 and st["free_to_bound"]["from"] == "free"
    r = S.api_probe({"system": s, "transition": s["transitions"][0]["id"], "state": "a", "nsteps": 4}, str(tmp_path))
    assert r["n"] == 4
    import tomli

    cfg = tomli.load(open(tmp_path / ".probe" / "bound_to_free" / "infretis.toml", "rb"))
    assert cfg["engine"]["subcycles"] == 30


def test_import_toml_applies_to_every_run(tmp_path):
    """An uploaded infretis.toml sets engine + settings and its other keys reach every generated run."""
    import tomli

    text = """
[infinit]
pL = 0.3
skip = 0.05
steps_per_iter = [40, 160]
nskip = 7
[runner]
workers = 3
wmdrun = ["0", "1", "2"]
[simulation]
steps = 777
seed = 5
interfaces = [1.0, 2.0]
load_dir = "old"
shooting_moves = ["wf", "wf"]
[simulation.tis_set]
maxlength = 4321
zero_momentum = true
n_jumps = 2
interface_cap = 9.0
[engine]
class = "lammps"
engine = "lammps"
input_path = "lammps_input"
lmp = "lmp_serial"
timestep = 0.003
subcycles = 250
temperature = 0.1
atom_style = "oxdna"
library = true
frozen = [57]
some_other_key = "kept"
[orderparameter]
class = "Old"
module = "old.py"
[output]
screen = 50
chunk_size = 12345
"""
    r = G.import_toml(text)
    e = r["engine"]
    assert e["class"] == "lammps" and e["settings"]["library"] == "library" and e["settings"]["frozen"] == "57"
    assert e["settings"]["atom_style"] == "oxdna" and e["settings"]["lmp"] == "lmp_serial" and e["settings"]["subcycles"] == 250
    assert r["settings"] == {"workers": 3, "steps": 777, "seed": 5, "maxlength": 4321, "zero_momentum": True, "n_jumps": 2,
                             "interface_cap": 9.0, "pL": 0.3, "skip": 0.05, "steps_per_iter": [40, 160], "chunk_mib": 12345 / (1 << 20)}
    assert "orderparameter" not in r["base"] and "interfaces" not in r["base"]["simulation"] and "wmdrun" not in r["base"]["runner"]
    assert r["base"]["engine"]["some_other_key"] == "kept" and r["base"]["infinit"]["nskip"] == 7
    assert any("some_other_key" in n for n in r["notes"]) and any("orderparameter" in n for n in r["notes"])
    # the leftovers reach a generated run (turtlemd toy system here), the designer's own keys win
    s = system(workdir=str(tmp_path), both=False)
    s["settings"].update(r["settings"]); s["settings"]["workers"] = 1
    s["toml_base"] = r["base"]; s["toml_name"] = "x.toml"
    G.generate(s, str(tmp_path))
    cfg = tomli.load(open(tmp_path / "transitions" / "bound_to_free" / "infretis.toml", "rb"))
    assert cfg["infinit"]["nskip"] == 7 and cfg["simulation"]["shooting_moves"] == ["wf", "wf"] and cfg["output"]["screen"] == 50
    assert cfg["simulation"]["tis_set"]["maxlength"] == 4321 and cfg["simulation"]["tis_set"]["interface_cap"] == 9.0
    assert cfg["simulation"]["load_dir"] == "load" and cfg["runner"]["workers"] == 1 and cfg["runner"]["wmdrun"] == ["0"]
    assert cfg["output"]["storage"] == "packed" and "interface_cap" in cfg["simulation"]["tis_set"]
    s["settings"]["interface_cap"] = ""      # a setting cleared in the form is not resurrected from the toml
    G.generate(s, str(tmp_path / "again"))
    cfg2 = tomli.load(open(tmp_path / "again" / "transitions" / "bound_to_free" / "infretis.toml", "rb"))
    assert "interface_cap" not in cfg2["simulation"]["tis_set"] and cfg2["infinit"]["auto_cap"] is True
    assert "auto_cap" not in cfg["infinit"]          # a fixed cap: no automatic one
    s["settings"]["interface_cap"] = "none"  # no cap at all
    G.generate(s, str(tmp_path / "none"))
    cfg3 = tomli.load(open(tmp_path / "none" / "transitions" / "bound_to_free" / "infretis.toml", "rb"))
    assert "interface_cap" not in cfg3["simulation"]["tis_set"] and "auto_cap" not in cfg3["infinit"]
    assert cfg["orderparameter"]["class"] != "Old" and cfg["engine"]["class"] == "turtlemd" and "some_other_key" in cfg["engine"]
    assert cfg["infinit"]["cstep"] == -1 and cfg["simulation"]["interfaces"][0] != 1.0
    # the server route
    assert S.api_import_toml({"content": text})["settings"]["workers"] == 3


def test_server_file_browser(tmp_path):
    """The GUI lists and reads files on the server (the browser cannot see them)."""
    from infretis.tools.designer import server as srv

    (tmp_path / "sub").mkdir()
    (tmp_path / "a.lammpstrj").write_text("ITEM: TIMESTEP\n0\n")
    (tmp_path / ".hidden").write_text("x")
    r = srv.api_files(str(tmp_path))
    assert r["exists"] and r["dirs"] == ["sub"] and [f["name"] for f in r["files"]] == ["a.lammpstrj"]
    assert r["parent"] == str(tmp_path.parent)
    assert not srv.api_files(str(tmp_path / "nope"))["exists"]
    f = srv.api_read_file({"path": str(tmp_path / "a.lammpstrj")})
    assert f["name"] == "a.lammpstrj" and f["content"].startswith("ITEM: TIMESTEP")
    with pytest.raises(ValueError):
        srv.api_read_file({"path": str(tmp_path / "sub")})


def test_background_job_reports_progress_and_result():
    import time
    from infretis.tools.designer import server as srv

    def work(progress):
        progress("step 1")
        time.sleep(0.2)
        return {"ok": True}

    jid = srv.start_job(work, "test")
    time.sleep(0.05)
    j = srv.api_job(jid)
    assert not j["done"] and j["status"] == "step 1" and j["label"] == "test"
    for _ in range(50):
        j = srv.api_job(jid)
        if j["done"]:
            break
        time.sleep(0.05)
    assert j["done"] and j["result"] == {"ok": True}

    def bad(progress):
        raise ValueError("boom")

    jid = srv.start_job(bad, "bad")
    for _ in range(50):
        j = srv.api_job(jid)
        if j["done"]:
            break
        time.sleep(0.02)
    assert "boom" in j["error"]
    with pytest.raises(ValueError):
        srv.api_job("nope")


def _vacancy_hop():
    """A 3x3x3 Pb lattice (spacing 6, Pb-Br 3.0 as in CsPbBr3) with one Br on the Pb0-Pb9 bond midpoint (A)
    that hops to the Pb9-Pb18 midpoint (B)."""
    pb = [(6.0 * i, 6.0 * j, 6.0 * k) for i in range(3) for j in range(3) for k in range(3)]
    # Pb0 = (0,0,0), Pb9 = (6,0,0), Pb18 = (12,0,0)
    a_pos = pb + [(3.0, 0.3, 0.0)]
    b_pos = pb + [(9.0, 0.3, 0.0)]
    names = ["Pb"] * 27 + ["Br"]

    def xyz(pos):
        return f"{len(pos)}\nLattice=\"18 0 0 0 18 0 0 0 18\"\n" + "\n".join(f"{n} {x} {y} {z}" for n, (x, y, z) in zip(names, pos))

    return parse_xyz(xyz(a_pos)), parse_xyz(xyz(b_pos))


def test_migration_candidates_for_a_vacancy_hop(tmp_path):
    a, b = _vacancy_hop()
    c = candidates(a, b)
    kinds = {x["kind"] for x in c}
    assert {"site", "bipolar", "collective"} <= kinds
    site = next(x for x in c if x["kind"] == "site")
    assert site["atom"] == 27 and set(site["refs"]) == {9, 18}          # the B site is the Pb9-Pb18 midpoint
    assert site["lambda_b"] > site["lambda_a"] and site["lambda_b"] == pytest.approx(-0.3, abs=1e-6)
    bip = next(x for x in c if x["kind"] == "bipolar")
    assert set(bip["refs_a"]) == {0, 9} and set(bip["refs_b"]) == {9, 18}
    assert bip["lambda_a"] < 0 < bip["lambda_b"] and bip["lambda_a"] == pytest.approx(-bip["lambda_b"], abs=1e-6)
    col = next(x for x in c if x["kind"] == "collective")
    assert all(p[0] == 27 for p in col["pairs"]) and col["lambda_b"] > col["lambda_a"]
    for x in c:
        assert x["lambda_b"] > x["lambda_a"]
    # the generated module reproduces every new kind
    for kind in ("site", "bipolar", "collective") + (("coordination",) if "coordination" in kinds else ()):
        cand = next(x for x in c if x["kind"] == kind)
        files = op_files(cand, a, b)
        d = tmp_path / kind
        d.mkdir()
        for name, content in files["files"].items():
            (d / name).write_text(content)
        spec = importlib.util.spec_from_file_location("op_designer_" + kind, d / "op_designer.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sec = dict(files["section"])
        cwd = os.getcwd()
        os.chdir(d)
        try:
            op = getattr(mod, sec["class"])(**{k: v for k, v in sec.items() if k not in ("class", "module")})
            assert op.calculate(FakeSystem(a))[0] == pytest.approx(cand["lambda_a"], abs=1e-6)
            assert op.calculate(FakeSystem(b))[0] == pytest.approx(cand["lambda_b"], abs=1e-6)
        finally:
            os.chdir(cwd)
    # a periodic image of the hop gives the same values
    b2 = dict(b)
    b2["pos"] = b["pos"].copy()
    b2["pos"][27] += np.array([18.0, 0.0, 0.0])
    c2 = candidates(a, b2)
    assert next(x for x in c2 if x["kind"] == "bipolar")["lambda_b"] == pytest.approx(bip["lambda_b"], abs=1e-6)


@pytest.mark.skipif(importlib.util.find_spec("turtlemd") is None, reason="turtlemd not installed")
def test_md_first_flow(tmp_path, monkeypatch):
    """Generate -> state MD (probe --keep) -> place_interfaces from the frames; external trajectories; MD-first submission."""
    import tomli
    from infretis.tools.designer import place_interfaces as P
    from infretis.tools.designer import probe as PR

    s = system(settings={"timestep": 0.0002, "subcycles": 2}, workdir=str(tmp_path))
    s["settings"]["md_nsteps"] = 30
    G.generate(s, str(tmp_path))
    md = G.md_status(s, str(tmp_path))
    assert set(md) == {"bound", "free"} and not md["bound"]["done"] and md["bound"]["generated"]
    # the MD job of a state (what md.sh runs)
    for state in ("bound", "free"):
        mdir = tmp_path / "md" / state
        line = [ln for ln in open(mdir / "md.sh") if "designer.probe" in ln][0].split()
        assert line[-1] == "--keep" and line[4] == "conf.xyz" and line[5] == "30"
        cwd = os.getcwd()
        try:
            PR.main([str(mdir), str(mdir / line[4]), line[5], str(mdir / "probe.json"), "0", "--keep"])
        finally:
            os.chdir(cwd)
        fr = json.load(open(mdir / "md_frames.json"))
        assert fr["n"] == 30 and fr["source"] == "designer" and all((mdir / f).is_file() for f in fr["files"])
        # lambda of every arrow attached to the state, on every frame, made while the MD ran (md_lambdas)
        from infretis.tools.designer import md_lambdas as ML
        meta, arrays = ML.load(str(mdir))
        attached = sorted(x["name"] for x in G.directions(s) if s["states"][0 if state == "bound" else 1]["id"]
                          in [x["from"]] + list(x["targets"]))
        assert meta["n"] == 30 and sorted(meta["runs"]) == attached and len(attached) == 2
        import tomli as _tomli
        first = _tomli.load(open(mdir / "infretis.toml", "rb"))["orderparameter"]["runs"][0]["name"]
        assert np.allclose(arrays[meta["runs"][first]["key"]], fr["lambda"])
        for n in attached:
            assert ML.column(str(mdir), str(tmp_path / "transitions" / n), 30) is not None
        # afterwards, in one pass through the trajectory, every run's lambda comes out the same
        again = tmp_path / f"again_{state}"
        shutil.copytree(mdir, again)
        os.remove(again / ML.NPZ)
        os.remove(again / ML.META)
        assert sorted(ML.evaluate(str(again), [str(tmp_path / "transitions" / n) for n in attached])["computed"]) == attached
        meta2, arrays2 = ML.load(str(again))
        for n in attached:
            assert np.allclose(arrays2[meta2["runs"][n]["key"]], arrays[meta["runs"][n]["key"]])
        shutil.rmtree(again)
    md = G.md_status(s, str(tmp_path))
    assert md["bound"]["done"] and md["bound"]["frames"] == 30 and md["free"]["source"] == "designer"
    # a trajectory put into md/<state>/ by hand replaces the designer's MD (frames counted from the file)
    ext = tmp_path / "md" / "free"
    os.rename(ext / "md_frames.json", ext / "md_frames.bak")
    shutil.copy(ext / "md_0.xyz", ext / "my_traj.xyz")
    fr = G.md_frames(str(ext), "turtlemd")
    assert fr["source"] == "external" and fr["files"] == ["my_traj.xyz"] and fr["n"] == 30 and fr["frames"][5] == ["my_traj.xyz", 5]
    r = S.api_md_file({"system": s, "state": s["states"][1]["id"], "name": "other.xyz", "content": open(ext / "md_0.xyz").read()}, str(tmp_path))
    assert r["frames"] == 60 and r["md"]["free"]["source"] == "external"
    os.remove(ext / "other.xyz")
    # interfaces of a run from the MD of its states (80th / 20th percentile), start from a frame near lambda_A
    rdir = tmp_path / "transitions" / "bound_to_free"
    before = tomli.load(open(rdir / "infretis.toml", "rb"))
    cwd = os.getcwd()
    try:
        assert P.main([str(rdir)]) == 0
    finally:
        os.chdir(cwd)
    cfg = tomli.load(open(rdir / "infretis.toml", "rb"))
    placed = json.load(open(rdir / "md_interfaces.json"))
    assert cfg["designer"]["interfaces_source"] == "md" and cfg["simulation"]["interfaces"] == placed["interfaces"]
    assert cfg["simulation"]["interfaces"] != before["simulation"]["interfaces"]
    # the first 20 % of each MD (md_skip) are equilibration and not used
    assert placed["percentiles"]["a"]["n"] == 24 and placed["percentiles"]["b0"]["n"] == 24
    res = cfg["infinit"]["lamres"]
    assert placed["percentiles"]["a"]["p80"] < placed["interfaces"][0] <= placed["percentiles"]["a"]["p80"] + res + 1e-12
    # lambda_B: the edge of the end state towards A (its lowest lambda), on the lamres grid at or below it
    assert placed["lambda_b_rule"] == "edge" and res == 0.001
    assert placed["percentiles"]["b0"]["min"] - res - 1e-12 < placed["interfaces"][1] <= placed["percentiles"]["b0"]["min"]
    assert placed["initial_lambda"] < placed["interfaces"][0]
    assert cfg["infinit"]["initial_conf"] == "initial_md.xyz" and (rdir / "initial_md.xyz").is_file()
    # the trajectory put there by hand had no lambda columns: placing evaluated it in one pass, on every frame
    from infretis.tools.designer import md_lambdas as ML
    assert ML.column(str(ext), str(rdir), 30) is not None
    st = G.status(s, str(tmp_path))["bound_to_free"]
    assert st["interfaces_source"] == "md" and st["md_interfaces"]["initial_frame"][1] == placed["initial_frame"][1]
    # a started run and hand-set interfaces are left alone; a run without MD fails with a message
    (rdir / "load").mkdir()
    assert P.main([str(rdir)]) == 0
    s["transitions"][0]["interfaces"] = [0.5, 1.5]
    G.write_transition(s, G.directions(s)[0], str(tmp_path / "transitions" / "by_hand"))
    assert P.main([str(tmp_path / "transitions" / "by_hand")]) == 0
    assert tomli.load(open(tmp_path / "transitions" / "by_hand" / "infretis.toml", "rb"))["simulation"]["interfaces"] == [0.5, 1.5]
    shutil.rmtree(tmp_path / "md" / "bound")
    assert P.main([str(tmp_path / "transitions" / "free_to_bound")]) == 1
    # MD-first submission: the RETIS job of a run depends on the MD jobs of its states that are not done
    calls = []
    monkeypatch.setattr(S, "_sbatch", lambda script, cwd, extra=None: (calls.append((os.path.basename(cwd), script, extra)) or (100 + len(calls), f"submitted job {100 + len(calls)}")))
    del s["transitions"][0]["interfaces"]
    G.generate(s, str(tmp_path))   # md/bound is back (free has its external trajectory: done)
    r = S.api_submit({"system": s, "runs": ["free_to_bound"]}, str(tmp_path))
    assert calls == [("bound", "md.sh", None), ("free_to_bound", "run.sh", ["--dependency=afterok:101"])]
    assert r["free_to_bound"].startswith("submitted job 102 (after MD job 101)") and "bound: submitted job 101" in r["MD"]
    assert "free: MD done" in r["MD"]
    r = S.api_submit_md({"system": s}, str(tmp_path))
    assert r["free"]["job"] is None and r["free"]["message"].startswith("MD done (")
    # pressing a Run button again submits nothing while the jobs are queued (job.txt + squeue / sacct)
    queued = {str(tmp_path / "md" / "bound"): 101, str(tmp_path / "transitions" / "free_to_bound"): 102}
    monkeypatch.setattr(G, "job_active", lambda folder: {"job": queued[folder], "state": "PENDING"} if folder in queued else None)
    calls.clear()
    plan = S.api_submit({"system": s, "runs": ["free_to_bound"], "dry": True}, str(tmp_path))
    assert plan["_new"] == 0 and "already pending" in plan["free_to_bound"]
    r = S.api_submit({"system": s, "runs": ["free_to_bound"]}, str(tmp_path))
    assert calls == [] and r["_new"] == 0
    r = S.api_submit_md({"system": s, "dry": True}, str(tmp_path))
    assert not r["bound"]["new"] and "already pending" in r["bound"]["message"] and not r["free"]["new"]
    assert calls == []
    # a run whose MD job is queued waits for that job instead of submitting the MD again
    # bound_to_free had an empty load/ and no job (it never got past its zero paths): Generate wrote it anew
    assert not (tmp_path / "transitions" / "bound_to_free" / "load").exists()
    plan = S.api_submit({"system": s, "runs": ["bound_to_free"], "dry": True}, str(tmp_path))
    assert plan["_new"] == 1 and plan["bound_to_free"].startswith("will be submitted")
    r = S.api_submit({"system": s, "runs": ["bound_to_free"]}, str(tmp_path))
    assert calls == [("bound_to_free", "run.sh", ["--dependency=afterok:101"])]
    script = open(tmp_path / "submit_all.sh").read()
    assert "squeue -h -j" in script and "queued" in script


@pytest.mark.skipif(importlib.util.find_spec("turtlemd") is None, reason="turtlemd not installed")
def test_md_stats(tmp_path):
    """lambda of every run on the MD of its states: computed on request, cached until the MD changes."""
    from infretis.tools.designer import probe as PR

    s = system(settings={"timestep": 0.0002, "subcycles": 2}, workdir=str(tmp_path))
    s["settings"]["md_nsteps"] = 25
    G.generate(s, str(tmp_path))
    r = S.api_md_stats({"system": s}, str(tmp_path))
    assert r["bound_to_free"]["keys"] == {} and not r["bound_to_free"]["needs_compute"]
    mdir = tmp_path / "md" / "bound"
    cwd = os.getcwd()
    try:
        PR.main([str(mdir), str(mdir / "conf.xyz"), "25", str(mdir / "probe.json"), "0", "--keep"])
    finally:
        os.chdir(cwd)
    r = S.api_md_stats({"system": s}, str(tmp_path))
    assert r["bound_to_free"]["needs_compute"] and r["free_to_bound"]["needs_compute"]
    r = S.api_md_stats({"system": s, "compute": True, "runs": ["bound_to_free"]}, str(tmp_path))
    v = r["bound_to_free"]
    a = v["keys"]["a"]
    assert v["missing"] == ["b0"] and a["state_id"] == "s1" and a["state"] == "bound" and a["frames_total"] == 25
    assert len(a["trace"]) == 25 and sum(a["hist"]["counts"]) == 20 and a["p5"] <= a["p50"] <= a["p95"]
    assert a["skip"] == 0.2 and a["n"] == 20
    # the frames reproduce what the MD recorded with the same order parameter
    lam = json.load(open(mdir / "md_frames.json"))["lambda"]
    assert np.allclose(a["trace"], lam)
    assert "proposed" not in v and v["interfaces_source"] == "margin"
    # cached: no compute flag needed; a changed MD marks it stale
    r = S.api_md_stats({"system": s, "runs": ["bound_to_free"]}, str(tmp_path))
    assert r["bound_to_free"]["keys"]["a"]["n"] == 20 and not r["bound_to_free"].get("stale")
    # the skip line (md_skip.json) is applied to the cached trace: no new evaluation, not stale
    from infretis.tools.designer import pages

    assert pages.set_skip(s, str(tmp_path), "s1", 0.4) == 0.4
    r = S.api_md_stats({"system": s, "runs": ["bound_to_free"]}, str(tmp_path))
    assert r["bound_to_free"]["keys"]["a"]["n"] == 15 and r["bound_to_free"]["keys"]["a"]["skip"] == 0.4
    assert not r["bound_to_free"].get("stale")
    pg = S.api_md_page({"system": s, "state": "s1"}, str(tmp_path))
    assert pg["done"] and pg["skip"] == 0.4 and pg["skip_default"] == 0.2 and pg["frames"] == 25
    assert pg["runs"]["bound_to_free"]["keys"]["a"]["n"] == 15
    shutil.copy(mdir / "md_0.xyz", mdir / "md_1.xyz")
    os.utime(mdir / "md_frames.json")
    with open(mdir / "md_frames.json", "a") as fh:
        fh.write(" ")
    r = S.api_md_stats({"system": s, "runs": ["bound_to_free"]}, str(tmp_path))
    assert r["bound_to_free"]["stale"] and r["bound_to_free"]["needs_compute"]


def test_resume_finish_and_failed_start(tmp_path, monkeypatch):
    """Run RETIS resumes a stopped run, leaves a finished one, and a run that failed before its first round is written anew."""
    import tomli
    import tomli_w
    from infretis.tools.designer import place_interfaces as P

    s = system(workdir=str(tmp_path))
    s["transitions"][0]["interfaces"] = [0.5, 1.5]     # by hand: no MD needed
    G.generate(s, str(tmp_path))
    rdir = tmp_path / "transitions" / "bound_to_free"
    calls = []
    monkeypatch.setattr(S, "_sbatch", lambda script, cwd, extra=None: (calls.append(os.path.basename(cwd)) or (7, "submitted job 7")))
    monkeypatch.setattr(G, "job_active", lambda folder: None)

    def set_toml(**infinit):
        c = tomli.load(open(rdir / "infretis.toml", "rb"))
        c["infinit"].update(infinit)
        tomli_w.dump(c, open(rdir / "infretis.toml", "wb"))

    # a run generated before the production round existed: its four short rounds are done -> resumed with production
    (rdir / "load").mkdir()
    c = tomli.load(open(rdir / "infretis.toml", "rb"))
    del c["designer"]["production_steps"]
    c["infinit"].update(steps_per_iter=[10, 20], cstep=2)
    tomli_w.dump(c, open(rdir / "infretis.toml", "wb"))
    plan = S.api_submit({"system": s, "runs": ["bound_to_free"], "dry": True}, str(tmp_path))
    assert plan["_new"] == 1 and plan["bound_to_free"].startswith("resume at infinit round 3 of 3 (production round of 10000 steps added)")
    S.api_submit({"system": s, "runs": ["bound_to_free"]}, str(tmp_path))
    assert calls == ["bound_to_free"]
    cwd = os.getcwd()
    try:   # what run.sh does first: the production round goes into the toml, the interfaces stay
        assert P.main([str(rdir)]) == 0
    finally:
        os.chdir(cwd)
    c = tomli.load(open(rdir / "infretis.toml", "rb"))
    assert c["infinit"]["steps_per_iter"] == [10, 20, 10000] and c["infinit"]["cstep"] == 2
    assert c["simulation"]["interfaces"][0] == 0.5
    # finished: nothing to submit
    set_toml(cstep=3)
    calls.clear()
    r = S.api_submit({"system": s, "runs": ["bound_to_free"]}, str(tmp_path))
    assert calls == [] and r["bound_to_free"].startswith("finished")
    assert G.status(s, str(tmp_path))["bound_to_free"]["finished"]
    # failed before its first round (zero paths): not resubmitted; Generate keeps it aside and writes it anew
    set_toml(cstep=-1)
    r = S.api_submit({"system": s, "runs": ["bound_to_free"]}, str(tmp_path))
    assert calls == [] and "Generate runs" in r["bound_to_free"]
    made = G.generate(s, str(tmp_path))
    assert any("written anew" in m for m in made) and not (rdir / "load").exists()
    assert len(os.listdir(tmp_path / "transitions_failed")) == 1
    # a started run that is under way is still never touched by Generate
    (rdir / "load").mkdir()
    set_toml(cstep=1)
    assert any(m.endswith("bound_to_free (exists, skipped)") for m in G.generate(s, str(tmp_path)))


XC = "3\nstate C\nH 0 0 0\nH 4.5 0 0\nH 5 0 0\n"


def three_states(workdir):
    """bound -> free and bound -> far, both measured by the H-H distance (0.74, 3.0, 4.5)."""
    s = system(workdir=workdir, both=False)
    s["states"].append({"id": "s3", "name": "far", "x": 2, "y": 0, "xyz": XC, "natoms": 3})
    c = candidates(parse_xyz(XA), parse_xyz(XC))
    s["transitions"].append({"id": "t3", "from": "s1", "targets": ["s3"], "op": choose(c), "candidates": c, "probe": {}})
    return s


def test_safeguard_rejects_other_states(tmp_path):
    """A run rejects paths that enter a state that is none of its own (free -> mono9 in free -> mono7)."""
    import tomli

    s = three_states(str(tmp_path))
    G.generate(s, str(tmp_path))
    with open(tmp_path / "transitions" / "bound_to_free" / "infretis.toml", "rb") as fh:
        cfg = tomli.load(fh)
    op = cfg["orderparameter"]
    assert op["class"] == "ForbiddenStates" and op["main"]["class"] != "ForbiddenStates"
    (far,) = op["forbidden"]
    assert far["state"] == "far" and "bound -> far" in cfg["designer"]["safeguard"][0]
    assert cfg["designer"]["safeguard"] and cfg["output"]["storage"] == "packed" and "packed" in cfg["designer"]["storage"]
    # bound -> far: 'free' would be recognised by the distance >= 2.77, which the end state far also reaches: not guarded
    with open(tmp_path / "transitions" / "bound_to_far" / "infretis.toml", "rb") as fh:
        cfg2 = tomli.load(fh)
    assert not cfg2["orderparameter"].get("forbidden")
    assert any("free" in n for n in cfg2["designer"]["safeguard_notes"])
    # the generated module rejects a frame in 'far' and passes the main order parameter through elsewhere
    rdir = tmp_path / "transitions" / "bound_to_free"
    spec = importlib.util.spec_from_file_location("op_sg", rdir / op["module"])
    mod = importlib.util.module_from_spec(spec)
    cwd = os.getcwd()
    os.chdir(rdir)
    try:
        spec.loader.exec_module(mod)
        guard = mod.ForbiddenStates(main=op["main"], forbidden=op["forbidden"])
        main = getattr(mod, op["main"]["class"])(**op["main"].get("kwargs", {}))
        ok = FakeSystem(parse_xyz(XB))
        assert guard.calculate(ok) == main.calculate(ok)
        with pytest.raises(Exception) as err:
            guard.calculate(FakeSystem(parse_xyz(XC)))
        assert getattr(err.value, "reject", False)
    finally:
        os.chdir(cwd)
    # no safeguard when switched off
    s["settings"]["forbid_other_states"] = "no"
    shutil.rmtree(tmp_path / "transitions")
    G.generate(s, str(tmp_path))
    with open(tmp_path / "transitions" / "bound_to_free" / "infretis.toml", "rb") as fh:
        assert tomli.load(fh)["orderparameter"]["class"] != "ForbiddenStates"


def test_excluded_too_fast_and_failures(tmp_path, monkeypatch):
    """Arrows that do not occur get no run; a too-fast run and an uninspected failure are not submitted."""
    s = three_states(str(tmp_path))
    s["transitions"][1]["exclude"] = "too fast"
    s["transitions"][0]["interfaces"] = [0.8, 2.9]     # by hand: no MD needed
    made = G.generate(s, str(tmp_path))
    assert any("does not occur" in m for m in made)
    assert not (tmp_path / "transitions" / "bound_to_far").exists()
    st = G.status(s, str(tmp_path))
    assert st["bound_to_far"]["excluded"] == "too fast" and not st["bound_to_free"]["excluded"]
    calls = []
    monkeypatch.setattr(S, "_sbatch", lambda script, cwd, extra=None: (calls.append(os.path.basename(cwd)) or (7, "submitted job 7")))
    monkeypatch.setattr(G, "job_active", lambda folder: None)
    rdir = tmp_path / "transitions" / "bound_to_free"
    # a failed job: red until inspected
    fake = {"job": 42, "log": "slurm-42.log", "state": "FAILED", "note": "RuntimeError: too many consecutive failures (Unphysical frame)"}
    monkeypatch.setattr(G, "slurm_info", lambda folder: dict(fake) if str(folder).endswith("bound_to_free") else None)
    f = G.failure(str(rdir))
    assert f["job"] == 42 and not f["inspected"] and "unstable" in f["reason"]
    r = S._submit({"system": s, "dry": True}, str(tmp_path))
    assert "inspect it" in r["bound_to_free"] and "does not occur" in r["bound_to_far"] and r["_new"] == 0
    from infretis.tools.designer import pages

    assert pages.mark_inspected(str(rdir)) == 42 and G.failure(str(rdir))["inspected"]
    r = S._submit({"system": s, "dry": True}, str(tmp_path))
    assert r["bound_to_free"].startswith("will be submitted") and r["_new"] == 1
    # a cancelled job is no failure
    fake["state"] = "CANCELLED by 1"
    assert G.failure(str(rdir)) is None
    # the start state's MD reaches lambda_B: place_interfaces writes outcome.json, and the run is not submitted
    from infretis.tools.designer import place_interfaces as P

    P.write_outcome(str(rdir), "too_fast", "the plain MD reaches lambda_B")
    assert G.status(s, str(tmp_path))["bound_to_free"]["outcome"]["outcome"] == "too_fast"
    r = S._submit({"system": s}, str(tmp_path))
    assert "does not occur in RETIS" in r["bound_to_free"] and not calls


def test_too_fast_rule():
    from infretis.tools.designer import place_interfaces as P

    a = {"trace": [0.0] * 8 + [1.0, 0.1], "skip": 0.2}
    assert P.too_fast(a, 0.9) and "1 of 8" in P.too_fast(a, 0.9)
    assert P.too_fast(a, 1.5) == ""
    a = {"trace": [2.0] + [0.0] * 9, "skip": 0.2}   # reached only in the skipped start: not too fast
    assert P.too_fast(a, 1.0) == ""


def test_retis_page_wham(tmp_path):
    """The RETIS page analyses one infinit round with inft wham: flux, P_cross, rate, block errors, free energy."""
    from infretis.tools.designer import pages

    s = system(workdir=str(tmp_path), both=False)
    s["transitions"][0]["interfaces"] = [0.8, 2.9]
    G.generate(s, str(tmp_path))
    rdir = tmp_path / "transitions" / "bound_to_free"
    assert pages.retis_page(s, str(rdir))["status"] == "not analysed yet"
    assert pages.run_wham(s, str(rdir))["status"] == "the run has not started"
    (rdir / "load").mkdir()
    assert pages.run_wham(s, str(rdir))["status"] == "too few paths for WHAM yet"


def test_diagnose_adjust_and_run_anew(tmp_path, monkeypatch):
    """RETIS sheet: the moves of a run from sim.log with hints, the rounds still to come and maxlength can change,
    and a run can be put aside to be written anew."""
    import tomli
    import tomli_w
    from infretis.tools.designer import pages

    s = system(workdir=str(tmp_path), both=False)
    s["transitions"][0]["interfaces"] = [0.8, 2.9]
    G.generate(s, str(tmp_path))
    rdir = tmp_path / "transitions" / "bound_to_free"
    monkeypatch.setattr(G, "job_active", lambda folder: None)
    cfg = tomli.load(open(rdir / "infretis.toml", "rb"))
    cfg["infinit"]["cstep"] = 0
    cfg["infinit"]["steps_per_iter"] = [20, 40, 1000]
    cfg["simulation"]["tis_set"]["maxlength"] = 2000
    tomli_w.dump(cfg, open(rdir / "infretis.toml", "wb"))
    cfg["current"] = {"cstep": 20, "maxop": 0.85}
    tomli_w.dump(cfg, open(rdir / "restart.toml", "wb"))
    (rdir / "sim.log").write_text(
        "[INFO]: shooted sh in ensembles: 000 with paths: 0 -> 0\n[INFO]: with status: BTX len: 1999 op: [0.0000 0.0834] and\n" * 10
        # the random length cap of the shooting move (FTL/BTL) is no maxlength hit: no hint for [0+]
        + "[INFO]: shooted sh in ensembles: 001 with paths: 1 -> 1\n[INFO]: with status: FTL len: 12 op: [0.0000 0.0834] and\n" * 6
        + "[INFO]: shooted sh in ensembles: 001 with paths: 1 -> 1\n[INFO]: with status: BTL len: 9 op: [0.0000 0.0834] and\n" * 4
        + "[INFO]: shooted wf in ensembles: 002 with paths: 7 -> 8\n[INFO]: with status: ACC len: 3 op: [0.0000 0.8500] and\n")
    (rdir / "last_infretis_pcross.txt").write_text("0.8 1.0\n0.82 1.0\n0.85 0.0\n")
    d = pages.diagnose(str(rdir))
    assert d["ensembles"][0]["name"] == "[0-]" and d["ensembles"][0]["status"] == {"BTX": 10} and d["ensembles"][2]["status"] == {"ACC": 1}
    keys = {h["key"] for h in d["hints"]}
    assert [h["text"][:5] for h in d["hints"] if h["key"] == "maxlength"] == ["[0-]:"]
    assert {"maxlength", "rounds"} <= keys and d["round_length"] == 20 and d["moves_in_round"] == 20
    # round 1 already has 20 moves: it can grow but not shrink below that
    with pytest.raises(ValueError):
        pages.adjust_run(str(rdir), [10, 40, 1000])
    ch = pages.adjust_run(str(rdir), [40, 160, 400, 1000], 20000)
    assert len(ch) == 2 and (rdir / "adjustments.log").exists()
    for f in ("infretis.toml", "restart.toml"):
        c = tomli.load(open(rdir / f, "rb"))
        assert c["infinit"]["steps_per_iter"] == [40, 160, 400, 1000] and c["simulation"]["tis_set"]["maxlength"] == 20000
    # rounds that are done stay
    c = tomli.load(open(rdir / "infretis.toml", "rb"))
    c["infinit"]["cstep"] = 1
    tomli_w.dump(c, open(rdir / "infretis.toml", "wb"))
    with pytest.raises(ValueError):
        pages.adjust_run(str(rdir), [50, 160, 400, 1000])
    assert pages.adjust_run(str(rdir), [40, 160, 400, 1000]) == []
    # a run with a job is not touched
    monkeypatch.setattr(G, "job_active", lambda folder: {"job": 1, "state": "RUNNING"})
    with pytest.raises(ValueError):
        pages.adjust_run(str(rdir), [40, 200, 400, 1000])
    with pytest.raises(ValueError):
        pages.run_anew(str(tmp_path), "bound_to_free")
    monkeypatch.setattr(G, "job_active", lambda folder: None)
    aside = pages.run_anew(str(tmp_path), "bound_to_free")
    assert not rdir.exists() and os.path.isdir(aside) and "transitions_failed" in aside
    assert G.status(s, str(tmp_path))["bound_to_free"]["exists"] is False


def test_fe2d_ready_rule():
    from infretis.tools.designer import pages

    assert not pages.fe2d_ready({"status": "too few paths"})[0]
    assert not pages.fe2d_ready({"status": "ok", "reactive": 3, "rel_err": {"rate": 0.1}})[0]
    ok, why = pages.fe2d_ready({"status": "ok", "reactive": 30, "rel_err": {"rate": 0.5}})
    assert not ok and "50 %" in why
    assert pages.fe2d_ready({"status": "ok", "reactive": 30, "rel_err": {"rate": 0.15}})[0]


def test_free_energy_histogram_drops_outside_points():
    from inftools.analysis.Free_energy import update_histogram

    h = update_histogram(np.array([-0.5, 0.5, 1.5, 9.5, 10.5]), 1.0, np.zeros(10), 0.0, None, 1.0, None)
    assert h.sum() == 3 and h[0] == 1 and h[9] == 1
    h2 = update_histogram(np.array([[0.5, 0.5, 5.0], [0.5, 7.0, 0.5]]), 1.0, np.zeros((4, 4)), 0.0, 0.0, 1.0, 1.0)
    assert h2.sum() == 1 and h2[0, 0] == 1


def test_stop_and_restart_one_run(tmp_path, monkeypatch):
    """RETIS sheet: Stop cancels the job of one run, Restart submits only that run (with the usual guards)."""
    s = system(workdir=str(tmp_path))
    for t in s["transitions"]:
        t["interfaces"] = [0.8, 2.9] if t["id"] == "t1" else [-2.9, -0.8]
    G.generate(s, str(tmp_path))
    calls, cancelled = [], []
    monkeypatch.setattr(S, "_sbatch", lambda script, cwd, extra=None: (calls.append(os.path.basename(cwd)) or (7, "submitted job 7")))
    active = {"bound_to_free": {"job": 5, "state": "RUNNING"}}
    monkeypatch.setattr(G, "job_active", lambda folder: active.get(os.path.basename(str(folder))))

    class Done:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr(S.subprocess, "run", lambda args, **kw: (cancelled.append(args) or Done()))
    r = S.api_stop_run({"system": s, "run": "bound_to_free"}, str(tmp_path))
    assert r["job"] == 5 and cancelled == [["scancel", "5"]]
    assert "already stopped" in S.api_stop_run({"system": s, "run": "free_to_bound"}, str(tmp_path))["message"]
    # running: restart refuses; stopped: only this run goes out
    assert S.api_restart_run({"system": s, "run": "bound_to_free", "dry": True}, str(tmp_path))["new"] == 0
    active.clear()
    plan = S.api_restart_run({"system": s, "run": "bound_to_free", "dry": True}, str(tmp_path))
    assert plan["new"] == 1 and not calls
    r = S.api_restart_run({"system": s, "run": "bound_to_free"}, str(tmp_path))
    assert r["new"] == 1 and calls == ["bound_to_free"]


def test_stop_all(tmp_path, monkeypatch):
    """Stop all: lists (dry) and cancels every active job of the project, MD and runs, in one scancel."""
    s = system(workdir=str(tmp_path))
    for t in s["transitions"]:
        t["interfaces"] = [0.8, 2.9] if t["id"] == "t1" else [-2.9, -0.8]
    G.generate(s, str(tmp_path))
    active = {"bound_to_free": {"job": 5, "state": "RUNNING"}, "free": {"job": 3, "state": "PENDING"}}
    os.makedirs(tmp_path / "md" / "free", exist_ok=True)
    monkeypatch.setattr(G, "job_active", lambda folder: active.get(os.path.basename(str(folder))))
    cancelled = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr(S.subprocess, "run", lambda args, **kw: (cancelled.append(args) or Done()))
    plan = S.api_stop_all({"system": s, "dry": True}, str(tmp_path))
    assert sorted(j["job"] for j in plan["jobs"]) == [3, 5] and not cancelled
    S.api_stop_all({"system": s}, str(tmp_path))
    assert cancelled == [["scancel", "3", "5"]]
    active.clear()
    assert S.api_stop_all({"system": s}, str(tmp_path))["jobs"] == [] and len(cancelled) == 1


def test_auto_rounds(tmp_path):
    """Default infinit rounds: the first is 5 x workers, then progressively longer, then production."""
    import tomli

    assert G.auto_rounds(8) == [40, 160, 400, 1000, 2000] and G.auto_rounds(2) == [10, 40, 100, 250, 500]
    assert G.rounds_setting({"workers": 4, "steps_per_iter": "auto"}) == [20, 80, 200, 500, 1000]
    assert G.rounds_setting({"workers": 4, "steps_per_iter": [10, 20]}) == [10, 20]
    assert G.DEFAULTS["maxlength"] == 20000
    s = system(workdir=str(tmp_path))
    s["settings"] = {"workers": 2, "steps": 5000}
    for t in s["transitions"]:
        t["interfaces"] = [0.8, 2.9] if t["id"] == "t1" else [-2.9, -0.8]
    G.generate(s, str(tmp_path))
    with open(tmp_path / "transitions" / "bound_to_free" / "infretis.toml", "rb") as fh:
        c = tomli.load(fh)
    assert c["infinit"]["steps_per_iter"] == [10, 40, 100, 250, 500, 5000]
    assert c["simulation"]["tis_set"]["maxlength"] == 20000


def test_regenerate(tmp_path, monkeypatch):
    """Regenerate: settings applied in place to a started run (progress kept), from scratch, and state MDs."""
    import tomli
    import tomli_w
    from infretis.tools.designer import pages as P

    monkeypatch.setattr(G, "job_active", lambda folder: None)
    s = system(workdir=str(tmp_path))
    s["settings"] = {"workers": 2, "steps": 5000, "steps_per_iter": [10, 20, 30], "maxlength": 2000, "slurm_mem": "4G"}
    for t in s["transitions"]:
        t["interfaces"] = [0.8, 2.9] if t["id"] == "t1" else [-2.9, -0.8]
    G.generate(s, str(tmp_path))
    run = tmp_path / "transitions" / "bound_to_free"
    os.makedirs(run / "load")                      # started: in round 2 (cstep 1) with 15 moves
    c = tomli.load(open(run / "infretis.toml", "rb"))
    c["infinit"]["cstep"] = 1
    tomli_w.dump(c, open(run / "infretis.toml", "wb"))
    r = json.loads(json.dumps(c))
    r["current"] = {"cstep": 15}
    tomli_w.dump(r, open(run / "restart.toml", "wb"))
    (run / "load" / "keep.txt").write_text("paths")
    s["settings"].update(steps_per_iter="auto", maxlength=20000, slurm_mem="16G", pL=0.25, workers=8)
    plan = P.regenerate(s, str(tmp_path), "settings", dry=True)
    it = {i["name"]: i for i in plan["items"]}
    assert it["bound_to_free"]["ok"] and it["free_to_bound"]["action"].startswith("not started")
    assert not os.path.exists(run / "adjustments.log")        # dry: nothing written
    P.regenerate(s, str(tmp_path), "settings", names=["bound_to_free"], dry=False)
    for f in ("infretis.toml", "restart.toml"):
        c = tomli.load(open(run / f, "rb"))
        # round 1 done; auto rounds with the run's own 2 workers ([10, 40, 100, 250, 500]) from round 2 on
        assert c["infinit"]["steps_per_iter"] == [10, 40, 100, 250, 500, 5000], c["infinit"]["steps_per_iter"]
        assert c["simulation"]["tis_set"]["maxlength"] == 20000 and c["infinit"]["pL"] == 0.25
        assert c["runner"]["workers"] == 2
    sh = (run / "run.sh").read_text()
    assert "--mem=16G" in sh and f'cd "{run}"' in sh and "designer_regen_" not in sh and "--job-name=bound_to_free" in sh
    assert (run / "load" / "keep.txt").exists() and sorted(os.listdir(run.parent)) == ["bound_to_free", "free_to_bound"]
    assert P.regenerate(s, str(tmp_path), "settings", dry=True)["items"][0]["ok"] is False   # applied: nothing left
    # a failed last job need not be inspected first: applying the settings counts as its inspection, also with
    # nothing left to change (the run.sh / toml stay as they are)
    (run / "slurm-77.log").write_text("x\n")
    monkeypatch.setattr(G, "slurm_info", lambda folder: {"job": "77", "state": "OUT_OF_MEMORY", "note": "oom"})
    before = (run / "run.sh").read_text(), (run / "adjustments.log").read_text()
    it = P.regenerate(s, str(tmp_path), "settings", dry=True)["items"][0]
    assert it["ok"] and "nothing to change" in it["action"] and "job 77" in it["action"]
    done = P.regenerate(s, str(tmp_path), "settings", names=["bound_to_free"], dry=False)["items"][0]
    assert "77 marked as inspected" in done["done"] and G.failure(str(run))["inspected"]
    assert ((run / "run.sh").read_text(), (run / "adjustments.log").read_text()) == before
    assert P.regenerate(s, str(tmp_path), "settings", dry=True)["items"][0]["ok"] is False   # inspected now
    # from scratch: the old folder goes aside
    P.regenerate(s, str(tmp_path), "anew", names=["bound_to_free"], dry=False)
    assert not (run / "load").exists() and os.listdir(tmp_path / "transitions_failed")
    # a run whose job failed before it started (no load/) is written anew in its own folder, where the old log
    # stays: writing it anew counts as the inspection, so Run RETIS takes it at once
    other = tmp_path / "transitions" / "free_to_bound"
    assert not G.failure(str(other))["inspected"]
    done = next(i for i in P.regenerate(s, str(tmp_path), "anew", names=["free_to_bound"], dry=False)["items"] if i["name"] == "free_to_bound")
    assert "written anew" in done["done"] and "77 marked as inspected" in done["done"] and G.failure(str(other))["inspected"]
    # MD: a done MD goes to md_old/, its skip is kept
    mdir = tmp_path / "md" / "bound"
    os.makedirs(mdir, exist_ok=True)
    (mdir / "md_frames.json").write_text("{}")
    (mdir / "md_skip.json").write_text('{"skip": 0.3}')
    res = P.regenerate(s, str(tmp_path), "md", names=["bound"], dry=False)
    assert res["applied"] == ["bound"] and os.listdir(tmp_path / "md_old")
    assert not (mdir / "md_frames.json").exists() and (mdir / "md_skip.json").exists() and (mdir / "md.sh").exists()


def test_md_steps_and_subcycles(tmp_path):
    """State MD: length in MD steps, frames = MD steps / MD subcycles; subcycles are integers >= the engine's."""
    import tomli

    s = system(workdir=str(tmp_path))
    esub = G.engine_subcycles(s)
    assert G.md_output(s) == (esub, 2000, 2000 * esub)                  # legacy default: 2000 frames
    s["settings"].update(md_steps=100 * 3 * esub, probe_subcycles=3 * esub)
    assert G.md_output(s) == (3 * esub, 100, 300 * esub)
    for bad in ({"probe_subcycles": 2.5}, {"probe_subcycles": "x"}, {"md_steps": "1e3.5"}, {"md_steps": 12.5}):
        with pytest.raises(ValueError):
            G.md_output({**s, "settings": {**s["settings"], **bad}})
    if esub > 1:
        with pytest.raises(ValueError, match="at least the engine"):
            G.md_output({**s, "settings": {**s["settings"], "probe_subcycles": esub - 1}})
    sid = s["states"][0]["id"]
    mdir = tmp_path / "md" / "x"
    G.write_md_dir(s, sid, str(mdir))
    assert "probe.json" in (mdir / "md.sh").read_text() and " 100 probe.json" in (mdir / "md.sh").read_text()
    assert tomli.load(open(mdir / "infretis.toml", "rb"))["engine"]["subcycles"] == 3 * esub


def test_json_safe_replaces_nan():
    """Replies never carry NaN / inf (browsers reject the whole JSON)."""
    out = S.json_safe({"a": float("nan"), "b": [1.0, float("inf"), {"c": -float("inf")}], "d": 2})
    assert out == {"a": None, "b": [1.0, None, {"c": None}], "d": 2}
    json.loads(json.dumps(out, allow_nan=False))


def test_stop_when_converged(tmp_path, monkeypatch):
    """run.sh starts converge.py; it stops once the rate's block error does not move; Run RETIS skips a converged run;
    Restart continues it without the automatic stop."""
    from infretis.tools.designer import converge as C

    h = lambda n, e, r=20, prod=True: {"paths": n, "rel_err": e, "reactive": r, "production": prod}  # noqa: E731
    assert C.converged([h(100, .5), h(200, .3), h(300, .2), h(400, .15)], .05, 3, 10) is None       # still falling
    assert C.converged([h(100, .3), h(200, .2), h(300, .201), h(400, .199), h(500, .2)], .05, 3, 10)
    assert C.converged([h(100, .2), h(200, .2), h(200, .2), h(300, .2)], .05, 3, 10) is None        # no new paths
    assert C.converged([h(100, .2, 3), h(200, .2, 3), h(300, .2, 3), h(400, .2, 3)], .05, 3, 10) is None  # few reactive
    assert C.converged([h(100, .2, 20, False)] * 4, .05, 3, 10) is None                             # not production
    # the block error has to be below converge_max_err (default 40 %), the skipped start has to suffice
    stable = [h(100, 1.5), h(200, 1.5), h(300, 1.51), h(400, 1.5)]
    assert C.converged(stable, .05, 3, 10) and C.converged(stable, .05, 3, 10, 0.4) is None
    assert C.DEFAULTS["converge_max_err"] == 0.4
    low = [h(100, .3), h(200, .3), h(300, .3), dict(h(400, .3), skip_ok=False)]
    assert C.converged(low, .05, 3, 10, 0.4) is None
    low[-1].update(skip_ok=True, skip_text="the second half agrees")
    assert "below 40 %" in C.converged(low, .05, 3, 10, 0.4) and "second half agrees" in C.converged(low, .05, 3, 10, 0.4)
    low[-1]["skip_ok"] = None                                                                    # no verdict: no block
    assert C.converged(low, .05, 3, 10, 0.4)

    s = system(workdir=str(tmp_path))
    for t in s["transitions"]:
        t["interfaces"] = [0.8, 2.9] if t["id"] == "t1" else [-2.9, -0.8]
    G.generate(s, str(tmp_path))
    run = tmp_path / "transitions" / "bound_to_free"
    sh = (run / "run.sh").read_text()
    assert "infretis.tools.designer.converge . --pid $inf" in sh and "[ -f converged.json ] && exit 0" in sh
    assert C.enabled(str(run))
    # the watcher: three stable checks in production -> converged.json and the job is stopped
    errs = iter([.3, .2, .201, .199, .2])
    n = iter(range(100, 1000, 100))
    monkeypatch.setattr(C, "check", lambda tdir: h(next(n), next(errs)))
    stopped = []
    monkeypatch.setattr(C, "stop_job", lambda pid: stopped.append(pid))
    for _ in range(5):
        why = C.watch(str(run), pid=None, once=True)
    assert why and stopped == [None] and (run / "converged.json").exists() and (run / "convergence.json").exists()
    # Run RETIS skips it; Restart continues it without the stop
    import tomli
    import tomli_w

    os.makedirs(run / "load")
    c = tomli.load(open(run / "infretis.toml", "rb"))
    c["infinit"]["cstep"] = len(c["infinit"]["steps_per_iter"]) - 1      # in the production round
    tomli_w.dump(c, open(run / "infretis.toml", "wb"))
    monkeypatch.setattr(G, "job_active", lambda folder: None)
    monkeypatch.setattr(S, "_sbatch", lambda script, cwd, extra=None: (9, "submitted job 9"))
    assert "converged" in S._submit({"system": s, "runs": ["bound_to_free"]}, str(tmp_path))["bound_to_free"]
    assert G.status(s, str(tmp_path))["bound_to_free"]["converged"]
    plan = S.api_restart_run({"system": s, "run": "bound_to_free", "dry": True}, str(tmp_path))
    assert plan["new"] == 1 and "without the automatic stop" in plan["message"] and (run / "converged.json").exists()
    S.api_restart_run({"system": s, "run": "bound_to_free"}, str(tmp_path))
    assert not (run / "converged.json").exists() and (run / "autostop_off").exists() and not C.enabled(str(run))
    assert [f for f in os.listdir(run) if f.startswith("converged_")]


def _save_one(args):
    mdir, name, value = args
    from infretis.tools.designer import md_lambdas as ML
    ML.save(mdir, 50, {name: ("sig-" + name, np.full(50, value))})


def test_md_lambdas_concurrent_saves_merge(tmp_path):
    """Evaluations of different runs on the same MD finishing together keep every column (lock + merge)."""
    import multiprocessing as mp
    from infretis.tools.designer import md_lambdas as ML

    jobs = [(str(tmp_path), f"run{i}", float(i)) for i in range(8)]
    with mp.get_context("fork").Pool(8) as pool:
        pool.map(_save_one, jobs)
    meta, arrays = ML.load(str(tmp_path))
    assert sorted(meta["runs"]) == sorted(f"run{i}" for i in range(8))
    for i in range(8):
        assert np.allclose(arrays[meta["runs"][f"run{i}"]["key"]], i)
    # a new column for a run that has one replaces it in place
    ML.save(str(tmp_path), 50, {"run3": ("new", np.full(50, 33.0))})
    meta2, arrays2 = ML.load(str(tmp_path))
    assert meta2["runs"]["run3"]["key"] == meta["runs"]["run3"]["key"] and np.allclose(arrays2[meta2["runs"]["run3"]["key"]], 33)
    assert len(arrays2) == 8


def test_lambda_b_check_verdicts():
    """P(λ_B | λ) = P_cross(λ_B) / P_cross(λ): committed well before λ_B, only at λ_B, or λ_B not reached."""
    from infretis.tools.designer import commit

    x = np.linspace(0.0, 10.0, 201)
    flat = np.where(x < 6.0, np.exp(-(x - 0.0)), np.exp(-6.0))          # P_cross flat from λ = 6 on
    r = commit.check(x, flat, 0.0, 10.0)
    assert r["verdict"] == "committed" and abs(r["lambda_90"] - 6.0) < 0.2 and r["margin"] > 0.3
    falling = np.exp(-x)                                                  # still falling at λ_B
    r = commit.check(x, falling, 0.0, 10.0)
    assert r["verdict"] == "not committed" and r["lambda_90"] >= 9.85
    r = commit.check(x[:100], falling[:100], 0.0, 10.0)
    assert r["verdict"] == "not reached"
    # negative λ (sign -1 runs) work the same way: λ grows from A to B
    r = commit.check(x - 12.0, flat, -12.0, -2.0)
    assert r["verdict"] == "committed" and abs(r["lambda_90"] + 6.0) < 0.2


def _dump_frame(step, pos, quat):
    lines = ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", str(len(pos)), "ITEM: BOX BOUNDS pp pp ff",
             "0 10", "0 10", "0 10", "ITEM: ATOMS id type x y z vx vy vz c_quat[1] c_quat[2] c_quat[3] c_quat[4] angmomx angmomy angmomz"]
    for i, (p, q) in enumerate(zip(pos, quat)):
        lines.append(f"{i + 1} {i % 4 + 1} {p[0]} {p[1]} {p[2]} 0.1 0 0 {q[0]} {q[1]} {q[2]} {q[3]} 0 0 0")
    return "\n".join(lines) + "\n"


def test_active_paths_and_export(tmp_path):
    """lambda(t) of the active paths, and the extended XYZ / oxDNA export of one (folder storage)."""
    from infretis.tools.designer import active

    run = tmp_path / "run"
    (run / "input").mkdir(parents=True)
    (run / "input" / "lammps.data").write_text(
        "x\n\n4 atoms\n4 atom types\n2 bonds\n1 bond types\n4 ellipsoids\n\n0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\n"
        "Masses\n\n1 1\n2 1\n3 1\n4 1\n\nAtoms # hybrid\n\n"
        "1 1 0.5 5 5 1 1 1 0 0 0\n2 2 9.8 5 5 1 1 1 0 0 0\n3 3 9.0 5 5 1 1 1 0 0 0\n4 4 5 5 5 2 1 1 0 0 0\n\n"
        "Bonds\n\n1 1 1 2\n2 1 2 3\n")
    (run / "restart.toml").write_text(
        '[simulation]\ninterfaces = [0.0, 1.0]\nload_dir = "load"\n'
        '[engine]\nclass = "lammps"\natom_style = "oxdna"\nsubcycles = 10\ninput_path = "input"\n'
        '[current]\ncstep = 5\nactive = [7, 8]\nlocked = [[[1], ["8"]]]\n')
    quat = [[1, 0, 0, 0]] * 4
    pos = [[0.5, 5, 5], [9.8, 5, 5], [9.0, 5, 5], [5, 5, 5]]   # atom 1 and 2 bonded across the x boundary
    for pn, lam in ((7, [-0.1, 0.2, -0.2]), (8, [-0.1, 0.5, 1.2, 0.3])):
        acc = run / "load" / str(pn) / "accepted"
        acc.mkdir(parents=True)
        (acc / "t.lammpstrj").write_text("".join(_dump_frame(k, pos, quat) for k in range(len(lam))))
        (run / "load" / str(pn) / "order.txt").write_text("# t lambda\n" + "".join(f"{k} {x}\n" for k, x in enumerate(lam)))
        (run / "load" / str(pn) / "traj.txt").write_text("# step file index vel\n" + "".join(f"{k} t.lammpstrj {k} 1\n" for k in range(len(lam))))
    a = active.active_paths(str(run))
    assert a["storage"] == "folders" and a["interfaces"] == [0.0, 1.0]
    e0, e1 = a["ensembles"]
    assert (e0["name"], e0["pn"], e0["length"], e0["locked"]) == ("[0-]", 7, 3, False)
    assert (e1["name"], e1["pn"], e1["lmax"], e1["locked"]) == ("[0+]", 8, 1.2, True)
    assert e1["l"] == [-0.1, 0.5, 1.2, 0.3]
    out = active.export_path(str(run), 8)
    assert out["frames"] == 4 and len(out["files"]) == 3
    import ase.io
    frames = ase.io.read(out["files"][0], index=":")
    assert len(frames) == 4 and abs(frames[2].info["lambda"] - 1.2) < 1e-9 and frames[1].info["step"] == 10
    p = frames[0].positions
    assert np.linalg.norm(p[0] - p[1]) < 1.0            # made whole across the periodic boundary
    assert list(frames[0].arrays["strand"]) == [1, 1, 1, 2]
    top = open(out["files"][2]).read().split("\n")
    assert top[0] == "4 2" and top[1] == "1 A -1 1" and top[2] == "1 C 0 2" and top[4] == "2 T -1 -1"
    dat = open(out["files"][1]).read().split("\n")
    assert dat[0] == "t = 0" and len(dat[3].split()) == 15
    assert [float(x) for x in dat[3].split()[3:9]] == [1, 0, 0, 0, 0, 1]   # a1 = x, a3 = z of the unit quaternion
    every = active.export_path(str(run), 8, every=3)
    assert every["frames"] == 2   # frames 0 and 3 (the last one is always kept)
    assert active.export_path(str(run), 8, every=2)["frames"] == 3   # 0, 2 and the last


def test_md_progress(tmp_path):
    """Progress of a state MD from file sizes: salvaged parts plus the growing trajectory."""
    md = tmp_path / "md"
    (md / "probe_tmp").mkdir(parents=True)
    (md / "md.sh").write_text("python -m infretis.tools.designer.probe . conf.lammpstrj 100 probe.json 0 --keep\n")
    assert G.md_progress(str(md)) == {"done": 0, "total": 100, "frac": 0.0}
    frame = _dump_frame(0, [[0, 0, 0]] * 3, [[1, 0, 0, 0]] * 3)
    (md / "probe_tmp" / "000_1_0_conf.lammpstrj").write_text(frame)
    (md / "probe_tmp" / "000_1_0_trajF.lammpstrj").write_text(frame * 20 + frame[:30])   # 20 frames and a partial one
    p = G.md_progress(str(md))
    assert p["done"] == 20 and p["frac"] == 0.2 and p["rate"] > 0 and p["eta"] > 0
    (md / "md_parts.json").write_text(json.dumps({"signature": "x", "parts": [{"file": "md_part0.lammpstrj", "n": 50}]}))
    assert G.md_progress(str(md))["done"] == 50 + 19   # a continued trajectory starts with the last kept frame


def test_interfaces_main_peak_of_bimodal_states():
    """A side peak beyond a valley (one frayed base pair in 25 % of the frames) holds the plain 80th percentile
    of the start state and the lowest lambda of the end state: lambda_A / lambda_B go to the main peak."""
    from infretis.tools.designer import place_interfaces as PI

    rng = np.random.default_rng(1)
    bound = np.abs(rng.normal(0.15, 0.08, 7500))
    frayed = rng.normal(1.15, 0.08, 2500)
    a = np.concatenate([bound, frayed])
    pa = PI.percentiles(list(a))
    assert pa["p80"] > 0.9 and 0.15 < pa["p80_main"] < 0.4 and 0.4 < pa["max_main"] < 1.0
    # end state, run direction: lambda increases towards it; a rare excursion far below its peak
    b = np.concatenate([10.0 + rng.normal(0, 0.1, 9000), 8.9 + rng.normal(0, 0.08, 800), 7.6 + rng.normal(0, 0.05, 200)])
    pb = PI.percentiles(list(b))
    assert 9.0 < pb["min_main"] < 9.8 and pb["min"] < 7.8
    how = {}
    la, lb, _ = G.interfaces_for({"lambda_a": pa["p50"], "lambda_b": pb["p50"], "label": "t"}, {"a": pa, "b0": pb}, 1, 0.2,
                                 ("a", ["b0"]), info=how)
    assert 0.15 < la < 0.4 and 9.0 < lb < 9.8
    assert how["lambda_a_rule"] == "main peak" and how["lambda_b_main"]
    # one peak with a plain tail: the old rule, no *_main entries
    one = np.abs(rng.normal(0.15, 0.08, 10000))
    p1 = PI.percentiles(list(one))
    assert "p80_main" not in p1 and "max_main" not in p1 and "min_main" not in p1
    how = {}
    la, lb, _ = G.interfaces_for({"lambda_a": p1["p50"], "lambda_b": 10.0, "label": "t"},
                                 {"a": p1, "b0": PI.percentiles(list(10.0 + rng.normal(0, 0.1, 5000)))}, 1, 0.2, ("a", ["b0"]), info=how)
    assert abs(la - (np.floor(p1["p80"] / 0.001) + 1) * 0.001) < 1e-9 and how["lambda_a_rule"] == "p80" and not how["lambda_b_main"]


def test_server_start_status_stop(tmp_path, monkeypatch, capsys):
    """infretissimo start runs the server in the background (state file with pid and host), a second start
    finds it, stop ends it; a stale entry (machine restarted) is cleaned up, one from another machine refuses."""
    import socket

    monkeypatch.setattr(S, "STATE_DIR", str(tmp_path / "state"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    wd = tmp_path / "wd"
    wd.mkdir()
    assert S.main(["start", "--workdir", str(wd), "--port", str(port)]) == 0
    st = S._read_state(port)
    assert st and st["host"] == S._host() and S._alive(st["pid"]) and S._port_answers(port)
    assert S.main(["start", "--workdir", str(wd), "--port", str(port)]) == 0
    assert "already playing" in capsys.readouterr().out
    assert S.main(["stop", "--port", str(port)]) == 0
    assert S._read_state(port) is None and not S._port_answers(port)
    # stale entry of this machine: removed, the server starts
    os.makedirs(S.STATE_DIR, exist_ok=True)
    with open(S._state_file(port), "w", encoding="utf-8") as fh:
        json.dump({"pid": 2 ** 22 + 7, "host": S._host(), "port": port, "workdir": str(wd), "started": "x", "log": "x"}, fh)
    assert S.main(["start", "--workdir", str(wd), "--port", str(port)]) == 0 and S._port_answers(port)
    assert S.main(["stop", "--port", str(port)]) == 0
    # another machine: start and stop refuse, nothing is killed
    with open(S._state_file(port), "w", encoding="utf-8") as fh:
        json.dump({"pid": 1, "host": "elsewhere-node", "port": port, "workdir": str(wd), "started": "x", "log": "x"}, fh)
    assert S.main(["start", "--port", str(port)]) == 1 and S.main(["stop", "--port", str(port)]) == 1
    assert "elsewhere-node" in capsys.readouterr().out


def test_job_script_header_edit(tmp_path, monkeypatch):
    """The SLURM input box: the #SBATCH lines of run.sh are shown and replaced (logged), other lines refused."""
    from infretis.tools.designer import pages

    d = tmp_path / "run"
    d.mkdir()
    (d / "run.sh").write_text("#!/bin/bash\n#SBATCH --job-name=x\n#SBATCH --output=slurm-%j.log\n#SBATCH --mem=8G\n\necho hi\n")
    sc = pages.job_script(str(d), "run.sh")
    assert sc["header"].splitlines() == ["#SBATCH --job-name=x", "#SBATCH --output=slurm-%j.log", "#SBATCH --mem=8G"]
    assert "echo hi" in sc["body"]
    monkeypatch.setattr(G, "job_active", lambda folder: None)
    ch = pages.set_job_header(str(d), "run.sh", sc["header"].replace("--mem=8G", "--mem=32G") + "\n#SBATCH --time=2:00:00")
    assert ch == ["#SBATCH --mem=8G -> #SBATCH --mem=32G", "+ #SBATCH --time=2:00:00"]
    text = (d / "run.sh").read_text()
    assert text.startswith("#!/bin/bash\n#SBATCH --job-name=x\n") and "--mem=32G" in text and text.rstrip().endswith("echo hi")
    assert "SLURM input" in (d / "adjustments.log").read_text()
    for bad in ("#SBATCH --output=slurm-%j.log\nrm -rf /", "#SBATCH --mem=32G"):
        with pytest.raises(ValueError):
            pages.set_job_header(str(d), "run.sh", bad)
    monkeypatch.setattr(G, "job_active", lambda folder: {"job": "1"})
    with pytest.raises(ValueError, match="queued or running"):
        pages.set_job_header(str(d), "run.sh", sc["header"])


def test_lambda_b_settings_and_edits_by_hand(tmp_path):
    """auto λ_B / extra rounds / converged rounds reach [infinit]; λ_B and the cap by hand per run."""
    import tomli
    from infretis.tools.designer import pages as P
    from infretis.tools.designer import place_interfaces as PI

    s = system(workdir=str(tmp_path), both=False)
    s["settings"]["workers"] = 1
    G.generate(s, str(tmp_path))
    tdir = tmp_path / "transitions" / "bound_to_free"
    cfg = tomli.load(open(tdir / "infretis.toml", "rb"))
    inf = cfg["infinit"]
    assert inf["auto_lambda_b"] is True and inf["extra_rounds"] == 5 and inf["converged_tol"] == 0.2
    assert inf["auto_cap"] is True
    # per arrow: λ_B and a fixed cap (Generate keeps them)
    la0, lb0 = cfg["simulation"]["interfaces"]
    hand, capv = round(lb0 + 0.25, 3), round(lb0 - 0.1, 3)
    s["transitions"][0]["lambda_b"] = hand
    s["transitions"][0]["interface_cap"] = str(capv)
    s["settings"].update(auto_lambda_b="no", extra_rounds=0, converged_tol=0)
    G.generate(s, str(tmp_path / "b"))
    cfg = tomli.load(open(tmp_path / "b" / "transitions" / "bound_to_free" / "infretis.toml", "rb"))
    assert cfg["simulation"]["interfaces"][-1] == hand and cfg["designer"]["lambda_b_hand"] == hand
    assert cfg["simulation"]["tis_set"]["interface_cap"] == capv and "auto_cap" not in cfg["infinit"]
    assert "auto_lambda_b" not in cfg["infinit"] and cfg["infinit"]["extra_rounds"] == 0
    # not started: straight into infretis.toml
    lam_a = tomli.load(open(tdir / "infretis.toml", "rb"))["simulation"]["interfaces"][0]
    r = P.set_run_lambda(str(tdir), lam_a + 0.5, "none")
    cfg = tomli.load(open(tdir / "infretis.toml", "rb"))
    assert cfg["simulation"]["interfaces"][-1] == lam_a + 0.5 and cfg["designer"]["lambda_b_hand"] == lam_a + 0.5
    assert cfg["infinit"]["auto_cap"] is False and "interface_cap" not in cfg["simulation"]["tis_set"]
    assert "infretis.toml" in r["how"]
    with pytest.raises(ValueError):
        P.set_run_lambda(str(tdir), lam_a - 1, None)
    # started, in a short round: pending for infinit
    (tdir / "load").mkdir()
    cfg["infinit"]["cstep"] = 1
    import tomli_w
    tomli_w.dump(cfg, open(tdir / "infretis.toml", "wb"))
    P.set_run_lambda(str(tdir), lam_a + 0.7, None)
    P.set_run_lambda(str(tdir), None, "auto")
    assert tomli.load(open(tdir / "infinit_edits.toml", "rb")) == {"lambda_b": lam_a + 0.7, "interface_cap": "auto"}
    assert P.lambda_edits(str(tdir))["pending"]["lambda_b"] == lam_a + 0.7
    # production: refused
    cfg["infinit"]["cstep"] = len(cfg["infinit"]["steps_per_iter"]) - 1
    tomli_w.dump(cfg, open(tdir / "infretis.toml", "wb"))
    with pytest.raises(ValueError, match="production"):
        P.set_run_lambda(str(tdir), lam_a + 0.9, None)
    # λ_B guesses: low quantiles of the nearest end state's MD beyond λ_B
    b = list(np.linspace(5.0, 10.0, 1001))
    g = PI.lambda_b_guesses([b, list(np.linspace(8.0, 12.0, 101))], 5.2)
    assert g == sorted(g) and g[0] > 5.2 and g[-1] <= 6.0 + 1e-9


def test_slurm_resources_cpus_gpus_omp_extra(tmp_path):
    """Threads per worker (OMP), CPU cores, GPUs and the advanced options file reach run.sh and md.sh."""
    r = G.slurm_resources({}, 8)
    assert (r["cpus"], r["threads"], r["extra_header"], r["extra_setup"]) == (8, 1, "", "")
    assert G.slurm_resources({"omp_threads": "4"}, 8)["cpus"] == 32
    assert G.slurm_resources({"slurm_cpus": 32}, 8)["threads"] == 4
    assert G.slurm_resources({"slurm_cpus": 4}, 8)["cpus"] == 8          # at least one core per worker
    assert G.slurm_resources({"slurm_cpus": 16, "omp_threads": 1}, 8)["threads"] == 1
    extra = "#!/bin/bash\n#SBATCH --gres=gpu:a100:2\n#SBATCH --account=abc\n\nmodule load cuda\nnvidia-cuda-mps-control -d\n"
    s = system(workdir=str(tmp_path))
    s["settings"].update({"omp_threads": 2, "slurm_gpus": 1, "slurm_extra": extra})
    G.generate(s, str(tmp_path))
    run = (tmp_path / "transitions" / "bound_to_free" / "run.sh").read_text()
    md = (tmp_path / "md" / "bound" / "md.sh").read_text()
    w = int(s["settings"].get("workers") or G.DEFAULTS["workers"])
    for sh, cpus in ((run, 2 * w), (md, 2)):
        head = sh.split("\n\n")[0]
        assert f"#SBATCH --cpus-per-task={cpus}" in head and "export OMP_NUM_THREADS=2" in sh
        # the file's #SBATCH lines come after the designer's own (they win), its other lines before the run
        assert head.index("#SBATCH --gres=gpu:1") < head.index("#SBATCH --gres=gpu:a100:2") and "#SBATCH --account=abc" in head
        assert sh.index("nvidia-cuda-mps-control -d") < sh.index("export OMP_NUM_THREADS") and sh.count("#!/bin/bash") == 1


def test_slurm_mem_without_unit_is_gb(tmp_path):
    """'64' in Settings must not become --mem=64 (SLURM: 64 MB; all jobs died at start)."""
    assert [G.slurm_mem(x) for x in ("64", 64, " 32g ", "4000M", "2GB", "1T")] == ["64G", "64G", "32G", "4000M", "2G", "1T"]
    import pytest
    with pytest.raises(ValueError):
        G.slurm_mem("lots")
    s = system(workdir=str(tmp_path))
    s["settings"]["slurm_mem"] = "64"
    G.generate(s, str(tmp_path))
    assert "#SBATCH --mem=64G\n" in (tmp_path / "transitions" / "bound_to_free" / "run.sh").read_text()
    assert "#SBATCH --mem=64G\n" in (tmp_path / "md" / "bound" / "md.sh").read_text()


def test_linked_run_is_followed_never_changed(tmp_path):
    """A run folder that is a symlink (e.g. a production run with its own scripts on the project space) is shown
    and analysed, but Generate, Regenerate, Run RETIS, Stop, Adjust, λ edits and Start anew leave it alone."""
    from infretis.tools.designer import pages

    ext = tmp_path / "production_run"
    (ext / "load" / "0").mkdir(parents=True)
    (ext / "infretis.toml").write_text('[simulation]\ninterfaces = [0.1, 0.5]\n[engine]\nclass = "turtlemd"\n'
                                       '[infinit]\nsteps_per_iter = [10, 20, 1000]\ncstep = 1\n')
    (ext / "restart.toml").write_text('[simulation]\ninterfaces = [0.1, 0.5]\n')
    before = sorted(p.name for p in ext.rglob("*"))
    wd = tmp_path / "project"
    s = system(workdir=str(wd), both=False)
    (wd / "transitions").mkdir(parents=True)
    tdir = wd / "transitions" / "bound_to_free"
    os.symlink(ext, tdir)
    made = G.generate(s, str(wd))
    assert any("linked run" in m for m in made)
    assert G.linked_run(str(tdir)) == os.path.realpath(ext)
    st = G.status(s, str(wd))["bound_to_free"]
    assert st["linked"] == os.path.realpath(ext) and st["started"]
    assert "linked run" in S._submit({"system": s, "runs": ["bound_to_free"]}, str(wd))["bound_to_free"]
    plan = pages.regenerate(s, str(wd), "settings", dry=True)
    item = next(x for x in plan["items"] if x["name"] == "bound_to_free")
    assert not item["ok"] and "linked run" in item["action"]
    for call in (lambda: pages.set_run_lambda(str(tdir), 0.4), lambda: pages.run_anew(str(wd), "bound_to_free")):
        with pytest.raises(ValueError, match="linked run"):
            call()
    assert S.api_restart_all({"system": s, "dry": True}, str(wd))["submit"].get("bound_to_free") is None
    with pytest.raises(ValueError, match="linked run"):   # no start script set: no SLURM box either
        S.api_job_script({"system": s, "run": "bound_to_free", "header": "#SBATCH --output=slurm-%j.log"}, str(wd))
    assert sorted(p.name for p in ext.rglob("*")) == before   # nothing written into the linked run
    # a stopped linked run can be adjusted (its job reads the tomls when it starts); the old files stay
    assert pages.adjust_run(str(tdir), None, 200000) == ["maxlength 0 -> 200000"]
    import tomli
    assert tomli.load(open(ext / "restart.toml", "rb"))["simulation"]["tis_set"]["maxlength"] == 200000
    assert len(list(ext.glob("restart.toml.before_adjust_*"))) == 1 and (ext / "adjustments.log").is_file()
    assert "already stopped" in S.api_stop_run({"system": s, "run": "bound_to_free"}, str(wd))["message"]
    assert os.path.islink(tdir)
    # with linked_runs.toml the run is restarted with its own job script and stopped with its own stop command
    (ext / "go.sh").write_text("#!/bin/bash\n#SBATCH --output=slurm-%j.log\n#SBATCH --mem=32G\necho run\n")
    (wd / "linked_runs.toml").write_text('start = "go.sh"\nstop = "echo stopping {job} in {dir}"\n')
    assert G.run_script(str(tdir)) == "go.sh"
    msg = S._submit({"system": s, "runs": ["bound_to_free"], "dry": True}, str(wd))
    assert "will be submitted" in msg["bound_to_free"] and "MD" not in msg   # no state MD for a linked run
    assert "bound_to_free" in S.api_restart_all({"system": s, "dry": True}, str(wd))["submit"]
    assert S._stop_linked(str(tdir), 42) == f"stopping 42 in {os.path.realpath(ext)}"
    S.api_job_script({"system": s, "run": "bound_to_free",
                      "header": "#SBATCH --output=slurm-%j.log\n#SBATCH --mem=64G"}, str(wd))
    assert "--mem=64G" in (ext / "go.sh").read_text() and "echo run" in (ext / "go.sh").read_text()
    (wd / "linked_runs.toml").write_text('start = "go.sh"\n[runs.bound_to_free]\nstop = "echo own"\n')
    assert G.linked_cfg(str(tdir)) == {"start": "go.sh", "stop": "echo own"}
    # classic storage with archived order files: rate yes, free energy no
    assert not G.archived_orders(str(tdir))
    (ext / "load" / "paths_archive.txt.gz").write_bytes(b"")
    assert G.archived_orders(str(tdir))


def test_analysis_converged_rule(tmp_path):
    """A run counts as converged from its last analysis: production round, block error < 50 %, running rate within
    30 % of the final value over the last 20 % of the paths, >= 100 reactive paths."""
    (tmp_path / "load").mkdir()
    (tmp_path / "infretis.toml").write_text("[infinit]\nsteps_per_iter = [10, 20, 1000]\ncstep = 2\n")
    def put(rel, tail_y, reactive=150):
        pts = [[float(x), 1.0e-8 * (3.0 if x < 80 else tail_y)] for x in range(0, 101, 5)]
        res = {"status": "ok", "summary": {"rate": 1.0e-8}, "rel_err": {"rate": rel}, "reactive": reactive, "rate": pts,
               "source": "production"}
        (tmp_path / "inspect.json").write_text(json.dumps(res))
    put(0.3, 1.1)
    assert "block error 30 %" in G.analysis_converged(str(tmp_path))
    put(0.45, 1.1)
    assert G.analysis_converged(str(tmp_path)) is None          # block error above converge_max_err (40 %)
    res = json.loads((tmp_path / "inspect.json").read_text())
    (tmp_path / "infretis.toml").write_text("[infinit]\nsteps_per_iter = [10, 20, 1000]\ncstep = 2\n"
                                            "[designer]\nconverge_max_err = 0.5\n")
    assert "block error 45 % (< 50 %)" in G.analysis_converged(str(tmp_path))   # the run's own limit
    res["skip_check"] = {"ok": False}
    (tmp_path / "inspect.json").write_text(json.dumps(res))
    assert G.analysis_converged(str(tmp_path)) is None          # the start of the run still biases the rate
    (tmp_path / "infretis.toml").write_text("[infinit]\nsteps_per_iter = [10, 20, 1000]\ncstep = 2\n")
    put(0.6, 1.1)
    assert G.analysis_converged(str(tmp_path)) is None          # block error too large
    put(0.3, 1.5)
    assert G.analysis_converged(str(tmp_path)) is None          # running rate still moving
    put(0.3, 1.1, reactive=20)
    assert G.analysis_converged(str(tmp_path)) is None          # too few reactive paths
    put(0.3, 1.1)
    (tmp_path / "infretis.toml").write_text("[infinit]\nsteps_per_iter = [10, 20, 1000]\ncstep = 1\n")
    assert G.analysis_converged(str(tmp_path)) is None          # not in production yet


def test_global_buttons_skip_converged_runs_until_all_converged(tmp_path):
    """A converged run is continued by its own ▶ Restart; Run / Restart RETIS leave it alone until every run converged."""
    import tomli
    import tomli_w

    s = system(workdir=str(tmp_path))
    G.generate(s, str(tmp_path))
    names = ["bound_to_free", "free_to_bound"]
    for n in names:
        d = tmp_path / "transitions" / n
        (d / "load").mkdir()
        cfg = tomli.load(open(d / "infretis.toml", "rb"))
        cfg["infinit"]["cstep"] = len(cfg["infinit"]["steps_per_iter"]) - 1   # in production
        tomli_w.dump(cfg, open(d / "infretis.toml", "wb"))
        tomli_w.dump(cfg, open(d / "restart.toml", "wb"))

    def converge(n):
        pts = [[float(x), 1.0e-8] for x in range(0, 101, 5)]
        (tmp_path / "transitions" / n / "inspect.json").write_text(json.dumps(
            {"status": "ok", "summary": {"rate": 1.0e-8}, "rel_err": {"rate": 0.2}, "reactive": 200, "rate": pts}))

    converge(names[0])
    out = S._submit({"system": s, "dry": True}, str(tmp_path))
    assert out[names[0]].startswith("converged") and "will be submitted" in out[names[1]]
    plan = S.api_restart_all({"system": s, "dry": True}, str(tmp_path))["submit"]
    assert names[0] not in plan and "will be submitted" in plan[names[1]]
    one = S.api_restart_run({"system": s, "run": names[0], "dry": True}, str(tmp_path))
    assert "will be submitted" in one["message"]                         # its own Restart continues it
    converge(names[1])
    out = S._submit({"system": s, "dry": True}, str(tmp_path))
    assert all("will be submitted" in out[n] for n in names)             # all converged: the global buttons take them
    plan = S.api_restart_all({"system": s, "dry": True}, str(tmp_path))["submit"]
    assert all("will be submitted" in plan[n] for n in names)


def test_failure_note_skips_cluster_footer_and_reads_run_logs(tmp_path):
    """The statistics a cluster appends to a job log are no error message; a linked run's own logs (linked_runs.toml
    logs = [...]) give the reason, only from the part written by that job."""
    run = tmp_path / "project" / "transitions" / "r"
    ext = tmp_path / "ext"
    ext.mkdir()
    run.parent.mkdir(parents=True)
    os.symlink(ext, run)
    (tmp_path / "project" / "linked_runs.toml").write_text('start = "go.sh"\nlogs = ["wrap.log"]\n')
    footer = ("\n\n==============\nJOB STATISTICS\n==============\nJob ID: 7\nState: FAILED (exit code 1)\n"
              "Memory Utilized: 12.21 GB\nIf \"OOM Killed\" appears in the job output, or if any job step state\n"
              "is \"OUT_OF_MEMORY\", you may have requested too little memory. Please\nsee https://x for more\ninformation.\n")
    (ext / "slurm-7.log").write_text(footer)
    (ext / "wrap.log").write_text("2026 [r] job 6 on node: copy\n2026 [r] ERROR: old problem\n"
                                  "2026 [r] job 7 on node: copy\n2026 [r] ERROR: the state file lists active paths whose "
                                  "files are missing in load/: 5:traj.txt\n2026 [r] job 8 on node: copy\n2026 [r] ERROR: later\n")
    info = G._log_note(str(run), "slurm-7.log", {"job": 7, "state": "FAILED", "note": ""})
    assert "active paths whose files are missing" in info["note"] and "later" not in info["note"]
    assert "do not match" in G.fail_reason(info["note"], "FAILED")
    (ext / "slurm-9.log").write_text("Traceback (most recent call last):\nValueError: bad input\n" + footer)
    assert G._log_note(str(run), "slurm-9.log", {"job": 9, "state": "FAILED", "note": ""})["note"] == "ValueError: bad input"
    oom = G._log_note(str(run), "slurm-7.log", {"job": 7, "state": "OUT_OF_MEMORY", "note": ""})["note"]
    assert oom.startswith("out of memory") and "12.21 GB" in oom


def test_adopt_takes_over_a_linked_run(tmp_path, monkeypatch):
    """adopt.py: a linked run (classic load/) becomes a run of the project: load/ packed, tomls marked with the
    project, run.sh written with the larger --mem; the folder and its symlink stay."""
    import tomli
    from infretis.classes.packedstore import PackedStore
    from infretis.tools.designer import adopt

    here = os.path.dirname(os.path.abspath(__file__))
    ext = tmp_path / "production_run"
    ext.mkdir()
    shutil.copytree(os.path.join(here, "../../../examples/turtlemd/double_well/load_copy"), ext / "load")
    (ext / "load" / "99" / "accepted").mkdir(parents=True)   # a leftover of a deleted path: no traj.txt, not a path
    common = ('[simulation]\ninterfaces = [-0.99, -0.8, 1.0]\n[engine]\nclass = "turtlemd"\n'
              '[runner]\nworkers = 2\n[output]\ndelete_old = true\n'
              '[orderparameter]\nclass = "Position"\nmodule = "orderp.py"\n'
              '[infinit]\nsteps_per_iter = [10, 20, 1000]\ncstep = 2\n')
    (ext / "infretis.toml").write_text(common)
    (ext / "restart.toml").write_text(common + '[current]\ncstep = 50\nactive = [0, 1, 2]\n')
    (ext / "run_loop.sh").write_text("#!/bin/bash\n#SBATCH --mem=128G\n")
    wd = tmp_path / "project"
    s = system(workdir=str(wd), both=False)
    s["settings"]["slurm_mem"] = "64"
    (wd / "transitions").mkdir(parents=True)
    with open(wd / "system.json", "w") as fh:
        json.dump(s, fh)
    tdir = wd / "transitions" / "bound_to_free"
    os.symlink(ext, tdir)
    assert G.linked_run(str(tdir))
    monkeypatch.setattr(adopt, "jobs_in", lambda folder: ["123"])
    with pytest.raises(RuntimeError, match="stop them first"):
        adopt.adopt_run(str(wd), "bound_to_free")
    monkeypatch.setattr(adopt, "jobs_in", lambda folder: [])
    assert adopt.adopt_run(str(wd), "bound_to_free") == "taken over"
    assert PackedStore.is_packed(str(ext / "load"))
    assert [e for e in os.listdir(ext / "load") if e.isdigit()] == ["99"]   # the leftover stays, it is no path
    for f in ("infretis.toml", "restart.toml"):
        cfg = tomli.load(open(ext / f, "rb"))
        assert cfg["output"]["storage"] == "packed" and cfg["output"]["chunk_size"] == 256 * G.MIB
        d = cfg["designer"]
        assert d["project"] == os.path.realpath(wd) and d["production_steps"] == 1000
        assert d["interfaces_source"] == "hand" and d["from"] == "bound" and d["to"] == ["free"]
        assert (ext / (f + adopt.BACKUP)).is_file()
    assert G.linked_run(str(tdir)) is None and G.adopted(str(tdir)) and os.path.islink(tdir)
    run_sh = (ext / "run.sh").read_text()
    assert "#SBATCH --mem=128G" in run_sh and f'cd "{tdir}"' in run_sh
    assert G.run_script(str(tdir)) == "run.sh"
    # the production round is its own last round: nothing is added, the run resumes
    prog = G.run_progress(str(tdir))
    assert prog["planned"] == [10, 20, 1000] and not prog["finished"]
    # another project linking the same run still only follows it
    other = tmp_path / "other" / "transitions"
    other.mkdir(parents=True)
    os.symlink(ext, other / "bound_to_free")
    assert G.linked_run(str(other / "bound_to_free"))


def test_end_state_codes_columns_and_archive(tmp_path):
    """The end-state split reads codes from any column (negative: from the end), falls back to the smallest /
    largest of end_state_columns for rows without a code, and finds the last frames of archived retired paths."""
    import gzip
    from infretis.tools.designer import endstates

    t = tmp_path / "run"
    (t / "load" / "1").mkdir(parents=True)
    (t / "infretis.toml").write_text('[simulation]\ninterfaces = [-5.0, -0.8]\n[designer]\nto = ["m7", "m9"]\n'
                                     'end_state_column = -1\nend_state_codes = [7, 9]\nend_state_columns = [1, 3]\n'
                                     'end_state_rule = "min"\n')
    # pn, cycle, maxop ... weight (last column)
    (t / "infretis_data.txt").write_text("1 0 -0.5 1.0\n2 0 -0.6 1.0\n3 0 -0.7 2.0\n4 0 -3.0 5.0\n")
    # time, lambda, n7, x, n9, x, code
    (t / "load" / "1" / "order.txt").write_text("0 -5 9 0 9 0 0\n1 -0.5 0.5 0 8 0 7\n")
    with gzip.open(t / "load" / "paths_archive.txt.gz", "wt") as fh:
        fh.write("# path 2 order.txt\n0 -5 9 0 9 0 0\n5 -0.6 8 0 0.6 0 9\n# path 2 energy.txt\n0 1 2\n"
                 "# path 3 order.txt\n0 -0.7 6 0 0.7 0.1\n")   # path 3: written before the code column existed
    r = endstates.analyse(str(t))
    assert r["reactive_paths"] == 3 and r["missing_frames"] == 0 and r["unclear"] == 0
    assert r["counts"] == {"m7": 1, "m9": 2}
    assert r["weighted_fractions"]["m9"] == pytest.approx(0.75)


def test_hand_placed_md_counts_are_cached(tmp_path, monkeypatch):
    """Frames of trajectories put into md/<state>/ are counted once per file version; the status leaves out the
    frame list; Generate keeps such a folder."""
    mdir = tmp_path / "md"
    mdir.mkdir()
    frame = "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 1\n0 1\n0 1\nITEM: ATOMS id type x y z\n1 1 0 0 0\n"
    (mdir / "production.lammpstrj").write_text(frame * 3)
    calls = []
    real = G.count_frames
    monkeypatch.setattr(G, "count_frames", lambda p: calls.append(p) or real(p))
    fr = G.md_frames(str(mdir), "lammps")
    assert fr["n"] == 3 and len(fr["frames"]) == 3 and len(calls) == 1
    fr = G.md_frames(str(mdir), "lammps", with_frames=False)
    assert fr["n"] == 3 and fr["frames"] is None and len(calls) == 1
    (mdir / "production.lammpstrj").write_text(frame * 4)
    os.utime(mdir / "production.lammpstrj", (1, 1))
    assert G.md_frames(str(mdir), "lammps", with_frames=False)["n"] == 4 and len(calls) == 2


def test_parallel_estimates_of_one_arrow_are_combined_not_added():
    """free -> mono9 measured by a direct run and as the share of a free -> mono7 or mono9 run: one rate."""
    from infretis.tools.designer import state_network as SN

    edges = SN.merge_parallel([{"source": "F", "target": "9", "rate": 1e-8, "sigma": 1e-8, "run": "a"},
                               {"source": "F", "target": "9", "rate": 1e-8, "sigma": 1e-8, "run": "b"},
                               {"source": "F", "target": "7", "rate": 5e-8, "run": "b"}])
    f9 = next(e for e in edges if e["target"] == "9")
    assert len(edges) == 2 and f9["rate"] == pytest.approx(1e-8) and f9["sigma"] < 1e-8 and f9["run"] == "a + b"


def test_generate_counts_as_inspection(tmp_path, monkeypatch):
    """Generate runs is the inspection of every failed last job (runs and state MDs): Run RETIS / Run MD take them
    again afterwards, as after Restart."""
    from infretis.tools.designer import server as S

    monkeypatch.setattr(G, "job_active", lambda folder: None)
    s = system(workdir=str(tmp_path))
    for t in s["transitions"]:
        t["interfaces"] = [0.8, 2.9] if t["id"] == "t1" else [-2.9, -0.8]
    G.generate(s, str(tmp_path))
    monkeypatch.setattr(G, "slurm_info", lambda folder: {"job": "77", "state": "FAILED", "note": "no MD"})
    run = str(tmp_path / "transitions" / "bound_to_free")
    assert not G.failure(run)["inspected"]
    r = S.api_generate(s, str(tmp_path))
    assert any("bound_to_free: failed job 77" in m for m in r["made"])
    assert any(m.startswith("MD ") and "failed job 77" in m for m in r["made"])
    assert G.failure(run)["inspected"]
    assert all(v["failure"]["inspected"] for v in G.md_status(s, str(tmp_path)).values() if v.get("failure"))
    assert not [m for m in S.api_generate(s, str(tmp_path))["made"] if "inspected" in m]   # once only


def test_failure_before_the_folder_was_written_anew_counts_as_inspected(tmp_path, monkeypatch):
    """A failed job whose log is older than the run's run.sh (Generate / Regenerate / applied settings wrote the
    folder since) belongs to the old setup: inspected, so Run RETIS takes the run again."""
    monkeypatch.setattr(G, "job_active", lambda folder: None)
    s = system(workdir=str(tmp_path))
    for t in s["transitions"]:
        t["interfaces"] = [0.8, 2.9] if t["id"] == "t1" else [-2.9, -0.8]
    G.generate(s, str(tmp_path))
    run = tmp_path / "transitions" / "bound_to_free"
    (run / "slurm-77.log").write_text("place_interfaces: no MD for a\n")
    monkeypatch.setattr(G, "slurm_info", lambda folder: {"job": 77, "log": "slurm-77.log", "state": "FAILED", "note": "no MD"})
    now = os.path.getmtime(run / "run.sh")
    os.utime(run / "slurm-77.log", (now + 60, now + 60))       # the job ran after the folder was written: a failure
    f = G.failure(str(run))
    assert not f["inspected"] and not f["rewritten"]
    os.utime(run / "slurm-77.log", (now - 600, now - 600))     # the folder was written anew after the job
    f = G.failure(str(run))
    assert f["inspected"] and f["rewritten"]


@pytest.mark.skipif(importlib.util.find_spec("turtlemd") is None, reason="turtlemd not installed")
def test_generate_computes_the_order_parameters_on_the_md(tmp_path):
    """Generate runs evaluates every run's order parameter on the frames of its finished state MDs: the MD page
    shows them without a separate computation."""
    from infretis.tools.designer import probe as PR

    s = system(settings={"timestep": 0.0002, "subcycles": 2}, workdir=str(tmp_path))
    s["settings"]["md_nsteps"] = 25
    r = S.api_generate(s, str(tmp_path))
    assert not [m for m in r["made"] if "λ on the state MDs" in m]       # no MD yet: nothing to evaluate
    mdir = tmp_path / "md" / "bound"
    cwd = os.getcwd()
    try:
        PR.main([str(mdir), str(mdir / "conf.xyz"), "25", str(mdir / "probe.json"), "0", "--keep"])
    finally:
        os.chdir(cwd)
    r = S.api_generate(s, str(tmp_path))
    assert any(m.startswith("λ on the state MDs (MD page)") for m in r["made"]), r["made"]
    st = S.api_md_stats({"system": s}, str(tmp_path))                     # cached: no compute flag needed
    assert st["bound_to_free"]["keys"]["a"]["frames_total"] == 25 and not st["bound_to_free"].get("needs_compute")


def test_skip_verdict():
    """Rate of the second half of the paths against the rate without the first 10 %: nested, so the spread of the
    difference is sqrt(err_half^2 - err^2) (at least err_half / 2)."""
    from infretis.tools.designer import pages as P

    ok = P.skip_verdict(1e-8, 0.2, 1.2e-8, 0.3)
    assert ok["ok"] is True and abs(ok["z"] - np.log(1.2) / (0.3 ** 2 - 0.2 ** 2) ** 0.5) < 1e-12
    bad = P.skip_verdict(1e-8, 0.1, 3e-8, 0.15)
    assert bad["ok"] is False and bad["z"] > 2 and "still biases" in bad["text"]
    assert P.skip_verdict(1e-8, 0.2, 0.0, None)["ok"] is None and P.skip_verdict(None, None, 1e-8, 0.2)["ok"] is None
    assert abs(P.skip_verdict(1e-8, 0.3, 1.1e-8, 0.3)["z"] - np.log(1.1) / 0.15) < 1e-12   # equal errors: err_half / 2


def test_regenerate_unconverges_a_run_stopped_above_the_error_limit(tmp_path, monkeypatch):
    """A run that the automatic stop stopped at a block error above converge_max_err (an older rule) is flagged;
    Regenerate (settings) sets its converged.json aside, so Run RETIS continues it with the automatic stop."""
    import tomli

    monkeypatch.setattr(G, "job_active", lambda folder: None)
    s = system(workdir=str(tmp_path))
    for t in s["transitions"]:
        t["interfaces"] = [0.8, 2.9] if t["id"] == "t1" else [-2.9, -0.8]
    G.generate(s, str(tmp_path))
    run = tmp_path / "transitions" / "bound_to_free"
    (run / "load").mkdir()
    conv = {"reason": "stable", "checks": [{"rel_err": 1.53, "paths": 900, "reactive": 30}]}
    (run / "converged.json").write_text(json.dumps(conv))
    assert "153 %, above 40 %" in G.stale_converged(str(run))
    assert G.status(s, str(tmp_path))["bound_to_free"]["converged_stale"]
    assert G.stale_converged(str(run), 2.0) is None
    plan = S.api_regenerate({"system": s, "mode": "settings", "names": ["bound_to_free"], "dry": True}, str(tmp_path))
    it = [x for x in plan["items"] if x["name"] == "bound_to_free"][0]
    assert it["ok"] and "no longer counts" in it["action"] and (run / "converged.json").exists()
    S.api_regenerate({"system": s, "mode": "settings", "names": ["bound_to_free"], "dry": False}, str(tmp_path))
    assert not (run / "converged.json").exists() and not (run / "autostop_off").exists()
    assert [f for f in os.listdir(run) if f.startswith("converged_")] and not G.run_converged(str(run))
    assert tomli.load(open(run / "infretis.toml", "rb"))["designer"]["converge_max_err"] == 0.4
    # below the limit it stays converged
    conv["checks"][0]["rel_err"] = 0.3
    (run / "converged.json").write_text(json.dumps(conv))
    assert G.stale_converged(str(run)) is None


def test_regenerate_clears_every_inspection_request(tmp_path, monkeypatch):
    """After a regeneration (any mode, any names) no failed job waits for inspection: every run and state MD of the
    project and of its other temperatures counts as inspected."""
    from infretis.tools.designer import temperature as TS

    monkeypatch.setattr(G, "job_active", lambda folder: None)
    s = system(workdir=str(tmp_path))
    for t in s["transitions"]:
        t["interfaces"] = [0.8, 2.9] if t["id"] == "t1" else [-2.9, -0.8]
    G.generate(s, str(tmp_path))
    member = tmp_path / "temperatures" / "T280"
    ms = json.loads(json.dumps(s))
    ms["workdir"] = str(member)
    ms["temperature_of"] = str(tmp_path)
    member.mkdir(parents=True)
    G.generate(ms, str(member))
    (member / "system.json").write_text(json.dumps(ms))
    (tmp_path / "system.json").write_text(json.dumps(s))
    monkeypatch.setattr(TS, "members", lambda base: [{"workdir": str(tmp_path), "name": "base", "T": 300, "base": True},
                                                     {"workdir": str(member), "name": "T280", "T": 280, "base": False}])
    monkeypatch.setattr(TS, "base_of", lambda wd: str(tmp_path))
    monkeypatch.setattr(G, "slurm_info", lambda folder: {"job": "77", "state": "FAILED", "note": "x"})
    runs = [tmp_path / "transitions" / n for n in ("bound_to_free", "free_to_bound")]
    runs += [member / "transitions" / n for n in ("bound_to_free", "free_to_bound")]
    assert not any(G.failure(str(r))["inspected"] for r in runs)
    r = S.api_regenerate({"system": s, "mode": "settings", "names": ["bound_to_free"], "dry": False}, str(tmp_path))
    assert all(G.failure(str(x))["inspected"] for x in runs)
    assert any(n.startswith("T280: free_to_bound: failed job 77") for n in r["inspected"])
    assert all(v["failure"]["inspected"] for wd, sy in ((tmp_path, s), (member, ms))
               for v in G.md_status(sy, str(wd)).values() if v.get("failure"))


def test_retis_anyway_for_a_too_fast_run(tmp_path, monkeypatch):
    """RETIS anyway: the run's toml gets [designer] retis_anyway, outcome.json is set aside (back on undo while the
    run has not started); Generate writes the key from the arrow; the flag stays per temperature."""
    import tomli

    s = system(workdir=str(tmp_path))
    for t in s["transitions"]:
        t["interfaces"] = [0.8, 2.9] if t["id"] == "t1" else [-2.9, -0.8]
    G.generate(s, str(tmp_path))
    run = tmp_path / "transitions" / "bound_to_free"
    (run / "outcome.json").write_text(json.dumps({"outcome": "too_fast", "reason": "reaches lambda_B"}))
    assert G.run_outcome(str(run))
    r = S.api_retis_anyway({"system": s, "run": "bound_to_free", "on": True}, str(tmp_path))
    assert r["on"] and len(r["notes"]) == 2 and not G.run_outcome(str(run))
    assert tomli.load(open(run / "infretis.toml", "rb"))["designer"]["retis_anyway"] is True
    r = S.api_retis_anyway({"system": s, "run": "bound_to_free", "on": False}, str(tmp_path))
    assert G.run_outcome(str(run)) and "retis_anyway" not in tomli.load(open(run / "infretis.toml", "rb"))["designer"]
    # the arrow's flag reaches the run through Generate
    s["transitions"][0]["retis_anyway"] = True
    G.generate(s, str(tmp_path / "again"))
    name = [n for n in os.listdir(tmp_path / "again" / "transitions")
            if tomli.load(open(tmp_path / "again" / "transitions" / n / "infretis.toml", "rb"))["designer"].get("retis_anyway")]
    assert len(name) == 1
    # a decision at one temperature stays there when the network changes at another
    old = json.loads(json.dumps(s))
    new = json.loads(json.dumps(s))
    new["transitions"][0].pop("retis_anyway")
    member = json.loads(json.dumps(s))
    member["transitions"][0]["retis_anyway"] = True
    S.network_delta_into(old, new, member)
    assert member["transitions"][0].get("retis_anyway") is True


def test_play_slurm_job_state_and_fine(tmp_path, monkeypatch):
    """play --slurm: a job script with the runs' partition, time and env_line; the state follows squeue; the
    server in the job notes where it listens; fine cancels the job."""
    monkeypatch.setattr(S, "STATE_DIR", str(tmp_path / "state"))
    work = tmp_path / "proj"
    work.mkdir()
    (work / "system.json").write_text(json.dumps({"settings": {
        "slurm_partition": "long.q", "slurm_time": "100:00:00", "env_line": "source /some/env.sh"}}))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/lib/of the login shell")
    queue, calls = {}, []

    class Out:
        def __init__(self, rc=0, out="", err=""):
            self.returncode, self.stdout, self.stderr = rc, out, err

    def run(cmd, **_):
        calls.append(cmd)
        if cmd[0] == "sbatch":
            queue["42"] = ("PENDING", "", "Priority")
            return Out(out="42\n")
        if cmd[0] == "squeue":
            job = cmd[cmd.index("-j") + 1]
            return Out(out="|".join(queue[job]) + "\n") if job in queue else Out(1, err="Invalid job id specified")
        if cmd[0] == "scancel":
            queue.pop(cmd[1], None)
            return Out()
        raise AssertionError(cmd)

    monkeypatch.setattr(S.subprocess, "run", run)
    monkeypatch.setattr(S.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(S, "_port_answers", lambda port, host="127.0.0.1": False)
    tunnels = []
    monkeypatch.setattr(S, "_tunnel", lambda port, node: tunnels.append((port, node)))
    clock = [1000.0]   # waiting for the queue takes no real time
    monkeypatch.setattr(S.time, "time", lambda: clock[0])
    monkeypatch.setattr(S.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    # queued: play returns, saying so; the script carries the settings of the runs and the login environment
    assert S.main(["play", "--slurm", "--workdir", str(work), "--port", "8799"]) == 0
    script = (tmp_path / "state" / "server-8799.sbatch").read_text()
    assert "#SBATCH --partition=long.q" in script and "#SBATCH --time=100:00:00" in script
    assert "source /some/env.sh" in script and "export LD_LIBRARY_PATH='/lib/of the login shell'" in script
    st = S._read_state(8799)
    assert st["jobid"] == "42" and S._where(dict(st)) == "queued" and not tunnels

    # it runs: the server in the job notes pid and node (as _serve does), play opens the tunnel to that node
    queue["42"] = ("RUNNING", "node7", "None")
    st.update(pid=1234, host="node7")
    S._write_state(8799, st)
    assert S.main(["play", "--port", "8799", "--workdir", str(work)]) == 0
    assert tunnels == [(8799, "node7")]

    # encore: cancelled and submitted again as a job, with the same settings
    assert S.main(["encore", "--port", "8799"]) == 0
    assert ["scancel", "42"] in calls and sum(c[0] == "sbatch" for c in calls) == 2
    assert S._read_state(8799)["slurm"]["partition"] == "long.q" and S._where(S._read_state(8799)) == "queued"
    # fine cancels it and removes the state
    calls.clear()
    assert S.main(["fine", "--port", "8799"]) == 0
    assert ["scancel", "42"] in calls and S._read_state(8799) is None
    # a job squeue no longer knows is gone
    S._write_state(8799, {**st, "jobid": "43"})
    assert S._where(S._read_state(8799)) == "gone"


def test_setup_combination_keeps_the_time_order(tmp_path):
    """The setup rounds are combined in time order (round 0, 1, ..., the running round) from the per-round files,
    each with the start infinit skips; rounds before a move of lambda_A / lambda_B are left out."""
    import tomli_w
    from inftools.misc.data_helper import data_reader

    from infretis.tools.designer import pages as P

    def data(name, pns, intf):
        ne = len(intf)
        rows = []
        for pn in pns:
            frac = ["1.0", "1.0"] + ["----"] * (ne - 2)
            rows.append("\t" + "\t".join([str(pn), "5", "0.5"] + frac + frac) + "\t")
        (tmp_path / name).write_text("# xxx\n" + "\n".join(rows) + "\n")

    def toml(name, intf, cstep, done=0, data_file=None):
        c = {"simulation": {"interfaces": intf}, "infinit": {"steps_per_iter": [10, 10, 10, 10, 100], "cstep": cstep,
             "skip": 0.1}, "current": {"cstep": done}, "output": {"data_file": data_file or "infretis_data.txt"}}
        tomli_w.dump(c, open(tmp_path / name, "wb"))

    old, new = [0.0, 0.5, 1.0], [0.0, 0.3, 0.6, 1.0]
    toml("infretis_1.toml", [0.0, 0.5, 1.2], 0)          # round 0 ended at another lambda_B: not combined
    data("infretis_data_1.txt", range(0, 10), [0.0, 0.5, 1.2])
    toml("infretis_2.toml", old, 1, data_file="infretis_data_2.txt")
    data("infretis_data_2.txt", range(100, 120), old)
    toml("infretis_3.toml", new, 2, data_file="infretis_data_3.txt")
    data("infretis_data_3.txt", range(200, 230), new)
    toml("restart.toml", new, 3, done=10, data_file="infretis_data_4.txt")
    data("infretis_data_4.txt", range(300, 310), new)
    combo = P.setup_combination(str(tmp_path))
    assert [os.path.basename(t) for t in combo["tomls"]] == ["infretis_2.toml", "infretis_3.toml", "restart.toml"]
    assert combo["skip"] == [2, 3, 1] and "time order" in combo["what"] and "round 0" not in combo["what"]
    cfg, n = P._combo_work(str(tmp_path), combo, str(tmp_path))
    pns = [int(p["pn"]) for p in data_reader(str(tmp_path / "all.txt"))]
    assert pns == list(range(102, 120)) + list(range(203, 230)) + list(range(301, 310)) and n == len(pns)
    assert cfg["simulation"]["interfaces"] == [0.0, 0.3, 0.5, 0.6, 1.0]
