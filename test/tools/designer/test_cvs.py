"""CV library of the designer (cvs.py, resources/cvs_designer.py): CV kinds, definitions, the CV columns of a run's
order data (WithCVs) in a real run, their evaluation afterwards on the stored frames, and the column layouts."""
import os
import shutil
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # test_designer's system()

import numpy as np
import pytest

from infretis.tools.designer import cvs

MOD = cvs._module()


def test_kinds_on_positions():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [9.5, 0.0, 0.0]])
    box = MOD._box([10.0, 10.0, 10.0], [True, True, True])
    f = lambda **cv: MOD.make_cv({"name": "x", **cv})(pos, box)   # noqa: E731
    assert f(kind="distance", atoms=[1, 2]) == pytest.approx(1.0)
    assert f(kind="distance", atoms=[1, 5]) == pytest.approx(0.5)               # minimum image
    assert MOD.make_cv({"name": "x", "kind": "distance", "atoms": [1, 5]})(pos, MOD._box([10, 10, 10], [False, True, True])) == pytest.approx(9.5)
    assert f(kind="angle", atoms=[1, 2, 3]) == pytest.approx(90.0)
    assert abs(f(kind="dihedral", atoms=[1, 2, 3, 4])) == pytest.approx(90.0)
    assert f(kind="com_distance", a=[1, 2], b=[3, 4]) == pytest.approx(np.linalg.norm([0.5, 1.0, 0.5]))
    assert f(kind="min_distance", a=[1], b=[3, 4]) == pytest.approx(np.sqrt(2.0))
    c = f(kind="coordination", a=[1], b=[2, 3, 4], r0=1.2, n=6, m=12)
    assert 1.0 < c < 2.0                    # atom 2 (r = 1) mostly counts, 3 and 4 (r = 1.41, 1.73) less
    assert f(kind="rgyr", a=[1, 2]) == pytest.approx(0.5)
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    ref = (pos[:4] @ rot.T + 3.0).tolist()
    assert f(kind="rmsd", a=[1, 2, 3, 4], ref=ref) == pytest.approx(0.0, abs=1e-9)
    src = "def cv_x2(pos, box):\n    return 2 * pos[1, 0]\n"
    assert f(kind="custom", source=src, function="cv_x2") == pytest.approx(2.0)
    # a failing CV gives NaN, it never stops a run
    assert np.isnan(MOD.CVSet([{"name": "bad", "kind": "distance", "atoms": [1, 99]}]).values(pos, None)[0])


def test_definitions():
    assert cvs.parse_group("1-3, 7 9-10") == [1, 2, 3, 7, 9, 10] and cvs.parse_group([4, 5]) == [4, 5]
    with pytest.raises(ValueError):
        cvs.parse_group("1-3, x")
    system = {"engine": {"class": "lammps", "settings": {"wall": "yes"}},
              "states": [{"id": "s1", "name": "A", "xyz": "2\n\nC 0 0 0\nC 1 0 0\n"}],
              "cvs": [{"name": "d", "kind": "distance", "atoms": "1 2"}, {"name": "r", "kind": "rmsd", "a": "1-2", "state": "A"},
                      {"name": "off", "kind": "distance", "atoms": "1", "off": True}]}
    out = cvs.normalize(system)
    assert [c["name"] for c in out] == ["d", "r"] and out[0]["atoms"] == [1, 2] and out[1]["ref"] == [[0, 0, 0], [1, 0, 0]]
    assert cvs.periodic(system) == [True, True, False]
    chk = cvs.check(system)
    assert chk["cvs"] == ["d", "r"] and chk["states"][0]["values"][0] == pytest.approx(1.0)
    for bad in ({"name": "d", "kind": "distance", "atoms": "1"}, {"name": "", "kind": "rgyr", "a": "1"},
                {"name": "c", "kind": "coordination", "a": "1", "b": "2"}):
        with pytest.raises(ValueError):
            cvs.normalize({**system, "cvs": [bad]})
    assert cvs.custom_functions("def helper(x): pass\ndef cv_a(pos, box): return 1\n") == ["cv_a"]


def test_layouts():
    """Every CV row ends with the number of its CV set: the columns are known per row, also in a path that mixes
    rows of several sets (the moves reuse pieces of older paths)."""
    d = {"cv_layouts": [{"id": 0, "names": ["a", "b"], "since_pn": 0}]}
    assert cvs.row_cols(d, [0, 1.5, 7, 8.1, 8.2, 0]) == {"a": 3, "b": 4}     # time, λ, a fixed column, a, b, set 0
    assert cvs.row_cols(d, [0, 1.5, 7]) == {} and cvs.base_width(d, [0, 1.5, 7, float("nan"), float("nan"), float("nan")]) == 3
    lays, lid = cvs.new_layout(d, ["a", "c", "e"], 120)
    assert lid == 1 and lays[-1] == {"id": 1, "names": ["a", "c", "e"], "since_pn": 120}
    d2 = {"cv_layouts": lays}
    assert cvs.row_cols(d2, [0, 1.5, 7, 8.1, 8.2, 0]) == {"a": 3, "b": 4}
    assert cvs.row_cols(d2, [0, 1.5, 7, 1, 2, 3, 1]) == {"a": 3, "c": 4, "e": 5}
    assert cvs.row_cols(d2, [0, 1.5, 7, 1, 2, 3, 5]) == {}                    # no set 5: not a CV row
    assert cvs.base_width(d2, [0, 1.5, 7, 1, 2, 3, 1]) == 3


def _run_double_well(tmp_path, cv_section=True, packed=True):
    import tomli
    import tomli_w

    from infretis.scheduler import scheduler
    from infretis.setup import setup_config

    sim = Path(__file__).parent.parent.parent / "simulations"
    load_dir = (sim / "../../examples/turtlemd/double_well/load_copy").resolve()
    run = tmp_path / "run"
    run.mkdir()
    shutil.copytree(load_dir, run / "load")
    shutil.copy(load_dir / "../orderp.py", run)
    with open(sim / "data/wf.toml", "rb") as fh:
        cfg = tomli.load(fh)
    if packed:
        cfg["output"]["storage"] = "packed"
    src = "def cv_twice(pos, box):\n    return 2.0 * float(pos[0][0])\n"
    if cv_section:
        (run / cvs.MODULE).write_text(cvs.module_source())
        cfg["orderparameter"] = {"class": "WithCVs", "module": cvs.MODULE, "op": dict(cfg["orderparameter"]),
                                 "cvs": [{"name": "twice", "kind": "custom", "source": src, "function": "cv_twice"}],
                                 "periodic": [False, False, False]}
    with open(run / "infretis.toml", "wb") as fh:
        tomli_w.dump(cfg, fh)
    cwd = os.getcwd()
    os.chdir(run)
    try:
        scheduler(setup_config("infretis.toml"))
    finally:
        os.chdir(cwd)
    return run, sim, src


def test_withcvs_in_a_real_run_and_afterwards(tmp_path):
    """The CV column rides along without changing λ or the moves; the evaluation afterwards on the stored frames
    gives the same values as the column written during the run."""
    import filecmp

    from infretis.classes.packedstore import PackedStore

    run, sim, src = _run_double_well(tmp_path)
    assert filecmp.cmp(run / "infretis_data.txt", sim / "data/10steps_wf/infretis_data.txt")   # same paths, same λ
    store = PackedStore(str(run / "load"), readonly=True)
    pns = [pn for pn in sorted(store.records) if os.path.isfile(store.chunk_file(store.records[pn].chunk))]
    # rows of the loaded initial paths have no CV column; new rows have time, λ = x, twice = 2 x, set 0; a path
    # can mix both (order_array pads with NaN)
    newer = []
    for pn in pns:
        arr = np.atleast_2d(store.order_array(pn))
        if arr.shape[1] == 4:
            rows = np.isfinite(arr[:, 2])
            assert np.allclose(arr[rows, 2], 2 * arr[rows, 1]) and np.all(arr[rows, 3] == 0)
            newer.append(pn)
    assert newer, "no path with the CV column"
    # afterwards on the stored frames (a project with the same CV)
    system = {"engine": {"class": "turtlemd", "settings": {}}, "states": [],
              "cvs": [{"name": "twice", "kind": "custom", "source": src, "function": "cv_twice"}]}
    r = cvs.evaluate(str(run), system=system, log=lambda m: None)
    assert r["evaluated"] == len(pns) > 0
    cache = cvs.load_cache(str(run))["twice"]
    for pn in newer:
        arr = np.atleast_2d(store.order_array(pn))
        rows = np.isfinite(arr[:, 2])
        assert np.allclose(cache["values"][pn][rows], arr[rows, 2])
        assert np.allclose(cache["values"][pn], 2 * arr[:, 1])                # also the rows without the column
    # a second pass has nothing left to do; a changed definition starts again
    assert cvs.evaluate(str(run), system=system, log=lambda m: None)["evaluated"] == 0
    system["cvs"][0]["source"] = src.replace("2.0", "3.0")
    assert cvs.evaluate(str(run), system=system, log=lambda m: None)["evaluated"] == len(pns)


def test_generate_and_regenerate_with_cvs(tmp_path, monkeypatch):
    """Generate wraps the run's order parameter (safeguard inside) and writes the module; Regenerate (settings)
    adds or changes the CV columns of a started run in place, λ untouched; main_orderparameter sees through it."""
    import tomli
    import tomli_w

    from infretis.tools.designer import generate as G
    from infretis.tools.designer import pages as P
    from infretis.tools.designer.place_interfaces import main_orderparameter

    from test_designer import system as make_system   # pylint: disable=import-error

    monkeypatch.setattr(G, "job_active", lambda folder: None)
    monkeypatch.setenv("INFRETISSIMO_RUN_CODE", "live")    # the checkout: reads paths with mixed order rows
    s = make_system(workdir=str(tmp_path))
    s["cvs"] = [{"name": "x0", "kind": "distance", "atoms": "1 2"}]
    G.generate(s, str(tmp_path))
    run = tmp_path / "transitions" / "bound_to_free"
    cfg = tomli.load(open(run / "infretis.toml", "rb"))
    op = cfg["orderparameter"]
    assert op["class"] == "WithCVs" and op["cvs"][0]["name"] == "x0" and (run / cvs.MODULE).is_file()
    assert cfg["designer"]["cv_layouts"] == [{"id": 0, "names": ["x0"], "since_pn": 0}] and op["layout_id"] == 0
    assert main_orderparameter(cfg)["orderparameter"].get("class") != "WithCVs"
    assert cvs.unwrap(op) == op["op"]
    # a started run without CVs gets them in place
    s2 = make_system(workdir=str(tmp_path / "b"))
    G.generate(s2, str(tmp_path / "b"))
    run2 = tmp_path / "b" / "transitions" / "bound_to_free"
    os.makedirs(run2 / "load")
    before = tomli.load(open(run2 / "infretis.toml", "rb"))
    tomli_w.dump(before, open(run2 / "restart.toml", "wb"))
    s2["cvs"] = [{"name": "x0", "kind": "distance", "atoms": "1 2"}]
    it = {i["name"]: i for i in P.regenerate(s2, str(tmp_path / "b"), "settings", dry=True)["items"]}["bound_to_free"]
    assert it["ok"] and any("CV columns none -> x0" in c for c in it["changes"]), (it["action"], it.get("cv_note"))
    P.regenerate(s2, str(tmp_path / "b"), "settings", names=["bound_to_free"], dry=False)
    for f in ("infretis.toml", "restart.toml"):
        c = tomli.load(open(run2 / f, "rb"))
        assert c["orderparameter"]["class"] == "WithCVs" and c["orderparameter"]["op"] == before["orderparameter"]
        assert c["designer"]["cv_layouts"][-1]["names"] == ["x0"] and c["orderparameter"]["layout_id"] == 0
        assert c["simulation"]["interfaces"] == before["simulation"]["interfaces"]
    assert (run2 / cvs.MODULE).is_file()
    assert P.regenerate(s2, str(tmp_path / "b"), "settings", dry=True)["items"][0]["ok"] is False   # nothing left
    # removing them again unwraps
    s2["cvs"] = []
    P.regenerate(s2, str(tmp_path / "b"), "settings", names=["bound_to_free"], dry=False)
    assert tomli.load(open(run2 / "infretis.toml", "rb"))["orderparameter"] == before["orderparameter"]


def test_regenerate_keeps_cvs_off_runs_with_old_code(tmp_path, monkeypatch):
    """A started run whose (frozen) code cannot reload paths with mixed order rows keeps its order parameter: the
    plan says why and points to the computation on the stored frames."""
    import tomli

    from infretis.tools.designer import generate as G
    from infretis.tools.designer import pages as P

    from test_designer import system as make_system   # pylint: disable=import-error

    monkeypatch.setattr(G, "job_active", lambda folder: None)
    monkeypatch.setenv("INFRETISSIMO_RUN_CODE", "live")
    s = make_system(workdir=str(tmp_path))
    G.generate(s, str(tmp_path))
    run = tmp_path / "transitions" / "bound_to_free"
    os.makedirs(run / "load")
    old = tomli.load(open(run / "infretis.toml", "rb"))["orderparameter"]
    monkeypatch.setattr(cvs, "code_reads_mixed_rows", lambda tdir: False)
    s["cvs"] = [{"name": "x0", "kind": "distance", "atoms": "1 2"}]
    it = {i["name"]: i for i in P.regenerate(s, str(tmp_path), "settings", dry=True)["items"]}["bound_to_free"]
    assert "cannot reload paths" in it["note"] and not any("CV columns" in c for c in it["changes"])
    P.regenerate(s, str(tmp_path), "settings", names=["bound_to_free"], dry=False)
    assert tomli.load(open(run / "infretis.toml", "rb"))["orderparameter"] == old


def test_code_check_reads_the_last_pythonpath(tmp_path):
    old = tmp_path / "old" / "infretis" / "classes"
    new = tmp_path / "new" / "infretis" / "classes"
    for d, text in ((old, "def order_array(): pass\n"), (new, "# " + cvs.FIXED_MARK + "\n")):
        d.mkdir(parents=True)
        (d / "packedstore.py").write_text(text)
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.sh").write_text(f"export PYTHONPATH={tmp_path / 'new'}${{PYTHONPATH:+:$PYTHONPATH}}\n"
                                f"export PYTHONPATH={tmp_path / 'old'}${{PYTHONPATH:+:$PYTHONPATH}}\n")
    assert cvs.code_reads_mixed_rows(str(run)) is False
    (run / "run.sh").write_text(f"export PYTHONPATH={tmp_path / 'new'}\n")
    assert cvs.code_reads_mixed_rows(str(run)) is True
