"""oxDNA (LAMMPS atom_style oxdna) support of the designer: file I/O, block detection, generation."""

import os

import numpy as np
import pytest
import tomli

from infretis.tools.designer import engines as E
from infretis.tools.designer import generate as G
from infretis.tools.designer import lammpsio as L
from infretis.tools.designer import ops_oxdna as O
from infretis.tools.designer import server as S

DEMO = "/vast.mnt/home/20225982/DNA/designer_demo/oxdna"
pytestmark = pytest.mark.skipif(not os.path.isdir(DEMO), reason="oxDNA demo files not available")


def rd(name):
    with open(os.path.join(DEMO, name), encoding="utf-8") as fh:
        return fh.read()


def engine():
    return {"class": "lammps", "settings": {"atom_style": "oxdna", "timestep": 0.003, "temperature": 0.1, "subcycles": 250,
                                           "library": "library", "frozen": "57", "wall": "yes"}, "files": {"lammps.data": rd("lammps.data")}}


def state(sid, name, fname):
    r = S.api_convert_state({"engine": engine(), "filename": fname, "content": rd(fname)})
    return {"id": sid, "name": name, "x": 0, "y": 0, **r}


def test_lammps_io_roundtrip():
    d = L.parse_data(rd("lammps.data"), "oxdna")
    assert len(d["ids"]) == 57 and d["quat"].shape == (57, 4) and len(d["bonds"]) == 55
    fr = L.parse_dump_frame(rd("free.lammpstrj"))
    assert fr["quat"].shape == (57, 4) and fr["box"][0] == [0.0, 30.0]
    text = L.dump_frame_text(fr["types"], fr["pos"], fr["vel"], fr["box"], fr["quat"], fr["angmom"], "pp pp ff")
    back = L.parse_dump_frame(text)
    assert np.allclose(back["pos"], fr["pos"]) and np.allclose(back["quat"], fr["quat"]) and "ff" in text.splitlines()[4]
    info = L.state_from_lammps(rd("mono9.lammpstrj"), "oxdna")
    assert info["natoms"] == 57 and info["has_orientations"] and info["xyz"].splitlines()[2].split()[0] in "ACGT"


def test_blocks_and_candidates():
    e = engine()
    S_ = {k: O.structure({"name": k, "native": {"content": rd(f)}}, e) for k, f in
          (("AB", "bivalent.lammpstrj"), ("m9", "mono9.lammpstrj"), ("m7", "mono7.lammpstrj"), ("F", "free.lammpstrj"))}
    assert S_["AB"]["strands"] == [[1, 27], [28, 57]]
    assert [O._label(b) for b in O.paired_blocks(S_["AB"])] == ["1-9:38-46 (9 bp)", "21-27:28-34 (7 bp)"]
    assert O.paired_blocks(S_["F"]) == []
    c = O.candidates(S_["AB"], S_["m9"], settings={"frozen": [57], "temperature": 0.1})
    assert c[0]["section"]["class"] == "BlockOpening" and c[0]["section"]["sign"] == 1.0
    assert c[0]["section"]["pairs"][0] == [21, 34] and c[0]["lambda_a"] < 1 < c[0]["lambda_b"]
    c = O.candidates(S_["F"], [S_["m9"], S_["m7"]], settings={"frozen": [57], "temperature": 0.1})
    sec = c[0]["section"]
    assert sec["class"] == "AnyBlockBinding" and sec["sign"] == -1.0 and sec["separation"] == "strands"
    assert c[0]["end_state_column"] == 1 and c[0]["end_state_columns"] == [2, 4] and c[0]["end_state_rule"] == "min"
    assert len(c[0]["parts"]) == 2 and c[0]["lambda_a"] < -20 and c[0]["lambda_b"] > -1
    c = O.candidates(S_["AB"], [S_["m9"], S_["m7"]], settings={})
    assert c[0]["section"]["class"] == "EitherBlockOpening" and c[0]["end_state_rule"] == "max"
    # more than two end states: the general class with one block per end state (here the two blocks twice
    # would clash, so split B9 into two halves to fake a third block)
    with pytest.raises(ValueError, match="same block"):
        O.candidates(S_["F"], [S_["m9"], S_["m7"], S_["m9"]], settings={})
    sec = O._section("MultiBlockOpening", [(21, 34), (22, 33)], [], S_["F"]["strands"], {}, -1.0, "strands", 1.5)
    sec["blocks"] = [[[21, 34], [22, 33], [23, 32]], [[1, 46], [2, 45], [3, 44]], [[5, 42], [6, 41], [7, 40]]]
    sec["mode"] = "min"
    for key in ("pairs", "pairs_other", "segment1", "segment2"):
        sec.pop(key, None)
    vals = O.evaluate(sec, S_["m9"])
    assert len(vals) >= 6 and vals[0] == pytest.approx(0.0, abs=0.5)      # B9 halves are paired in mono9: min n_open ~ 0
    assert vals[2] > 2.5 and vals[3] < 0.5 and vals[4] < 0.5             # B7 open, both B9 halves closed
    assert vals[1] in (2.0, 3.0)                                         # end-state column: one of the paired B9 halves
    # two end states: the end-state column tells which block is bound (1 = pairs, 2 = pairs_other)
    sec2 = O.candidates(S_["F"], [S_["m9"], S_["m7"]], settings={"frozen": [57], "temperature": 0.1})[0]["section"]
    v9, v7, vf = (O.evaluate(sec2, S_[k]) for k in ("m9", "m7", "F"))
    blocks = [sec2["pairs"][0], sec2["pairs_other"][0]]
    k9 = 1 if blocks[0][0] < 10 else 2
    assert v9[1] == float(k9) and v7[1] == float(3 - k9) and vf[1] == 0.0


def test_generate_oxdna_two_end_states(tmp_path):
    sys_ = {"name": "ox", "workdir": str(tmp_path), "engine": engine(),
            "settings": {"workers": 1, "steps_per_iter": [10, 20]},
            "states": [state("F", "free", "free.lammpstrj"), state("m9", "mono9", "mono9.lammpstrj"), state("m7", "mono7", "mono7.lammpstrj")],
            "transitions": [{"id": "t7", "from": "F", "targets": ["m9", "m7"], "op": None, "candidates": [], "probe": {}},
                            {"id": "t7r", "from": "m7", "targets": ["F"], "op": None, "candidates": [], "probe": {}}]}
    sys_ = S.api_auto(sys_)["system"]
    made = [os.path.basename(m) for m in G.generate(sys_, str(tmp_path))]
    assert made == ["free", "mono9", "mono7", "free_to_mono9_or_mono7", "mono7_to_free"]
    tdir = tmp_path / "transitions" / "free_to_mono9_or_mono7"
    cfg = tomli.load(open(tdir / "infretis.toml", "rb"))
    assert cfg["engine"]["atom_style"] == "oxdna" and cfg["engine"]["library"] is True and cfg["engine"]["frozen"] == [57]
    assert cfg["orderparameter"]["class"] == "AnyBlockBinding" and cfg["orderparameter"]["guard"] is True
    assert cfg["designer"]["end_state_column"] == 1 and cfg["designer"]["end_state_columns"] == [2, 4]
    assert cfg["designer"]["to"] == ["mono9", "mono7"]
    assert (tdir / "op_oxdna.py").is_file() and (tdir / "input" / "lammps.input").is_file()
    inp = (tdir / "input" / "lammps.input").read_text()
    assert "group fixed  id 57" in inp and "wall/reflect" in inp and "boundary p p f" in inp
    conf = (tdir / "initial.lammpstrj").read_text()
    assert "c_quat[1]" in conf and conf.splitlines()[4].endswith("ff")
    rev = tomli.load(open(tmp_path / "transitions" / "mono7_to_free" / "infretis.toml", "rb"))
    assert rev["orderparameter"]["class"] == "BlockOpening" and rev["orderparameter"]["sign"] == 1.0
    assert rev["simulation"]["interfaces"][0] < rev["simulation"]["interfaces"][1]


def test_data_file_follows_the_start_state(tmp_path):
    e = engine()
    st = state("F", "free", "free.lammpstrj")
    # a state in a bigger box: the run's data file gets that box
    fr = L.parse_dump_frame(st["native"]["content"])
    big = L.dump_frame_text(fr["types"], fr["pos"], fr["vel"], [[0.0, 40.0]] * 3, fr["quat"], fr["angmom"])
    st_big = {**st, "native": {"name": "big.lammpstrj", "content": big}}
    text = E.lammps_data_for_state(e, st_big)
    assert "0 40 xlo xhi" in text and "0 40 zlo zhi" in text
    assert E.lammps_data_for_state(e, st) == e["files"]["lammps.data"]
    # a state given as a data file is used as it is
    data_state = {**st, "native": {"name": "s.data", "content": rd("lammps.data").replace("0 30 xlo xhi", "0 35 xlo xhi")}}
    assert "0 35 xlo xhi" in E.lammps_data_for_state({**e, "files": {}}, data_state)
    E.write_engine_files(e, str(tmp_path / "input"), st_big)
    assert "0 40 ylo yhi" in (tmp_path / "input" / "lammps.data").read_text()
