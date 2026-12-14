"""CV suggestions, the CV preview and the velocity CVs (sign under time reversal)."""

import numpy as np
import pytest

from infretis.tools.designer import cv_suggest as cs
from infretis.tools.designer import cvs as cvlib
from infretis.tools.designer.xyz import write_xyz


def _lattice(hop: float):
    """A 4x4x4 simple-cubic lattice of Pb (spacing 3) with Br on the x bonds of one row; the Br at index 64
    sits between Pb 0 and Pb 1 and moves by ``hop`` along y towards the bond Pb 0 - Pb 4."""
    names, pos = [], []
    for i in range(4):
        for j in range(4):
            for k in range(4):
                names.append("Pb")
                pos.append([3.0 * i, 3.0 * j, 3.0 * k])
    names.append("Br")
    pos.append([1.5, 0.0 + hop, 0.0])
    return names, np.array(pos)


def _system(hop_b: float = 1.5):
    na, pa = _lattice(0.0)
    nb, pb = _lattice(hop_b)
    pa[64] = [1.5, 0.0, 0.0]
    pb[64] = [0.0, 1.5, 0.0]   # from the x bond 0-16 (Pb 0 and Pb 16 at x = 3) to the y bond 0-4
    box = [12.0, 12.0, 12.0]
    return {
        "engine": {"class": "ase", "settings": {"pbc": True}},
        "states": [
            {"id": "A", "name": "A", "xyz": write_xyz(na, pa, box=box)},
            {"id": "B", "name": "B", "xyz": write_xyz(nb, pb, box=box)},
        ],
        "transitions": [{"id": "t", "from": "A", "targets": ["B"], "op": {"kind": "distance", "index": [64, 4], "label": "d(Br64-Pb4)"}}],
    }


def test_compress_parse_roundtrip():
    xs = [1, 2, 3, 7, 9, 10, 11, 20, 21]
    txt = cs.compress(xs)
    assert txt == "1-3, 7, 9-11, 20, 21"
    assert cs.parse_atoms(txt) == xs


def test_suggest_finds_the_hopping_atom_and_its_bonds():
    out = cs.suggest(_system())["transitions"][0]
    roles = {g["role"]: g["atoms"] for g in out["groups"]}
    assert "65" in roles["mover"]                       # Br (index 64) from the order parameter, numbered from 1
    names = [c["name"] for c in out["cvs"]]
    kinds = {c["kind"] for c in out["cvs"]}
    assert {"velocity_along", "distance", "angle", "distance_sum", "coordination"} <= kinds
    assert len(names) == len(set(names))
    old = next(c for c in out["cvs"] if c["family"] == "bond hand-over" and c["kind"] == "distance" and not c["name"].startswith("d_new"))
    new = next(c for c in out["cvs"] if c["name"].startswith("d_new"))
    assert old["atoms"].split()[0] == "65" and new["atoms"].split()[0] == "65"
    assert old["atoms"] != new["atoms"]
    # every suggestion is a valid CV of the library and computes on the states
    sysd = _system()
    sysd["cvs"] = [{k: v for k, v in c.items() if k not in ("family", "why", "in_library", "velocity")} for c in out["cvs"]]
    chk = cvlib.check(sysd)
    for row in chk["states"]:
        for name, v in zip(chk["cvs"], row["values"]):
            kind = next(c["kind"] for c in sysd["cvs"] if c["name"] == name)
            if (cvlib.KINDS[kind]).get("velocity"):
                assert isinstance(v, str) and "velocities" in v   # the xyz has none
            else:
                assert isinstance(v, float), (name, v)


def test_renumbered_structures_are_not_compared_atom_by_atom():
    sysd = _system()
    na, pa = _lattice(0.0)
    perm = np.random.default_rng(1).permutation(64)
    pb = pa.copy()
    pb[:64] = pa[perm]                                   # same lattice, Pb numbered anew
    sysd["states"][1]["xyz"] = write_xyz(na, pb, box=[12.0, 12.0, 12.0])
    st = cs._structures(sysd)
    c = cs.centre(sysd, sysd["transitions"][0], st)
    assert not c["match"] and c["target"] is None
    assert any("do not match" in n for n in cs.suggest(sysd)["transitions"][0]["notes"])


def test_preview_draws_the_cv():
    sysd = _system()
    r = cs.preview(sysd, {"name": "d", "kind": "distance", "atoms": "65 1"}, "A")
    assert r["error"] is None and len(r["pos"]) == 65 and r["groups"]["atoms"] == [64, 0]
    assert len(r["lines"]) == 1 and abs(float(r["lines"][0]["label"]) - 1.5) < 1e-6
    assert [round(v["value"], 3) for v in r["values"]] == [1.5, 1.5]   # Br next to Pb 1 in both (other bond)
    r = cs.preview(sysd, {"name": "c", "kind": "coordination", "a": "65", "b": "1-64", "r0": 2.0}, "A")
    assert r["spheres"] and all(l["style"] == "contact" for l in r["lines"])
    r = cs.preview(sysd, {"name": "x", "kind": "distance", "atoms": "65 999"}, "A")
    assert r["error"]


def test_velocity_cvs_and_the_sign_under_time_reversal():
    mod = cvlib._module()
    pos = np.array([[0.0, 0, 0], [1.0, 0, 0], [3.0, 0, 0], [0.0, 2.0, 0]])
    vel = np.array([[0.0, 0, 0], [0.5, 0, 0], [0.0, 0, 0], [0.0, -1.0, 0]])
    cvs = [
        {"name": "vr", "kind": "radial_velocity", "a": [1], "b": [2]},
        {"name": "sp", "kind": "speed", "a": [2]},
        {"name": "ms", "kind": "msq_speed", "a": [2, 4]},
        {"name": "va", "kind": "velocity_along", "a": [2], "direction": [2.0, 0, 0]},
        {"name": "vc", "kind": "velocity_cos", "a": [2], "b": [3]},
        {"name": "nr", "kind": "nearest_radial_velocity", "a": [1], "b": [2, 3, 4]},
        {"name": "ds", "kind": "distance_sum", "a": [1], "b": [2, 3]},
    ]
    s = mod.CVSet(cvs)
    v = dict(zip(s.names, s.values(pos, None, vel)))
    assert v["vr"] == pytest.approx(0.5)           # atom 2 moves away from atom 1: the distance grows
    assert v["sp"] == pytest.approx(0.5) and v["ms"] == pytest.approx((0.25 + 1.0) / 2)
    assert v["va"] == pytest.approx(0.5) and v["vc"] == pytest.approx(1.0)
    assert v["nr"] == pytest.approx(0.5)           # atom 2 nearest to atom 1, moving away from it
    assert v["ds"] == pytest.approx(1.0 + 3.0)
    # infretis hands the order parameter the velocities in the direction of the path (vel_rev already applied);
    # an odd CV is written for the frame file's velocities, so a later reversal (copied order data) stays right
    eff = -vel                                       # a frame with vel_rev = True: file velocities times -1
    w = dict(zip(s.names, s.values(pos, None, eff, vel_rev=True)))
    for name in ("vr", "va", "vc", "nr"):
        assert w[name] == pytest.approx(v[name])     # = value for the file's velocities
    for name in ("sp", "ms"):
        assert w[name] == pytest.approx(v[name])     # even: unchanged anyway
    # no velocities: NaN, never an exception
    assert all(np.isnan(x) for x in s.values(pos, None, None)[:6])
    assert cvlib.odd_names({"cvs": cvs}) == ["vr", "va", "vc", "nr"]


def test_custom_cv_may_take_the_velocities():
    mod = cvlib._module()
    fn = mod.make_cv({"name": "k", "kind": "custom", "function": "cv_k", "source": "def cv_k(pos, box, vel):\n    return float((vel ** 2).sum())\n"})
    assert fn(np.zeros((2, 3)), None, np.ones((2, 3))) == pytest.approx(6.0)
    fn = mod.make_cv({"name": "p", "kind": "custom", "function": "cv_p", "source": "def cv_p(pos, box):\n    return float(pos.sum())\n"})
    assert fn(np.ones((2, 3)), None, None) == pytest.approx(6.0)


def test_direction_from_two_states():
    sysd = _system()
    d = cvlib.direction_vector(sysd, {"from": "A", "to": "B"}, [65])
    assert np.allclose(d, np.array([-1.5, 1.5, 0]) / np.hypot(1.5, 1.5), atol=1e-5)
    with pytest.raises(ValueError):
        cvlib.direction_vector(sysd, {"from": "A", "to": "B"}, [2])   # Pb 2 does not move


def test_velocity_preview_takes_the_last_md_frame(tmp_path):
    """A relaxed input frame has no velocities: a velocity CV is drawn on the last frame of the state's MD
    (LAMMPS dump with vx vy vz), with the direction it projects on as a dashed arrow."""
    import os

    from infretis.tools.designer import generate as gen

    s = _system()
    s["workdir"] = str(tmp_path)
    cv = {"name": "vr", "kind": "radial_velocity", "a": "1", "b": "65"}
    r0 = cs.preview(s, cv, "A")
    assert r0["frame_note"] == "" and "MD" in r0["velocity_note"]
    assert [a["style"] for a in r0["arrows"]] == ["dir"]             # the direction, no velocities
    names, pos = _lattice(0.0)
    pos[64] = [1.5, 0.4, 0.0]
    vel = np.zeros_like(pos)
    vel[64] = [0.0, 0.01, 0.0]
    mdir = gen.md_dir(str(tmp_path), s["states"][0])
    os.makedirs(mdir)
    order = np.random.default_rng(0).permutation(len(pos))          # a dump is not sorted by id
    with open(os.path.join(mdir, "md_0.lammpstrj"), "w", encoding="utf-8") as fh:
        for step in (0, 10):
            fh.write(f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{len(pos)}\nITEM: BOX BOUNDS pp pp pp\n"
                     + "0 12\n" * 3 + "ITEM: ATOMS id type x y z vx vy vz\n")
            for i in order:
                fh.write(f"{i + 1} 1 {pos[i][0]} {pos[i][1]} {pos[i][2]} {vel[i][0]} {vel[i][1]} {vel[i][2]}\n")
    r = cs.preview(s, cv, "A")
    assert "step 10" in r["frame_note"]
    assert np.allclose(r["pos"][64], [1.5, 0.4, 0.0])
    styles = [a.get("style") for a in r["arrows"]]
    assert "dir" in styles and None in styles                        # direction and the velocity arrow of Br 65
    assert r["value"] == pytest.approx(cvlib._module().make_cv(dict(cvlib.normalize(dict(s, cvs=[cv]))[0]))(   # noqa: SLF001
        np.asarray(r["pos"]), np.array([12.0, 12.0, 12.0]), vel))


OWN_OP = """
from infretis.classes.orderparameter import OrderParameter


class HopOP(OrderParameter):
    END_STATES = ["A", "B"]

    def __init__(self, pb, pb_first, pb_last, br_first, br_last, end_states=None, start=None):
        super().__init__(description="hop")

    @classmethod
    def designer_kwargs(cls, structure, kwargs):
        return dict(kwargs, pb=[0, 16], pb_first=0, pb_last=63, br_first=64, br_last=64)

    def calculate(self, system):
        return [0.0, 0.0]
"""


def test_preview_of_an_own_op_shows_the_atoms_designer_kwargs_adds():
    """An own order parameter whose atoms come from designer_kwargs (as Generate fills them in): the structure view
    marks them, the element the label names first is the one that moves (Br_i, not the Pb-Pb of the site)."""
    sysd = _system()
    sysd["transitions"][0]["op"] = {"kind": "custom", "label": "Br_i flip: angle about Pb-Pb",
                                    "section": {"class": "HopOP", "module": "op_hop.py"}, "source": OWN_OP}
    r = cs.preview(sysd, {"kind": "op", "transition": "t"}, "A")
    assert r["error"] is None
    assert r["groups"]["atoms"] == [64] and r["groups"]["b"] == [0, 16]
    assert any(g["label"].startswith("pb") for g in r["op_groups"])
