"""Reference cell (refcell.py): every state MD first runs an NPT of a defect-free reference structure and scales its
start structure to the averaged box (setting reference_structure)."""
import os

import numpy as np
import pytest

from infretis.tools.designer import generate as G
from infretis.tools.designer import lammpsio as L
from infretis.tools.designer import refcell as R

TEMPLATE = """variable timestep index infretis_timestep
variable temperature index infretis_temperature
variable lammpsdata index infretis_lammpsdata
variable initconf index infretis_initconf
units real
atom_style charge
read_data ${lammpsdata}
read_dump ${initconf} 0 x y z vx vy vz box yes
pair_style reaxff NULL checkqeq yes
pair_coeff * * ff.reax Cs Pb Br
fix qeq all qeq/reaxff 1 0.0 10.0 1e-6 reaxff
fix 1 all nve
thermo ${subcycles}
dump 1 all custom 5 ${name}.lammpstrj id type x y z vx vy vz id
timestep ${timestep}
fix lang all langevin ${temperature} ${temperature} $(100.0*dt) 7
run ${nsteps}
"""

DATA = """LAMMPS data

3 atoms
1 atom types

0 10 xlo xhi
0 10 ylo yhi
0 10 zlo zhi

Masses

1 1.008

Atoms # atomic

1 1 0 0 0
2 1 0.74 0 0
3 1 5 0 0
"""


def _active(text):
    return [ln.split("#", 1)[0].strip() for ln in text.splitlines() if ln.split("#", 1)[0].strip()]


def test_reference_input_keeps_the_force_field_and_replaces_the_rest():
    lines = _active(R.reference_input(TEMPLATE, [10, 20, 30], "aniso", 1.0))
    assert "fix qeq all qeq/reaxff 1 0.0 10.0 1e-6 reaxff" in lines and "pair_coeff * * ff.reax Cs Pb Br" in lines
    assert "read_data ${lammpsdata}" in lines
    for gone in ("fix 1 all nve", "read_dump", "dump 1", "fix lang", "run ${nsteps}", "thermo ${subcycles}"):
        assert not any(ln.startswith(gone) for ln in lines), gone
    assert [ln for ln in lines if ln.startswith("run ")] == ["run 10", "run 20", "run 30"]
    assert any("npt temp" in ln and "aniso 1 1" in ln for ln in lines)
    assert lines[-1].startswith('print "REFERENCE_CELL')
    with pytest.raises(ValueError):
        R.reference_input(TEMPLATE, [1, 1, 1], "box")


def test_steps_of():
    assert R.steps_of("") == list(R.DEFAULT_STEPS) and R.steps_of("1, 2, 3") == [1, 2, 3]
    for bad in ("1 2", "1 2 0", "-1 2 3"):
        with pytest.raises(ValueError):
            R.steps_of(bad)


def test_scale_frame_affine_about_the_lower_corner():
    pos = np.array([[1.0, 2.0, 3.0], [9.0, 5.0, 1.0]])
    text = L.dump_frame_text(np.array([1, 2]), pos, np.ones_like(pos), [[-1.0, 9.0], [0.0, 10.0], [2.0, 12.0]])
    out = R.scale_frame(text, [11.0, 10.0, 9.0])
    fr = L.parse_dump_frame(out)
    assert fr["box"] == [[-1.0, 10.0], [0.0, 10.0], [2.0, 11.0]]
    assert np.allclose(fr["pos"][:, 0], -1 + (pos[:, 0] + 1) * 1.1) and np.allclose(fr["pos"][:, 1], pos[:, 1])
    assert np.allclose(fr["pos"][:, 2], 2 + (pos[:, 2] - 2) * 0.9) and np.allclose(fr["vel"], 1.0)
    assert R.scale_frame(out, [11.0, 10.0, 9.0]) is None          # once


def test_apply_reuses_the_cell_and_scales_once(tmp_path, monkeypatch):
    R.write_reference_dir(str(tmp_path), {"reference_structure": DATA, "reference_npt_steps": "1 1 1"}, TEMPLATE,
                          500.0, 2.0, 0)
    (tmp_path / "conf.lammpstrj").write_text(
        L.dump_frame_text(np.array([1]), np.array([[5.0, 5.0, 5.0]]), np.zeros((1, 3)), [[0, 10.0]] * 3))
    ran = []

    def fake_run(cmd, shell, cwd, capture_output, text):
        ran.append(cmd)
        assert "-var temperature 500.0" in cmd and "-var lammpsdata reference.data" in cmd
        (tmp_path / "reference" / "reference_cell.txt").write_text("REFERENCE_CELL 10.2 10.2 10.2 1061.2\n")

        class P:
            returncode, stderr = 0, ""
        return P()
    monkeypatch.setattr(R, "lmp_command", lambda mdir: "lmp")
    monkeypatch.setattr(R.subprocess, "run", fake_run)
    cell = R.apply(str(tmp_path), "conf.lammpstrj", log=lambda m: None)
    assert cell["cell"] == [10.2, 10.2, 10.2] and len(ran) == 1
    assert np.allclose(L.parse_dump_frame((tmp_path / "conf.lammpstrj").read_text())["pos"], 5.1)
    assert (tmp_path / "conf.lammpstrj.unscaled").exists()
    R.apply(str(tmp_path), "conf.lammpstrj", log=lambda m: None)    # the NPT is not run again
    assert len(ran) == 1
    # another temperature: a new NPT
    R.write_reference_dir(str(tmp_path), {"reference_structure": DATA, "reference_npt_steps": "1 1 1"}, TEMPLATE,
                          600.0, 2.0, 0)
    with pytest.raises(AssertionError):
        R.apply(str(tmp_path), "conf.lammpstrj", log=lambda m: None)


def test_md_sh_runs_the_reference_first(tmp_path):
    from test_designer import system

    s = system(engine="lammps", settings={"temperature": 450, "timestep": 2, "atom_style": "atomic"},
               files={"lammps.data": DATA, "lammps.input": TEMPLATE}, workdir=str(tmp_path))
    sid = s["states"][0]["id"]
    G.write_md_dir(s, sid, str(tmp_path / "md" / "a"))
    assert "refcell" not in (tmp_path / "md" / "a" / "md.sh").read_text()
    s["settings"].update(reference_structure=DATA, reference_structure_name="pristine.data")
    G.write_md_dir(s, sid, str(tmp_path / "md" / "b"))
    sh = (tmp_path / "md" / "b" / "md.sh").read_text().splitlines()
    i = next(k for k, ln in enumerate(sh) if "refcell" in ln)
    assert sh[i].endswith(" . conf.lammpstrj") and "designer.probe" in sh[i + 1]
    ref = tmp_path / "md" / "b" / "reference"
    assert (ref / "reference.data").read_text() == DATA and "npt temp" in (ref / "reference.in").read_text()
    import json
    p = json.loads((ref / "params.json").read_text())
    assert p["temperature"] == 450.0 and p["timestep"] == 2.0 and p["name"] == "pristine.data"
    t = system(engine="turtlemd", workdir=str(tmp_path))
    t["settings"]["reference_structure"] = DATA
    with pytest.raises(ValueError, match="LAMMPS"):
        G.write_md_dir(t, t["states"][0]["id"], str(tmp_path / "md" / "c"))
