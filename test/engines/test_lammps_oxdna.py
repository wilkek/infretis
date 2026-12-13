"""Test the oxDNA mode of the LAMMPS engine (atom_style = "oxdna").

The data is a 57-nucleotide oxDNA2 complex tethered to a wall. The
propagation tests need a LAMMPS build with the CG-DNA and ASPHERE packages
(`lmp` on the path and the `lammps` Python module) and are skipped otherwise.
"""

import importlib.util
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from infretis.classes.engines.factory import create_engine
from infretis.classes.engines.lammps import (
    N_OXDNA_EXTRA,
    OXDNA_EXTRA_COLUMNS,
    check_lammps_input,
    get_atom_masses,
    quat_to_rotmat,
    read_ellipsoid_inertia,
    read_lammpstrj_full,
    write_lammpstrj,
    write_oxdna_data,
)
from infretis.classes.formatter import FileIO
from infretis.classes.orderparameter import create_orderparameter
from infretis.classes.path import Path
from infretis.classes.system import System

HERE = pathlib.Path(__file__).resolve().parent
OXDNA = HERE / "data/oxdna"
N_ATOMS = 57


def has_cgdna():
    lmp = shutil.which("lmp")
    if lmp is None:
        return False
    out = subprocess.run([lmp, "-h"], capture_output=True, text=True).stdout
    return "CG-DNA" in out and "ASPHERE" in out


HAS_CGDNA = has_cgdna()
HAS_LAMMPS_MODULE = importlib.util.find_spec("lammps") is not None


def oxdna_config(tmp_path, **engine):
    inp = tmp_path / "lammps_input"
    shutil.copytree(OXDNA, inp, dirs_exist_ok=True)
    pairs = [[i, 47 - i] for i in range(1, 10)]
    return {
        "engine": {
            "class": "lammps",
            "engine": "lammps",
            "input_path": str(inp),
            "lmp": "lmp",
            "timestep": 0.003,
            "subcycles": 100,
            "temperature": 0.1,
            "atom_style": "oxdna",
            "frozen": [57],
            **engine,
        },
        "orderparameter": {
            "class": "NativeBasePairs",
            "module": str(inp / "op_oxdna.py"),
            "pairs": pairs,
            "group1": [1, 27],
            "group2": [28, 57],
        },
    }


def make_engine(config, tmp_path, seed=3):
    engine = create_engine(config)
    engine.order_function = create_orderparameter(config)
    engine.rgen = np.random.default_rng(seed)
    exe_dir = tmp_path / f"worker_{seed}_{engine.library}"
    exe_dir.mkdir()
    engine.set_mdrun({"exe_dir": str(exe_dir)})
    return engine


def test_quat_to_rotmat():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(5, 4))
    rot = quat_to_rotmat(q)
    for r in rot:
        assert np.allclose(r @ r.T, np.eye(3))
        assert np.isclose(np.linalg.det(r), 1.0)
    # identity quaternion, and a rotation of 180 degrees about z
    assert np.allclose(quat_to_rotmat(np.array([[1, 0, 0, 0]]))[0], np.eye(3))
    assert np.allclose(quat_to_rotmat(np.array([[0, 0, 0, 1]]))[0], np.diag([-1, -1, 1]))


def test_masses_and_inertia():
    mass = get_atom_masses(OXDNA / "lammps.data", "oxdna")
    assert mass.shape == (N_ATOMS, 1)
    assert np.allclose(mass, 3.1575)
    inertia = read_ellipsoid_inertia(OXDNA / "lammps.data", mass)
    # spheres of diameter 1.173984503142341: I = m d^2 / 10
    assert np.allclose(inertia, 3.1575 * 1.173984503142341**2 / 10.0)


def test_check_input_oxdna():
    check_lammps_input(OXDNA / "lammps.input", oxdna=True)
    with pytest.raises(ValueError, match="read_dump"):
        check_lammps_input(OXDNA / "lammps.input", oxdna=False)


def test_lammpstrj_round_trip(tmp_path):
    id_type, pos, vel, box, extra = read_lammpstrj_full(
        str(OXDNA / "conf.lammpstrj"), 0, N_ATOMS
    )
    assert extra.shape == (N_ATOMS, N_OXDNA_EXTRA)
    assert np.allclose(np.linalg.norm(extra[:, :4], axis=1), 1.0, atol=1e-6)
    out = tmp_path / "out.lammpstrj"
    write_lammpstrj(str(out), id_type, pos, vel, box, extra=extra)
    assert OXDNA_EXTRA_COLUMNS in out.read_text()
    _, pos2, vel2, box2, extra2 = read_lammpstrj_full(str(out), 0, N_ATOMS)
    assert np.allclose(pos, pos2) and np.allclose(vel, vel2)
    assert np.allclose(extra, extra2) and np.allclose(box, box2)


def test_write_oxdna_data(tmp_path):
    _, pos, vel, _, extra = read_lammpstrj_full(
        str(OXDNA / "conf.lammpstrj"), 0, N_ATOMS
    )
    out = tmp_path / "init.data"
    write_oxdna_data(OXDNA / "lammps.data", out, pos, vel, extra[:, :4], extra[:, 4:])
    lines = out.read_text().splitlines()
    atoms = lines.index("Atoms # hybrid") + 2
    row = lines[atoms].split()
    idx = int(row[0]) - 1
    assert np.allclose([float(x) for x in row[2:5]], pos[idx])
    assert row[8:11] == ["0", "0", "0"]
    velo = lines.index("Velocities") + 2
    row = lines[velo].split()
    idx = int(row[0]) - 1
    assert np.allclose([float(x) for x in row[1:4]], vel[idx])
    assert np.allclose([float(x) for x in row[4:7]], extra[idx, 4:])
    ell = lines.index("Ellipsoids") + 2
    row = lines[ell].split()
    idx = int(row[0]) - 1
    assert np.allclose([float(x) for x in row[4:8]], extra[idx, :4])
    # everything else is kept
    assert sum(1 for line in lines if line.strip()) == sum(
        1 for line in (OXDNA / "lammps.data").read_text().splitlines() if line.strip()
    )


def test_engine_setup_and_velocities(tmp_path):
    engine = make_engine(oxdna_config(tmp_path), tmp_path)
    assert engine.oxdna and engine.units == "lj" and engine.kb == 1.0
    assert list(engine.frozen) == [56]
    system = System()
    system.set_pos((str(tmp_path / "lammps_input/conf.lammpstrj"), 0))
    order = engine.calculate_order(system)
    assert hasattr(system, "quat") and system.quat.shape == (N_ATOMS, 4)
    assert 0.0 <= order[0] < 1.0  # the configuration is the bound state
    kin = []
    for seed in range(20):
        engine.rgen = np.random.default_rng(seed)
        _, kin_new = engine.modify_velocities(system, {"zero_momentum": False})
        kin.append(kin_new)
        _, _, vel, _, extra = read_lammpstrj_full(system.config[0], 0, N_ATOMS)
        assert np.all(vel[56] == 0.0) and np.all(extra[56, 4:] == 0.0)
        assert np.allclose(extra[:, :4], system.quat)
    # 56 mobile spheres: 3 kT translational + 3 kT rotational each, kT = 0.1
    assert abs(np.mean(kin) - 56 * 3 * 0.1) < 1.5


def test_reverse_velocities(tmp_path):
    engine = make_engine(oxdna_config(tmp_path), tmp_path)
    conf = str(tmp_path / "lammps_input/conf.lammpstrj")
    rev = str(tmp_path / "rev.lammpstrj")
    engine._reverse_velocities(conf, rev)
    _, pos, vel, _, extra = read_lammpstrj_full(conf, 0, N_ATOMS)
    _, pos2, vel2, _, extra2 = read_lammpstrj_full(rev, 0, N_ATOMS)
    assert np.allclose(pos, pos2) and np.allclose(vel, -vel2)
    assert np.allclose(extra[:, :4], extra2[:, :4])
    assert np.allclose(extra[:, 4:], -extra2[:, 4:])


def propagate(engine, tmp_path, maxlen=8):
    system = System()
    system.set_pos((str(tmp_path / "lammps_input/conf.lammpstrj"), 0))
    engine.calculate_order(system)
    path = Path(maxlen=maxlen)
    msg = FileIO(str(tmp_path / f"msg_{engine.library}.txt"), "w", None, backup=False)
    msg.open()
    success, status = engine._propagate_from(
        "oxtest", path, system, {"interfaces": [-1.0, 0.0, 100.0]}, msg
    )
    msg.close()
    return path, status


@pytest.mark.skipif(not HAS_CGDNA, reason="needs LAMMPS with CG-DNA")
def test_propagate_external(tmp_path):
    engine = make_engine(oxdna_config(tmp_path), tmp_path)
    path, status = propagate(engine, tmp_path)
    assert path.length == 8 and "Max. path length" in status
    orders = [ph.order[0] for ph in path.phasepoints]
    assert all(0.0 <= o < 2.0 for o in orders)
    assert all(-1.5 < ph.vpot < -0.8 for ph in path.phasepoints)
    # a stored phase point keeps no per-frame arrays (they would hold the
    # whole frame alive: GBs for long paths)
    assert all(getattr(ph, "quat", None) is None for ph in path.phasepoints)
    assert all(getattr(ph, "angmom", None) is None for ph in path.phasepoints)
    # the trajectory holds the quaternions and angular momenta
    traj = tmp_path / "worker_3_False/oxtest.lammpstrj"
    _, _, _, _, extra = read_lammpstrj_full(str(traj), 3, N_ATOMS)
    assert extra is not None and np.allclose(np.linalg.norm(extra[:, :4], axis=1), 1, atol=1e-5)


@pytest.mark.skipif(
    not (HAS_CGDNA and HAS_LAMMPS_MODULE), reason="needs the lammps Python module"
)
def test_library_matches_external(tmp_path):
    external = propagate(make_engine(oxdna_config(tmp_path), tmp_path, seed=5), tmp_path)[0]
    engine = make_engine(oxdna_config(tmp_path, library=True), tmp_path, seed=5)
    library = propagate(engine, tmp_path)[0]
    engine._lmp.close()
    assert all(getattr(ph, "quat", None) is None for ph in library.phasepoints)
    for p1, p2 in zip(external.phasepoints, library.phasepoints):
        assert np.allclose(p1.order, p2.order, atol=1e-6)
        assert np.isclose(p1.vpot, p2.vpot, atol=1e-6)
