"""Test the GPUMD engine with a stand-in for the gpumd executable."""

import os
import pathlib
import sys

import numpy as np
import pytest
from ase.io import read

from infretis.classes.engines.factory import create_engine
from infretis.classes.engines.gpumd import (
    EKIN_UNIT,
    GPUMDEngine,
    read_gpumd_xyz,
    write_gpumd_xyz,
)
from infretis.classes.orderparameter import create_orderparameter
from infretis.classes.path import Path
from infretis.classes.system import System

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data" / "gpumd"
CELL = np.diag([20.0, 20.0, 20.0])


def make_engine(tmp_path, **settings):
    config = {
        "engine": {
            "class": "gpumd",
            "gpumd": f"{sys.executable} {DATA / 'fake_gpumd.py'}",
            "input_path": str(DATA),
            "timestep": 1.0,
            "subcycles": 1,
            "temperature": 300.0,
            **settings,
        },
        "orderparameter": {"class": "Distance", "index": [0, 1], "periodic": False},
    }
    engine = create_engine(config)
    engine.order_function = create_orderparameter(config)
    engine.rgen = np.random.default_rng(1)
    exe_dir = tmp_path / "worker0"
    exe_dir.mkdir()
    engine.set_mdrun({"exe_dir": str(exe_dir)})
    return engine


def write_h2(tmp_path, distance=10.0, speed=1.0):
    """Two H atoms, the first moving towards the second with speed Å/fs."""
    pos = np.zeros((2, 3))
    pos[0, 0] = distance
    vel = np.zeros((2, 3))
    vel[0, 0] = -speed
    conf = tmp_path / "initial.xyz"
    write_gpumd_xyz(conf, ["H", "H"], pos, vel, CELL)
    return conf


def count_frames(filename):
    with open(filename) as f:
        return sum(1 for line in f if line.startswith("pbc="))


def test_propagate_stops_at_interface(tmp_path):
    """Distance 10 Å, closing at 1 Å/fs: phase points 10, 9, ..., 1 Å, then
    the left interface (1.05) is crossed. GPUMD is asked for 1000 steps and
    must be killed long before."""
    engine = make_engine(tmp_path)
    conf = write_h2(tmp_path)
    system = System()
    system.config = (str(conf), 0)
    path = Path(maxlen=1000)
    ens_set = {"ens_name": "001", "interfaces": [1.05, None, np.inf]}
    success, status = engine.propagate(path, ens_set, system)
    orders = np.array([p.order for p in path.phasepoints]).flatten()
    assert path.length == 10
    assert np.allclose(orders, np.linspace(10, 1, 10))
    # phase point i is frame i of its trajectory file, frame 0 written by the engine
    for i, php in enumerate(path.phasepoints):
        traj, idx = php.config
        assert idx == i
        assert np.isclose(read_gpumd_xyz(traj, idx)["pos"][0, 0], 10 - i)
    assert count_frames(path.phasepoints[0].config[0]) < 1001
    # energies: no energy for the initial file, then from the frame headers
    vpot = np.array([p.vpot for p in path.phasepoints])
    assert np.isnan(vpot[0])
    assert np.allclose(vpot[1:], -np.arange(1, 10))
    ekin = 0.5 * 1.008 * EKIN_UNIT
    assert np.allclose([p.ekin for p in path.phasepoints], ekin, rtol=1e-3)


def test_propagate_maxlen(tmp_path):
    """No crossing: the path ends at maxlen when GPUMD has written all frames."""
    engine = make_engine(tmp_path)
    conf = write_h2(tmp_path, speed=0.01)
    system = System()
    system.config = (str(conf), 0)
    path = Path(maxlen=5)
    ens_set = {"ens_name": "001", "interfaces": [1.05, None, np.inf]}
    engine.propagate(path, ens_set, system)
    assert path.length == 5
    orders = np.array([p.order for p in path.phasepoints]).flatten()
    assert np.allclose(orders, 10 - 0.01 * np.arange(5))


def test_reverse_and_extract(tmp_path):
    engine = make_engine(tmp_path)
    conf = write_h2(tmp_path)
    out = tmp_path / "rev.xyz"
    engine._reverse_velocities(str(conf), str(out))
    frame = read_gpumd_xyz(out, 0)
    assert np.isclose(frame["vel"][0, 0], 1.0)
    pos, vel, box, species = engine._read_configuration(str(out))
    assert np.allclose(box, [20.0, 20.0, 20.0])
    assert species == ["H", "H"]


def test_modify_velocities(tmp_path):
    """Maxwell-Boltzmann velocities at 300 K for many atoms, momentum zero."""
    engine = make_engine(tmp_path)
    n = 6000
    rng = np.random.default_rng(0)
    conf = tmp_path / "many.xyz"
    write_gpumd_xyz(conf, ["Pb"] * n, rng.random((n, 3)) * 20, np.zeros((n, 3)), CELL)
    system = System()
    system.config = (str(conf), 0)
    dek, kin_new = engine.modify_velocities(system, {"zero_momentum": True})
    frame = read_gpumd_xyz(system.config[0], 0)
    temp = 2 * kin_new / (3 * n * engine.kb)
    assert abs(temp - 300) < 10
    assert np.allclose(frame["vel"].sum(axis=0), 0, atol=1e-10)
    assert dek == float("inf")


def test_template_reserved_keyword(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "run.in").write_text("potential nep.txt\nensemble nve\nrun 100\n")
    with pytest.raises(ValueError, match="'run' is set by the GPUMD engine"):
        GPUMDEngine(timestep=1, subcycles=1, temperature=300, input_path=str(bad))


def test_wmdrun_sets_gpu(tmp_path):
    engine = make_engine(tmp_path)
    engine.set_mdrun({"exe_dir": engine.exe_dir, "wmdrun": "1"})
    conf = write_h2(tmp_path)
    system = System()
    system.config = (str(conf), 0)
    engine.propagate(Path(maxlen=3), {"ens_name": "001", "interfaces": [1.05, None, np.inf]}, system)
    used = (pathlib.Path(engine.exe_dir) / "gpumd_run" / "cuda_visible_devices.txt").read_text()
    assert used == "1"


class _Checked:
    """Order parameter wrapper with a structure check: unphysical below 5 Å."""

    def __init__(self, order_function):
        self.order_function = order_function

    def calculate(self, system):
        return self.order_function.calculate(system)

    def check(self, pos, cell):
        dist = np.linalg.norm(pos[0] - pos[1])
        return [f"distance {dist:.1f}"] if dist < 5 else []


def test_check_structure(tmp_path):
    engine = make_engine(tmp_path, check_structure=True)
    engine.order_function = _Checked(engine.order_function)
    conf = write_h2(tmp_path)
    system = System()
    system.config = (str(conf), 0)
    path = Path(maxlen=1000)
    success, status = engine.propagate(path, {"ens_name": "001", "interfaces": [1.05, None, np.inf]}, system)
    assert status == "UNP" and not success
    # phase points 10 .. 5 Å are fine, 4 Å is unphysical and not added
    assert path.length == 6
    # the unphysical phase point and the one before are saved in the run directory
    run_dir = tmp_path
    bad = read(run_dir / "unphysical_frames.extxyz", ":")
    pre = read(run_dir / "pre_break_frames.extxyz", ":")
    assert len(bad) == 1 and len(pre) == 1
    assert bad[0].info["step_nr"] == 6 and bad[0].info["worker"] == "worker0"
    assert np.isclose(bad[0].positions[0, 0], 4.0)
    assert np.isclose(pre[0].positions[0, 0], 5.0)
    assert "phase point 6 unphysical, distance 4.0" in (run_dir / "unphysical_events.log").read_text()


def test_ensemble_check(tmp_path):
    """Three ensemble members with forces 0.1, 0.2, 0.3 eV/Å in x: sigma_F = 0.1."""
    models = []
    for i in range(3):
        model = tmp_path / f"split{i}.txt"
        model.write_text("nep4 1 H\n")
        models.append(str(model))
    engine = make_engine(
        tmp_path, ensemble_models=models, ensemble_every=2, sigma_threshold=0.05, min_spacing=2
    )
    conf = write_h2(tmp_path, speed=0.01)
    system = System()
    system.config = (str(conf), 0)
    path = Path(maxlen=11)
    engine.propagate(path, {"ens_name": "001", "interfaces": [1.05, None, np.inf]}, system)
    run_in = (pathlib.Path(engine.exe_dir) / "gpumd_run" / "run.in").read_text().splitlines()
    assert run_in[:4] == ["potential nep.txt"] + [f"potential {m}" for m in models]
    assert "dump_observer observe 2 2 0 1" in run_in
    log = np.genfromtxt(tmp_path / "ensemble_log" / "worker0.dat", usecols=(1, 2))
    # phase points 2, 4, 6, 8, 10 are checked
    assert np.allclose(log[:, 0], [2, 4, 6, 8, 10])
    assert np.allclose(log[:, 1], 0.1)
    saved = read(tmp_path / "uncertain_frames" / "worker0.extxyz", ":")
    # all checks are above the threshold; with min_spacing 2: checks 1, 3, 5
    assert [a.info["step_nr"] for a in saved] == [2, 6, 10]
    assert np.allclose(saved[0].arrays["sigma_f"], 0.1)
