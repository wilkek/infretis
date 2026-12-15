"""Test the exact-mtk integrator of the ase_external engine."""

import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import pytest
import tomli_w
from ase import units
from ase.build import bulk
from ase.calculators.lj import LennardJones
from ase.io import read
from ase.io.trajectory import Trajectory
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from infretis.classes.engines.exact_mtk import (
    KEYS,
    ExactMTKNPT,
    draw_state,
    negate_state,
    redraw_state,
)
from infretis.classes.engines.factory import create_engine
from infretis.classes.orderparameter import create_orderparameter
from infretis.classes.path import Path
from infretis.classes.system import System

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
TEMPERATURE = 80.0


def argon(seed=0):
    """Return a small periodic argon crystal with velocities."""
    atoms = bulk("Ar", "fcc", a=5.3, cubic=True) * (2, 2, 2)
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=TEMPERATURE, rng=np.random.default_rng(seed)
    )
    return atoms


def mtk_settings(tdamp=100.0, pdamp=1000.0):
    """Return integrator settings as the engine makes them."""
    return {
        "timestep": 1.0 * units.fs,
        "temperature_K": TEMPERATURE,
        "pressure_au": 1.0 * units.bar,
        "tdamp": tdamp * units.fs,
        "pdamp": pdamp * units.fs,
        "tchain": 5,
        "pchain": 5,
    }


def make_config():
    """Return settings for an ase_external engine with exact-mtk."""
    return {
        "engine": {
            "class": "ase_external",
            "temperature": TEMPERATURE,
            "pressure": 1.0,
            "input_path": ".",
            "timestep": 1.0,
            "subcycles": 2,
            "integrator": "exact-mtk",
            "tdamp": 200.0,
            "pdamp": 500.0,
            "calculator_settings": {
                "module": str(REPO / "examples/ase/H2/H2-calc.py"),
                "class": "LennardJonesCalc",
                "sigma": 3.4,
                "epsilon": 0.0104,
                "rc": 5.0,
                "smooth": False,
            },
        },
        "orderparameter": {
            "class": "Distance",
            "index": [0, 1],
            "periodic": False,
        },
    }


def test_six_cell_dof():
    """The barostat chain counts the 6 components of the symmetric p_g."""
    dyn = ExactMTKNPT(argon(), **mtk_settings())
    baro = dyn._barostat
    assert baro._cell_dof == 6
    assert np.isclose(baro._R[0], 6 * baro._kT * baro._pdamp**2)
    assert np.allclose(baro._R[1:], baro._kT * baro._pdamp**2)


def test_draw_state():
    """Drawn states are symmetric and have the stationary variances."""
    dyn = ExactMTKNPT(argon(), **mtk_settings())
    assert dyn.state_source == "drawn"
    rng = np.random.default_rng(1)
    states = [draw_state(dyn, rng) for _ in range(4000)]
    p_g = np.array([s["mtk_p_g"].reshape(3, 3) for s in states])
    assert np.allclose(p_g, p_g.transpose(0, 2, 1))
    kT, W = dyn._kT, dyn._barostat.W
    # equipartition: sum(p_g^2) / W = 6 kT, not the 9 kT of plain MTKNPT
    assert np.isclose(np.mean(np.sum(p_g**2, axis=(1, 2))) / W, 6 * kT, rtol=0.05)
    p_eta = np.array([s["mtk_p_eta"] for s in states])
    assert np.allclose(np.var(p_eta, axis=0), dyn._thermostat._Q * kT, rtol=0.1)
    p_xi = np.array([s["mtk_p_xi"] for s in states])
    assert np.allclose(np.var(p_xi, axis=0), dyn._barostat._R * kT, rtol=0.1)


def test_state_roundtrip(tmp_path: pathlib.PosixPath):
    """The extended state survives a frame written to a .traj file."""
    atoms = argon()
    atoms.calc = LennardJones(sigma=3.4, epsilon=0.0104, rc=5.0)
    dyn = ExactMTKNPT(atoms, rng=np.random.default_rng(2), **mtk_settings())
    dyn.run(3)
    dyn.export_state(atoms)
    state = dyn.get_state()
    p_g = np.reshape(state["mtk_p_g"], (3, 3))
    assert np.allclose(p_g, p_g.T) and np.abs(p_g).max() > 0
    with Trajectory(str(tmp_path / "frame.traj"), "w") as traj:
        traj.write(atoms)
    stored = read(tmp_path / "frame.traj")

    # the same dynamics continues from the stored state
    dyn2 = ExactMTKNPT(stored, **mtk_settings())
    assert dyn2.state_source == "info"
    for key in KEYS:
        assert np.allclose(dyn2.get_state()[key], state[key])

    # a state of other damping times does not belong to the dynamics
    dyn3 = ExactMTKNPT(stored, **mtk_settings(tdamp=1000.0))
    assert dyn3.state_source == "drawn"

    # reversal negates the momenta, twice gives them back
    negate_state(stored.info)
    for key in KEYS:
        assert np.allclose(stored.info[key], -np.asarray(state[key]))
    negate_state(stored.info)
    for key in KEYS:
        assert np.allclose(stored.info[key], state[key])

    # a shooting point gets a new state
    redraw_state(stored, mtk_settings())
    assert not np.allclose(stored.info["mtk_p_g"], state["mtk_p_g"])


def test_time_reversal():
    """Forward, negate all momenta, forward again: back at the start."""
    atoms = argon()
    atoms.calc = LennardJones(sigma=3.4, epsilon=0.0104, rc=5.0)
    pos0, cell0 = atoms.positions.copy(), atoms.cell.array.copy()
    dyn = ExactMTKNPT(atoms, rng=np.random.default_rng(3), **mtk_settings())
    dyn.run(20)
    assert np.abs(atoms.positions - pos0).max() > 1e-3
    dyn.export_state(atoms)
    atoms.set_velocities(-atoms.get_velocities())
    negate_state(atoms.info)
    dyn = ExactMTKNPT(atoms, **mtk_settings())
    assert dyn.state_source == "info"
    dyn.run(20)
    assert np.allclose(atoms.positions, pos0, atol=1e-6)
    assert np.allclose(atoms.cell.array, cell0, atol=1e-6)


def test_engine(tmp_path: pathlib.PosixPath):
    """Shooting points get a drawn state, reversed frames a negated one."""
    os.chdir(tmp_path)
    config = make_config()
    engine = create_engine(config)
    assert engine.Integrator is ExactMTKNPT
    assert np.isclose(engine.integrator_settings["tdamp"], 200 * units.fs)
    assert np.isclose(engine.integrator_settings["pdamp"], 500 * units.fs)
    engine.exe_dir = str(tmp_path)

    atoms = argon()
    atoms.write("initial.traj")
    system = System()
    system.config = ("initial.traj", 0)
    engine.modify_velocities(system, {"zero_momentum": False})
    shot = read(system.config[0])
    assert all(key in shot.info for key in KEYS)
    assert np.isclose(shot.info["mtk_tdamp_fs"], 200.0)
    assert np.isclose(shot.info["mtk_pdamp_fs"], 500.0)

    engine._reverse_velocities(system.config[0], "reversed.traj")
    rev = read("reversed.traj")
    assert np.allclose(rev.get_velocities(), -shot.get_velocities())
    for key in KEYS:
        assert np.allclose(rev.info[key], -np.asarray(shot.info[key]))

    # the order parameter gets the full cell
    box = engine._read_configuration("reversed.traj")[2]
    assert np.shape(box) == (3, 3)


def test_propagate(tmp_path: pathlib.PosixPath):
    """Run two MD segments with a worker: the state is carried along."""
    os.chdir(tmp_path)
    config = make_config()
    with open("infretis.toml", "wb") as wfile:
        tomli_w.dump(config, wfile)
    engine = create_engine(config)
    engine.order_function = create_orderparameter(config)
    exe_dir = tmp_path / "worker0"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO}{os.pathsep}{env.get('PYTHONPATH', '')}"
    worker = subprocess.Popen(
        [
            sys.executable,
            str(REPO / "infretis/classes/engines/propagator.py"),
            "infretis.toml",
            "worker0",
        ],
        env=env,
    )
    try:
        for _ in range(600):
            if exe_dir.is_dir() or worker.poll() is not None:
                break
            time.sleep(0.1)
        assert worker.poll() is None and exe_dir.is_dir()
        engine.set_mdrun({"exe_dir": str(exe_dir)})

        atoms = argon()
        redraw_state(atoms, engine.integrator_settings)
        state0 = {key: np.array(atoms.info[key]) for key in KEYS}
        atoms.write("initial.traj")
        ens_set = {"ens_name": "001", "interfaces": [-np.inf, None, np.inf]}

        # forward
        system = System()
        system.config = (str(tmp_path / "initial.traj"), 0)
        path = Path(maxlen=4)
        engine.propagate(path, ens_set, system)
        assert path.length == 4
        frames = read(path.phasepoints[0].config[0], index=":")
        assert len(frames) == 4
        for key in KEYS:
            assert np.allclose(frames[0].info[key], state0[key])
        for frame in frames:
            p_g = np.reshape(frame.info["mtk_p_g"], (3, 3))
            assert np.allclose(p_g, p_g.T)
        assert not np.allclose(frames[-1].info["mtk_p_g"], state0["mtk_p_g"])

        # backward from the last frame: it starts from the negated state
        # and comes back to the first frame
        last = path.phasepoints[-1]
        system2 = System()
        system2.config = last.config
        system2.vel_rev = False
        path2 = Path(maxlen=4)
        engine.propagate(path2, ens_set, system2, reverse=True)
        back = read(path2.phasepoints[0].config[0], index=":")
        for key in KEYS:
            assert np.allclose(back[0].info[key], -np.asarray(frames[-1].info[key]))
            assert np.allclose(back[-1].info[key], -state0[key], atol=1e-8)
        assert np.allclose(
            back[-1].cell.array, frames[0].cell.array, atol=1e-8
        )
        assert np.allclose(
            back[-1].get_velocities(), -frames[0].get_velocities(), atol=1e-8
        )
    finally:
        worker.kill()
        worker.wait()
