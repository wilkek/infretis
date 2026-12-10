"""Test the LAMMPS engine: units, atom styles and the library (keep-alive) mode.

The propagation tests run the H2 example with LAMMPS and are skipped when
LAMMPS (the `lmp` program / the `lammps` Python module) is not available.
"""

import importlib.util
import os
import pathlib
import shutil

import numpy as np
import pytest
import tomli

from infretis.classes.engines.factory import create_engine
from infretis.classes.engines.lammps import (
    LAMMPS_UNITS,
    get_atom_masses,
    read_lammps_units,
)
from infretis.classes.orderparameter import create_orderparameter
from infretis.classes.path import Path
from infretis.classes.system import System

HERE = pathlib.Path(__file__).resolve().parent
H2 = HERE / "../../examples/lammps/H2"
HAS_LMP = shutil.which("lmp") is not None
HAS_LAMMPS_MODULE = importlib.util.find_spec("lammps") is not None


def h2_config(tmp_path, units="real", **engine):
    """The H2 example, copied to tmp_path, optionally in another unit system."""
    inp = tmp_path / "lammps_input"
    shutil.copytree(H2 / "lammps_input", inp, dirs_exist_ok=True)
    if units != "real":
        text = (inp / "lammps.input").read_text().replace("units real", f"units {units}")
        (inp / "lammps.input").write_text(text)
    with open(H2 / "infretis.toml", "rb") as rfile:
        config = tomli.load(rfile)
    config["engine"].update({"input_path": str(inp), "lmp": "lmp", **engine})
    return config


def make_engine(config, tmp_path, seed=3):
    engine = create_engine(config)
    engine.order_function = create_orderparameter(config)
    engine.rgen = np.random.default_rng(seed)
    exe_dir = tmp_path / f"worker_{seed}_{engine.library}"
    exe_dir.mkdir()
    engine.set_mdrun({"exe_dir": str(exe_dir)})
    return engine


def test_units_from_input(tmp_path):
    config = h2_config(tmp_path, units="metal")
    assert read_lammps_units(pathlib.Path(config["engine"]["input_path"]) / "lammps.input") == "metal"
    engine = create_engine(config)
    assert engine.units == "metal"
    assert engine.kb == LAMMPS_UNITS["metal"]["kb"]


def test_unsupported_units(tmp_path):
    config = h2_config(tmp_path, units="cgs")
    with pytest.raises(NotImplementedError, match="units 'cgs'"):
        create_engine(config)


@pytest.mark.parametrize("units", ["real", "metal", "lj"])
def test_modify_velocities_temperature(tmp_path, units):
    """The drawn velocities have the engine temperature in the LAMMPS units."""
    config = h2_config(tmp_path, units=units)
    engine = make_engine(config, tmp_path)
    shutil.copy(H2 / "lammps_input/conf.lammpstrj", engine.exe_dir)
    kin = []
    for _ in range(4000):
        system = System()
        system.config = (os.path.join(engine.exe_dir, "conf.lammpstrj"), 0)
        _, kin_new = engine.modify_velocities(system, {"zero_momentum": False})
        kin.append(kin_new)
    # 2 atoms, 6 degrees of freedom: <Ekin> = 3 kT
    temperature = np.mean(kin) / (3 * engine.kb)
    assert abs(temperature - 300) < 15


def test_atomic_style_masses(tmp_path):
    data = tmp_path / "atomic.data"
    data.write_text(
        "test\n\n3 atoms\n2 atom types\n\n0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\n"
        "Masses\n\n1 1.008\n2 207.2\n\nAtoms # atomic\n\n"
        "2 2 1.0 1.0 1.0\n1 1 0.0 0.0 0.0\n3 1 2.0 2.0 2.0\n"
    )
    masses = get_atom_masses(data, "atomic")
    assert np.allclose(masses.flatten(), [1.008, 207.2, 1.008])


def propagate_h2(engine, n_paths=3):
    """Shoot a few paths from the H2 configuration, return their order parameters."""
    shutil.copy(H2 / "lammps_input/conf.lammpstrj", engine.exe_dir)
    conf = os.path.join(engine.exe_dir, "conf.lammpstrj")
    results = []
    for i in range(n_paths):
        system = System()
        system.config = (conf, 0)
        engine.modify_velocities(system, {"zero_momentum": True})
        path = Path(maxlen=2000)
        ens_set = {"ens_name": "000", "interfaces": [3.45, None, 3.625]}
        success, status = engine.propagate(path, ens_set, system, reverse=bool(i % 2))
        orders = np.array([p.order[0] for p in path.phasepoints])
        ekin = np.array([p.ekin for p in path.phasepoints], dtype=float)
        results.append((success, status, orders, ekin, path))
    return results


@pytest.mark.skipif(not HAS_LMP, reason="LAMMPS (lmp) not available")
def test_propagate_external(tmp_path):
    engine = make_engine(h2_config(tmp_path), tmp_path)
    for success, status, orders, ekin, path in propagate_h2(engine):
        assert success
        assert orders[-1] < 3.45 or orders[-1] > 3.625
        assert np.all(np.isfinite(ekin))


@pytest.mark.skipif(not (HAS_LMP and HAS_LAMMPS_MODULE), reason="LAMMPS not available")
def test_library_matches_external(tmp_path):
    """Library mode gives the same paths and energies as running lmp."""
    external = propagate_h2(make_engine(h2_config(tmp_path), tmp_path, seed=7))
    library = propagate_h2(make_engine(h2_config(tmp_path, library=True), tmp_path, seed=7))
    for (s1, st1, o1, e1, p1), (s2, st2, o2, e2, p2) in zip(external, library):
        assert (s1, st1) == (s2, st2)
        assert len(o1) == len(o2)
        assert np.allclose(o1, o2, atol=1e-5)
        assert np.allclose(e1, e2, rtol=1e-5)
        # phase point i is frame i of the trajectory written in library mode
        for i, php in enumerate(p2.phasepoints):
            assert php.config[1] == i
