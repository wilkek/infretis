"""MD page temperature: frames of a plain dump are found by a seek, never by reading the file from the top."""
import numpy as np
import pytest

from infretis.classes.engines.lammps import read_lammpstrj_full
from infretis.tools.designer import pages


def _dump(path, nframes, natoms, every=100, rng=None):
    rng = rng or np.random.default_rng(1)
    with open(path, "w", encoding="utf-8") as fh:
        for k in range(nframes):
            fh.write(f"ITEM: TIMESTEP\n{k * every}\nITEM: NUMBER OF ATOMS\n{natoms}\n"
                     "ITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\nITEM: ATOMS id type x y z vx vy vz\n")
            for i in rng.permutation(natoms):   # unsorted ids, numbers of all lengths: frames differ in width
                v = rng.normal(size=3) * 10.0 ** rng.integers(-3, 3)
                fh.write(f"{i + 1} 1 {rng.random():.{rng.integers(1, 9)}f} 0 0 {v[0]:g} {v[1]:g} {v[2]:g}\n")


def test_velocities_near_finds_every_frame(tmp_path):
    path, n, natoms = str(tmp_path / "md_0.lammpstrj"), 300, 7
    _dump(path, n, natoms)
    for idx in list(range(0, n, 13)) + [1, 2, n - 2, n - 1]:
        _, _, ref, _, _ = read_lammpstrj_full(path, idx, natoms)
        assert np.allclose(pages._velocities_near(path, idx, n, natoms), ref), idx


def test_md_temperature_on_a_plain_dump(tmp_path):
    n, natoms = 1000, 5
    _dump(str(tmp_path / "md_0.lammpstrj"), n, natoms)
    fr = {"n": n, "frames": [["md_0.lammpstrj", i] for i in range(n)], "files": ["md_0.lammpstrj"]}
    eng = {"class": "lammps", "settings": {"units": "lj"}}
    temps, _ = pages.md_temperature(str(tmp_path), fr, eng)
    every = max(1, n // pages.MAX_POINTS)
    ref = []
    for i in range(0, n, every):
        _, _, v, _, _ = read_lammpstrj_full(str(tmp_path / "md_0.lammpstrj"), i, natoms)
        ref.append(float(np.sum(v ** 2) / (3 * natoms)))
    assert np.allclose(temps, ref)


def test_timestep_check_nve_thermostat_and_blowup(tmp_path):
    """Time step check of a state MD: conserved energy without a thermostat is stable, a temperature far below the
    target is reported, energy drift without a thermostat and blow-ups make the state unstable."""
    rng = np.random.default_rng(3)
    n = 2000
    ek = 150 + 8 * rng.standard_normal(n)
    vp = -25000 - ek + 0.02 * rng.standard_normal(n)              # E_tot conserved to 0.02
    T = ek * 300 / 300                                            # at its target
    c = pages.timestep_check(list(T), list(ek), list(vp), 150.0, 0.2, thermostat=False)
    assert c["verdict"] == "ok" and c["nve"] and not c["unstable"]
    cold = pages.timestep_check(list(T), list(ek), list(vp), 300.0, 0.2, thermostat=False)   # NVE at half the target
    assert cold["verdict"] == "bad" and not cold["unstable"] and "thermostat" in cold["lines"][-1][0]
    drift = pages.timestep_check(list(T), list(ek), list(vp + np.linspace(0, 40, n)), 150.0, 0.2, thermostat=False)
    assert drift["verdict"] == "bad" and drift["unstable"]
    langevin = pages.timestep_check(list(T), list(ek), list(vp + 5 * rng.standard_normal(n)), 150.0, 0.2, thermostat=True)
    assert langevin["verdict"] == "ok" and not langevin["unstable"]
    hot = list(T)
    hot[1500] = 2000.0
    assert pages.timestep_check(hot, None, None, 150.0)["unstable"]
    nan = list(T)
    nan[1200] = float("nan")
    assert pages.timestep_check(nan, None, None, 150.0)["verdict"] == "bad"
    assert pages.timestep_check([1.0] * 5, None, None, 1.0) is None


def test_md_thermostat_from_the_input(tmp_path):
    (tmp_path / "input").mkdir()
    f = tmp_path / "input" / "lammps.input"
    f.write_text("fix 1 all nve\nfix qeq all qeq/reaxff 1 0.0 10.0 1e-6 reaxff\n")
    assert pages.md_thermostat(str(tmp_path)) is False
    f.write_text("fix 1 mobile nve/asphere\nfix 2 mobile langevin 0.1 0.1 1 4 angmom 10\n# fix 3 all nvt\n")
    assert pages.md_thermostat(str(tmp_path)) is True
    assert pages.md_thermostat(str(tmp_path / "none")) is None


def test_state_md_is_nvt():
    """An NVE engine input gets a Langevin thermostat for the state MD (before run, on the integrator's group); an
    input with a thermostat stays as it is; md_ensemble nve keeps the input, npt is not there yet."""
    from infretis.tools.designer import generate as gen

    nve = "fix 1 mobile nve/asphere\ntimestep ${timestep}\nrun ${nsteps}\n"
    out, added = gen.nvt_input(nve)
    assert added and out.index("langevin") < out.index("run ${nsteps}") and "fix infretissimo_nvt mobile langevin" in out
    assert gen.has_thermostat(out) and gen.nvt_input(out) == (out, False)
    own = "fix 1 all nve\nfix 2 all langevin 300 300 100 4\nrun 10\n"
    assert gen.nvt_input(own) == (own, False)
    assert gen.md_ensemble({"settings": {}}) == "nvt" and gen.md_ensemble({"settings": {"md_ensemble": "NVE"}}) == "nve"
    with pytest.raises(ValueError):
        gen.md_ensemble({"settings": {"md_ensemble": "npt"}})
