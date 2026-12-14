"""MD page temperature: frames of a plain dump are found by a seek, never by reading the file from the top."""
import numpy as np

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
