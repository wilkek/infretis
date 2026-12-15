"""Tests for the opaque (whole segment file) mode of the packed store."""

import os

import numpy as np
import pytest

ase = pytest.importorskip("ase")
from ase import Atoms  # noqa: E402
from ase.io.trajectory import Trajectory  # noqa: E402

from infretis.classes.packedstore import PackedStore  # noqa: E402
from infretis.classes.path import Path, load_path  # noqa: E402
from infretis.classes.system import System  # noqa: E402


def make_segment(fname, nframes, seed):
    """Write a small ASE trajectory and return its positions per frame."""
    rng = np.random.default_rng(seed)
    pos = []
    with Trajectory(fname, "w") as traj:
        for _ in range(nframes):
            atoms = Atoms("H2", positions=rng.random((2, 3)), cell=[5, 5, 5])
            atoms.set_velocities(rng.random((2, 3)))
            traj.write(atoms)
            pos.append(atoms.positions.copy())
    return pos


def make_path(files, pn):
    """A path: backward segment reversed, then the forward segment."""
    path = Path()
    (back, nb), (forw, nf) = files
    for i in reversed(range(nb)):
        pp = System()
        pp.config = (back, i)
        pp.vel_rev = True
        pp.order = [float(i)]
        path.phasepoints.append(pp)
    for i in range(1, nf):
        pp = System()
        pp.config = (forw, i)
        pp.order = [float(nb + i)]
        path.phasepoints.append(pp)
    path.path_number = pn
    return path


def positions_of(path):
    """Positions of every frame, as nested lists so == compares values."""
    out = []
    for pp in path.phasepoints:
        with Trajectory(pp.config[0]) as traj:
            out.append(traj[pp.config[1]].positions.round(12).tolist())
    return out


def test_opaque_store_release_recover_unpack(tmp_path):
    work = tmp_path / "worker0"
    work.mkdir()
    load = tmp_path / "load"
    store = PackedStore(load)
    store.keep_traj_fnames = [".log"]
    back, forw = str(work / "000_1_trajB.traj"), str(work / "000_2_trajF.traj")
    make_segment(back, 4, 1)
    make_segment(forw, 5, 2)
    open(work / "000_1_trajB.log", "w").write("side file\n")
    path = make_path([(back, 4), (forw, 5)], pn=0)
    expected = positions_of(path)
    stored = store.store(path, cycle=1)
    assert store.opaque and store.ext == ".traj"
    # segment files were moved, renamed and the side file came along
    assert sorted(f for f in os.listdir(load) if f != "writer.lock") == [
        "energy.txt", "index.txt", "order.txt", "traj.txt",
        "traj_000000.log", "traj_000000.traj", "traj_000001.traj",
    ]
    assert not os.path.exists(back) and not os.path.exists(forw)
    assert positions_of(stored) == expected
    assert [p.config[1] for p in stored.phasepoints] == [3, 2, 1, 0, 1, 2, 3, 4]
    # reopen, load, swap-like reference, release and garbage collection
    store2 = PackedStore(load)
    store2.keep_traj_fnames = [".log"]
    loaded = store2.load(0)
    assert positions_of(loaded) == expected
    assert [p.vel_rev for p in loaded.phasepoints] == [True] * 4 + [False] * 4
    swapped = loaded.copy()
    swapped.path_number = 7
    store2.store(swapped, cycle=2)
    assert store2.chunk_refs[0] == {0, 7}
    store2.release("load", 0, [])
    assert os.path.isfile(load / "traj_000000.traj")
    # a new path using only the forward file of the old one plus a new file
    new = str(work / "000_3_trajF.traj")
    new_pos = make_segment(new, 3, 3)
    p2 = make_path([(store2.chunk_file(1), 2), (new, 3)], pn=8)
    p2_pos = positions_of(p2)
    store2.store(p2, cycle=3)
    assert store2.is_chunk_file(str(load / "traj_000002.traj")) == 2
    store2.release("load", 7, [])
    assert not os.path.exists(load / "traj_000000.traj")
    assert not os.path.exists(load / "traj_000000.log")
    assert os.path.isfile(load / "traj_000001.traj")  # still used by 8
    # crash simulation: a file moved but not committed, partial index line
    make_segment(str(load / "traj_000003.traj"), 2, 4)
    open(load / "index.txt", "a").write("P 9 1")
    store3 = PackedStore(load)
    assert not os.path.exists(load / "traj_000003.traj")
    assert store3.cur_chunk == 3
    assert positions_of(store3.load(8)) == p2_pos
    # unpack a step range: only the needed segment file is copied
    out = tmp_path / "classic"
    store3.unpack(8, str(out), start=2, stop=2)
    assert os.listdir(out / "8" / "accepted") == ["traj_000002.traj"]
    sub = load_path(str(out / "8"))
    assert sub.length == 1
    assert np.allclose(positions_of(sub)[0], new_pos[1])
    store3.unpack(8, str(out / "all"))
    assert sorted(os.listdir(out / "all" / "8" / "accepted")) == [
        "traj_000001.traj", "traj_000002.traj",
    ]
    assert positions_of(load_path(str(out / "all" / "8"))) == p2_pos


def test_import_dir_copies_opaque_files(tmp_path):
    src = tmp_path / "classic" / "5"
    acc = src / "accepted"
    acc.mkdir(parents=True)
    pos = make_segment(str(acc / "seg.traj"), 3, 5)
    with open(src / "traj.txt", "w") as fh:
        fh.write("# Cycle: 4, status: ACC\n#  Step Filename index vel\n")
        for i in range(3):
            fh.write(f"{i} seg.traj {i} 1\n")
    with open(src / "order.txt", "w") as fh:
        fh.write("# Cycle: 4, status: ACC, move: ld\n# Time Orderp\n")
        for i in range(3):
            fh.write(f"{i} {i * 0.5}\n")
    store = PackedStore(tmp_path / "load")
    store.import_dir(str(src))
    assert os.path.isfile(acc / "seg.traj")  # source untouched
    loaded = store.load(5)
    assert loaded.length == 3 and store.record(5).cycle == 4
    assert all(np.allclose(a, b) for a, b in zip(positions_of(loaded), pos))
