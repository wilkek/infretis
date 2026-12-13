"""A full disk: discard the run's unused data, retry once, then wait before the next try (diskspace.py)."""

import errno

import pytest

from infretis.classes.diskspace import DiskFullError, SpaceGuard, is_disk_full
from infretis.classes.packedstore import PackedStore


def full():
    return OSError(errno.EDQUOT, "Disk quota exceeded")


def guard(**kw):
    log = []
    g = SpaceGuard(lambda: log.append("free") or "freed", sleep=lambda s: log.append(f"sleep {s:.0f}"),
                   clock=lambda: 0.0, **kw)
    return g, log


def test_is_disk_full():
    assert is_disk_full(full()) and is_disk_full(OSError(errno.ENOSPC, "No space left on device"))
    assert is_disk_full("LAMMPS (library) failed for x at phase point 3: ERROR on proc 0: Error writing dump 1: Cannot allocate memory")
    assert is_disk_full("[Errno 12] Cannot allocate memory: '/vast/run/worker3/x.lammpstrj'")
    assert not is_disk_full(OSError(errno.ENOENT, "No such file")) and not is_disk_full("entered another state")
    assert not is_disk_full(MemoryError("Cannot allocate memory"))


def test_discard_then_one_retry():
    g, log = guard()
    tries = []

    def write():
        tries.append(1)
        if len(tries) == 1:
            raise full()
        return "ok"

    assert g.run(write, "x") == "ok" and log == ["free"] and len(tries) == 2


def test_still_full_waits_before_the_next_try_and_gives_up():
    g, log = guard(wait=600, max_wait=1200, max_total=3000)
    tries = []

    def write():
        tries.append(1)
        if len(tries) <= 3:
            raise full()
        return "ok"

    assert g.run(write, "x") == "ok"
    # discard + immediate retry, then waits (600, 1200) each followed by a discard and a try
    assert log == ["free", "sleep 600", "free", "sleep 1200", "free"]
    g, log = guard(wait=600, max_wait=1200, max_total=2000)

    def never():
        raise full()

    with pytest.raises(DiskFullError, match="still full"):
        g.run(never, "x")
    assert log == ["free", "sleep 600", "free", "sleep 1200", "free"]


def test_other_errors_pass_through():
    g, log = guard()

    def broken():
        raise OSError(errno.EACCES, "Permission denied")

    with pytest.raises(OSError):
        g.run(broken, "x")
    assert log == []


def test_worker_failures():
    g, log = guard(wait=600)
    g.worker_failed("Error writing dump 1")          # first: discard, the next move is the retry
    assert log == ["free"]
    g.worker_failed("Error writing dump 1")          # stays full: wait first
    assert log == ["free", "sleep 600", "free"]
    g.ok()                                          # a move went through
    g.worker_failed("Error writing dump 1")
    assert log == ["free", "sleep 600", "free", "free"]


def test_packed_store_undoes_a_failed_write(tmp_path, monkeypatch):
    from infretis.classes.path import Path
    from infretis.classes.system import System

    src = tmp_path / "w.lammpstrj"
    frame = "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 1\n0 1\n0 1\nITEM: ATOMS id type x y z\n1 1 0 0 0\n"
    src.write_text(frame * 4)

    def path(pn):
        p = Path(maxlen=10)
        for i in range(4):
            s = System()
            s.order = [float(i)]
            s.config = (str(src), i)
            s.vel_rev = False
            p.append(s)
        p.path_number = pn
        return p

    store = PackedStore(tmp_path / "load")
    store.store(path(1), cycle=0)
    size = (tmp_path / "load" / f"traj_{store.cur_chunk:06d}.lammpstrj").stat().st_size
    real = store._copy_frames

    def half(p):                       # writes the frames, then the disk is full
        real(p)
        raise full()

    monkeypatch.setattr(store, "_copy_frames", half)
    with pytest.raises(OSError):
        store.store(path(2), cycle=1)
    assert (tmp_path / "load" / f"traj_{store.cur_chunk:06d}.lammpstrj").stat().st_size == size
    monkeypatch.setattr(store, "_copy_frames", real)
    store.store(path(2), cycle=1)      # the retry works (no "Chunk has size ..." error)
    assert store.load(2).length == 4 and store.load(1).length == 4
