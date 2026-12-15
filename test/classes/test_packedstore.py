"""Tests for the packed path store."""

import os
import shutil
from pathlib import Path as PPath

import numpy as np
import pytest

from infretis.classes.packedstore import (
    PackedStore,
    frame_lines_of,
    read_frame_text,
    scan_frame_offsets,
)
from infretis.classes.path import load_path

HERE = PPath(__file__).parent
LOAD_COPY = HERE / "../../examples/turtlemd/double_well/load_copy"
PATH_DIRS = sorted(
    (p for p in LOAD_COPY.iterdir() if p.is_dir()), key=lambda p: int(p.name)
)


def frames_of(path):
    """Return the frame texts of a path through the engine-side reader."""
    out = []
    for pp in path.phasepoints:
        fname, idx = pp.config
        out.append(read_frame_text(fname, idx, frame_lines_of(fname)))
    return out


def test_scan_offsets_matches_line_skipping():
    pdir = PATH_DIRS[0]
    path = load_path(str(pdir))
    traj = path.phasepoints[0].config[0]
    nlines = frame_lines_of(traj)
    offs = scan_frame_offsets(traj, nlines)
    with open(traj, "rb") as fh:
        data = fh.read()
    nframes = data.count(b"\n") // nlines
    assert len(offs) == nframes + 1
    assert offs[-1] == len(data)
    for i in range(nframes):
        text = data[offs[i] : offs[i + 1]].decode()
        assert text == read_frame_text(traj, i, nlines)
        assert text.count("\n") == nlines


def test_store_and_load_roundtrip(tmp_path):
    store = PackedStore(tmp_path / "load", chunk_size=10**9)
    originals = {}
    for pdir in PATH_DIRS:
        path = load_path(str(pdir))
        path.path_number = int(pdir.name)
        originals[path.path_number] = (path, frames_of(path))
        stored = store.store(path, cycle=7)
        # frames are copied verbatim, in path order
        assert frames_of(stored) == originals[path.path_number][1]
        # the original path object is untouched
        assert "load_copy" in path.phasepoints[0].config[0]
    files = sorted(f for f in os.listdir(tmp_path / "load") if f != "writer.lock")
    assert files == [
        "energy.txt",
        "index.txt",
        "order.txt",
        "traj.txt",
        "traj_000000.idx",
        "traj_000000.xyz",
    ]
    # reopen and compare
    store2 = PackedStore(tmp_path / "load")
    for pn, (path, frames) in originals.items():
        loaded = store2.load(pn)
        assert loaded.length == path.length
        assert frames_of(loaded) == frames
        for a, b in zip(loaded.phasepoints, path.phasepoints):
            assert np.allclose(a.order, b.order)
            assert a.vel_rev == b.vel_rev
            if b.ekin is not None:
                assert np.isclose(a.ekin, b.ekin)
                assert np.isclose(a.vpot, b.vpot)
            else:
                assert a.ekin is None or np.isnan(a.ekin)
    # the chunk is a valid concatenated trajectory
    text = open(tmp_path / "load" / "traj_000000.xyz").read()
    assert text == "".join(f for _, f in [(0, "".join(v[1])) for v in originals.values()])


def test_reference_without_copy_and_release(tmp_path):
    store = PackedStore(tmp_path / "load", chunk_size=1)  # roll every path
    paths = []
    for pdir in PATH_DIRS:
        path = load_path(str(pdir))
        path.path_number = int(pdir.name)
        paths.append(store.store(path, cycle=0))
    nchunks = len(PATH_DIRS)
    assert len(store.chunk_refs) == nchunks
    # a "swapped" path: same frames, new number -> nothing is copied
    swapped = paths[0].copy()
    swapped.path_number = 100
    before = os.path.getsize(store.chunk_file(0))
    out = store.store(swapped, cycle=1)
    assert os.path.getsize(store.chunk_file(0)) == before
    assert out.phasepoints[0].config == paths[0].phasepoints[0].config
    assert store.chunk_refs[0] == {paths[0].path_number, 100}
    # release the original: chunk 0 stays (still referenced by 100)
    store.release("load", paths[0].path_number, [])
    assert os.path.isfile(store.chunk_file(0))
    store.release("load", 100, [])
    assert not os.path.isfile(store.chunk_file(0))
    assert not os.path.isfile(store.chunk_idx_file(0))
    assert store.has_path(100) is False
    with pytest.raises(FileNotFoundError):
        store.load(100)
    # text blocks survive the release
    assert store.order_array(100).shape[0] == paths[0].length
    # state survives a reopen
    store2 = PackedStore(tmp_path / "load")
    assert store2.released == {paths[0].path_number, 100}
    assert 0 not in store2.chunk_refs
    assert store2.load(paths[1].path_number).length == paths[1].length


def test_alias(tmp_path):
    store = PackedStore(tmp_path / "load")
    path = load_path(str(PATH_DIRS[1]))
    path.path_number = 1
    store.store(path, cycle=0)
    store.alias(55, 1)
    assert frames_of(store.load(55)) == frames_of(store.load(1))
    store.release("load", 1, [])
    assert store.has_path(55) and os.path.isfile(store.chunk_file(0))
    store2 = PackedStore(tmp_path / "load")
    assert store2.has_path(55) and not store2.has_path(1)


def _fill(tmp_path, chunk_size=10**9):
    store = PackedStore(tmp_path / "load", chunk_size=chunk_size)
    for pdir in PATH_DIRS:
        path = load_path(str(pdir))
        path.path_number = int(pdir.name)
        store.store(path, cycle=3)
    return store


def _snapshot(load_dir):
    return {f: open(load_dir / f, "rb").read() for f in os.listdir(load_dir)}


@pytest.mark.parametrize(
    "damage",
    [
        "index_partial_line",
        "index_missing_last_commit",
        "data_files_garbage_appended",
        "chunk_garbage_appended",
        "new_chunk_file",
        "everything_after_commit",
        "commit_line_without_data",
    ],
)
def test_crash_recovery(tmp_path, damage):
    """Whatever is on disk after the last commit line must be undone."""
    store = _fill(tmp_path)
    load_dir = tmp_path / "load"
    good = _snapshot(load_dir)
    last_pn = PATH_DIRS[-1].name
    index = open(load_dir / "index.txt").read()
    if damage == "index_partial_line":
        with open(load_dir / "index.txt", "a") as fh:
            fh.write("P 99 1 ACC 3 0 1 0 1 0 1 0 1")  # no newline
    elif damage == "index_missing_last_commit":
        # simulate a crash between writing the data and the commit line:
        # drop the last P line, keep the data it points to
        lines = index.splitlines(keepends=True)
        lines = lines[:-1]
        open(load_dir / "index.txt", "w").write("".join(lines))
        for pdir in PATH_DIRS:
            pass
        good = None  # checked below
    elif damage == "data_files_garbage_appended":
        for name in ("order.txt", "energy.txt", "traj.txt"):
            with open(load_dir / name, "a") as fh:
                fh.write("# Cycle: 9, status: ACC\n 0 1.0 2.0\n")
    elif damage == "chunk_garbage_appended":
        with open(load_dir / "traj_000000.xyz", "a") as fh:
            fh.write("2\n# half a frame\nH 0 0 0")
        with open(load_dir / "traj_000000.idx", "a") as fh:
            fh.write("12345 10\n")
    elif damage == "new_chunk_file":
        open(load_dir / "traj_000001.xyz", "w").write("garbage")
        open(load_dir / "traj_000001.idx", "w").write("0 7\n")
    elif damage == "everything_after_commit":
        with open(load_dir / "index.txt", "a") as fh:
            fh.write("R 1")  # partial line
        with open(load_dir / "traj_000000.xyz", "a") as fh:
            fh.write("garbage\n")
        with open(load_dir / "order.txt", "a") as fh:
            fh.write("garbage\n")
    elif damage == "commit_line_without_data":
        # a complete commit line whose data never made it to disk
        rec = index.splitlines()[-1].split()
        rec[1] = "99"
        rec[6] = str(int(rec[6]) + 5000)  # order_end beyond the file
        with open(load_dir / "index.txt", "a") as fh:
            fh.write(" ".join(rec) + "\nR 1\n")
    store2 = PackedStore(load_dir)
    if good is not None:
        assert _snapshot(load_dir) == good
        for pdir in PATH_DIRS:
            assert frames_of(store2.load(int(pdir.name))) == frames_of(
                load_path(str(pdir))
            )
    else:
        assert not store2.has_path(int(last_pn))
        for pdir in PATH_DIRS[:-1]:
            assert frames_of(store2.load(int(pdir.name))) == frames_of(
                load_path(str(pdir))
            )
        # the lost path can be stored again, and lands where it was
        path = load_path(str(PATH_DIRS[-1]))
        path.path_number = int(last_pn)
        store2.store(path, cycle=3)
        assert frames_of(store2.load(int(last_pn))) == frames_of(path)
        assert open(load_dir / "index.txt").read() == index


def test_readonly_does_not_touch_files(tmp_path):
    _fill(tmp_path)
    load_dir = tmp_path / "load"
    with open(load_dir / "index.txt", "a") as fh:
        fh.write("P 99 1 ACC")
    before = _snapshot(load_dir)
    store = PackedStore(load_dir, readonly=True)
    assert _snapshot(load_dir) == before
    assert store.has_path(int(PATH_DIRS[0].name))
    with pytest.raises(PermissionError):
        store.release("load", int(PATH_DIRS[0].name), [])


def test_import_dir(tmp_path):
    store = PackedStore(tmp_path / "load")
    for pdir in PATH_DIRS:
        store.import_dir(str(pdir))
    for pdir in PATH_DIRS:
        assert frames_of(store.load(int(pdir.name))) == frames_of(
            load_path(str(pdir))
        )


def test_get_store_sees_changes_of_another_instance(tmp_path):
    from infretis.classes.packedstore import get_store

    _fill(tmp_path)
    load = tmp_path / "load"
    shared = get_store(str(load))
    other = PackedStore(load)
    other.alias(500, int(PATH_DIRS[0].name))
    assert not shared.has_path(500)
    assert get_store(str(load)).has_path(500)
    # its own appends do not trigger a re-read
    size = shared._index_size
    shared.alias(501, int(PATH_DIRS[1].name))
    assert shared._index_size > size and get_store(str(load)) is shared


def test_forget_after_a_lost_save(tmp_path):
    """A job stored path n and an alias, released an active path, then died before saving traj_num = n:
    the restart forgets n (and the alias) and takes the release back; n can be stored again."""
    store = PackedStore(tmp_path / "load")
    paths = []
    for k, pdir in enumerate(PATH_DIRS[:3]):
        path = load_path(str(pdir))
        path.path_number = k
        store.store(path, cycle=k)
        paths.append(path)
    # the lost move: path 3 stored, alias 4 of it, active path 1 released
    late = load_path(str(PATH_DIRS[0]))
    late.path_number = 3
    store.store(late, cycle=3)
    store.alias(4, 3)
    store.release("load", 1, [])
    # restart with the saved state: traj_num 3, active 0, 1, 2
    again = PackedStore(tmp_path / "load")
    notes = again.forget_after(3, [0, 1, 2])
    assert len(notes) == 3 and not again.has_path(3) and not again.has_path(4) and again.has_path(1)
    assert frames_of(again.load(1)) == frames_of(load_path(str(PATH_DIRS[1])))
    redo = load_path(str(PATH_DIRS[2]))
    redo.path_number = 3
    again.store(redo, cycle=3)
    # the index replays to the same state
    third = PackedStore(tmp_path / "load")
    assert third.has_path(1) and third.has_path(3) and not third.has_path(4)
    assert frames_of(third.load(3)) == frames_of(load_path(str(PATH_DIRS[2])))
    assert third.forget_after(4, [0, 1, 2, 3]) == []
