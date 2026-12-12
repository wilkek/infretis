"""Compaction of the packed path store (M lines)."""

import os
import shutil
from pathlib import Path as PPath

import pytest

from infretis.classes import packedstore as ps
from infretis.classes.packedstore import PackedStore, apply_remap, get_store
from infretis.classes.path import load_path

HERE = PPath(__file__).parent
LOAD_COPY = HERE / "../../examples/turtlemd/double_well/load_copy"
PATH_DIRS = sorted(
    (p for p in LOAD_COPY.iterdir() if p.is_dir()), key=lambda p: int(p.name)
)


def texts(store, pn):
    """The frame texts of a stored path, read through the store."""
    return [store.frame_text(f, i) for f, i, _ in store.frames(pn)]


def path_texts(store, path):
    """The frame texts a Path object points at."""
    return [store.frame_text(*pp.config) for pp in path.phasepoints]


def snapshot(load_dir):
    """The non-empty files (a rolled back chunk may stay as an empty file)."""
    out = {f: open(load_dir / f, "rb").read() for f in sorted(os.listdir(load_dir))}
    return {f: data for f, data in out.items() if data}


def make_store(tmp_path):
    """Paths 0..7 in chunk 0, then chunk 1 opened; keep 2 and an alias of 5.

    Returns the store, the Path objects of the kept paths, and their texts.
    """
    store = PackedStore(tmp_path / "load", chunk_size=10**9)
    stored = {}
    for pdir in PATH_DIRS:
        path = load_path(str(pdir))
        path.path_number = int(pdir.name)
        stored[path.path_number] = store.store(path, cycle=0)
    store.chunk_size = 1
    path = load_path(str(PATH_DIRS[0]))
    path.path_number = 20
    stored[20] = store.store(path, cycle=1)  # last path of chunk 0; rolls
    assert store.cur_chunk == 1
    store.alias(30, 5)
    keep = {2, 30}
    want = {pn: texts(store, pn) for pn in keep}
    for pn in list(stored):
        if pn not in keep:
            store.release("load", pn)
    assert store.live_paths() == keep
    assert os.path.isfile(store.chunk_file(0))  # pinned by 2 and 30
    return store, {2: stored[2], 30: stored[5]}, want


def test_compact_moves_live_frames_and_deletes_chunk(tmp_path):
    store, objs, want = make_store(tmp_path)
    size0 = os.path.getsize(store.chunk_file(0))
    assert store.compact_due
    remap = store.compact()
    assert not store.compact_due
    assert not os.path.isfile(store.chunk_file(0))
    assert not os.path.isfile(store.chunk_idx_file(0))
    assert os.path.getsize(store.chunk_file(1)) < size0 / 2
    for pn, text in want.items():
        assert texts(store, pn) == text
        assert store.record(pn).uses == [1]
    # the Path objects held in memory follow the frames
    assert apply_remap([objs[2], objs[30], "", None], remap) > 0
    assert path_texts(store, objs[2]) == want[2]
    assert path_texts(store, objs[30]) == want[30]
    # the moves are in the index and survive a reopen
    index = open(tmp_path / "load" / "index.txt").read()
    assert index.count("\nM ") == 2  # path 2 and path 5 (the record of 30)
    store2 = PackedStore(tmp_path / "load")
    assert not store2.notes
    for pn, text in want.items():
        assert texts(store2, pn) == text
        assert store2.load(pn).length == len(text)
    assert set(store2.chunk_refs) == {1}
    assert store2.chunk_refs[1] == {2, 30}
    # nothing more to do; storing goes on after the copied frames
    assert store2.compact() == {}
    path = load_path(str(PATH_DIRS[3]))
    path.path_number = 40
    store2.store(path, cycle=2)
    assert texts(PackedStore(tmp_path / "load"), 40) == path_texts(store2, store2.load(40))


def test_compact_leaves_protected_full_and_too_large_chunks(tmp_path):
    store, _, _ = make_store(tmp_path)
    before = snapshot(tmp_path / "load")
    # a path out at a worker uses chunk 0 (via the alias of its record, too)
    for protect in ([2], [5], [30]):
        assert store.compact(protect=protect) == {}
        assert store.compact_due  # tried again later
    # more to copy than allowed
    assert store.compact(max_copy=10) == {}
    assert store.compact_due
    # half used counts as used enough
    assert store.compact(below=0.01) == {}
    assert store.compact(below=0) == {}
    assert snapshot(tmp_path / "load") == before


@pytest.mark.parametrize(
    "crash",
    ["frames_copied", "blocks_written", "half_the_moves", "before_delete"],
)
def test_crash_during_compaction(tmp_path, crash):
    """A compaction cut off anywhere leaves a consistent store."""
    store, _, want = make_store(tmp_path)
    load_dir = tmp_path / "load"
    pre = snapshot(load_dir)
    store.compact()
    post = snapshot(load_dir)
    index_pre = pre["index.txt"].decode()
    index_post = post["index.txt"].decode()
    m_lines = index_post[len(index_pre):].splitlines(keepends=True)
    assert len(m_lines) == 2 and all(m.startswith("M ") for m in m_lines)
    files = dict(post)
    files["traj_000000.xyz"] = pre["traj_000000.xyz"]
    files["traj_000000.idx"] = pre["traj_000000.idx"]
    if crash == "frames_copied":
        files["index.txt"] = pre["index.txt"]
        files["traj.txt"] = pre["traj.txt"]
    elif crash == "blocks_written":
        files["index.txt"] = pre["index.txt"]
    elif crash == "half_the_moves":
        files["index.txt"] = (index_pre + m_lines[0] + m_lines[1][:7]).encode()
    shutil.rmtree(load_dir)
    load_dir.mkdir()
    for name, data in files.items():
        (load_dir / name).write_bytes(data)
    store2 = PackedStore(load_dir, chunk_size=1)  # the run's chunk size
    for pn, text in want.items():
        assert texts(store2, pn) == text
    if crash in ("frames_copied", "blocks_written"):
        assert snapshot(load_dir) == pre  # rolled back to before
        store2.compact()  # and the next compaction does it
    elif crash == "half_the_moves":
        # one path moved, the other still in chunk 0, which stays
        assert os.path.isfile(store2.chunk_file(0))
        store2.compact()
    else:
        assert any("stale chunk" in n for n in store2.notes)
    assert not os.path.isfile(store2.chunk_file(0))
    for pn, text in want.items():
        assert texts(PackedStore(load_dir), pn) == text


def test_failed_compaction_changes_nothing(tmp_path, monkeypatch):
    store, objs, want = make_store(tmp_path)
    pre = snapshot(tmp_path / "load")
    real_append = ps._append

    def failing(filename, data):
        if filename.endswith("traj.txt"):
            raise OSError("Disk quota exceeded")
        return real_append(filename, data)

    monkeypatch.setattr(ps, "_append", failing)
    with pytest.raises(OSError):
        store.compact()
    monkeypatch.setattr(ps, "_append", real_append)
    assert snapshot(tmp_path / "load") == pre
    for pn, text in want.items():
        assert texts(store, pn) == text
    # the store goes on as before
    path = load_path(str(PATH_DIRS[4]))
    path.path_number = 40
    store.store(path, cycle=2)
    assert PackedStore(tmp_path / "load").has_path(40)
    assert store.compact()  # and compacts the next time


def test_get_store_applies_a_later_chunk_size(tmp_path):
    load = str(tmp_path / "load")
    first = get_store(load)
    assert first.chunk_size == ps.DEFAULT_CHUNK_SIZE == 1 << 28
    assert get_store(load, chunk_size=200) is first
    assert first.chunk_size == 200
    assert get_store(load).chunk_size == 200
    ps._STORES.pop(os.path.abspath(load))
