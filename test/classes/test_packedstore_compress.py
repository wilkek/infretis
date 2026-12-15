"""Compressed chunks of the packed path store (zlib frames, .zdx tables)."""

import os
import shutil
from pathlib import Path as PPath

import pytest

from infretis.classes import packedstore as ps
from infretis.classes.packedstore import PackedStore, frame_lines_of, read_frame_text
from infretis.classes.path import load_path

HERE = PPath(__file__).parent
LOAD_COPY = HERE / "../../examples/turtlemd/double_well/load_copy"
PATH_DIRS = sorted((p for p in LOAD_COPY.iterdir() if p.is_dir()), key=lambda p: int(p.name))


@pytest.fixture(autouse=True)
def always_swap(monkeypatch):
    """The double-well frames are tiny: compress them even when that saves little."""
    monkeypatch.setattr(ps, "COMPRESS_MIN_GAIN", -10.0)


def originals():
    """The frame texts of the example paths, read from their own files."""
    out = {}
    for pdir in PATH_DIRS:
        path = load_path(str(pdir))
        out[int(pdir.name)] = [read_frame_text(f, i, frame_lines_of(f)) for f, i in (pp.config for pp in path.phasepoints)]
    return out


def texts(store, pn):
    return [store.frame_text(f, i) for f, i, _ in store.frames(pn)]


def fill(tmp_path):
    """Every path in a chunk of its own (chunk_size 1): all chunks but the last are sealed."""
    store = PackedStore(tmp_path / "load", chunk_size=1)
    for pdir in PATH_DIRS:
        path = load_path(str(pdir))
        path.path_number = int(pdir.name)
        store.store(path, cycle=0)
    return store


def test_compress_keeps_every_frame_exact(tmp_path):
    store = fill(tmp_path)
    want = originals()
    chunks = store.compressible()
    assert chunks and max(chunks) < store.cur_chunk
    for chunk in chunks:
        assert store.compress_chunk(chunk) != 0
        cfile = store.chunk_file(chunk)
        assert ps.is_compressed(cfile)
        assert not os.path.isfile(store.chunk_idx_file(chunk))
        assert os.path.isfile(ps.zidx_file_of(cfile))
    assert store.compressible() == []
    for pn, frames in want.items():
        assert texts(store, pn) == frames
        # the engines read through read_frame_text
        assert [read_frame_text(f, i, 0) for f, i, _ in store.frames(pn)] == frames


def test_reopen_after_compression_keeps_the_last_commit(tmp_path):
    """The last P line names a chunk that is compressed now: no roll back, new frames go to a new chunk."""
    store = fill(tmp_path)
    for chunk in store.compressible():
        store.compress_chunk(chunk)
    load = tmp_path / "load"
    index = open(load / "index.txt").read()
    store2 = PackedStore(load, chunk_size=10**9)   # a larger chunk_size than when the chunks rolled
    assert open(load / "index.txt").read() == index
    assert set(store2.records) == set(store.records)
    assert not ps.is_compressed(store2.chunk_file(store2.cur_chunk))
    path = load_path(str(PATH_DIRS[0]))
    path.path_number = 50
    store2.store(path, cycle=1)
    assert texts(store2, 50) == originals()[int(PATH_DIRS[0].name)]
    for pn, frames in originals().items():
        assert texts(store2, pn) == frames


def test_compaction_reads_compressed_chunks(tmp_path):
    store = fill(tmp_path)
    keep = int(PATH_DIRS[1].name)
    want = texts(store, keep)
    for chunk in store.compressible():
        store.compress_chunk(chunk)
    store.chunk_size = 10**9
    for pdir in PATH_DIRS:
        if int(pdir.name) != keep:
            store.release("load", int(pdir.name))
    store.compact(below=1.01)   # every chunk qualifies
    assert texts(store, keep) == want
    # the copied frames are plain text in the current chunk
    assert all(not ps.is_compressed(f) for f, _, _ in store.frames(keep))


def test_protected_chunks_wait(tmp_path):
    store = fill(tmp_path)
    pn = int(PATH_DIRS[0].name)
    used = set(store.record(pn).uses)
    assert used & set(store.compressible())
    assert not used & set(store.compressible(protect=[pn]))


@pytest.mark.parametrize("stop", ["before_chunk_swap", "before_idx_removed", "temporary_files"])
def test_interrupted_swap(tmp_path, stop):
    store = fill(tmp_path)
    chunk = store.compressible()[0]
    cfile, idx = store.chunk_file(chunk), store.chunk_idx_file(chunk)
    zdx = ps.zidx_file_of(cfile)
    plain, plain_idx = open(cfile, "rb").read(), open(idx, "rb").read()
    store.compress_chunk(chunk)
    packed, packed_zdx = open(cfile, "rb").read(), open(zdx, "rb").read()
    if stop == "before_chunk_swap":   # the .zdx is in place, the chunk is still the plain one
        open(cfile, "wb").write(plain)
        open(idx, "wb").write(plain_idx)
    elif stop == "before_idx_removed":   # the chunk is swapped, the old .idx still there
        open(idx, "wb").write(plain_idx)
    else:   # the temporary files of a compression that stopped while writing
        open(cfile, "wb").write(plain)
        open(idx, "wb").write(plain_idx)
        os.remove(zdx)
        open(cfile + ".ztmp", "wb").write(packed[:20])
        open(zdx + ".tmp", "wb").write(packed_zdx[:5])
    store2 = PackedStore(tmp_path / "load")
    if stop == "before_idx_removed":
        assert ps.is_compressed(cfile) and not os.path.isfile(idx) and os.path.isfile(zdx)
    else:
        assert not ps.is_compressed(cfile) and os.path.isfile(idx) and not os.path.isfile(zdx)
    assert not [f for f in os.listdir(tmp_path / "load") if f.endswith((".ztmp", ".tmp"))]
    for pn, frames in originals().items():
        assert texts(store2, pn) == frames


def test_failed_compression_changes_nothing(tmp_path, monkeypatch):
    store = fill(tmp_path)
    chunk = store.compressible()[0]
    load = tmp_path / "load"
    before = {f: open(load / f, "rb").read() for f in os.listdir(load)}

    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ps.os, "replace", full_disk)
    with pytest.raises(OSError):
        store.compress_chunk(chunk)
    monkeypatch.undo()
    assert {f: open(load / f, "rb").read() for f in os.listdir(load)} == before


def test_cli_compress(tmp_path, capsys):
    from infretis.tools import packed_store as tool

    fill(tmp_path)
    want = originals()
    assert tool.main(["compress", str(tmp_path / "load")]) == 0
    assert "saved" in capsys.readouterr().out
    assert tool.main(["check", str(tmp_path / "load")]) == 0
    store = PackedStore(tmp_path / "load", readonly=True)
    for pn, frames in want.items():
        assert texts(store, pn) == frames


def test_text_compaction_during_a_run_is_triggered_by_released_text(tmp_path):
    store = PackedStore(tmp_path / "load", chunk_size=10**9)
    for pdir in PATH_DIRS:
        path = load_path(str(pdir))
        path.path_number = int(pdir.name)
        store.store(path, cycle=0)
    store.chunk_size = 1
    path = load_path(str(PATH_DIRS[0]))
    path.path_number = 40
    store.store(path, cycle=1)          # rolls: chunk 0 is sealed
    assert store.text_released == 0 and not store.text_compaction_due(min_bytes=1, fraction=0.0)
    keep = int(PATH_DIRS[0].name)
    want = texts(store, keep)
    for pdir in PATH_DIRS[1:]:
        store.release("load", int(pdir.name))
    store.release("load", 40)
    assert store.text_released > 0
    assert store.text_compaction_due(min_bytes=1, fraction=0.0)
    assert not store.text_compaction_due()            # far below 1 GiB
    store.compact_text(force=True)
    assert store.text_released == 0
    assert texts(store, keep) == want
