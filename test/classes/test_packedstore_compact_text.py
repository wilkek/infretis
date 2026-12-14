"""Text compaction of the packed path store: energy.txt / traj.txt without the blocks of paths whose frames are
gone; order.txt stays whole, the reversal flags of every frame stay readable."""

import json
import os

import pytest

from infretis.classes import packedstore as ps
from infretis.classes.packedstore import PackedStore
from test.classes.test_packedstore_compact import make_store, texts


def released_and_gone(tmp_path):
    """make_store, compacted (chunk 0 deleted): paths 0..20 except 2 have no frames on disk any more."""
    store, _objs, want = make_store(tmp_path)
    store.compact()
    assert not os.path.isfile(store.chunk_file(0))
    gone = [pn for pn in store.records if not store._holders(pn)]   # 5 stays: its alias 30 is live
    assert gone
    before = {pn: (store.order_block(pn), store.energy_block(pn), store.frames(pn)) for pn in store.records}
    return store, want, gone, before


def test_compact_text_keeps_order_and_live_paths(tmp_path):
    store, want, gone, before = released_and_gone(tmp_path)
    load = tmp_path / "load"
    order0 = (load / "order.txt").read_bytes()
    sizes0 = {f: os.path.getsize(load / f) for f in ("energy.txt", "traj.txt")}
    notes = store.compact_text(force=True)
    assert notes and "text compaction" in notes[0]
    assert (load / "order.txt").read_bytes() == order0                   # order.txt untouched
    assert all(os.path.getsize(load / f) < sizes0[f] for f in sizes0)   # both smaller
    assert not (load / ps.TEXT_JOURNAL).exists() and not list(load.glob("*.new"))
    for s in (store, PackedStore(load)):                                 # in memory and after a reopen
        for pn in want:                                                  # live: everything as before
            assert texts(s, pn) == want[pn]
            assert s.energy_block(pn) == before[s.aliases.get(pn, pn)][1]
            assert s.frames(pn) == before[s.aliases.get(pn, pn)][2]
        for pn in gone:                                                  # frames gone: order + reversal flags
            assert s.order_block(pn) == before[pn][0]
            assert s.energy_block(pn) == ""
            assert [r for _f, _i, r in s.frames(pn)] == [r for _f, _i, r in before[pn][2]]
            assert all(f.endswith(ps.RELEASED_FRAMES) for f, _i, _r in s.frames(pn))
        assert s.load(2).length == len(want[2])
    # a second run has nothing left to gain
    assert store.compact_text() == []


def test_compact_text_rolls_forward_after_a_crash(tmp_path):
    store, want, gone, before = released_and_gone(tmp_path)
    load = tmp_path / "load"
    real_finish = PackedStore._finish_text_compaction
    calls = []

    def crash(self):   # the journal and the new files are written, then the job dies before the swap
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real_finish(self)

    PackedStore._finish_text_compaction = crash
    try:
        with pytest.raises(KeyboardInterrupt):
            store.compact_text(force=True)
    finally:
        PackedStore._finish_text_compaction = real_finish
    assert (load / ps.TEXT_JOURNAL).exists() and (load / "traj.txt.new").exists()
    reopened = PackedStore(load)                                           # the next writable open completes it
    assert "Completed an interrupted text compaction" in reopened.notes
    assert not (load / ps.TEXT_JOURNAL).exists()
    for pn in want:
        assert texts(reopened, pn) == want[pn]
    for pn in gone:
        assert reopened.order_block(pn) == before[pn][0] and reopened.energy_block(pn) == ""


def test_a_path_without_frames_is_not_taken_back(tmp_path):
    store, _want, gone, _before = released_and_gone(tmp_path)
    store.compact_text(force=True)
    with pytest.raises(ValueError, match="frames are gone"):
        store.forget_after(10**6, active=[gone[0]])


def test_refresh_sees_a_replaced_index(tmp_path):
    store, _want, gone, _before = released_and_gone(tmp_path)
    reader = PackedStore(tmp_path / "load", readonly=True)
    store.compact_text(force=True)
    reader.refresh()
    assert reader.energy_block(gone[0]) == ""


def test_cli_compact_text(tmp_path, capsys):
    from infretis.tools import packed_store as tool

    store, _want, _gone, _before = released_and_gone(tmp_path)
    del store
    assert tool.main(["compact-text", str(tmp_path / "load"), "--dry"]) == 0
    assert "to free" in capsys.readouterr().out
    assert tool.main(["compact-text", str(tmp_path / "load")]) == 0
    assert "text compaction" in capsys.readouterr().out
