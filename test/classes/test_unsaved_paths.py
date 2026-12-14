"""A full disk in the middle of a step (2026-12-14, b7n13b9): the clean-up released the path the saved restart.toml
still named, and every restart stopped without a word. The clean-up keeps those paths now, and a restart that finds
an active path gone takes the path the unsaved step had accepted in its place."""
from types import SimpleNamespace

from infretis.classes.packedstore import PackedStore
from infretis.classes.path import Path
from infretis.classes.repex import REPEX_state
from infretis.classes.system import System
from infretis.setup import adopt_unsaved_paths


def _path(pn, orders, src):
    p = Path(maxlen=50)
    for i, o in enumerate(orders):
        s = System()
        s.order = [float(o)]
        s.config = (str(src), i)
        s.vel_rev = False
        p.append(s)
    p.path_number = pn
    return p


def test_full_disk_clean_up_keeps_what_restart_toml_names():
    released = []
    st = SimpleNamespace(
        config={"output": {"delete_old": True, "keep_maxop_trajs": False}, "simulation": {"load_dir": "load"},
                "current": {"active": [1, 2], "locked": [[[1], ["2"]]]}},
        pn_olds={"2": {"adress": None, "max_op": [0.0]}, "7": {"adress": None, "max_op": [0.0]}},
        live_paths=lambda: [1, 3],            # in memory 2 is already replaced by 3 (the unsaved step)
        locked_paths=lambda: [],
        pstore=SimpleNamespace(is_link=lambda d, pn: False, release=lambda d, pn, a: released.append(pn)),
        storage="packed", maxop=1.0, _named_in=REPEX_state._named_in, _saved_named=None)
    st.pstore._gc = lambda: None
    st.pstore.chunk_refs = {}
    note = REPEX_state.free_run_space(st)
    assert released == ["7"] and "2" in st.pn_olds and "(7)" in note
    # once restart.toml is written without path 2, it may go
    st._saved_named = {"1", "3"}
    REPEX_state.free_run_space(st)
    assert released == ["7", "2"]


def test_restart_takes_the_path_the_unsaved_step_accepted(tmp_path, monkeypatch):
    src = tmp_path / "w.lammpstrj"
    frame = "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 1\n0 1\n0 1\nITEM: ATOMS id type x y z\n1 1 0 0 0\n"
    src.write_text(frame * 4)
    monkeypatch.chdir(tmp_path)
    store = PackedStore(str(tmp_path / "load"))
    intf = [0.0, 1.0, 2.0, 5.0]
    store.store(_path(1, [0.1, -0.5, -1.0, 0.2], src), cycle=0)        # [0^-]
    store.store(_path(2, [-0.5, 1.5, -0.5], src), cycle=0)             # [0^+]
    store.store(_path(3, [-0.5, 2.5, -0.5], src), cycle=0)             # [1^+]
    store.store(_path(9, [-0.5, 1.2, -0.4], src), cycle=1)             # the unsaved step's new [0^+] path
    store.store(_path(10, [-0.5, 0.5, -0.4], src), cycle=1)            # unsaved, but valid in no lost slot
    # [0^+] path 8 was released by the full disk; restart.toml still names it
    cfg = {"simulation": {"load_dir": "load", "interfaces": intf}, "output": {"store": "packed"},
           "current": {"active": [1, 8, 3], "traj_num": 9, "locked": [[[1], ["8"]], [[2], ["3"]]]}}
    monkeypatch.setattr("infretis.classes.packedstore.storage_mode", lambda c: "packed")
    notes = adopt_unsaved_paths(cfg)
    assert cfg["current"]["active"] == [1, 9, 3] and cfg["current"]["traj_num"] == 10
    assert cfg["current"]["locked"] == [[[2], ["3"]]] and "path 9" in notes[0]
    # nothing lost: nothing changes
    assert adopt_unsaved_paths(cfg) == []
