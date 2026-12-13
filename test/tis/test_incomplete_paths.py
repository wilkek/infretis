"""Incomplete paths (an MD that failed or stopped between the states) are
never accepted, and a restart discards them; a (re)start releases the stored
paths the run no longer uses."""

import os
from pathlib import Path as PPath

import pytest

from infretis.classes.packedstore import PackedStore, get_store
from infretis.classes.path import Path as InfPath
from infretis.classes.path import load_path
from infretis.classes.system import System
from infretis.core.tis import extender, path_end_problem
from infretis.setup import release_unused_paths, repair_active_paths

HERE = PPath(__file__).parent
LOAD_COPY = HERE / "../../examples/turtlemd/double_well/load_copy"
INTF = [-0.99, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, 1.0]


def ensembles(intf=INTF):
    ens = {0: {"interfaces": (float("-inf"), intf[0], intf[0]), "start_cond": "R", "ens_name": "000"},
           1: {"interfaces": (intf[0], intf[0], intf[-1]), "start_cond": "L", "ens_name": "001"}}
    for i in range(len(intf) - 2):
        ens[i + 2] = {"interfaces": (intf[0], intf[i + 1], intf[-1]), "start_cond": "L", "ens_name": f"{i + 2:03d}"}
    return ens


def point(op):
    s = System()
    s.order = [op]
    s.config = ("none", 0)
    s.vel_rev = False
    return s


def make_path(ops, maxlen=1000):
    p = InfPath(maxlen=maxlen)
    for op in ops:
        p.append(point(op))
    return p


def test_path_end_problem():
    ens = ensembles()[3]   # [1+]: (-0.99, -0.8, 1.0)
    assert path_end_problem(make_path([-1.0, -0.5, -1.0]), ens) is None
    assert path_end_problem(make_path([-1.0, 0.2, 1.1]), ens) is None
    assert "incomplete" in path_end_problem(make_path([-1.0, -0.5, 0.2]), ens)
    assert "starts" in path_end_problem(make_path([-0.5, -0.4, -1.0]), ens)


class FailingForward:
    """Backward MD reaches A, forward MD stops halfway (e.g. out of memory)."""

    def propagate(self, path, ens_set, system, reverse=False):
        if reverse:
            path.append(point(system.order[0]))
            path.append(point(-1.2))
            return True, "Crossed left interface!"
        path.append(point(system.order[0]))
        path.append(point(0.1))
        return False, "LAMMPS (library) failed"


def test_extender_rejects_a_failed_forward_md():
    ens = {"interfaces": (-0.99, -0.8, 1.0), "tis_set": {"maxlength": 1000}, "start_cond": "L"}
    seg = make_path([-0.7, -0.6, -0.5])
    ok, trial, status = extender(seg, FailingForward(), ens, start_cond="L")
    assert not ok and status == "ERR"


def _store(tmp_path):
    load = tmp_path / "load"
    store = PackedStore(load)
    for pdir in sorted(p for p in LOAD_COPY.iterdir() if p.is_dir()):
        path = load_path(str(pdir))
        path.path_number = int(pdir.name)
        store.store(path, cycle=0)
    return str(load), store


def _config(load, active, traj_num=20):
    return {"simulation": {"load_dir": load, "interfaces": INTF},
            "output": {"storage": "packed", "delete_old": True, "keep_maxop_trajs": True},
            "current": {"active": list(active), "traj_num": traj_num, "frac": {}}}


def test_restart_discards_an_incomplete_active_path(tmp_path):
    load, store = _store(tmp_path)
    # path 9: path 5 cut off in the middle, as path 1609 of a real run
    cut = store.load(5)
    cut.phasepoints = [pp for pp in cut.phasepoints[:3]]
    cut.path_number = 9
    store.store(cut, cycle=1)
    active = [0, 1, 2, 3, 9, 5, 6, 7]
    config = _config(load, active)
    ens = ensembles()
    paths = [get_store(load).load(pn) for pn in active]
    for pn, p in zip(active, paths):
        p.path_number = pn
    assert path_end_problem(paths[4], ens[4])
    paths = repair_active_paths(config, paths, ens)
    new = config["current"]["active"][4]
    assert new == 20 and config["current"]["traj_num"] == 21
    assert all(path_end_problem(p, ens[i]) is None for i, p in enumerate(paths))
    st = get_store(load)
    assert st.has_path(20) and not st.has_path(9)


def test_restart_without_a_substitute_stops_with_a_clear_message(tmp_path):
    load, store = _store(tmp_path)
    top = store.load(7)
    top.phasepoints = top.phasepoints[:3]
    top.path_number = 9
    store.store(top, cycle=1)
    active = [0, 1, 2, 3, 4, 5, 6, 9]
    config = _config(load, active)
    paths = [get_store(load).load(pn) for pn in active]
    for pn, p in zip(active, paths):
        p.path_number = pn
    ens = ensembles([-0.99, -0.8, -0.7, -0.6, -0.5, -0.4, 0.0, 1.0])   # only path 7 crosses 0.0
    with pytest.raises(RuntimeError, match="no other active path"):
        repair_active_paths(config, paths, ens)


def test_start_releases_unused_stored_paths(tmp_path):
    load, store = _store(tmp_path)
    store.alias(30, 3)                 # infinit: the next round continues with an alias
    active = [0, 1, 2, 30, 4, 5, 6, 7]
    config = _config(load, active)
    n = release_unused_paths(config)
    st = get_store(load)
    live = st.live_paths()
    assert set(active) <= live and 3 not in live and n == 1
    # keep_maxop_trajs keeps the highest-lambda path even when it is not active
    store = get_store(load)
    config = _config(load, [0, 1, 2, 30, 4, 5, 6])
    best = max(live, key=lambda pn: store.order_array(pn)[:, 1].max())
    release_unused_paths(config)
    if best not in config["current"]["active"]:
        assert get_store(load).has_path(best)


def test_restart_rebuilds_minus_from_stored_frames(tmp_path):
    """b7n13b9 mono7_to_free: [0^-] and [0^+] both broken (a failed zero swap). [0^+] gets a copy of the
    nearest valid path, [0^-] a 3-frame path [p1 rev, p0 rev, p1] of stored frames (no other [0^-] source)."""
    load, store = _store(tmp_path)
    minus = store.load(0)
    minus.phasepoints = minus.phasepoints[:1] + [pp for pp in minus.phasepoints if pp.order[0] < INTF[0]][:1]
    minus.path_number = 9
    store.store(minus, cycle=1)
    plus = store.load(1)
    plus.phasepoints = [pp for pp in plus.phasepoints[:3]]
    plus.path_number = 10
    store.store(plus, cycle=1)
    active = [9, 10, 2, 3, 4, 5, 6, 7]
    config = _config(load, active)
    ens = ensembles()
    paths = [get_store(load).load(pn) for pn in active]
    for pn, p in zip(active, paths):
        p.path_number = pn
    assert path_end_problem(paths[0], ens[0]) and path_end_problem(paths[1], ens[1])
    paths = repair_active_paths(config, paths, ens)
    assert all(path_end_problem(p, ens[i]) is None for i, p in enumerate(paths))
    cur = config["current"]["active"]
    assert cur[1] == 20 and cur[0] == 21 and config["current"]["traj_num"] == 22
    st = get_store(load)
    new = st.load(21)
    src = st.load(2)          # [0^+] was repaired with a copy of ensemble 002's path: the nearest valid source
    assert [pp.order[0] for pp in new.phasepoints] == pytest.approx(
        [src.phasepoints[1].order[0], src.phasepoints[0].order[0], src.phasepoints[1].order[0]])
    assert [pp.config for pp in new.phasepoints] == [src.phasepoints[i].config for i in (1, 0, 1)]
    flips = [bool(pp.vel_rev) for pp in new.phasepoints]
    base = [bool(src.phasepoints[i].vel_rev) for i in (1, 0, 1)]
    assert flips == [not base[0], not base[1], base[2]]
    assert not st.has_path(9) and not st.has_path(10)
