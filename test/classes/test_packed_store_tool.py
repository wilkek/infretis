"""Tests for the infretis-store command line tool."""

import os
import shutil
from pathlib import Path as PPath

from infretis.classes.packedstore import PackedStore, frame_lines_of, read_frame_text
from infretis.classes.path import load_path
from infretis.tools.packed_store import main

HERE = PPath(__file__).parent
LOAD_COPY = HERE / "../../examples/turtlemd/double_well/load_copy"


def frames_of(path):
    return [
        read_frame_text(pp.config[0], pp.config[1], frame_lines_of(pp.config[0]))
        for pp in path.phasepoints
    ]


def test_pack_unpack_roundtrip(tmp_path, capsys):
    load = tmp_path / "load"
    shutil.copytree(LOAD_COPY, load)
    dirs = sorted(p for p in os.listdir(load) if p.isdigit())
    originals = {int(d): frames_of(load_path(str(load / d))) for d in dirs}
    # a symlinked directory (as infinit makes them) becomes an alias
    os.symlink(dirs[0], load / "99")
    # a directory without trajectory files is kept as text only
    shutil.rmtree(load / dirs[-1] / "accepted")
    assert main(["pack", str(load), "--remove"]) == 0
    assert sorted(os.listdir(load)) == [
        "energy.txt", "index.txt", "order.txt", "traj.txt",
        "traj_000000.idx", "traj_000000.xyz",
    ]
    store = PackedStore(load, readonly=True)
    for pn, frames in originals.items():
        if pn == int(dirs[-1]):
            assert not store.has_path(pn)
            assert store.order_array(pn).shape[0] == len(frames)
            continue
        assert frames_of(store.load(pn)) == frames
    assert frames_of(store.load(99)) == originals[int(dirs[0])]
    assert main(["check", str(load)]) == 0
    assert "0 problems" in capsys.readouterr().out
    # unpack to a classic directory and compare
    out = tmp_path / "classic"
    assert main(["unpack", str(load), dirs[1], "--out", str(out)]) == 0
    unpacked = load_path(str(out / dirs[1]))
    assert frames_of(unpacked) == originals[int(dirs[1])]
    assert [p.vel_rev for p in unpacked.phasepoints] == [
        p.vel_rev for p in store.load(int(dirs[1])).phasepoints
    ]
    assert main(["ls", str(load), "--all"]) == 0
    # unpack only a step range
    pn = int(dirs[1])
    full = store.load(pn)
    start, stop = 2, full.length - 2
    part = tmp_path / "part"
    assert main(["unpack", str(load), dirs[1], "--out", str(part), "--start", str(start), "--stop", str(stop)]) == 0
    sub = load_path(str(part / dirs[1]))
    assert sub.length == stop - start + 1
    assert frames_of(sub) == originals[pn][start : stop + 1]
    for a, b in zip(sub.phasepoints, full.phasepoints[start : stop + 1]):
        assert a.order[0] == b.order[0] and a.vel_rev == b.vel_rev
    steps = [int(l.split()[0]) for l in open(part / dirs[1] / "traj.txt") if not l.startswith("#")]
    assert steps == list(range(start, stop + 1))
    assert "steps: 2-" in open(part / dirs[1] / "traj.txt").readline()
    # out-of-range stop is clipped, empty range is refused
    assert main(["unpack", str(load), dirs[1], "--out", str(tmp_path / "clip"), "--start", str(full.length - 1), "--stop", "999"]) == 0
    assert load_path(str(tmp_path / "clip" / dirs[1])).length == 1
    assert main(["unpack", str(load), dirs[1], "--out", str(tmp_path / "empty"), "--start", "5", "--stop", "3"]) == 0
    assert not (tmp_path / "empty").exists()
