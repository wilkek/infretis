"""The writer lock of the packed store: one writer at a time, tools give way to runs."""

import json
import os
import socket
import subprocess
import sys
import threading
import time

import pytest

from infretis.classes import packedstore as ps
from infretis.classes import storelock
from infretis.classes.packedstore import PackedStore

from test_packedstore_compress import fill, originals, texts  # noqa: F401  (always_swap is autouse there only)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(storelock, "POLL", 0.05)
    monkeypatch.setattr(storelock, "LIVE_GRACE", 0.2)
    monkeypatch.setattr(storelock, "WAIT_FOR_YIELD", 5.0)
    monkeypatch.setattr(storelock, "_slurm_alive", lambda job: None)   # no SLURM in the tests
    monkeypatch.setattr(ps, "COMPRESS_MIN_GAIN", -10.0)
    yield
    storelock._release_all()


def plant(load, **rec):
    """A lock of another writer."""
    os.makedirs(load, exist_ok=True)
    base = {"host": socket.gethostname(), "pid": 1, "job": "", "tool": "infretis run", "yields": False, "since": "then"}
    base.update(rec)
    with open(os.path.join(load, storelock.LOCK_FILE), "w") as fh:
        fh.write(json.dumps(base) + "\n")
    return base


@pytest.fixture
def sleeper():
    """A live process on this host that is not us."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield p.pid
    p.kill()
    p.wait()


def test_writable_open_takes_the_lock_and_is_reentrant(tmp_path):
    load = str(tmp_path / "load")
    PackedStore(load)
    rec = storelock.read_lock(load)
    assert rec["pid"] == os.getpid() and rec["tool"] == "infretis run" and not rec["yields"]
    PackedStore(load)   # the same process: infinit and infretis share the store
    storelock.release(load)
    assert storelock.read_lock(load) is None


def test_readonly_open_takes_no_lock(tmp_path):
    load = str(tmp_path / "load")
    PackedStore(load)
    storelock.release(load)
    PackedStore(load, readonly=True)
    assert storelock.read_lock(load) is None


def test_a_second_live_writer_is_refused(tmp_path, sleeper):
    load = str(tmp_path / "load")
    plant(load, pid=sleeper, job="4242")
    with pytest.raises(storelock.StoreLocked, match="job 4242"):
        PackedStore(load)
    assert storelock.read_lock(load)["pid"] == sleeper   # left alone


def test_a_dead_writer_on_this_host_is_taken_over(tmp_path, sleeper):
    load = str(tmp_path / "load")
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    plant(load, pid=p.pid)
    PackedStore(load)
    assert storelock.read_lock(load)["pid"] == os.getpid()


def test_another_host_counts_by_its_heartbeat(tmp_path):
    load = str(tmp_path / "load")
    plant(load, host="elsewhere", pid=123)
    with pytest.raises(storelock.StoreLocked):
        PackedStore(load)
    old = time.time() - storelock.STALE_AFTER - 60
    os.utime(storelock.lock_file(load), (old, old))
    PackedStore(load)
    assert storelock.read_lock(load)["host"] == socket.gethostname()


def test_a_finished_slurm_job_is_taken_over(tmp_path, monkeypatch):
    load = str(tmp_path / "load")
    plant(load, host="elsewhere", pid=123, job="77")
    monkeypatch.setattr(storelock, "_slurm_alive", lambda job: job != "77")
    PackedStore(load)
    assert storelock.read_lock(load)["pid"] == os.getpid()


def test_a_run_waits_for_a_yielding_tool(tmp_path, sleeper):
    load = str(tmp_path / "load")
    plant(load, pid=sleeper, tool="infretis-store compress", yields=True)
    seen = []

    def tool_gives_way():
        while not storelock.wanted(load):
            time.sleep(0.02)
        seen.append(True)
        os.remove(storelock.lock_file(load))   # the tool stops after its chunk and releases

    t = threading.Thread(target=tool_gives_way)
    t.start()
    PackedStore(load)
    t.join()
    assert seen and storelock.read_lock(load)["pid"] == os.getpid()
    assert not storelock.wanted(load)


def test_a_tool_does_not_wait_for_a_run(tmp_path, sleeper, capsys):
    from infretis.tools import packed_store as tool

    fill(tmp_path)
    load = str(tmp_path / "load")
    storelock.release(load)
    plant(load, pid=sleeper, job="999")
    assert tool.main(["compress", load]) == 3
    assert "in use by infretis run (job 999" in capsys.readouterr().err
    assert not any(n.endswith(".zdx") for n in os.listdir(load))


def test_the_cli_compressor_stops_when_a_run_wants_the_store(tmp_path, capsys):
    from infretis.tools import packed_store as tool

    fill(tmp_path)
    want = originals()
    load = str(tmp_path / "load")
    storelock.release(load)
    with open(storelock.want_file(load), "w") as fh:
        fh.write("{}\n")
    assert tool.main(["compress", load, "--force"]) == 0
    assert "a run waits for this store: stopped after 0/" in capsys.readouterr().out
    assert not any(n.endswith(".zdx") for n in os.listdir(load))
    assert storelock.read_lock(load) is None   # released for the run
    os.remove(storelock.want_file(load))
    store = PackedStore(load, readonly=True)
    for pn, frames in want.items():
        assert texts(store, pn) == frames


def test_the_cli_leaves_a_store_alone_that_a_run_just_wrote(tmp_path, capsys):
    """A run from before the writer lock holds none: its fresh index tells."""
    from infretis.tools import packed_store as tool

    fill(tmp_path)
    load = str(tmp_path / "load")
    storelock.release(load)
    assert tool.main(["compress", load]) == 3
    assert "written" in capsys.readouterr().err
    assert tool.main(["compress", load, "--force"]) == 0
    assert any(n.endswith(".zdx") for n in os.listdir(load))
    assert storelock.read_lock(load) is None
