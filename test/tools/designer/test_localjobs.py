"""Local jobs (no SLURM): submit, state, log, failure, dependencies, cores, cancel."""
import os
import time

import pytest

from infretis.tools.designer import generate as gen
from infretis.tools.designer import localjobs


@pytest.fixture(autouse=True)
def local_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("INFRETISSIMO_PREFS", str(tmp_path / "prefs"))
    monkeypatch.setenv("INFRETISSIMO_JOBS", "local")
    monkeypatch.setenv("INFRETISSIMO_LOCAL_POLL", "0.2")


def folder(tmp_path, name, body, cpus=1):
    d = tmp_path / name
    d.mkdir()
    (d / "run.sh").write_text(f"#!/bin/bash\n#SBATCH --cpus-per-task={cpus}\n#SBATCH --mem=4G\n{body}\n")
    return str(d)


def wait_for(jid, states, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = localjobs.state(jid).get("state")
        if st in states:
            return st
        time.sleep(0.1)
    raise AssertionError(f"job {jid} still {localjobs.state(jid)}")


def test_use_local_follows_the_switch_and_sbatch(monkeypatch):
    assert localjobs.use_local()
    monkeypatch.setenv("INFRETISSIMO_JOBS", "slurm")
    assert not localjobs.use_local()
    monkeypatch.setenv("INFRETISSIMO_JOBS", "auto")
    monkeypatch.setattr(localjobs.shutil, "which", lambda name: None)
    assert localjobs.use_local()


def test_job_runs_and_reads_like_a_slurm_job(tmp_path):
    d = folder(tmp_path, "run", 'echo "job $SLURM_JOB_ID on $SLURM_CPUS_PER_TASK cores"')
    jid, msg = localjobs.submit("run.sh", d)
    assert "submitted job" in msg and open(os.path.join(d, "job.txt")).read().strip() == str(jid)
    assert wait_for(jid, ("COMPLETED", "FAILED")) == "COMPLETED"
    assert open(os.path.join(d, f"slurm-{jid}.log")).read().strip() == f"job {jid} on 1 cores"
    info = gen.slurm_info(d)
    assert info["job"] == jid and info["state"] == "COMPLETED" and info["exit_code"] == "0:0"
    assert gen.job_active(d) is None and gen.failure(d) is None


def test_failed_job_shows_in_the_failure_box(tmp_path):
    d = folder(tmp_path, "bad", 'echo "ValueError: no interfaces"; exit 3')
    jid, _ = localjobs.submit("run.sh", d)
    assert wait_for(jid, ("COMPLETED", "FAILED")) == "FAILED"
    f = gen.failure(d)
    assert f["job"] == jid and "no interfaces" in f["note"] and gen.slurm_info(d)["exit_code"] == "3:0"


def test_dependency_waits_and_never_starts_after_a_failure(tmp_path):
    a = folder(tmp_path, "md", "sleep 1")
    b = folder(tmp_path, "run", "echo started")
    ja, _ = localjobs.submit("run.sh", a)
    jb, msg = localjobs.submit("run.sh", b, [f"--dependency=afterok:{ja}"])
    assert f"after job {ja}" in msg
    assert localjobs.state(jb)["state"] == "PENDING"
    assert wait_for(jb, ("COMPLETED",)) == "COMPLETED"
    assert localjobs.state(jb)["started"] >= localjobs.state(ja)["ended"]
    c = folder(tmp_path, "md2", "exit 1")
    e = folder(tmp_path, "run2", "echo never")
    jc, _ = localjobs.submit("run.sh", c)
    je, _ = localjobs.submit("run.sh", e, [f"--dependency=afterok:{jc}"])
    wait_for(jc, ("FAILED",))
    t0 = time.time()
    while not localjobs.never_starts(je) and time.time() - t0 < 10:
        time.sleep(0.1)
    assert localjobs.never_starts(je) == "DependencyNeverSatisfied"
    assert gen.job_active(e) is not None            # pending for ever, as in SLURM ...
    assert localjobs.cancel([je]) == [je]           # ... until it is cancelled
    assert localjobs.state(je)["state"] == "CANCELLED" and gen.job_active(e) is None


def test_jobs_share_the_cores(tmp_path):
    n = os.cpu_count() or 1
    a = folder(tmp_path, "a", "sleep 1", cpus=n)
    b = folder(tmp_path, "b", "true", cpus=n)
    ja, _ = localjobs.submit("run.sh", a)
    wait_for(ja, ("RUNNING", "COMPLETED"))
    jb, _ = localjobs.submit("run.sh", b)
    wait_for(jb, ("COMPLETED",))
    assert localjobs.state(jb)["started"] >= localjobs.state(ja)["ended"]


def test_cancel_stops_the_whole_job(tmp_path):
    d = folder(tmp_path, "long", "sleep 60 &\nchild=$!\necho $child > child.pid\nwait $child")
    jid, _ = localjobs.submit("run.sh", d)
    wait_for(jid, ("RUNNING",))
    t0 = time.time()
    while not os.path.isfile(os.path.join(d, "child.pid")) and time.time() - t0 < 10:
        time.sleep(0.1)
    child = int(open(os.path.join(d, "child.pid")).read())
    assert gen.job_active(d)["state"] == "RUNNING"
    assert localjobs.cancel([jid]) == [jid]
    assert wait_for(jid, ("CANCELLED",)) == "CANCELLED"
    time.sleep(0.5)
    assert not os.path.exists(f"/proc/{child}") or open(f"/proc/{child}/stat").read().split()[2] == "Z"
    assert gen.job_active(d) is None and gen.failure(d) is None   # cancelled is no failure


def test_a_vanished_launcher_counts_as_failed(tmp_path):
    d = folder(tmp_path, "gone", "true")
    jid, _ = localjobs.submit("run.sh", d)
    wait_for(jid, ("COMPLETED",))
    localjobs._update(jid, state="RUNNING", ended=None)        # as if the machine went down mid-run
    assert localjobs.state(jid)["state"] == "FAILED"
    assert "gone" in gen.slurm_info(d)["note"]


def test_the_server_buttons_use_local_jobs(tmp_path):
    """Run / Stop / Restart of the designer server go through localjobs when there is no SLURM."""
    from infretis.tools.designer import server

    a = folder(tmp_path, "md", "exit 1")
    b = folder(tmp_path, "run", "sleep 30")
    ja, msg = server._sbatch("run.sh", a)
    assert "submitted job" in msg and localjobs.is_local(ja)
    jb, _ = server._sbatch("run.sh", b, [f"--dependency=afterok:{ja}"])
    wait_for(ja, ("FAILED",))
    t0 = time.time()
    while not server._never_starts(jb) and time.time() - t0 < 10:
        time.sleep(0.1)
    assert server._never_starts(jb) == "DependencyNeverSatisfied"
    server._scancel([jb])
    assert localjobs.state(jb)["state"] == "CANCELLED"
