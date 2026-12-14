"""[runner] worker_dir: where infretis puts the worker folders (trial trajectories)."""
import os

from infretis.classes import repex
from infretis.classes.repex import filesystem_type, is_local_fs, worker_base


def test_default_is_the_run_folder(tmp_path):
    for value in (None, "", "."):
        base, note = worker_base(value, str(tmp_path))
        assert base == str(tmp_path) and note == "run folder"


def test_local_uses_tmpdir_on_a_local_disk(tmp_path, monkeypatch):
    run, scratch = tmp_path / "my_run", tmp_path / "scratch"
    run.mkdir(); scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setattr(repex, "filesystem_type", lambda path: "ext4")
    base, note = worker_base("local", str(run))
    assert os.path.dirname(base) == str(scratch) and os.path.basename(base).startswith("infretis_my_run_")
    assert "local disk" in note and "ext4" in note
    # the same run folder gets the same subfolder (restarts), another run folder another one
    assert worker_base("local", str(run))[0] == base
    other = tmp_path / "other"; other.mkdir()
    assert worker_base("local", str(other))[0] != base


def test_local_falls_back_to_the_run_folder(tmp_path, monkeypatch):
    run, scratch = tmp_path / "run", tmp_path / "scratch"
    run.mkdir(); scratch.mkdir()
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.delenv("SLURM_TMPDIR", raising=False)
    base, note = worker_base("local", str(run))
    assert base == str(run) and "not set" in note
    monkeypatch.setenv("TMPDIR", str(scratch))
    for fs in ("tmpfs", "nfs4", "lustre", "fuse.sshfs", "9p", ""):
        monkeypatch.setattr(repex, "filesystem_type", lambda path, fs=fs: fs)
        base, note = worker_base("local", str(run))
        assert base == str(run), fs


def test_explicit_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("MYSCRATCH", str(tmp_path / "s"))
    assert worker_base("$MYSCRATCH/w", str(tmp_path))[0] == str(tmp_path / "s" / "w")
    assert worker_base("sub", str(tmp_path))[0] == str(tmp_path / "sub")


def test_filesystem_type_reads_proc_mounts():
    assert filesystem_type("/") != ""
    assert is_local_fs("ext4") and is_local_fs("xfs") and not is_local_fs("tmpfs") and not is_local_fs("nfs4")


def test_run_with_worker_dir_gives_the_same_result(tmp_path):
    """The 10-step wf run of test_run_infretis with the worker folders elsewhere: same data, folders moved."""
    import filecmp
    import shutil
    from pathlib import Path

    import tomli
    import tomli_w

    from infretis.scheduler import scheduler
    from infretis.setup import setup_config

    sim = Path(__file__).parent.parent / "simulations"
    load_dir = (sim / "../../examples/turtlemd/double_well/load_copy").resolve()
    run = tmp_path / "run"
    run.mkdir()
    shutil.copytree(load_dir, run / "load")
    shutil.copy(load_dir / "../orderp.py", run)
    with open(sim / "data/wf.toml", "rb") as fh:
        cfg = tomli.load(fh)
    cfg["runner"]["worker_dir"] = str(tmp_path / "scratch")
    with open(run / "infretis.toml", "wb") as fh:
        tomli_w.dump(cfg, fh)
    cwd = os.getcwd()
    os.chdir(run)
    try:
        scheduler(setup_config("infretis.toml"))
    finally:
        os.chdir(cwd)
    assert filecmp.cmp(run / "infretis_data.txt", sim / "data/10steps_wf/infretis_data.txt")
    assert not any(p.name.startswith("worker") and p.is_dir() for p in run.iterdir())
    assert (tmp_path / "scratch" / "worker0").is_dir()
