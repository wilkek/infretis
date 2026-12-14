"""Old folders kept aside (transitions_failed/, md_old/, md_partial_old/): listed with sizes, deleted only from the list."""

import json
import os

import pytest

from infretis.tools.designer import oldfiles


def _project(root, name="proj", temperature_of=None):
    d = root / name
    d.mkdir(parents=True)
    sysd = {"name": name, "states": [], "transitions": [], "engine": {"class": "lammps", "settings": {"temperature": 300}}}
    if temperature_of:
        sysd["temperature_of"] = str(temperature_of)
        sysd["engine"]["settings"]["temperature"] = 280
    (d / "system.json").write_text(json.dumps(sysd))
    return d


def test_old_folders_listed_and_deleted_only_from_the_list(tmp_path, monkeypatch):
    from infretis.tools.designer import generate as gen

    monkeypatch.setattr(gen, "job_active", lambda folder: None)
    p = _project(tmp_path)
    (p / "transitions_failed" / "a_to_b_20261214-121800" / "load").mkdir(parents=True)
    (p / "transitions_failed" / "a_to_b_20261214-121800" / "load" / "order.txt").write_text("x" * 1000)
    (p / "md_old" / "a_20261214-113800").mkdir(parents=True)
    (p / "md" / "a" / "md_partial_old").mkdir(parents=True)
    (p / "md" / "a" / "md.lammpstrj").write_text("frames")          # in use: never listed
    (p / "transitions" / "a_to_b").mkdir(parents=True)
    e = {x["kind"]: x for x in oldfiles.old_entries(str(p))}
    assert set(e) == {"run", "MD", "MD piece"}
    assert e["run"]["name"] == "a_to_b" and e["run"]["bytes"] == 1000 and e["run"]["files"] == 1
    assert e["MD piece"]["name"] == "a"
    with pytest.raises(ValueError):   # a folder in use is refused, and nothing of the request is deleted
        oldfiles.delete_old(str(p), [e["run"]["path"], str(p / "transitions" / "a_to_b")], dry=False)
    assert os.path.isdir(e["run"]["path"])
    r = oldfiles.delete_old(str(p), [e["run"]["path"]], dry=True)
    assert r["bytes"] == 1000 and os.path.isdir(e["run"]["path"])   # dry: nothing deleted
    r = oldfiles.delete_old(str(p), [x["path"] for x in e.values()], dry=False)
    assert len(r["deleted"]) == 3 and not oldfiles.old_entries(str(p))
    assert (p / "md" / "a" / "md.lammpstrj").is_file() and (p / "transitions" / "a_to_b").is_dir()


def test_old_folders_of_every_temperature_and_a_running_one_is_kept(tmp_path, monkeypatch):
    from infretis.tools.designer import generate as gen

    p = _project(tmp_path)
    m = _project(p / "temperatures", "T280", temperature_of=p)
    keep = m / "transitions_failed" / "x_to_y_20261214-121800"
    keep.mkdir(parents=True)
    (keep / "job.txt").write_text("123")
    monkeypatch.setattr(gen, "job_active", lambda folder: {"job": "123", "state": "RUNNING"} if folder == str(keep) else None)
    e = oldfiles.old_entries(str(m))            # from a member: the whole series
    assert [x["member"] for x in e] == ["T280"]
    r = oldfiles.delete_old(str(p), [str(keep)], dry=False)
    assert not r["deleted"] and "running" in r["skipped"][str(keep)] and keep.is_dir()


def test_worker_folders_of_a_run_that_is_not_running(tmp_path, monkeypatch):
    """Worker folders of a run without an active job are one old entry (all of them); a running run's are not
    listed; deleting the entry leaves the run itself untouched."""
    from infretis.tools.designer import generate as gen

    p = _project(tmp_path)
    for run in ("a_to_b", "b_to_a"):
        for w in ("worker0", "worker1"):
            (p / "transitions" / run / w).mkdir(parents=True)
            (p / "transitions" / run / w / "trajF.lammpstrj").write_text("x" * 100)
        (p / "transitions" / run / "job.txt").write_text("5")
        (p / "transitions" / run / "load").mkdir()
    busy = str(p / "transitions" / "b_to_a")
    monkeypatch.setattr(gen, "job_active", lambda folder: {"job": "5", "state": "RUNNING"} if folder == busy else None)
    e = oldfiles.old_entries(str(p))
    assert [(x["kind"], x["name"], x["bytes"], len(x["paths"])) for x in e] == [("worker", "a_to_b", 200, 2)]
    r = oldfiles.delete_old(str(p), [e[0]["path"]], dry=False)
    assert r["bytes"] == 200 and not (p / "transitions" / "a_to_b" / "worker0").exists()
    assert (p / "transitions" / "a_to_b" / "load").is_dir() and (p / "transitions" / "b_to_a" / "worker0").is_dir()
    with pytest.raises(ValueError):   # the running run's workers are not on the list
        oldfiles.delete_old(str(p), [str(p / "transitions" / "b_to_a" / "worker*")], dry=False)


def test_run_sh_clears_the_worker_folders_of_an_earlier_job():
    from infretis.tools.designer import generate as gen

    assert "-name 'worker[0-9]*' -exec rm -rf {} +" in gen.SLURM_TEMPLATE.format_map(
        {k: "" for k in ("job", "partition", "cpus", "time", "mem", "extra_header", "env", "extra_setup", "code",
                         "threads", "rundir")})

