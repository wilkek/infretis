"""The convergence check finds its project also when transitions/ is a symlink (outsourced runs)."""

import json
import os

import pytest

from infretis.tools.designer import converge as C


def test_project_dir_through_a_symlinked_transitions_folder(tmp_path, monkeypatch):
    project = tmp_path / "home" / "proj"
    away = tmp_path / "space" / "proj" / "transitions" / "a_to_b"
    away.mkdir(parents=True)
    project.mkdir(parents=True)
    (project / "system.json").write_text(json.dumps({"settings": {"steps": 1234}}))
    os.symlink(away.parent, project / "transitions")
    logical = project / "transitions" / "a_to_b"

    monkeypatch.chdir(logical)                       # the kernel's cwd is the physical folder
    assert os.getcwd() == str(away)
    monkeypatch.setenv("PWD", str(logical))          # as bash after cd through the link (run.sh)
    assert C.logical_abspath(".") == str(logical)
    assert C.project_dir(".") == str(project)
    assert C.project_dir(str(logical)) == str(project)
    from infretis.tools.designer.generate import production_steps_of

    assert production_steps_of(".", {}) == 1234

    monkeypatch.setenv("PWD", "/nonexistent")         # a stale $PWD is ignored: only the physical path is left
    with pytest.raises(FileNotFoundError, match="no system.json"):
        C.project_dir(".")
