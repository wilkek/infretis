"""Custom order parameters of an arrow: a detected one with edited settings, or an own Python file."""

import copy
import os

import pytest
import tomli

from infretis.tools.designer import generate as G
from infretis.tools.designer import server as S

from .test_designer import system

OWN = '''import numpy as np
from infretis.classes.orderparameter import OrderParameter


class PairDistance(OrderParameter):
    """distance of two atoms (grows from bound to free in the test system)"""

    def __init__(self, i=0, j=1):
        super().__init__(description="own: pair distance")
        self.i, self.j = i, j

    def calculate(self, system):
        p = np.asarray(system.pos)
        return [float(np.linalg.norm(p[self.j] - p[self.i]))]
'''


def test_edit_the_chosen_one_keeps_the_designer_module(tmp_path):
    s = system(workdir=str(tmp_path))
    start = S.api_custom_op({"system": copy.deepcopy(s), "transition": "t1", "mode": "start"})
    sec = start["section"]
    assert sec["module"] == "op_designer.py" and sec["class"] and start["label"].startswith("edited: ")
    cand = S.api_custom_op({"system": copy.deepcopy(s), "transition": "t1", "op": start})["candidate"]
    assert cand["kind"] == "custom" and cand["score"] > 0 and cand["warnings"] == []
    assert cand["lambda_a"] == pytest.approx(s["transitions"][0]["op"]["lambda_a"])
    # a run with it: the designer's module, the safeguard still possible
    s["transitions"][0]["op"] = cand
    assert G.op_family(cand) == "generic"
    made = [os.path.basename(m) for m in G.generate(s, str(tmp_path))]
    assert "bound_to_free" in made
    assert (tmp_path / "transitions" / "bound_to_free" / "op_designer.py").is_file()


def test_own_python_file(tmp_path):
    s = system(workdir=str(tmp_path), both=False)
    op = {"label": "pair distance", "section": {"class": "PairDistance", "module": "op_mine.py", "i": 0, "j": 1}, "source": OWN}
    cand = S.api_custom_op({"system": copy.deepcopy(s), "transition": "t1", "op": op})["candidate"]
    assert cand["label"] == "pair distance" and cand["lambda_a"] == pytest.approx(0.74) and cand["lambda_b"] == pytest.approx(3.0)
    assert any("no safeguard" in w for w in cand["warnings"]) and G.op_family(cand) == "own:op_mine.py"
    s["transitions"][0]["op"] = cand
    G.generate(s, str(tmp_path))
    tdir = tmp_path / "transitions" / "bound_to_free"
    assert (tdir / "op_mine.py").read_text() == OWN
    cfg = tomli.load(open(tdir / "infretis.toml", "rb"))
    # the own class gets exactly its own settings (no sign it would not know), no ForbiddenStates wrapper
    assert cfg["orderparameter"] == {"class": "PairDistance", "module": "op_mine.py", "i": 0, "j": 1}
    from infretis.classes.orderparameter import create_orderparameter

    cwd = os.getcwd()
    try:
        os.chdir(tdir)
        assert type(create_orderparameter(cfg)).__name__ == "PairDistance"
    finally:
        os.chdir(cwd)


def test_custom_op_errors():
    s = system(both=False)
    bad = lambda op: S.api_custom_op({"system": copy.deepcopy(s), "transition": "t1", "op": op})  # noqa: E731
    # λ must grow from A to B: the reverse distance is flagged
    neg = bad({"section": {"class": "PairDistance", "module": "op_mine.py", "i": 1, "j": 0},
               "source": OWN.replace("return [float(", "return [-float(")})["candidate"]
    assert neg["score"] < 0 and any("must grow" in w for w in neg["warnings"])
    with pytest.raises(ValueError, match="has no class"):
        bad({"section": {"class": "Nope", "module": "op_mine.py"}, "source": OWN})
    with pytest.raises(ValueError, match="must not be called"):
        bad({"section": {"class": "PairDistance", "module": "op_designer.py"}, "source": OWN})
    with pytest.raises(SyntaxError):
        bad({"section": {"class": "X", "module": "op_mine.py"}, "source": "class X(:\n"})
    s2 = system(both=False)
    s2["states"].append({"id": "s3", "name": "third", "x": 2, "y": 0, "xyz": s2["states"][1]["xyz"], "natoms": 3})
    s2["transitions"][0]["targets"] = ["s2", "s3"]
    with pytest.raises(ValueError, match="one head"):
        S.api_custom_op({"system": s2, "transition": "t1", "op": {"section": {"class": "PairDistance", "module": "op_mine.py"}, "source": OWN}})
