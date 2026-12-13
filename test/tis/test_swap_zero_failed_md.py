"""A zero swap whose MD stops early is rejected, and never reported as ACC.

Regression (b7n13b9, mono7_to_free, 2026-12-13): the [0^+] propagation of a
zero swap was stopped by the order parameter's guard (ForbiddenStates) after
a few steps. retis_swap_zero returned accept False but the status of the
partial [0^+] path, "ACC"; run_md accepts on the status, so both trial paths
became active, among them a 2-point [0^-] path. The run later crashed in
get_shooting_point (low >= high) and refused to restart.
"""

import numpy as np

from infretis.classes.path import Path
from infretis.classes.system import System
from infretis.core.tis import retis_swap_zero


def _path(orders, maxlen=100):
    path = Path(maxlen=maxlen)
    for order in orders:
        system = System()
        system.order = [order]
        system.vpot = 0.0
        path.append(system)
    path.status = "ACC"
    return path


class _Engine:
    """Appends fixed segments; the segment marked 'fail' stops like the
    order parameter's guard does (success False, path.rejected_by set)."""

    def __init__(self, segments):
        self.segments = list(segments)

    def propagate(self, path, ens_set, shooting_point, reverse=False):
        orders, fail = self.segments.pop(0)
        for order in orders:
            system = System()
            system.order = [order]
            system.vpot = 0.0
            path.append(system)
        if fail:
            path.rejected_by = "entered another state of the scheme: mono9"
            return False, "rejected by the order parameter"
        return True, "ok"

    def dump_phasepoint(self, phasepoint, deffnm="conf"):
        pass


def _ens(interfaces, start_cond):
    return {
        "interfaces": interfaces,
        "start_cond": start_cond,
        "mc_move": "sh",
        "rgen": np.random.default_rng(1),
        "tis_set": {"maxlength": 100},
    }


def _picked():
    ens0 = _ens((-np.inf, 2.0, 2.0), ("R",))
    ens1 = _ens((2.0, 2.0, 4.0), ("L",))
    return {
        -1: {"ens": ens0, "traj": _path([3.0, 1.0, 1.0, 3.0])},
        0: {"ens": ens1, "traj": _path([1.0, 3.0, 3.5, 1.0])},
    }


def test_failed_plus_propagation_is_not_acc():
    engine = _Engine([([1.0, 1.5, 2.5], False), ([3.0, 3.2, 3.4], True)])
    accept, (path0, path1), status = retis_swap_zero(
        _picked(), {-1: [engine], 0: [engine]}
    )
    assert not accept
    assert status == "UNP" and path1.status == "UNP"


def test_failed_minus_propagation_is_not_acc():
    engine = _Engine([([1.0, 1.5, 2.5], True)])
    accept, (path0, _), status = retis_swap_zero(
        _picked(), {-1: [engine], 0: [engine]}
    )
    assert not accept
    assert status == "UNP" and path0.status == "UNP"


def test_successful_swap_still_accepted():
    engine = _Engine([([1.0, 1.5, 2.5], False), ([3.0, 3.2, 1.5], False)])
    accept, (path0, path1), status = retis_swap_zero(
        _picked(), {-1: [engine], 0: [engine]}
    )
    assert accept and status == "ACC"
    assert [p.order[0] for p in path0.phasepoints] == [2.5, 1.5, 1.0, 3.0]
    assert [p.order[0] for p in path1.phasepoints] == [1.0, 3.0, 3.2, 1.5]


def _md_items(picked):
    return {
        "picked": picked,
        "moves": [],
        "mc_moves": ["sh", "sh", "sh"],
        "trial_len": [],
        "trial_op": [],
        "generated": [],
        "interfaces": [0.2, 0.3, 1.0],
        "cap": None,
    }


def test_run_md_never_accepts_an_invalid_path(monkeypatch):
    """Whatever the move reports, run_md turns an accepted path that is not
    valid in its ensemble into a rejection (ERR) and keeps the old path."""
    from infretis.core import tis

    old = _path([0.1, 0.35, 0.1])
    ens1 = _ens((0.2, 0.2, 1.0), "L")
    ens1["tis_set"] = {"maxlength": 100, "lambda_minus_one": False}
    monkeypatch.setattr(tis, "ENGINES", {})
    monkeypatch.setattr(tis, "log_mdlogs", lambda *_: None)

    # [0+] trial that stops between the states (like path 9591 of mono7_to_free)
    bad = _path([0.1, 0.25, 0.385, 0.3])
    monkeypatch.setattr(tis, "select_shoot", lambda picked: (True, [bad], "ACC"))
    picked = {0: {"ens": ens1, "traj": old, "exe_dir": "."}}
    out = tis.run_md(_md_items(picked))
    assert out["status"] == "ERR"
    assert picked[0]["traj"] is old
    assert "[001]" in out["invalid_paths"][0] and "incomplete" in out["invalid_paths"][0]

    # [0+] trial that never crosses lambda_0
    flat = _path([0.1, 0.15, 0.1])
    monkeypatch.setattr(tis, "select_shoot", lambda picked: (True, [flat], "ACC"))
    picked = {0: {"ens": ens1, "traj": old, "exe_dir": "."}}
    out = tis.run_md(_md_items(picked))
    assert out["status"] == "ERR" and "does not cross" in out["invalid_paths"][0]

    # a valid trial is accepted as before
    good = _path([0.1, 0.25, 0.32, 0.15])
    monkeypatch.setattr(tis, "select_shoot", lambda picked: (True, [good], "ACC"))
    monkeypatch.setattr(tis, "calc_cv_vector", lambda *a, **k: (1.0,))
    picked = {0: {"ens": ens1, "traj": old, "exe_dir": "."}}
    out = tis.run_md(_md_items(picked))
    assert out["status"] == "ACC" and picked[0]["traj"] is good
    assert "invalid_paths" not in out
