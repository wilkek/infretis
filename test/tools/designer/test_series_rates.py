"""Rates for the Arrhenius fits: every rate there is counts (the last convergence check when no analysis is newer),
and a temperature without rates does not stop the fits of the others."""
import json
import os
import time

import numpy as np
import pytest

from infretis.tools.designer import endstates
from infretis.tools.designer import temperature as TS


def _project(tmp_path):
    base = tmp_path / "proj"
    base.mkdir()
    sysd = {"name": "proj", "workdir": str(base),
            "engine": {"class": "lammps", "settings": {"atom_style": "oxdna", "temperature": 0.1}},
            "settings": {}, "states": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
            "transitions": [{"id": "t1", "from": "a", "targets": ["b"]}]}
    (base / "system.json").write_text(json.dumps(sysd))
    return str(base)


def _checks(tdir, *rates):
    checks = [{"time": f"2026-12-14 1{i}:00:00", "status": "ok", "paths": 100 * (i + 1), "rate": r, "rel_err": 0.2}
              for i, r in enumerate(rates)]
    checks.append({"time": "2026-12-14 19:00:00", "status": "wham failed", "rate": None})
    with open(os.path.join(tdir, "convergence.json"), "w", encoding="utf-8") as fh:
        json.dump({"checks": checks, "settings": {}}, fh)


def test_wham_rate_takes_the_last_convergence_check(tmp_path):
    tdir = str(tmp_path)
    assert endstates.wham_rate(tdir) is None
    _checks(tdir, 1e-5, 2e-5)
    r = endstates.wham_rate(tdir)
    assert r["rate_per_phase_point"] == pytest.approx(2e-5) and r["rel_err"] == pytest.approx(0.2)
    assert "convergence.json" in r["source"]
    # an analysis made after the check is newer: it counts
    with open(os.path.join(tdir, "inspect.json"), "w", encoding="utf-8") as fh:
        json.dump({"status": "ok", "summary": {"rate": 3e-5}, "rel_err": {"rate": 0.1}}, fh)
    t = time.time()
    os.utime(os.path.join(tdir, "convergence.json"), (t - 60, t - 60))
    assert endstates.wham_rate(tdir)["rate_per_phase_point"] == pytest.approx(3e-5)
    # a broken file is no rate, not an error
    os.remove(os.path.join(tdir, "inspect.json"))
    with open(os.path.join(tdir, "convergence.json"), "w", encoding="utf-8") as fh:
        fh.write("{not json")
    assert endstates.wham_rate(tdir) is None


def test_a_temperature_without_rates_does_not_stop_the_fits(tmp_path):
    base = _project(tmp_path)
    TS.add_members(base, [0.09, 0.11, 0.12])

    def status_fn(system, workdir):
        T = TS.engine_T(system)
        v = {"transition": "t1", "from": "A", "to": ["B"], "exists": True, "started": True}
        if T < 0.115:
            v["rate"] = {"per_phase_point": np.exp(-2.0 / T), "per_time": np.exp(-2.0 / T), "time_unit": "tu"}
        return {"A_to_B": v}     # T = 0.12: started, not analysed yet

    r = TS.series(base, status_fn=status_fn)
    assert "problem" not in r and r["rate_unit"] == "tu"
    a = r["arrows"][0]
    assert [p["T"] for p in a["points"]] == [0.09, 0.1, 0.11]
    assert a["fit"]["Ea_over_kB"] == pytest.approx(2.0, rel=1e-6)
    assert {m["T"]: m["missing"] for m in r["members"]}[0.12] == 1
