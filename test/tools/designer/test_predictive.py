"""Predictive power (cv-profet) of the designer: crossing rows, profiles, and T_A of a separating CV."""
import io
from types import SimpleNamespace

import numpy as np
import pytest

from infretis.tools.designer import predictive


class _Store:
    def __init__(self, spans):
        self.spans = spans

    def record(self, pn):
        return SimpleNamespace(order=self.spans[pn])


def _order_block(rows):
    return b"# time lambda a b\n" + b"".join(f"{i} {lam} {a} {b}\n".encode() for i, (lam, a, b) in enumerate(rows))


def test_crossing_rows_first_crossing_and_early_exit():
    other = _order_block([(0.0, 9, 9), (5.0, 9, 9)])
    path = _order_block([(0.0, 1, 10), (0.4, 2, 20), (0.3, 3, 30), (1.2, 4, 40), (2.5, 5, 50)])
    data = other + path
    store = _Store({1: (0, len(other)), 2: (len(other), len(data))})
    fh = io.BytesIO(data)
    # thresholds in any order; the row is the first one at or above each
    rows = predictive.crossing_rows(store, 2, [1.0, 0.35, 3.0], fh)
    assert rows == {1: [0.4, 2.0, 20.0], 0: [1.2, 4.0, 40.0]}   # 3.0 is never reached
    # the other path's block is not read into path 2's rows
    assert predictive.crossing_rows(store, 1, [1.0], fh) == {0: [5.0, 9.0, 9.0]}


def test_profile_continuous_and_discrete():
    n = 1000
    dbg = {"x_grid": np.linspace(0, 1, n), "r_sg": np.ones(n), "u_sg": np.full(n, np.nan), "P_PP": np.zeros(n)}
    out = predictive._profile(dbg)
    assert len(out["x"]) <= predictive.MAX_PROFILE and out["unreactive"][0] is None and "p_reactive" in out
    out = predictive._profile({"x_vals": [0, 1, 2], "r_pmf": [0.1, 0.2, 0.7], "u_pmf": [0.6, 0.3, 0.1]})
    assert out["discrete"] and out["x"] == [0.0, 1.0, 2.0]
    assert predictive._profile({}) is None


def test_load_result_missing(tmp_path):
    assert predictive.load_result(str(tmp_path)) is None


@pytest.mark.skipif(predictive.cv_profet_dir() is None, reason="cv-profet checkout not found")
def test_separating_cv_scores_higher_than_noise():
    rng = np.random.default_rng(1)
    n = 400
    r = rng.random(n) < 0.3
    w = np.full(n, 1.0 / n)
    good = np.where(r, rng.normal(3, 0.5, n), rng.normal(0, 0.5, n))
    noise = rng.normal(0, 1, n)
    compute = predictive._ppa()
    t_good, p_a, _ = compute(good, w, r)
    t_noise = compute(noise, w, r)[0]
    # a useless CV scores about P_A, not 0: the skill removes that
    assert predictive.skill(t_good, p_a) > 0.8 and abs(predictive.skill(t_noise, p_a)) < 0.15


def test_skill():
    assert predictive.skill(0.3, 0.3) == 0 and predictive.skill(1, 0.5) == 1 and predictive.skill(0.9, 1) is None


@pytest.mark.skipif(predictive.cv_profet_dir() is None, reason="cv-profet checkout not found")
def test_profile_shapes_have_equal_area():
    """As cv-profet's OVERLAP plot: r and u each with area 1 (a rare outcome as visible as the common one), the
    overlap integrand with area S_A = 1 - T_A."""
    rng = np.random.default_rng(2)
    n = 2000
    r = rng.random(n) < 0.05                     # few reactive paths: unscaled, r would be 19x smaller than u
    x = np.where(r, rng.normal(1.5, 0.6, n), rng.normal(0, 0.6, n))
    t_a, p_a, dbg = predictive._ppa()(x, np.full(n, 1.0 / n), r)
    pf = predictive._profile(dbg)
    xs = np.asarray(pf["x"])
    area = lambda k: float(np.sum(np.nan_to_num(np.asarray(pf[k], dtype=float))) * (xs[1] - xs[0]))
    assert pf["shape"] and abs(area("reactive") - 1) < 0.05 and abs(area("unreactive") - 1) < 0.05
    assert abs(area("overlap") - (1 - t_a)) < 0.05
