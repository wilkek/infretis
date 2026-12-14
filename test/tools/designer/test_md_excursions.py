"""State MDs that leave their state (a defect hopping at a high temperature): the frames outside it are not used,
the run starts from the setup frame when too few are left, and one or two transitions in the MD do not make RETIS
needless (place_interfaces, md_lambdas)."""

import numpy as np

from infretis.tools.designer import md_lambdas as ML
from infretis.tools.designer import place_interfaces as P


def test_excursions_from_the_end_state_codes():
    code = np.array([0] * 20 + [1] * 5 + [0] * 15 + [2] * 30, dtype=float)
    assert ML.excursions(code) == [(20, 25), (40, 70)]
    assert ML.left_at(code) == 20 and ML.exits(code) == 2 and ML.exits(code, 30) == 1
    # a short stay back (fewer than settle frames) does not end the excursion; transit (code 0) is in the state
    code = np.array([0] * 10 + [1] * 3 + [0] * 4 + [1] * 3 + [0] * 20, dtype=float)
    assert ML.excursions(code) == [(10, 20)]
    # an end state's MD: its own code is the reference
    code = np.array([1] * 10 + [2] * 5 + [1] * 20, dtype=float)
    assert ML.excursions(code) == [(10, 15)]
    assert ML.excursions(np.full(10, np.nan)) == [] and ML.left_at(None) is None
    assert list(ML.inside(8, [(2, 4), (6, 8)])) == [True, True, False, False, True, True, False, False]


def test_used_frames_and_the_setup_frame():
    idx, setup = P.used_frames(100, 20, [(60, 100, 1)])
    assert idx == list(range(20, 60)) and not setup
    idx, setup = P.used_frames(100, 20, [(30, 40, 1)])                 # back after a while: those frames count
    assert idx == list(range(20, 30)) + list(range(40, 100)) and not setup
    idx, setup = P.used_frames(100, 20, [(30, 100, 1)])                # left for good before MIN_USED frames
    assert idx == list(range(0, 30)) and setup
    assert P.used_frames(50, 10, None) == (list(range(10, 50)), False)


def test_too_fast_counts_transitions_by_their_codes():
    ex = [(30, 40, 1), (50, 60, 3), (70, 80, 1), (90, 95, 1)]
    assert P.count_exits(ex, 0, 2) == (3, 1) and P.count_exits(ex, 60, 2) == (2, 0)
    trace = [0.0] * 50 + [5.0] * 10
    assert P.too_fast({"trace": trace, "exits": 1, "exits_other": 0}, 1.0) == ""      # one hop: RETIS
    assert "end state of the run 3 times" in P.too_fast({"trace": trace, "exits": 3}, 1.0)
    assert "rejects" in P.too_fast({"trace": trace, "exits": 0, "exits_other": 3}, 1.0)
    assert "of 60 frames" in P.too_fast({"trace": trace}, 1.0)                        # no codes: the lambda rule


def test_md_lambdas_keeps_the_codes_next_to_lambda(tmp_path):
    lam, code = np.arange(5.0), np.array([0, 0, 1, 1, 0], dtype=float)
    ML.save(str(tmp_path), 5, {"run": ("sig", lam, code)})
    meta, arrays = ML.load(str(tmp_path))
    key = meta["runs"]["run"]["key"]
    assert list(arrays[key]) == list(lam) and list(arrays[key + "_code"]) == list(code)
    ML.save(str(tmp_path), 5, {"other": ("sig2", lam)})                 # a run without codes gets its own key
    meta, arrays = ML.load(str(tmp_path))
    assert meta["runs"]["other"]["key"] != key and meta["runs"]["other"]["key"] + "_code" not in arrays
    ML.save(str(tmp_path), 5, {"run": ("sig3", lam)})                   # new lambda without codes: old codes go
    meta, arrays = ML.load(str(tmp_path))
    assert key + "_code" not in arrays
