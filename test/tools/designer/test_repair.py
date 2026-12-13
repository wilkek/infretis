"""Check paths / Repair of the RETIS sheet (designer repair.py) on a stopped run."""

import pathlib

import pytest
import tomli
import tomli_w

from infretis.classes.packedstore import PackedStore, get_store
from infretis.classes.path import load_path
from infretis.tools.designer import generate as gen
from infretis.tools.designer import repair

LOAD_COPY = pathlib.Path(__file__).parent / "../../../examples/turtlemd/double_well/load_copy"
INTF = [-0.99, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, 1.0]


def _run(tmp_path):
    tdir = tmp_path / "A_to_B"
    store = PackedStore(tdir / "load")
    for pdir in sorted(p for p in LOAD_COPY.iterdir() if p.is_dir()):
        path = load_path(str(pdir))
        path.path_number = int(pdir.name)
        store.store(path, cycle=0)
    minus = store.load(0)                                  # a failed zero swap: [0^-] cut after 2 points
    minus.phasepoints = minus.phasepoints[:1] + [pp for pp in minus.phasepoints if pp.order[0] < INTF[0]][:1]
    minus.path_number = 9
    store.store(minus, cycle=1)
    plus = store.load(1)                                   # and [0^+] stopped halfway
    plus.phasepoints = plus.phasepoints[:3]
    plus.path_number = 10
    store.store(plus, cycle=1)
    config = {"simulation": {"load_dir": "load", "interfaces": INTF, "shooting_moves": ["sh"] * 8,
                             "tis_set": {"maxlength": 1000, "lambda_minus_one": False}},
              "output": {"storage": "packed", "delete_old": True, "keep_maxop_trajs": True},
              "current": {"active": [9, 10, 2, 3, 4, 5, 6, 7], "traj_num": 20, "cstep": 5, "frac": {},
                          "locked": [[[0], ["9"]], [[1], ["10"]], [[3], ["3"]]]}}
    with open(tdir / "restart.toml", "wb") as fh:
        tomli_w.dump(config, fh)
    return tdir


def test_check_and_repair(tmp_path, monkeypatch):
    tdir = _run(tmp_path)
    out = repair.check(str(tdir))
    assert [p["ensemble"] for p in out["problems"]] == ["000", "001"]
    monkeypatch.setattr(gen, "job_active", lambda folder: {"job": "123", "state": "RUNNING"})
    with pytest.raises(ValueError, match="stop it first"):
        repair.repair(str(tdir))
    monkeypatch.setattr(gen, "job_active", lambda folder: None)
    out = repair.repair(str(tdir))
    assert len(out["repaired"]) == 2 and out["remaining"] == []
    assert out["backup"].startswith("restart.toml.before_repair_") and (tdir / out["backup"]).is_file()
    cfg = tomli.load(open(tdir / "restart.toml", "rb"))
    assert cfg["current"]["active"][:2] == [21, 20] and cfg["current"]["traj_num"] == 22
    # the moves in flight at the stop follow the replaced paths (b7n13b9: "11235 is not in list")
    assert cfg["current"]["locked"] == [[[0], ["21"]], [[1], ["20"]], [[3], ["3"]]]
    assert repair.check(str(tdir))["problems"] == []
    log = (tdir / "adjustments.log").read_text()
    assert log.count("repair (Check paths)") == 4 and "3 stored frames" in log and "move in flight" in log
    st = get_store(str(tdir / "load"))
    assert st.has_path(21) and not st.has_path(9)
    # nothing to do the second time
    assert repair.repair(str(tdir))["repaired"] == []


def test_stale_moves_in_flight_are_found_and_dropped(tmp_path, monkeypatch):
    """A run repaired by an older version: active paths fine, but [current] locked still names a replaced path."""
    tdir = _run(tmp_path)
    monkeypatch.setattr(gen, "job_active", lambda folder: None)
    repair.repair(str(tdir))
    cfg = tomli.load(open(tdir / "restart.toml", "rb"))
    cfg["current"]["locked"].append([[2], ["9"]])          # 9 is gone
    with open(tdir / "restart.toml", "wb") as fh:
        tomli_w.dump(cfg, fh)
    out = repair.check(str(tdir))
    assert [p["ensemble"] for p in out["problems"]] == ["move"] and out["problems"][0]["path"] == 9
    out = repair.repair(str(tdir))
    assert out["remaining"] == []
    cfg = tomli.load(open(tdir / "restart.toml", "rb"))
    assert [[2], ["9"]] not in cfg["current"]["locked"] and len(cfg["current"]["locked"]) == 3


def _order_block(cycle, orders):
    rows = "".join(f"{i:10d} {o:12.6f} {o:12.6f}\n" for i, o in enumerate(orders))
    return f"# Cycle: {cycle}, status: ACC, move: None\n#     Time       Orderp\n{rows}\n"


def test_data_rows_of_invalid_paths_are_found_and_dropped(tmp_path):
    """check_data finds rows of infretis_data whose path (order data in the packed store, released or not) is
    not valid in an ensemble it has weight in; fix_data drops that weight, removes empty rows, keeps a backup."""
    from infretis.tools.designer import repair as R

    tdir = tmp_path / "run"
    (tdir / "load").mkdir(parents=True)
    paths = {
        10: [0.1, 0.25, 0.4, 0.15],          # valid [0+] path (start A, crosses 0.2, back in A)
        11: [0.385, 0.199, 0.058, 0.304],    # like 9591 of mono7_to_free: starts outside A, ends between states
        12: [0.1, 0.25, 0.28, 0.1],          # valid in [0+] (crosses 0.2), not in [1+] (max 0.28 < 0.3)
    }
    order, index, pos = "", "", 0
    for pn, orders in paths.items():
        block = _order_block(pn, orders)
        index += f"P {pn} {pn} ACC {len(orders)} {pos} {pos + len(block)} 0 0 0 0 1 0 0 -\n"
        order += block
        pos += len(block)
    index += "R 11\nA 13 10\n"                # 11 released (its order data stays), 13 an alias of 10
    (tdir / "load" / "order.txt").write_text(order)
    (tdir / "load" / "index.txt").write_text(index)
    (tdir / "infretis.toml").write_text("[simulation]\ninterfaces = [0.2, 0.3, 1.0]\n")

    def row(pn, length, omax, fr):
        w = ["----" if f == "----" else "1.0" for f in fr]
        return f"\t{pn:3d}\t{length:5d}\t{omax:8.5f}\t" + "\t".join(fr) + "\t" + "\t".join(w) + "\t\n"

    data = ("#intf: 0.2,0.3,1.0\n"
            + row(10, 4, 0.4, ["----", "3.0", "2.0"])
            + row(11, 4, 0.385, ["----", "969.0", "----"])
            + row(12, 4, 0.28, ["----", "5.0", "1.5"])
            + row(13, 4, 0.4, ["----", "1.0", "----"]))
    (tdir / "infretis_data_6.txt").write_text(data)

    found = R.check_data(str(tdir))
    assert [(f["path"], f["ensembles"]) for f in found] == [(11, ["001"]), (12, ["002"])]
    assert "starts at 0.385" in found[0]["problem"] and found[0]["weight"] == 969.0
    assert "does not cross" in found[1]["problem"]

    notes = R.fix_data(str(tdir), "T")
    assert len(notes) == 2 and "row removed" in notes[0] and "weight in 002 dropped" in notes[1]
    new = (tdir / "infretis_data_6.txt").read_text().splitlines()
    assert [ln.split("\t")[1].strip() for ln in new[1:]] == ["10", "12", "13"]
    tok12 = new[2].split("\t")
    assert tok12[4:7] == ["----", "5.0", "----"] and tok12[7:10] == ["----", "1.0", "----"]
    assert (tdir / "infretis_data_6.txt.before_repair_T").read_text() == data
    assert R.check_data(str(tdir)) == []
