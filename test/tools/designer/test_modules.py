"""Tests of the designer modules of the roadmap: modules, prefs, network, arrhenius, outsource."""

import os

import numpy as np
import pytest

from infretis.tools.designer import arrhenius as A
from infretis.tools.designer import modules as M
from infretis.tools.designer import network as N
from infretis.tools.designer import outsource as O
from infretis.tools.designer import prefs as P


@pytest.fixture(autouse=True)
def _prefs(tmp_path, monkeypatch):
    monkeypatch.setenv("INFRETISSIMO_PREFS", str(tmp_path / "prefs"))


# ------------------------------------------------------------------ modules

def test_modules_requires_and_pages():
    sys_ = {}
    assert M.pages(sys_) == ["scheme", "md", "retis", "rates"]
    M.set_modules(sys_, ["predictive"])
    assert sys_["modules"] == ["cv", "predictive"]          # required module switched on along
    assert M.pages(sys_) == ["scheme", "md", "retis", "rates", "cv"]     # predictive power lives on the CV page
    assert M.check(["predictive"]) == {"predictive": "needs CVs + free energy"}
    with pytest.raises(ValueError):
        M.set_modules(sys_, ["nonsense"])
    d = {x["id"]: x for x in M.describe(sys_)}
    assert d["cv"]["enabled"] and not d["temperature"]["enabled"]


# ------------------------------------------------------------------ prefs

def _project(path):
    path.mkdir(parents=True)
    (path / "system.json").write_text("{}")
    return str(path)


def test_prefs_start_rules(tmp_path):
    assert P.start_project()["reason"] == "first start"
    a = _project(tmp_path / "a")
    b = _project(tmp_path / "b")
    P.remember(a, page="retis", selection={"run": "A_to_B", "T": None})
    P.remember(b, page="md")
    s = P.start_project()
    assert s["project"] == b and s["page"] == "md"
    s = P.start_project(explicit=a)                          # infretissimo play inside a project
    assert s["project"] == a and s["page"] == "retis" and s["selection"] == {"run": "A_to_B"}
    assert P.start_project(explicit=str(tmp_path))["project"] == b    # not a project: ignored
    os.remove(os.path.join(b, "system.json"))
    s = P.start_project()
    assert s["project"] is None and "gone" in s["reason"]
    assert [r["exists"] for r in P.recent()] == [False, True]
    with pytest.raises(ValueError):
        P.remember(a, page="nope")


def test_prefs_broken_file_and_settings(tmp_path):
    os.makedirs(P.prefs_dir(), exist_ok=True)
    with open(P.prefs_file(), "w") as fh:
        fh.write("{broken")
    assert P.load() == {"last": None, "projects": {}, "settings": {}}
    P.set_setting("outsource_parent", "/x")
    assert P.setting("outsource_parent") == "/x"
    assert P.load()["settings"] == {"outsource_parent": "/x"}


# ------------------------------------------------------------------ network

def _chain(k1, k2, b=1.0):
    st = ["a", "b"]
    ed = [{"source": "a", "target": "b", "rate": k1, "dr": [[b]]}, {"source": "a", "target": "b", "rate": k2, "dr": [[-b]]},
          {"source": "b", "target": "a", "rate": k2, "dr": [[b]]}, {"source": "b", "target": "a", "rate": k1, "dr": [[-b]]}]
    return st, ed


def test_chain_exact_vs_population_weighted():
    st, ed = _chain(3.0, 1.0)
    d = N.diffusion(st, ed)
    assert d["D"][0, 0] == pytest.approx(2 * 3 * 1 / 4)      # 2 k1 k2 b² / (k1 + k2)  (SI)
    assert d["D_pw"][0, 0] == pytest.approx(2.0)              # (k1 + k2) b² / 2
    assert np.allclose(d["drift"], 0)


def test_diffusion_matches_eigenvalue_random_biased_network():
    rng = np.random.default_rng(1)
    st = list("ABCD")
    ed = [{"source": s, "target": t, "rate": rng.uniform(0.5, 2), "dr": rng.normal(size=(rng.integers(1, 4), 3)).tolist()}
          for s in st for t in st for _ in range(2)]
    d = N.diffusion(st, ed)
    assert np.abs(d["drift"]).max() > 0.1
    assert np.allclose(d["D"], N.diffusion_numeric(st, ed, h=1e-4), atol=1e-5)


def test_cubic_vacancy_loops_only():
    # one site class, 12 equivalent neighbours (fcc-like halide sublattice of cubic CsPbX3): D = k a²/... per axis
    a = 1.0
    vecs = [[s1 * a / 2, s2 * a / 2, 0] for s1 in (1, -1) for s2 in (1, -1)]
    vecs += [[s1 * a / 2, 0, s2 * a / 2] for s1 in (1, -1) for s2 in (1, -1)]
    vecs += [[0, s1 * a / 2, s2 * a / 2] for s1 in (1, -1) for s2 in (1, -1)]
    k = 12.0
    res = N.analyse(["V"], [{"source": "V", "target": "V", "rate": k, "dr": vecs}])
    assert res["populations"] == {"V": 1.0}
    D = np.array(res["D"])
    assert np.allclose(D, np.eye(3) * k * (8 * (a / 2) ** 2) / 12 / 2)   # ½ Σ k/12 Δr_x² over 8 vectors with x ≠ 0
    assert np.allclose(D, res["D_pw"])


def test_populations_detailed_balance_mfpt():
    st = ["A", "B", "C"]
    E = {"A": 0.0, "B": 1.0, "C": 0.5}
    ed = []
    for s in st:
        for t in st:
            if s != t:
                ed.append({"source": s, "target": t, "rate": np.exp(-(max(E[s], E[t]) + 2 - E[s]))})
    res = N.analyse(st, ed, kT=1.0)
    p = np.array([res["populations"][s] for s in st])
    assert np.allclose(p, np.exp(-np.array([E[s] for s in st])) / np.exp(-np.array([E[s] for s in st])).sum())
    assert res["free_energy"]["B"] == pytest.approx(1.0)
    assert all(abs(x["flux_ratio"] - 1) < 1e-10 for x in res["detailed_balance"])
    K = N.generator(st, ed)
    tau = N.mfpt(K, [2])
    assert tau[2] == 0 and tau[0] > 0
    # two-state check: MFPT = 1/k
    K2 = N.generator(["x", "y"], [{"source": "x", "target": "y", "rate": 4.0}, {"source": "y", "target": "x", "rate": 1.0}])
    assert N.mfpt(K2, [1])[0] == pytest.approx(0.25)


def test_disconnected_network_reported():
    res = N.analyse(["A", "B", "C"], [{"source": "A", "target": "B", "rate": 1.0}, {"source": "B", "target": "A", "rate": 1.0}])
    assert "problem" in res and len(res["components"]) == 2
    with pytest.raises(ValueError):
        N.analyse(["A"], [{"source": "A", "target": "X", "rate": 1.0}])


def test_bootstrap_errors():
    st, ed = _chain(3.0, 1.0)
    for e in ed:
        e["sigma"] = 0.1 * e["rate"]
    b = N.bootstrap(st, ed, n=200)
    assert 0 < b["D"][0][0] < 0.5
    assert N.tensor_summary(np.diag([1.0, 3.0, 4.0]))["z_over_xy"] == pytest.approx(2.0)


# ------------------------------------------------------------------ arrhenius

def test_arrhenius_recovers_parameters():
    T = np.array([275, 288, 300, 313, 325.0])
    Ea, k0 = 0.25, 1e13
    k = k0 * np.exp(-Ea / (A.KB * T))
    f = A.fit(T, k, sigma=0.05 * k)
    assert f["Ea"] == pytest.approx(Ea, rel=1e-8) and f["k0"] == pytest.approx(k0, rel=1e-6)
    assert f["r2"] == pytest.approx(1.0)
    p = A.predict(f, 600.0)
    assert p["extrapolated"] and p["k"] == pytest.approx(k0 * np.exp(-Ea / (A.KB * 600)), rel=1e-6)
    assert p["k_lo"] < p["k"] < p["k_hi"]
    # noisy data: errors of the right size
    rng = np.random.default_rng(0)
    kn = k * np.exp(rng.normal(0, 0.1, len(T)))
    fn = A.fit(T, kn, sigma=0.1 * kn)
    assert abs(fn["Ea"] - Ea) < 4 * fn["Ea_err"]
    fu = A.fit(T, kn)                       # unweighted: error from the scatter
    assert np.isfinite(fu["Ea_err"]) and not fu["weighted"]
    with pytest.raises(ValueError):
        A.fit([300, 300], [1, 2])


def test_branching():
    pool = A.branching_pooled([0.5, 0.6], [0.1, 0.1])
    assert pool["pi"] == pytest.approx(0.55)
    T = np.array([340, 350, 360, 370, 380.0])
    pi = 1 / (1 + np.exp(-(0.3 - 0.05 / (A.KB * T))))
    f = A.branching_fit(T, pi, sigma=np.full(5, 0.02))
    assert f["dE"] == pytest.approx(0.05, rel=1e-6)


# ------------------------------------------------------------------ outsource

def _no_jobs(_):
    return []


def _make_project(tmp_path, failed=False):
    proj = tmp_path / "home" / "proj"
    (proj / "transitions" / "A_to_B" / "load").mkdir(parents=True)
    (proj / "md" / "A").mkdir(parents=True)
    (proj / "system.json").write_text("{}")
    (proj / "transitions" / "A_to_B" / "load" / "traj.txt").write_text("x" * 1000)
    os.symlink("A_to_B", proj / "transitions" / "alias")
    if failed:
        (proj / "transitions_failed" / "old").mkdir(parents=True)
    return proj


@pytest.mark.parametrize("force_copy", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_outsource_only_runs_and_back(tmp_path, monkeypatch, force_copy, failed):
    proj = _make_project(tmp_path, failed)
    target = tmp_path / "big" / "proj_runs"
    monkeypatch.setattr(O, "MARGIN_BYTES", 0)
    assert O.suggestion(str(proj)) == ""
    pl = O.plan(str(proj), str(target), jobs_fn=_no_jobs)
    assert pl["problems"] == []
    assert [m["dir"] for m in pl["moves"]] == ["transitions", "transitions_failed"]
    assert pl["moves"][1]["create"] is (not failed)
    res = O.outsource(str(proj), str(target), jobs_fn=_no_jobs, force_copy=force_copy)
    assert res["moved"][0]["how"] == ("copy" if force_copy else "rename")
    # only the runs moved: the project folder, system.json and md/ stay
    assert not proj.is_symlink() and (proj / "system.json").is_file() and not (proj / "md").is_symlink()
    for d in ("transitions", "transitions_failed"):
        assert (proj / d).is_symlink() and os.path.realpath(proj / d) == str(target / d)
    assert (proj / "transitions" / "A_to_B" / "load" / "traj.txt").read_text() == "x" * 1000
    assert os.path.islink(target / "transitions" / "alias")
    # putting a run aside stays a rename on the target storage
    os.rename(proj / "transitions" / "A_to_B", proj / "transitions_failed" / "A_to_B_1")
    assert (target / "transitions_failed" / "A_to_B_1" / "load" / "traj.txt").exists()
    st = O.status(str(proj))
    assert st["outsourced"] and st["target"] == str(target)
    assert O.suggestion(str(proj)) == str(tmp_path / "big" / "proj")
    assert "already" in " ".join(O.plan(str(proj), str(target), jobs_fn=_no_jobs)["problems"])
    assert "already" in " ".join(O.plan(str(proj), str(tmp_path / "other"), jobs_fn=_no_jobs)["problems"])
    O.bring_back(str(proj), jobs_fn=_no_jobs, force_copy=force_copy)
    for d in ("transitions", "transitions_failed"):
        assert (proj / d).is_dir() and not (proj / d).is_symlink()
    assert (proj / "transitions_failed" / "A_to_B_1" / "load" / "traj.txt").exists()
    assert not target.exists()                       # emptied outsource folder removed


def test_outsource_moves_cwd(tmp_path, monkeypatch):
    proj = _make_project(tmp_path)
    target = tmp_path / "big" / "runs"
    monkeypatch.setattr(O, "MARGIN_BYTES", 0)
    monkeypatch.chdir(proj / "transitions" / "A_to_B")
    O.outsource(str(proj), str(target), jobs_fn=_no_jobs, force_copy=True)
    assert os.path.realpath(os.getcwd()) == str(target / "transitions" / "A_to_B")


def test_outsource_refuses(tmp_path, monkeypatch):
    proj = _make_project(tmp_path)
    target = tmp_path / "big" / "runs"
    p = lambda t, **kw: " ".join(O.plan(str(proj), t, jobs_fn=kw.get("jobs_fn", _no_jobs))["problems"])
    assert "enter the folder" in p("")
    assert "absolute" in p("relative/path")
    assert "inside the project" in p(str(proj / "md" / "x"))
    assert "SLURM" in p(str(target), jobs_fn=lambda q: [{"job": "42", "name": "x", "state": "RUNNING", "workdir": q}])
    (target / "transitions").mkdir(parents=True)
    assert "exists already" in p(str(target))
    assert "not a designer project" in " ".join(O.plan(str(tmp_path), str(target), jobs_fn=_no_jobs)["problems"])
    monkeypatch.setattr(O, "space", lambda q: {"path": q, "free": 10, "total": 100, "inodes_total": 0, "inodes_free": 0})
    assert "not enough room" in p(str(tmp_path / "big" / "runs2"))
    with pytest.raises(ValueError):
        O.outsource(str(proj), str(tmp_path / "big" / "runs2"), jobs_fn=_no_jobs)
    assert not (proj / "transitions").is_symlink()
    with pytest.raises(ValueError):
        O.bring_back(str(proj), jobs_fn=_no_jobs)


def test_space_warning(monkeypatch, tmp_path):
    monkeypatch.setattr(O, "space", lambda p: {"free": 1 << 30, "total": 200 << 30, "inodes_total": 100, "inodes_free": 50})
    assert "nearly full" in O.warning(str(tmp_path))
    monkeypatch.setattr(O, "space", lambda p: {"free": 100 << 30, "total": 200 << 30, "inodes_total": 100, "inodes_free": 50})
    assert O.warning(str(tmp_path)) == ""


# ------------------------------------------------------------------ free energy of the states (Rates page)

from infretis.tools.designer import state_network as SN  # noqa: E402


def _sn_system(names, arrows):
    states = [{"id": f"s{i}", "name": n} for i, n in enumerate(names)]
    ids = {n: f"s{i}" for i, n in enumerate(names)}
    trans = [{"id": f"t{i}", "from": ids[a], "targets": [ids[x] for x in b]} for i, (a, b) in enumerate(arrows)]
    return {"states": states, "transitions": trans}


def _sn_run(i, frm, to, rate=None, rel=0.1, **kw):
    v = {"transition": f"t{i}", "from": frm, "to": to, "exists": True, "started": True}
    if rate is not None:
        v["rate"] = {"per_phase_point": rate, "per_time": rate * 100, "time_unit": "ps", "rel_err": rel}
    v.update(kw)
    return v


def test_state_free_energies_from_boltzmann_rates():
    E = {"A": 0.0, "B": 2.0, "C": 1.0}
    arrows = [(a, [b]) for a in E for b in E if a != b]
    status = {f"{a}_to_{b[0]}": _sn_run(i, a, b, np.exp(-(max(E[a], E[b[0]]) + 3 - E[a])))
              for i, (a, b) in enumerate(arrows)}
    r = SN.analyse_states(_sn_system(list(E), arrows), status)
    assert r["complete"] and r["missing"] == [] and r["rate_unit"] == "ps"
    g = r["groups"][0]
    for s, e in E.items():
        assert g["F"][s] == pytest.approx(e, abs=1e-9)
        assert 0 < g["F_err"]["B"] < 1
    assert all(abs(d["flux_ratio"] - 1) < 1e-9 for d in g["detailed_balance"])
    assert {(p["a"], p["b"]): p["dF"] for p in r["pairs"]}[("A", "B")] == pytest.approx(2.0)


def test_state_free_energies_branching_and_incomplete():
    arrows = [("A", ["B", "C"]), ("B", ["A"]), ("C", ["A"]), ("A", ["D"])]
    status = {
        "A_any": _sn_run(0, "A", ["B", "C"], 3.0, end_states={"weighted_fractions": {"B": 1 / 3, "C": 2 / 3}}),
        "B_to_A": _sn_run(1, "B", ["A"], 1.0),
        "C_to_A": _sn_run(2, "C", ["A"], 0.0),            # no path at lambda_B yet
        "A_to_D": _sn_run(3, "A", ["D"], None, excluded=False, started=False),
    }
    r = SN.analyse_states(_sn_system(["A", "B", "C", "D"], arrows), status)
    assert not r["complete"]
    edges = {(e["source"], e["target"]): e["rate"] for e in r["edges"]}
    assert edges == {("A", "B"): pytest.approx(100.0), ("A", "C"): pytest.approx(200.0), ("B", "A"): pytest.approx(100.0)}   # per time
    assert [g["states"] for g in r["groups"]] == [["A", "B"]]
    assert r["groups"][0]["F"] == {"A": pytest.approx(0.0), "B": pytest.approx(0.0)}
    assert sorted(r["isolated"]) == ["C", "D"]
    reasons = {m["arrow"]: m["reason"] for m in r["missing"]}
    assert reasons == {"C → A": "no path has reached λ_B yet", "A → D": "not started"}
    # an arrow that does not occur is not missing
    status["A_to_D"]["excluded"] = True
    assert "A → D" not in {m["arrow"] for m in SN.analyse_states(_sn_system(["A", "B", "C", "D"], arrows), status)["missing"]}


# ------------------------------------------------------------------ landing page endpoints

def test_home_start_remember_endpoints(tmp_path):
    from infretis.tools.designer import server as S

    proj = _project(tmp_path / "p1")
    (tmp_path / "p1" / "transitions" / "A_to_B").mkdir(parents=True)
    (tmp_path / "p1" / "transitions" / "A_to_B" / "infretis.toml").write_text("")
    assert S.api_start({})["reason"] == "first start"
    assert S.api_remember({"project": str(tmp_path), "page": "md"}) == {"remembered": False}   # not a project
    assert S.api_remember({"project": proj, "page": "retis", "selection": {"run": "A_to_B", "state": None}})["remembered"]
    st = S.api_start({})
    assert st["project"] == proj and st["page"] == "retis" and st["selection"] == {"run": "A_to_B"}
    h = S.api_home(str(tmp_path))
    assert h["recent"][0]["name"] == "p1" and h["recent"][0]["runs"] == 1 and h["recent"][0]["exists"]
    S.api_forget({"project": proj})
    assert S.api_home(str(tmp_path))["recent"] == []


# ------------------------------------------------------------------ temperature series

def _ts_project(tmp_path, engine=None):
    import json as _json

    base = tmp_path / "proj"
    base.mkdir()
    sysd = {"name": "proj", "workdir": str(base),
            "engine": engine or {"class": "lammps", "settings": {"atom_style": "oxdna", "temperature": 0.1}},
            "settings": {}, "states": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
            "transitions": [{"id": "t1", "from": "a", "targets": ["b"]}, {"id": "t2", "from": "b", "targets": ["a"]}]}
    (base / "system.json").write_text(_json.dumps(sysd))
    return str(base)


def test_temperature_members_and_arrhenius_series(tmp_path):
    from infretis.tools.designer import temperature as TS

    base = _ts_project(tmp_path)
    made = TS.add_members(base, [0.09, 0.11])
    assert [m["name"] for m in made] == ["T0.09", "T0.11"]
    assert [m["T"] for m in TS.members(base)] == [0.09, 0.1, 0.11]
    assert TS.base_of(made[0]["workdir"]) == base and TS.base_of(base) == base
    with pytest.raises(ValueError):
        TS.add_members(base, [0.1])                       # the project's own temperature
    with pytest.raises(ValueError):
        TS.add_members(made[0]["workdir"], [0.2])         # only in the project itself
    assert "temperature" in TS._load(base)["modules"]
    assert not TS.kelvin(TS._load(base))
    # rates: A->B with E_a/k_B = 2 (reduced), B->A with 1, prefactors 1e3 and 1e2
    import json as _json

    def status_fn(system, workdir):
        T = TS.engine_T(system)
        k = {"A": 1e3 * np.exp(-2.0 / T), "B": 1e2 * np.exp(-1.0 / T)}
        out = {}
        for frm, to, i in (("A", "B", 1), ("B", "A", 2)):
            out[f"{frm}_to_{to}"] = {"transition": f"t{i}", "from": frm, "to": [to], "exists": True, "started": True,
                                     "rate": {"per_phase_point": k[frm], "per_time": k[frm], "time_unit": "tu", "rel_err": 0.05}}
        return out

    r = TS.series(base, at=0.2, status_fn=status_fn)
    fits = {(a["source"], a["target"]): a["fit"] for a in r["arrows"]}
    assert fits[("A", "B")]["Ea_over_kB"] == pytest.approx(2.0, rel=1e-6)
    assert fits[("B", "A")]["k0"] == pytest.approx(1e2, rel=1e-6)
    assert fits[("A", "B")]["Ea_kTbase"] == pytest.approx(20.0, rel=1e-6)
    assert "Ea_eV" not in fits[("A", "B")]
    # free energy at each T: F(B) - F(A) = -ln(k_AB / k_BA) = (2 - 1)/T - ln 10
    for T in (0.09, 0.1, 0.11):
        g = r["fe"][TS.fmt_T(T)]["groups"][0]
        assert g["F"]["B"] - g["F"]["A"] == pytest.approx(1.0 / T - np.log(10), abs=1e-6)
    pa = {(p["source"], p["target"]): p for p in r["at"]["rates"]}
    assert pa[("A", "B")]["k"] == pytest.approx(1e3 * np.exp(-2.0 / 0.2), rel=1e-6) and pa[("A", "B")]["extrapolated"]
    g = r["at"]["fe"]["groups"][0]
    assert g["F"]["B"] - g["F"]["A"] == pytest.approx(1.0 / 0.2 - np.log(10), abs=1e-6)


def test_temperature_palette_reaches_every_member(tmp_path):
    from infretis.tools.designer import generate as gen
    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS

    base = _ts_project(tmp_path)
    made = TS.add_members(base, [0.09, 0.11])
    open_member = TS._load(made[0]["workdir"])
    r = S.api_temperature_palette({"system": open_member, "palette": "viridis"}, base)
    assert sorted(r["written"]) == sorted([base, made[1]["workdir"]])      # the open one is saved by the page
    assert TS._load(base)["temperature_palette"] == "viridis"
    assert TS._load(made[1]["workdir"])["temperature_palette"] == "viridis"
    assert "temperature_palette" not in TS._load(made[0]["workdir"])
    assert S.api_temperature_palette({"system": open_member, "palette": "viridis"}, base)["written"] == []
    with pytest.raises(ValueError):
        S.api_temperature_palette({"system": open_member, "palette": "../x"}, base)
    # the colour keys of the page survive normalize and the save
    sysd = TS._load(base)
    sysd["palette"] = {"hue": 211}
    sysd["states"][0]["color"] = "#12ab34"
    S.api_system_save(gen.normalize(sysd), base)
    back = S.api_system_load(base)["system"]
    assert back["palette"] == {"hue": 211} and back["states"][0]["color"] == "#12ab34"
    assert back["temperature_palette"] == "viridis"


def test_home_colours_and_series_grouping(tmp_path):
    import json as _json

    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS

    base = _ts_project(tmp_path)
    sysd = TS._load(base)
    sysd.update({"palette": {"hue": 211}, "page_color": "#f0f4ff", "temperature_palette": "viridis"})
    with open(os.path.join(base, "system.json"), "w", encoding="utf-8") as fh:
        _json.dump(sysd, fh)
    f = S._project_facts(base, [])
    assert f["palette"] == {"hue": 211} and f["page_color"] == "#f0f4ff" and f["temperature_palette"] == "viridis"
    made = TS.add_members(base, [0.12, 0.09])
    assert S._project_facts(made[0]["workdir"], [])["temperature_of"] == base
    single = tmp_path / "single"
    single.mkdir()
    (single / "system.json").write_text(_json.dumps({"states": [], "transitions": [], "engine": {"class": "ase"}}))
    (single / "transitions" / "a_to_b").mkdir(parents=True)
    (single / "transitions" / "a_to_b" / "infretis.toml").write_text("")
    (tmp_path / "proj" / "temperatures" / "T0.12" / "transitions" / "x").mkdir(parents=True)
    (tmp_path / "proj" / "temperatures" / "T0.12" / "transitions" / "x" / "infretis.toml").write_text("")
    rec = [{"path": made[0]["workdir"], "exists": True, "seen": 30, "page": "md"},   # newest: T = 0.12
           {"path": str(single), "exists": True, "seen": 20},
           {"path": base, "exists": True, "seen": 10},
           {"path": str(tmp_path / "gone"), "exists": False, "seen": 5}]
    for r in rec:
        if r["exists"]:
            r.update(S._project_facts(r["path"], []))
    out = S.group_series(rec, [])
    assert [r["path"] for r in out] == [base, str(single), str(tmp_path / "gone")]   # no member twice
    ser = out[0]
    assert ser["series"] and ser["last"] == made[0]["workdir"] and ser["seen"] == 30 and ser["page"] == "md"
    assert [m["T"] for m in ser["members"]] == [0.09, 0.1, 0.12]
    assert ser["temperature_palette"] == "viridis" and ser["palette"] == {"hue": 211} and ser["T_unit"] == ""
    assert ser["runs"] == 1 and [m["runs"] for m in ser["members"]] == [0, 0, 1]
    assert [m["seen"] for m in ser["members"]] == [None, 10, 30]
    assert "series" not in out[1] and out[1]["runs"] == 1


def test_apply_settings_to_all_temperatures(tmp_path):
    import json as _json

    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS

    base = _ts_project(tmp_path)
    sysd = TS._load(base)
    sysd.update({"settings": {"workers": 4, "maxlength": 1000}, "palette": {"hue": 10}, "temperature_palette": "viridis"})
    sysd["engine"]["files"] = {"ff": "old force field"}
    with open(os.path.join(base, "system.json"), "w", encoding="utf-8") as fh:
        _json.dump(sysd, fh)
    m09, m11 = [m["workdir"] for m in TS.add_members(base, [0.09, 0.11])]
    src = TS._load(m09)                                        # apply from a member
    src["settings"] = {"workers": 16, "maxlength": 5000, "slurm_time": "48:00:00"}
    src["engine"]["settings"]["salt"] = 0.5
    src["engine"]["files"] = {"ff": "new force field"}
    src["palette"] = {"hue": 99, "color": "#123456"}
    src["states"] = []                                          # the drawing is never copied
    before = {d: TS._load(d) for d in (base, m11)}
    dry = S.api_apply_settings_temperatures({"system": src, "dry": True}, base)
    assert {d: TS._load(d) for d in (base, m11)} == before      # a dry run writes nothing
    assert dry["changed"] == 2 and dry["source_T"] == 0.09 and sorted(x["T"] for x in dry["members"]) == [0.1, 0.11]
    keys = {x["T"]: {c["key"]: (c["old"], c["new"]) for c in x["changes"]} for x in dry["members"]}
    assert keys[0.1]["settings.workers"] == ("4", "16") and keys[0.1]["settings.slurm_time"] == (None, "48:00:00")
    assert keys[0.11]["engine.settings.salt"] == (None, "0.5") and keys[0.11]["engine.files.ff"] == ("new force field"[:0] + "old force field", "new force field")
    assert not any(k.endswith(".temperature") for k in keys[0.1]) and not any(k.startswith(("palette", "states", "name")) for k in keys[0.1])
    S.api_apply_settings_temperatures({"system": src, "dry": False}, base)
    for d, T in ((base, 0.1), (m11, 0.11)):
        s = TS._load(d)
        assert s["settings"] == src["settings"] and s["engine"]["files"] == {"ff": "new force field"}
        assert s["engine"]["settings"]["salt"] == 0.5 and s["engine"]["settings"]["temperature"] == T
        assert s["name"] == before[d]["name"] and s["workdir"] == before[d]["workdir"] and s.get("temperature_of") == before[d].get("temperature_of")
        assert s["palette"] == before[d]["palette"] and s["temperature_palette"] == "viridis" and len(s["states"]) == 2
    assert "settings" not in TS._load(m09) or TS._load(m09)["settings"] != src["settings"]   # the open one: saved by the page
    again = S.api_apply_settings_temperatures({"system": src, "dry": True}, base)
    assert again["changed"] == 0 and all(not x["changes"] for x in again["members"])
    single = tmp_path / "single"
    single.mkdir()
    (single / "system.json").write_text(_json.dumps({"engine": {"class": "lammps", "settings": {"atom_style": "oxdna", "temperature": 0.1}}, "states": [], "transitions": []}))
    with pytest.raises(ValueError):
        S.api_apply_settings_temperatures({"system": {"workdir": str(single), "states": [], "transitions": []}}, str(single))


def test_run_all_temperatures(tmp_path, monkeypatch):
    import json as _json

    from infretis.tools.designer import generate as G
    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS
    from infretis.tools.designer.ops import candidates, choose
    from infretis.tools.designer.xyz import parse_xyz

    xa = "3\nstate A\nH 0 0 0\nH 0.74 0 0\nH 5 0 0\n"
    xb = "3\nstate B\nH 0 0 0\nH 3.0 0 0\nH 5 0 0\n"
    c, cr = candidates(parse_xyz(xa), parse_xyz(xb)), candidates(parse_xyz(xb), parse_xyz(xa))
    base = tmp_path / "proj"
    base.mkdir()
    sysd = {"name": "proj", "workdir": str(base), "engine": {"class": "turtlemd", "settings": {"temperature": 1.0}, "files": {}},
            "settings": {"workers": 1, "steps_per_iter": [10, 20], "auto_probe": "no"},
            "states": [{"id": "s1", "name": "bound", "x": 0, "y": 0, "xyz": xa, "natoms": 3},
                       {"id": "s2", "name": "free", "x": 1, "y": 0, "xyz": xb, "natoms": 3}],
            "transitions": [{"id": "t1", "from": "s1", "targets": ["s2"], "op": choose(c), "candidates": c, "probe": {}},
                            {"id": "t2", "from": "s2", "targets": ["s1"], "op": choose(cr), "candidates": cr, "probe": {}}]}
    (base / "system.json").write_text(_json.dumps(sysd))
    cold, warm = [m["workdir"] for m in TS.add_members(str(base), [0.8, 1.2])]
    G.generate(TS._load(str(base)), str(base))          # T = 1.0: generated, nothing started
    G.generate(TS._load(cold), cold)                     # T = 0.8: generated; its sbatch fails below
    # T = 1.2: never generated
    submitted = {}
    calls = []

    def sbatch(script, cwd, extra=None):
        if "T0.8" in cwd:
            raise RuntimeError("sbatch: error: cluster down")
        calls.append((os.path.relpath(cwd, str(tmp_path)), script))
        submitted[os.path.realpath(cwd)] = 100 + len(calls)
        return 100 + len(calls), f"submitted job {100 + len(calls)}"

    running = {os.path.realpath(os.path.join(str(base), "transitions", "free_to_bound")): 7}   # already queued
    monkeypatch.setattr(S, "_sbatch", sbatch)
    monkeypatch.setattr(G, "job_active", lambda folder: (lambda j: {"job": j, "state": "PENDING"} if j else None)(
        running.get(os.path.realpath(str(folder))) or submitted.get(os.path.realpath(str(folder)))))
    open_sys = TS._load(str(base))
    plan = S.api_run_all_temperatures({"system": open_sys, "what": "retis", "dry": True}, str(base))
    by_T = {m["T"]: m for m in plan["members"]}
    assert [m["T"] for m in plan["members"]] == [0.8, 1.0, 1.2] and calls == []
    assert by_T[0.8]["actions"] == ["2 MD jobs", "2 RETIS runs"]
    assert by_T[1.0]["actions"] == ["2 MD jobs", "1 RETIS run"] and by_T[1.0]["open"]       # free_to_bound is queued
    assert by_T[1.2]["actions"] == ["generate", "2 MD jobs", "2 RETIS runs"]
    assert not os.path.isdir(os.path.join(warm, "transitions"))                             # a dry run writes nothing
    md_plan = S.api_run_all_temperatures({"system": open_sys, "what": "md", "dry": True}, str(base))
    assert [m["actions"] for m in md_plan["members"]] == [["2 MD jobs"], ["2 MD jobs"], ["generate", "2 MD jobs"]]
    # only the selected temperatures
    r = S.api_run_all_temperatures({"system": open_sys, "what": "retis", "members": [str(base)]}, str(base))
    assert [m["T"] for m in r["members"]] == [1.0] and {c[0] for c in calls} == {"proj/md/bound", "proj/md/free", "proj/transitions/bound_to_free"}
    assert all("submitted job" in s for s in r["members"][0]["submitted"]) and len(r["members"][0]["submitted"]) == 3
    calls.clear()
    r = S.api_run_all_temperatures({"system": open_sys, "what": "retis"}, str(base))
    by_T = {m["T"]: m for m in r["members"]}
    assert "cluster down" in by_T[0.8]["error"]                                              # one error ...
    assert by_T[1.0]["submitted"] == [] and not by_T[1.0]["error"]                           # ... queued / submitted: skipped
    assert by_T[1.2]["submitted"][0].startswith("generated") and len(by_T[1.2]["submitted"]) == 5   # ... the rest goes on
    assert {c[0] for c in calls} == {"proj/temperatures/T1.2/md/bound", "proj/temperatures/T1.2/md/free",
                                     "proj/temperatures/T1.2/transitions/bound_to_free", "proj/temperatures/T1.2/transitions/free_to_bound"}
    with pytest.raises(ValueError):
        S.api_run_all_temperatures({"system": open_sys, "what": "everything"}, str(base))


def test_apply_settings_selected_temperatures_only(tmp_path):
    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS

    base = _ts_project(tmp_path)
    m09, m11 = [m["workdir"] for m in TS.add_members(base, [0.09, 0.11])]
    src = TS._load(m09)
    src["settings"] = {"workers": 32}
    r = S.api_apply_settings_temperatures({"system": src, "members": [m11]}, base)
    assert [m["T"] for m in r["members"]] == [0.11] and r["changed"] == 1
    assert TS._load(m11)["settings"] == {"workers": 32} and TS._load(base)["settings"] == {}



def _runall_series(tmp_path):
    import json as _json

    from infretis.tools.designer import temperature as TS
    from infretis.tools.designer.ops import candidates, choose
    from infretis.tools.designer.xyz import parse_xyz

    xa = "3\nstate A\nH 0 0 0\nH 0.74 0 0\nH 5 0 0\n"
    xb = "3\nstate B\nH 0 0 0\nH 3.0 0 0\nH 5 0 0\n"
    c, cr = candidates(parse_xyz(xa), parse_xyz(xb)), candidates(parse_xyz(xb), parse_xyz(xa))
    base = tmp_path / "proj"
    base.mkdir()
    sysd = {"name": "proj", "workdir": str(base), "engine": {"class": "turtlemd", "settings": {"temperature": 1.0}, "files": {}},
            "settings": {"workers": 1, "steps_per_iter": [10, 20], "auto_probe": "no"},
            "states": [{"id": "s1", "name": "bound", "x": 0, "y": 0, "xyz": xa, "natoms": 3},
                       {"id": "s2", "name": "free", "x": 1, "y": 0, "xyz": xb, "natoms": 3}],
            "transitions": [{"id": "t1", "from": "s1", "targets": ["s2"], "op": choose(c), "candidates": c, "probe": {}},
                            {"id": "t2", "from": "s2", "targets": ["s1"], "op": choose(cr), "candidates": cr, "probe": {}}]}
    (base / "system.json").write_text(_json.dumps(sysd))
    cold, warm = [m["workdir"] for m in TS.add_members(str(base), [0.8, 1.2])]
    return str(base), cold, warm


def test_stop_all_temperatures(tmp_path, monkeypatch):
    import subprocess as _sp

    from infretis.tools.designer import generate as G
    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS

    base, cold, warm = _runall_series(tmp_path)
    for d in (os.path.join(base, "md", "bound"), os.path.join(base, "transitions", "bound_to_free"),
              os.path.join(cold, "transitions", "free_to_bound"), os.path.join(warm, "md", "free")):
        os.makedirs(d)
    jobs = {os.path.join(base, "md", "bound"): 11, os.path.join(base, "transitions", "bound_to_free"): 12,
            os.path.join(cold, "transitions", "free_to_bound"): 21, os.path.join(warm, "md", "free"): 31}
    linked = hasattr(S, "_stop_linked")     # linked runs (linked_runs.toml): stopped by their own stop command
    stopfile = tmp_path / "stopped.txt"
    if linked:
        os.makedirs(os.path.join(warm, "transitions"), exist_ok=True)
        for wd, name in ((cold, "prod_a"), (warm, "prod_b")):
            target = tmp_path / "production" / name
            target.mkdir(parents=True)
            os.symlink(str(target), os.path.join(wd, "transitions", name))
        with open(os.path.join(cold, "linked_runs.toml"), "w", encoding="utf-8") as fh:
            fh.write(f'stop = "echo {{job}} >> {stopfile}"\n')
        jobs[os.path.join(cold, "transitions", "prod_a")] = 22
        jobs[os.path.join(warm, "transitions", "prod_b")] = 32     # no linked_runs.toml in T1.2: left alone
    real = {os.path.realpath(k): v for k, v in jobs.items()}
    gone = set()
    monkeypatch.setattr(G, "job_active", lambda folder: (lambda j: {"job": j, "state": "RUNNING"} if j and j not in gone else None)(
        real.get(os.path.realpath(str(folder))) or jobs.get(str(folder))))
    cancelled = []
    run0 = _sp.run

    def fake_run(cmd, *a, **k):
        if isinstance(cmd, list) and cmd and cmd[0] == "scancel":
            if "31" in cmd:
                return _sp.CompletedProcess(cmd, 1, "", "scancel: error: slurm down")
            cancelled.extend(int(x) for x in cmd[1:])
            gone.update(int(x) for x in cmd[1:])
            return _sp.CompletedProcess(cmd, 0, "", "")
        return run0(cmd, *a, **k)

    monkeypatch.setattr(_sp, "run", fake_run)
    open_sys = TS._load(base)
    plan = S.api_run_all_temperatures({"system": open_sys, "what": "stop", "dry": True}, base)
    by_T = {m["T"]: m for m in plan["members"]}
    assert [m["T"] for m in plan["members"]] == [0.8, 1.0, 1.2] and cancelled == []
    assert by_T[1.0]["actions"] == ["MD bound: job 11 (running)", "bound_to_free: job 12 (running)"]
    assert by_T[0.8]["actions"][0] == "free_to_bound: job 21 (running)"
    if linked:
        assert by_T[0.8]["actions"][1:] == ["prod_a: job 22 (running)"]
        assert by_T[1.2]["actions"] == ["MD free: job 31 (running)"] and "prod_b" in by_T[1.2]["blockers"][0]
    # only the selected temperatures; the linked run by its stop command, never scancel
    r = S.api_run_all_temperatures({"system": open_sys, "what": "stop", "members": [cold]}, base)
    assert [m["T"] for m in r["members"]] == [0.8] and cancelled == [21] and not r["members"][0]["error"]
    if linked:
        assert stopfile.read_text().split() == ["22"] and "22" in r["members"][0]["submitted"][0]
    # an error in one temperature does not stop the others
    r = S.api_run_all_temperatures({"system": open_sys, "what": "stop", "members": [base, warm]}, base)
    by_T = {m["T"]: m for m in r["members"]}
    assert "slurm down" in by_T[1.2]["error"] and sorted(cancelled) == [11, 12, 21] and not by_T[1.0]["error"]
    assert 32 not in cancelled


def test_restart_all_temperatures(tmp_path, monkeypatch):
    from infretis.tools.designer import generate as G
    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS

    base, cold, warm = _runall_series(tmp_path)
    G.generate(TS._load(base), base)
    G.generate(TS._load(cold), cold)
    for wd in (base, cold):
        for run in ("bound_to_free", "free_to_bound"):
            open(os.path.join(wd, "transitions", run, "restart.toml"), "w").close()
    calls = []
    submitted = {}

    def sbatch(script, cwd, extra=None):
        calls.append(os.path.relpath(cwd, str(tmp_path)))
        submitted[os.path.realpath(cwd)] = 200 + len(calls)
        return 200 + len(calls), f"submitted job {200 + len(calls)}"

    running = {os.path.realpath(os.path.join(base, "transitions", "free_to_bound")): 9}   # queued: left alone
    monkeypatch.setattr(S, "_sbatch", sbatch)
    monkeypatch.setattr(S, "_never_starts", lambda job: "")
    monkeypatch.setattr(G, "job_active", lambda folder: (lambda j: {"job": j, "state": "PENDING"} if j else None)(
        running.get(os.path.realpath(str(folder))) or submitted.get(os.path.realpath(str(folder)))))
    open_sys = TS._load(base)
    plan = S.api_run_all_temperatures({"system": open_sys, "what": "restart", "dry": True}, base)
    by_T = {m["T"]: m for m in plan["members"]}
    assert by_T[0.8]["actions"] == ["bound_to_free", "free_to_bound"]
    assert by_T[1.0]["actions"] == ["bound_to_free"]
    assert by_T[1.2]["actions"] == [] and not by_T[1.2]["error"] and calls == []
    r = S.api_run_all_temperatures({"system": open_sys, "what": "restart", "members": [base]}, base)
    assert [m["T"] for m in r["members"]] == [1.0]
    assert r["members"][0]["submitted"] and r["members"][0]["submitted"][-1].startswith("restart bound_to_free: submitted job")
    assert "proj/transitions/bound_to_free" in calls and not any("T0.8" in c for c in calls)
    assert "proj/transitions/free_to_bound" not in calls


def test_complete_path(tmp_path, monkeypatch):
    from infretis.tools.designer import pathcomplete as PC

    a = tmp_path / "a"
    for d in ("Alpha", "alps", "beta", ".hidden", "run2", "run10", "xal"):
        (a / d).mkdir(parents=True)
    (a / "alps" / "system.json").write_text("{}")
    (a / "file.txt").write_text("x")
    (a / "falcon.txt").write_text("x")
    os.symlink(str(a / "Alpha"), str(a / "al_link"))
    r = PC.complete(str(a) + "/al", str(tmp_path))
    names = [e["name"] for e in r["entries"]]
    assert names == ["al_link", "Alpha", "alps", "xal"]                   # prefix matches (any case) first, then substring
    assert r["folder"] == str(a) and r["typed_dir"] == str(a) + "/" and r["prefix"] == "al" and not r["error"]
    by = {e["name"]: e for e in r["entries"]}
    assert by["alps"]["is_project"] and not by["Alpha"]["is_project"] and by["al_link"]["link"] and by["al_link"]["dir"]
    assert [e["name"] for e in PC.complete(str(a) + "/f", str(tmp_path))["entries"]] == []            # folders only
    assert [e["name"] for e in PC.complete(str(a) + "/f", str(tmp_path), dirs_only=False)["entries"]] == ["falcon.txt", "file.txt"]
    assert ".hidden" not in [e["name"] for e in PC.complete(str(a) + "/", str(tmp_path))["entries"]]
    assert [e["name"] for e in PC.complete(str(a) + "/.", str(tmp_path))["entries"]] == [".hidden"]
    assert [e["name"] for e in PC.complete(str(a) + "/run", str(tmp_path))["entries"]] == ["run2", "run10"]   # natural order
    capped = PC.complete(str(a) + "/", str(tmp_path), limit=3)
    assert len(capped["entries"]) == 3 and capped["more"] == 4
    # ~ and $VARS, relative paths from the base
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("DEMO_SPACE", str(a))
    r = PC.complete("~/a/be", "/nonexistent")
    assert r["folder"] == str(a) and [e["name"] for e in r["entries"]] == ["beta"] and r["typed_dir"] == "~/a/"
    assert [e["name"] for e in PC.complete("~", "/")["entries"]] == ["a"] and PC.complete("~", "/")["typed_dir"] == "~/"
    assert [e["name"] for e in PC.complete("$DEMO_SPACE/be", "/")["entries"]] == ["beta"]
    assert [e["name"] for e in PC.complete("a/xa", str(tmp_path))["entries"]] == ["xal"]
    # a folder that does not exist; the status of the whole path
    r = PC.complete(str(tmp_path / "nope" / "x"), str(tmp_path))
    assert r["entries"] == [] and "no such folder" in r["error"] and r["status"] == "new" and r["text"] == "will be created"
    assert PC.complete(str(a / "alps"), str(tmp_path))["status"] == "project"
    assert PC.complete(str(a / "beta"), str(tmp_path))["text"] == "exists"
    assert PC.complete(str(a / "file.txt"), str(tmp_path))["status"] == "file"


def test_complete_path_api_shortcuts(tmp_path, monkeypatch):
    import getpass

    from infretis.tools.designer import pathcomplete as PC
    from infretis.tools.designer import server as S

    monkeypatch.setenv("INFRETISSIMO_PREFS", str(tmp_path / "prefs"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for v in PC.PROJECT_VARS:
        monkeypatch.delenv(v, raising=False)
    (tmp_path / "home").mkdir()
    roots = tmp_path / "projroot"
    (roots / f"phys-{getpass.getuser()}").mkdir(parents=True)
    (roots / "someone-else").mkdir()
    monkeypatch.setattr(PC, "PROJECT_ROOTS", (str(roots),))
    start = tmp_path / "start"
    (start / "proj").mkdir(parents=True)
    (start / "proj" / "system.json").write_text("{}")
    r = S.api_complete_path({"path": "", "base": str(start / "proj"), "shortcuts": True}, str(start))
    sc = {s["label"]: s["path"] for s in r["shortcuts"]}
    assert sc["~ home"] == str(tmp_path / "home") and sc["open project"] == str(start / "proj") and sc["start folder"] == str(start)
    assert sc["project space"] == str(roots / f"phys-{getpass.getuser()}") and "someone-else" not in str(r["shortcuts"])
    assert [e["name"] for e in r["entries"]] == []                    # empty path: the open project's folder, no subfolders
    r = S.api_complete_path({"path": "pr", "base": "/does/not/exist"}, str(start))      # relative: from the start folder
    assert [(e["name"], e["is_project"]) for e in r["entries"]] == [("proj", True)] and "shortcuts" not in r


def test_outsource_temperatures(tmp_path, monkeypatch):
    from infretis.tools.designer import outsource as O
    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS

    monkeypatch.setenv("INFRETISSIMO_PREFS", str(tmp_path / "prefs"))
    base = _ts_project(tmp_path)
    m09, m11 = [m["workdir"] for m in TS.add_members(base, [0.09, 0.11])]
    for wd in (base, m09, m11):
        os.makedirs(os.path.join(wd, "transitions", "A_to_B"))
        with open(os.path.join(wd, "transitions", "A_to_B", "restart.toml"), "w", encoding="utf-8") as fh:
            fh.write(wd)
    busy = {"job": "77", "name": "x", "state": "RUNNING", "workdir": os.path.join(m11, "transitions", "A_to_B")}
    # a job of T = 0.11 blocks that temperature only (the base project holds the members' folders: not its job)
    monkeypatch.setattr(O, "running_jobs", lambda p: [busy] if O._within(busy["workdir"], p) else [])
    space = tmp_path / "space"
    open_sys = TS._load(base)
    plan = S.api_outsource_temperatures({"system": open_sys, "action": "outsource", "target": str(space), "dry": True}, base)
    by_T = {m["T"]: m for m in plan["members"]}
    assert [m["T"] for m in plan["members"]] == [0.09, 0.1, 0.11]
    assert by_T[0.09]["target"] == str(space / "proj" / "T0.09") and by_T[0.1]["target"] == str(space / "proj" / "proj")
    assert by_T[0.1]["location"] == "in the project" and not by_T[0.1]["blockers"] and by_T[0.1]["actions"][0].startswith("transitions/: ")
    assert any("SLURM job" in b for b in by_T[0.11]["blockers"])
    assert not space.exists() and not os.path.islink(os.path.join(base, "transitions"))       # a dry plan moves nothing
    # two of three; one error does not stop the other
    real = O.outsource

    def outsource(project, target, *a, **k):
        if project == m09 and os.environ.get("FAIL_T009"):
            raise RuntimeError("disk on fire")
        return real(project, target, *a, **k)

    monkeypatch.setattr(O, "outsource", outsource)
    monkeypatch.setenv("FAIL_T009", "1")
    r = S.api_outsource_temperatures({"system": open_sys, "action": "outsource", "target": str(space), "members": [base, m09]}, base)
    by_T = {m["T"]: m for m in r["members"]}
    assert "disk on fire" in by_T[0.09]["error"] and by_T[0.1]["submitted"] and not by_T[0.1]["error"]
    monkeypatch.delenv("FAIL_T009")
    r = S.api_outsource_temperatures({"system": open_sys, "action": "outsource", "target": str(space), "members": [m09]}, base)
    assert r["members"][0]["submitted"] and not r["members"][0]["error"]
    for wd, sub in ((base, "proj"), (m09, "T0.09")):
        link = os.path.join(wd, "transitions")
        assert os.path.islink(link) and os.path.realpath(link) == str(space / "proj" / sub / "transitions")
        assert os.path.islink(os.path.join(wd, "transitions_failed"))
        with open(os.path.join(link, "A_to_B", "restart.toml"), encoding="utf-8") as fh:
            assert fh.read() == wd
    assert not os.path.islink(os.path.join(m11, "transitions"))                                   # the third: untouched
    assert O.suggestion(m11) == os.path.join(str(space), "proj", "T0.11")                       # the series layout
    # bring back: the outsourced ones are offered; one of them comes back
    plan = S.api_outsource_temperatures({"system": open_sys, "action": "bring_back", "dry": True}, base)
    by_T = {m["T"]: m for m in plan["members"]}
    assert by_T[0.09]["location"].startswith("outsourced to ") and by_T[0.09]["actions"] and not by_T[0.11]["actions"]
    r = S.api_outsource_temperatures({"system": open_sys, "action": "bring_back", "members": [m09]}, base)
    assert r["members"][0]["submitted"] and not r["members"][0]["error"]
    assert not os.path.islink(os.path.join(m09, "transitions")) and os.path.isfile(os.path.join(m09, "transitions", "A_to_B", "restart.toml"))
    assert os.path.islink(os.path.join(base, "transitions")) and not os.path.islink(os.path.join(m11, "transitions"))
    with pytest.raises(ValueError):
        S.api_outsource_temperatures({"system": open_sys, "action": "outsource", "target": os.path.join(base, "inside")}, base)


def test_temperature_kelvin_units(tmp_path):
    from infretis.tools.designer import temperature as TS

    base = _ts_project(tmp_path, {"class": "ase", "settings": {"temperature": 300}})
    TS.add_members(base, [350])
    sysd = TS._load(base)
    assert TS.kelvin(sysd) and TS.engine_T(sysd) == 300

    def status_fn(system, workdir):
        T = TS.engine_T(system)
        k = 1e12 * np.exp(-0.3 / (8.617333262145e-5 * T))
        return {"A_to_B": {"transition": "t1", "from": "A", "to": ["B"], "exists": True, "started": True,
                           "rate": {"per_phase_point": k, "per_time": k, "time_unit": "fs", "rel_err": 0.1}}}

    f = TS.series(base, status_fn=status_fn)["arrows"][0]["fit"]
    assert f["Ea_eV"] == pytest.approx(0.3, rel=1e-6)


def test_temperature_components_and_plot(tmp_path):
    import json as _json

    from infretis.tools.designer import arrhenius_plot as AP
    from infretis.tools.designer import temperature as TS

    base = tmp_path / "proj"
    base.mkdir()
    sysd = {"name": "proj", "workdir": str(base), "engine": {"class": "ase", "settings": {"temperature": 300}},
            "settings": {}, "states": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}, {"id": "c", "name": "C"}],
            "transitions": [{"id": "t1", "from": "a", "targets": ["b"], "hops": {"b": "3 0 0; -3 0 0"}},
                            {"id": "t2", "from": "b", "targets": ["a"]},
                            {"id": "t3", "from": "a", "targets": ["c"], "hops": {"c": "0 0 3"}},
                            {"id": "t4", "from": "c", "targets": ["a"]}]}
    (base / "system.json").write_text(_json.dumps(sysd))
    base = str(base)
    TS.add_members(base, [350, 400])
    kb = 8.617333262145e-5
    E = {"t1": 0.2, "t2": 0.25, "t3": 0.4, "t4": 0.3}
    ends = {"t1": ("A", "B"), "t2": ("B", "A"), "t3": ("A", "C"), "t4": ("C", "A")}

    def status_fn(system, workdir):
        T = TS.engine_T(system)
        out = {}
        for tid, (frm, to) in ends.items():
            k = 1e12 * np.exp(-E[tid] / (kb * T))
            out[f"{frm}_to_{to}"] = {"transition": tid, "from": frm, "to": [to], "exists": True, "started": True,
                                     "rate": {"per_phase_point": k, "per_time": k, "time_unit": "s", "rel_err": 0.05}}
        return out

    with pytest.raises(ValueError):
        TS.parse_component("w")
    with pytest.raises(ValueError):
        TS.parse_hops("1 2")
    comps = ["x", "y", "z", "xy", "axis 1 1 0", "plane 0 0 1"]
    r = TS.series(base, at=500, status_fn=status_fn, components=comps)
    assert r["components"] == ["x", "y", "z", "xy", "[1 1 0]", "⊥[0 0 1]"]
    arr = {(a["source"], a["target"]): a for a in r["arrows"]}
    ab = {c["name"]: c for c in arr[("A", "B")]["components"]}
    assert ab["x"]["weight"] == pytest.approx(1) and ab["y"]["weight"] == pytest.approx(0)
    assert ab["y"]["fit"] is None
    assert ab["[1 1 0]"]["weight"] == pytest.approx(0.5)
    assert ab["[1 1 0]"]["fit"]["Ea_eV"] == pytest.approx(0.2, rel=1e-6)      # per arrow: the arrow's E_a
    assert ab["xy"]["weight"] == pytest.approx(1) and ab["⊥[0 0 1]"]["weight"] == pytest.approx(1)
    assert "components" not in arr[("B", "A")]                                   # no hop vector
    esc = {e["source"]: e for e in r["escape"]}
    lines = {ln["name"]: ln for ln in esc["A"]["lines"]}
    assert lines["x"]["fit"]["Ea_eV"] == pytest.approx(0.2, rel=1e-6)          # only A->B is along x
    assert lines["z"]["fit"]["Ea_eV"] == pytest.approx(0.4, rel=1e-6)          # only A->C is along z
    for i, p in enumerate(lines["all"]["points"]):
        assert p["k"] == pytest.approx(sum(lines[c]["points"][i]["k"] for c in "xyz"))
    assert lines["⊥[0 0 1]"]["points"][0]["k"] == pytest.approx(lines["x"]["points"][0]["k"])
    assert esc["A"]["without_hops"] == []
    # the figure and the numbers as files
    saved = AP.save(r, base, at=500)
    for f in saved["files"]:
        assert os.path.getsize(os.path.join(saved["folder"], f)) > 0
    assert [f.split(".")[-1] for f in saved["files"]] == ["pdf", "png", "csv"]
    rows = open(os.path.join(saved["folder"], saved["files"][2])).read()
    assert "escape A" in rows and "k_x (weight 1)" in rows
    # without components: no component keys, the plot still works
    r0 = TS.series(base, status_fn=status_fn)
    assert "escape" not in r0 and AP.save(r0, base)["files"]


# ------------------------------------------------------------------ codepin (frozen code of the jobs)

def _repo(path, name, text):
    import subprocess
    root = path / name
    (root / name).mkdir(parents=True)
    (root / name / "__init__.py").write_text(text)
    for args in (["init", "-q"], ["add", "."],
                 ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c"]):
        subprocess.run(["git", "-C", str(root), *args], check=True)
    return root


def test_codepin_frozen_copy_is_fixed(tmp_path):
    from infretis.tools.designer import codepin as C
    a = _repo(tmp_path, "infretis", "V = 1\n")
    b = _repo(tmp_path, "inftools", "W = 1\n")
    store = tmp_path / "run_code"
    roots = C.frozen([str(a), str(b)], root=str(store))
    assert [os.path.basename(r) for r in roots] == ["infretis", "inftools"]
    assert all(str(store) in r for r in roots)
    assert open(os.path.join(roots[0], "infretis", "__init__.py")).read() == "V = 1\n"
    # an uncommitted edit of the checkout does not reach the copy, and the copy is reused
    (a / "infretis" / "__init__.py").write_text("V = 2\n")
    assert C.frozen([str(a), str(b)], root=str(store)) == roots
    assert open(os.path.join(roots[0], "infretis", "__init__.py")).read() == "V = 1\n"
    # a commit gives a new copy; the old one stays as it is
    import subprocess
    subprocess.run(["git", "-C", str(a), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "d"], check=True)
    new = C.frozen([str(a), str(b)], root=str(store))
    assert new[0] != roots[0] and new[1] != roots[1]
    assert open(os.path.join(new[0], "infretis", "__init__.py")).read() == "V = 2\n"
    assert open(os.path.join(roots[0], "infretis", "__init__.py")).read() == "V = 1\n"
    # not a git checkout: used as it is
    plain = tmp_path / "plain"
    plain.mkdir()
    assert C.frozen([str(plain)], root=str(store)) == [str(plain)]


def test_codepin_regenerate_keeps_the_code_of_a_run():
    from infretis.tools.designer import codepin as C
    old = "a\nexport PYTHONPATH=/x/run_code/infretis-1_inftools-2/infretis:/y${PYTHONPATH:+:$PYTHONPATH}\nb\n"
    new = "A\nexport PYTHONPATH=/x/run_code/infretis-3_inftools-4/infretis:/y${PYTHONPATH:+:$PYTHONPATH}\nb\n"
    assert C.keep_pinned(new, old) == new.replace("infretis-3_inftools-4", "infretis-1_inftools-2")
    # a run that ran from the live checkout moves to the frozen copy
    live = "a\nexport PYTHONPATH=/x/infretis_packed:/y${PYTHONPATH:+:$PYTHONPATH}\n"
    assert C.keep_pinned(new, live) == new


def test_codepin_code_line(monkeypatch, tmp_path):
    from infretis.tools.designer import generate as G
    monkeypatch.setenv("INFRETISSIMO_RUN_CODE", "live")
    assert "live checkout" in G.code_line()
    monkeypatch.delenv("INFRETISSIMO_RUN_CODE")
    monkeypatch.setattr(G, "code_roots", lambda: [str(_repo(tmp_path, "infretis", "V = 1\n"))])
    P.set_setting("run_code_dir", str(tmp_path / "store"))
    line = G.code_line()
    assert "frozen copy" in line and str(tmp_path / "store") in line


def test_codepin_run_code_setting(monkeypatch, tmp_path):
    """Project setting run_code = live: run.sh uses the checkout, and regenerating a started run that had a
    frozen copy switches it to the checkout (keep_pinned keeps a frozen line only for a frozen one)."""
    from infretis.tools.designer import codepin as C
    from infretis.tools.designer import generate as G
    monkeypatch.delenv("INFRETISSIMO_RUN_CODE", raising=False)
    monkeypatch.setattr(G, "code_roots", lambda: ["/x/infretis_packed", "/x/inftools_packed"])
    line = G.code_line("live")
    assert "live checkout (setting run_code = live)" in line
    assert "export PYTHONPATH=/x/infretis_packed:/x/inftools_packed" in line
    assert C.pinned_line(line) is None
    old = "a\nexport PYTHONPATH=/d/run_code/infretis-1_inftools-2/infretis:/d/run_code/x/inftools${PYTHONPATH:+:$PYTHONPATH}\n"
    new = "a\n" + line + "\n"
    assert C.keep_pinned(new, old) == new
    assert G.DEFAULTS["run_code"] == "live" and "run_code" in G.SETTINGS_HELP


def test_codepin_unpin_at_submit(tmp_path):
    """run_code = live (default): a run.sh still pinned to a frozen copy gets the live code line when submitted."""
    from infretis.tools.designer import codepin as C
    from infretis.tools.designer import generate as G
    script = tmp_path / "run.sh"
    script.write_text("#!/bin/bash\nsource env.sh\n"
                      "# the infretis / inftools of the designer (packed path storage: few files per run); frozen copy of the committed code (codepin.py): x\n"
                      "export PYTHONPATH=/d/run_code/infretis-aa_inftools-bb/infretis:/d/run_code/infretis-aa_inftools-bb/inftools${PYTHONPATH:+:$PYTHONPATH}\n"
                      "export OMP_NUM_THREADS=1\n")
    live = "# live code\nexport PYTHONPATH=/x/infretis_packed:/x/inftools_packed${PYTHONPATH:+:$PYTHONPATH}"
    assert C.unpin_file(str(script), live) == "infretis-aa_inftools-bb"
    text = script.read_text()
    assert "run_code" not in text and "frozen copy" not in text
    assert text == "#!/bin/bash\nsource env.sh\n" + live + "\nexport OMP_NUM_THREADS=1\n"
    assert "switched from the frozen copy infretis-aa_inftools-bb" in (tmp_path / "adjustments.log").read_text()
    assert C.unpin_file(str(script), live) is None          # nothing pinned any more


def test_generate_in_all_temperatures_takes_the_rate_network(tmp_path):
    """▾ Generate runs in all temperatures: the drawing of the open project into every member (each keeps its
    temperature, settings and the probes of its arrows), then Generate in each; a dry run writes nothing."""
    import copy
    import json

    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS

    base, cold, warm = _runall_series(tmp_path)
    m = TS._load(cold)
    m["settings"]["workers"] = 4
    m["transitions"][0]["probe"] = {"note": {"measured_at": 0.8}}
    with open(os.path.join(cold, "system.json"), "w", encoding="utf-8") as fh:
        json.dump(m, fh)
    src = TS._load(base)                                       # the open project: a third state, an arrow less, CVs
    src["states"].append({**copy.deepcopy(src["states"][1]), "id": "s3", "name": "other", "x": 2})
    src["states"][1]["name"] = "unbound"
    src["transitions"] = [src["transitions"][0]]
    src["cvs"] = [{"name": "d12", "kind": "distance", "atoms": "1 2"}]
    plan = S.api_run_all_temperatures({"system": src, "what": "generate", "dry": True}, base)
    by_T = {x["T"]: x for x in plan["members"]}
    assert by_T[1.0]["actions"] == ["generate"]                                   # the open one: as it is
    assert by_T[0.8]["actions"] == ["rate network: 4 changes", "generate"]
    assert set(by_T[0.8]["details"]) == {"+ state other", "state unbound changed (was free)", "− arrow free → bound",
                                         "CV library changed"}                   # bound → unbound: only its probe differs
    assert len(TS._load(cold)["states"]) == 2 and not os.path.isdir(os.path.join(warm, "transitions"))   # dry: nothing
    r = S.api_run_all_temperatures({"system": src, "what": "generate", "members": [base, cold]}, base)
    assert [x["T"] for x in r["members"]] == [0.8, 1.0] and [x["error"] for x in r["members"]] == [None, None]
    c = TS._load(cold)
    assert [s["name"] for s in c["states"]] == ["bound", "unbound", "other"] and len(c["transitions"]) == 1
    assert c["transitions"][0]["probe"] == {"note": {"measured_at": 0.8}} and c["settings"]["workers"] == 4 and c["cvs"] == src["cvs"]
    assert c["engine"]["settings"]["temperature"] == 0.8 and c["temperature_of"]
    assert os.path.isfile(os.path.join(cold, "transitions", "bound_to_unbound", "infretis.toml"))
    assert next(x for x in r["members"] if x["open"])["system"]["cvs"] == src["cvs"]
    assert len(TS._load(warm)["states"]) == 2                                     # not selected: untouched
    again = S.api_run_all_temperatures({"system": src, "what": "generate", "dry": True, "members": [cold]}, base)
    assert again["members"][0]["actions"] == ["generate"]                          # nothing left to copy


def test_exclude_reaches_every_temperature(tmp_path):
    """'does not occur' of an arrow is the same at every temperature of the series."""
    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS

    base, cold, warm = _runall_series(tmp_path)
    src = TS._load(warm)                                          # the open project: a member
    r = S.api_exclude_temperatures({"system": src, "id": "t2", "exclude": "too fast"}, warm)
    assert sorted(r["written"]) == [0.8, 1.0] and r["missing"] == []
    for d in (base, cold):
        assert next(t for t in TS._load(d)["transitions"] if t["id"] == "t2")["exclude"] == "too fast"
    assert "exclude" not in next(t for t in TS._load(warm)["transitions"] if t["id"] == "t2")   # the page saves its own
    assert S.api_exclude_temperatures({"system": src, "id": "t2", "exclude": "too fast"}, warm)["written"] == []
    r = S.api_exclude_temperatures({"system": src, "id": "t2", "exclude": None}, warm)
    assert sorted(r["written"]) == [0.8, 1.0]
    assert all("exclude" not in t for d in (base, cold) for t in TS._load(d)["transitions"])
    assert S.api_exclude_temperatures({"system": src, "id": "nope", "exclude": "x"}, warm)["missing"] == [0.8, 1.0]


def test_network_change_reaches_every_temperature(tmp_path):
    """A save of one temperature carries its change of the rate network into the others (no extra step); their own
    probes and what the save did not touch stay."""
    import copy
    import json

    from infretis.tools.designer import server as S
    from infretis.tools.designer import temperature as TS

    base, cold, warm = _runall_series(tmp_path)
    c = TS._load(cold)
    c["transitions"][0]["probe"] = {"note": "measured at 0.8"}
    S.api_system_save(c, cold)                                     # only its probe changed: nobody else written
    c["layout"] = {"labels": {"t2": [5, 5]}}                       # a label of its own, not saved by the page
    with open(os.path.join(cold, "system.json"), "w") as fh:
        json.dump(c, fh)
    before = {d: TS._load(d) for d in (base, warm)}
    src = TS._load(warm)
    assert S.api_system_save(copy.deepcopy(src), warm)["network"]["T"] == []
    assert {d: TS._load(d) for d in (base, warm)} == before
    new = copy.deepcopy(src)                                       # at T = 1.2: a new state, an arrow edited, a label moved
    new["states"].append({"id": "s3", "name": "other", "x": 2, "y": 0, "xyz": src["states"][0]["xyz"], "natoms": 3})
    new["states"][1]["name"] = "unbound"
    new["transitions"][0]["targets"] = ["s2", "s3"]
    new["transitions"][0]["probe"] = {"note": "measured at 1.2"}
    new["layout"] = {"labels": {"t1": [1, 2]}}
    r = S.api_system_save(new, warm)
    assert sorted(r["network"]["T"]) == [0.8, 1.0] and r["network"]["problem"] is None
    for d in (base, cold):
        x = TS._load(d)
        assert [s["name"] for s in x["states"]] == ["bound", "unbound", "other"]
        assert x["transitions"][0]["targets"] == ["s2", "s3"]
    assert TS._load(cold)["transitions"][0]["probe"] == {"note": "measured at 0.8"}   # its own probe
    assert TS._load(base)["transitions"][0]["probe"] == {}
    assert TS._load(cold)["layout"] == {"labels": {"t2": [5, 5], "t1": [1, 2]}}       # only the moved label
    assert TS._load(cold)["engine"]["settings"]["temperature"] == 0.8                 # its own temperature
    gone = copy.deepcopy(new)                                      # removing an arrow and a state
    gone["transitions"] = gone["transitions"][:1]
    gone["transitions"][0]["targets"] = ["s2"]
    gone["states"] = gone["states"][:2]
    assert sorted(S.api_system_save(gone, warm)["network"]["T"]) == [0.8, 1.0]
    for d in (base, cold):
        x = TS._load(d)
        assert [t["id"] for t in x["transitions"]] == ["t1"] and len(x["states"]) == 2
    # not in a series: a plain save
    solo = tmp_path / "solo"
    solo.mkdir()
    one = copy.deepcopy(TS._load(base))
    one.pop("temperature_of", None)
    one["workdir"] = str(solo)
    S.api_system_save(one, str(solo))
    one["states"] = one["states"][:1]
    assert S.api_system_save(one, str(solo))["network"]["T"] == []


def test_place_interfaces_finds_the_md_of_an_outsourced_run(tmp_path, monkeypatch):
    """transitions/ outsourced (a symlink to another disk): run.sh changes into the run by its project path and calls
    place_interfaces with "."; the state MDs at ../../md/<state> are found from the project path ($PWD), not from
    the other disk."""
    from infretis.tools.designer import place_interfaces as P

    proj, disk = tmp_path / "proj", tmp_path / "disk"
    (proj / "md" / "A").mkdir(parents=True)
    (disk / "transitions" / "A_to_B").mkdir(parents=True)
    os.symlink(disk / "transitions", proj / "transitions")
    run = proj / "transitions" / "A_to_B"
    monkeypatch.chdir(run)
    monkeypatch.setenv("PWD", str(run))
    assert os.path.abspath(".") == os.path.realpath(run) != str(run)        # what Python alone sees
    assert P.run_path(".") == str(run)
    assert P.md_dir(P.run_path("."), "../../md/A") == str(proj / "md" / "A")
    assert P.md_dir(str(run), "../../md/A") == str(proj / "md" / "A")
    monkeypatch.setenv("PWD", "/nowhere")                                    # no usable $PWD: the physical path
    assert P.run_path(".") == os.path.realpath(run)
