"""HTTP server of InfRETISsimo, the rate-system designer of infretis (standard library only).

    infretissimo [--workdir DIR] [--port 8765] [--host 127.0.0.1]     (or infretis-designer)

On a cluster: ``ssh -L 8765:localhost:8765 user@login-node`` and open
http://localhost:8765 in the browser on your machine.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import shlex
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http import HTTPStatus

import tomli_w
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

from infretis.tools.designer import generate as gen
from infretis.tools.designer.engines import ENGINES, write_native_conf
from infretis.tools.designer import ops_oxdna
from infretis.tools.designer.ops import candidates, choose, multi_candidates
from infretis.tools.designer.xyz import parse_xyz

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def _workdir(system: Dict[str, Any], default: str) -> str:
    wd = system.get("workdir") or default
    return os.path.abspath(os.path.expanduser(wd))


def _engine_settings_for_ops(system: Dict[str, Any]) -> Dict[str, Any]:
    es = system.get("engine", {}).get("settings", {})
    frozen = str(es.get("frozen") or "").replace(";", ",").replace(" ", ",")
    return {"frozen": [int(x) for x in frozen.split(",") if x.strip()],
            "temperature": float(es.get("temperature") or 0.1)}


def is_oxdna(system: Dict[str, Any]) -> bool:
    e = system.get("engine", {})
    return e.get("class") == "lammps" and str(e.get("settings", {}).get("atom_style", "")).lower() == "oxdna"


def api_detect(body: Dict[str, Any]) -> Dict[str, Any]:
    """Candidates for one transition.

    Either ``xyz_a``/``xyz_b`` (plain structures) or ``system`` + ``transition``
    (uses the states of the design: oxDNA block order parameters when the
    engine is LAMMPS in oxdna mode, a combined order parameter when the
    transition has several end states).
    """
    opts = body.get("options", {})
    if "system" in body:
        system = gen.normalize(body["system"])
        t = next(x for x in system["transitions"] if x["id"] == body["transition"])
        st = {x["id"]: x for x in system["states"]}
        a = st[t["from"]]
        bs = [st[x] for x in gen.targets_of(t)]
        if not bs:
            raise ValueError("the transition has no end state")
        if is_oxdna(system):
            sa = ops_oxdna.structure(a, system["engine"])
            sbs = [ops_oxdna.structure(b, system["engine"]) for b in bs]
            cands = ops_oxdna.candidates(sa, sbs, settings=_engine_settings_for_ops(system))
            return {"candidates": cands, "auto": cands[0], "natoms": len(sa["pos"]), "box": sa["box"], "kind": "oxdna"}
        xa = parse_xyz(a["xyz"])
        xbs = [parse_xyz(b["xyz"]) for b in bs]
        kw = dict(max_pairs=int(opts.get("max_pairs", 10)), contact_scale=float(opts.get("contact_scale", 1.3)),
                  contact_cutoff=opts.get("contact_cutoff") or None, periodic=opts.get("periodic"))
        if len(xbs) > 1:
            cands = multi_candidates(xa, xbs, **kw)
            return {"candidates": cands, "auto": cands[0], "natoms": len(xa["names"]), "box": xa["box"], "kind": "combined"}
        cands = candidates(xa, xbs[0], **kw)
        return {"candidates": cands, "auto": choose(cands), "natoms": len(xa["names"]), "box": xa["box"], "kind": "generic"}
    a = parse_xyz(body["xyz_a"])
    b = parse_xyz(body["xyz_b"])
    cands = candidates(
        a, b,
        max_pairs=int(opts.get("max_pairs", 10)),
        contact_scale=float(opts.get("contact_scale", 1.3)),
        contact_cutoff=opts.get("contact_cutoff") or None,
        periodic=opts.get("periodic"),
    )
    return {"candidates": cands, "auto": choose(cands), "natoms": len(a["names"]), "box": a["box"], "kind": "generic"}


def api_custom_op(body: Dict[str, Any]) -> Dict[str, Any]:
    """Custom order parameter of one arrow.

    mode "start": the arrow's chosen order parameter as an editable one (class, module, settings);
    mode "evaluate": ``op`` = {label, section: {class, module, settings...}, source (an own file's text)}
    evaluated in the structures of the arrow's states (lambda per state, score, warnings)."""
    system = gen.normalize(body["system"])
    t = next(x for x in system["transitions"] if x["id"] == body["transition"])
    if body.get("mode") == "start":
        return gen.custom_op_start(system, t)
    return {"candidate": gen.evaluate_custom_op(system, t, body.get("op") or {})}


def api_auto(system: Dict[str, Any]) -> Dict[str, Any]:
    """Autonomous mode: pick an order parameter for every transition without one."""
    gen.normalize(system)
    done = []
    for t in system["transitions"]:
        if t.get("op"):
            continue
        res = api_detect({"system": system, "transition": t["id"]})
        t["candidates"] = res["candidates"]
        t["op"] = res["auto"]
        done.append(t["id"])
    return {"system": system, "chosen": done}


def api_convert_state(body: Dict[str, Any]) -> Dict[str, Any]:
    """A state uploaded in the engine's format -> xyz for the page (the file is kept as native)."""
    engine = body.get("engine", {})
    text = body["content"]
    name = body.get("filename", "")
    if engine.get("class") == "lammps":
        from infretis.tools.designer.engines import _type_map
        from infretis.tools.designer.lammpsio import state_from_lammps

        style = str(engine.get("settings", {}).get("atom_style", "full"))
        info = state_from_lammps(text, style, _type_map(engine, []) if engine.get("settings", {}).get("type_map") else None)
        return {**info, "native": {"name": name, "content": text}}
    if engine.get("class") == "ase" or name.endswith((".traj", ".cif", ".pdb", ".gro", ".g96", ".vasp", ".POSCAR")):
        import io

        from ase.io import read

        from infretis.tools.designer.xyz import write_xyz

        fmt = None
        if name.endswith(".g96"):
            fmt = "gromos"
        atoms = read(io.StringIO(text), format=fmt) if fmt or not name.endswith(".traj") else None
        if atoms is None:
            raise ValueError("binary .traj files cannot be uploaded as text; convert to extended xyz first")
        box = [float(x) for x in atoms.cell.lengths()] if atoms.cell.volume > 0 else None
        return {"xyz": write_xyz(list(atoms.get_chemical_symbols()), atoms.positions, box), "natoms": len(atoms),
                "box": box, "native": {"name": name, "content": text}}
    raise ValueError(f"cannot convert {name!r} for engine {engine.get('class')}; upload an xyz file")


def json_safe(obj: Any) -> Any:
    """NaN / inf become null: json.dumps writes them as NaN, which no browser parses (a whole reply, e.g. Status
    with one run whose crossing probability is NaN, would be lost)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def api_partitions() -> List[str]:
    """SLURM partitions of this cluster (empty when sinfo is not available)."""
    try:
        proc = subprocess.run(["sinfo", "-h", "-o", "%P"], capture_output=True, text=True, timeout=10)
    except Exception:  # pylint: disable=broad-except
        return []
    out = []
    for line in proc.stdout.split():
        name = line.rstrip("*")
        if name and name not in out:
            out.append(name)
    return out


def _state_of_key(t: Dict[str, Any], key: str) -> str:
    """State id of a probe key: "a" = start state, "b<k>" = k-th end state."""
    if key == "a":
        return t["from"]
    return gen.targets_of(t)[int(key[1:] or 0)]


def _patch_subcycles(toml_file: str, subcycles: int) -> None:
    """Set [engine] subcycles of a probe run (its output frequency)."""
    import tomli

    with open(toml_file, "rb") as fh:
        cfg = tomli.load(fh)
    cfg["engine"]["subcycles"] = int(subcycles)
    with open(toml_file, "wb") as fh:
        tomli_w.dump(cfg, fh)


def api_probe(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Run a short MD in one state with the order parameter of one transition."""
    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    t = next(x for x in system["transitions"] if x["id"] == body["transition"])
    which = body["state"]  # "a", "b0", "b1", ...
    if which == "b":
        which = "b0"
    state_id = _state_of_key(t, which)
    st = {s["id"]: s for s in system["states"]}
    if not t.get("op"):
        raise ValueError("choose an order parameter first")
    spec = next(x for x in gen.directions(system) if x["t"] is t)
    pdir = os.path.join(workdir, ".probe", spec["name"])
    shutil.rmtree(pdir, ignore_errors=True)
    # the probe needs increasing interfaces only formally: use the raw range
    probe_spec = dict(spec)
    probe_spec["t"] = {**t, "probe": {}}
    probe_spec["override"] = None
    gen.write_transition(system, probe_spec, pdir)
    # the probe has its own output frequency (MD steps per recorded lambda)
    settings = {**gen.DEFAULTS, **system.get("settings", {})}
    sub = body.get("subcycles", settings.get("probe_subcycles"))
    if sub not in (None, "") and system["engine"]["class"] != "gromacs":
        sub, esub = gen._as_int(sub, "probe subcycles"), gen.engine_subcycles(system)   # pylint: disable=protected-access
        if sub < esub:
            raise ValueError(f"probe subcycles ({sub}) must be at least the engine's subcycles ({esub})")
        _patch_subcycles(os.path.join(pdir, "infretis.toml"), sub)
    conf = write_native_conf(system["engine"], st[state_id], pdir, basename=f"probe_{which}")
    out = os.path.join(pdir, f"probe_{which}.json")
    cmd = [sys.executable, "-m", "infretis.tools.designer.probe", pdir, conf, str(int(body.get("nsteps", 500))), out,
           str(int(body.get("seed", 0)))]
    proc = subprocess.run(cmd, cwd=pdir, capture_output=True, text=True, timeout=float(body.get("timeout", 3600)))
    if proc.returncode != 0:
        raise RuntimeError("probe failed:\n" + proc.stderr[-3000:])
    with open(out, encoding="utf-8") as fh:
        result = json.load(fh)
    return result


def _live_code(system: Dict[str, Any], script: str) -> None:
    """run_code = live (the default): a job script still pinned to a frozen code copy is switched to the current
    code before it is submitted (codepin.unpin_file; noted in adjustments.log)."""
    from infretis.tools.designer import codepin

    mode = str({**gen.DEFAULTS, **(system.get("settings") or {})}.get("run_code") or "").strip().lower()
    if mode == "live":
        codepin.unpin_file(script, gen.code_line("live"))


def _sbatch(script: str, cwd: str, extra: Optional[List[str]] = None) -> Tuple[Optional[int], str]:
    """sbatch a script; note the job id in job.txt (a pending job has no log yet). Returns (id, message).

    Without SLURM (a laptop) the script runs as a local job (localjobs.py): same job.txt and slurm-<id>.log."""
    from infretis.tools.designer import localjobs

    if localjobs.use_local():
        return localjobs.submit(script, cwd, extra)
    try:   # a script written on another cluster may name a partition this one does not have
        with open(os.path.join(cwd, script), encoding="utf-8") as fh:
            part = next((ln.split("=", 1)[1].strip() for ln in fh if ln.startswith("#SBATCH --partition=")), "")
    except OSError:
        part = ""
    known = api_partitions() if part else []
    if part and known and part not in known:
        return None, (f"partition {part} does not exist on this cluster ({', '.join(known)}): pick one in Settings, "
                      "then Regenerate (apply the current settings / MD)")
    try:
        proc = subprocess.run(["sbatch", "--parsable"] + (extra or []) + [script], cwd=cwd, capture_output=True, text=True)
    except FileNotFoundError:
        return None, "sbatch not found (not on a SLURM cluster): run the script by hand"
    msg = (proc.stdout + proc.stderr).strip()
    try:
        jid = int(msg.split(";")[0].split()[0])
    except (ValueError, IndexError):
        return None, msg or "sbatch failed"
    with open(os.path.join(cwd, "job.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{jid}\n")
    return jid, f"submitted job {jid}"


# one submission at a time (two open pages, a double press): the check for a queued job and the sbatch belong together
SUBMIT_LOCK = threading.Lock()


def api_md(system: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """MD status per state (Run MD button)."""
    return gen.md_status(system, _workdir(system, default_workdir))


def api_submit_md(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """sbatch md.sh in every state folder whose MD is neither done nor queued / running.

    Returns per state: message, job (the new or the still active job), new (submitted now / would be with dry).
    """
    with SUBMIT_LOCK:
        return _submit_md(body, default_workdir)


def _submit_md(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    system = body["system"]
    workdir = _workdir(system, default_workdir)
    wanted = set(body.get("states") or [])
    dry = bool(body.get("dry"))
    cancelled = {int(j) for j in body.get("assume_cancelled") or []}   # Restart: jobs it cancels first
    out: Dict[str, Any] = {}
    for key, info in gen.md_status(system, workdir).items():
        if wanted and info["id"] not in wanted and key not in wanted:
            continue
        active = gen.job_active(info["dir"]) if info["exists"] else None
        if active and int(active["job"]) in cancelled:
            active = None
        if info["done"]:
            out[key] = {"message": f"MD done ({info['frames']} frames, {info['source']}): not submitted", "job": None, "new": False}
        elif active:
            out[key] = {"message": f"job {active['job']} already {active['state'].lower()}: not submitted again",
                        "job": active["job"], "new": False}
        elif info.get("failure") and not info["failure"]["inspected"] and not body.get("assume_inspected"):
            f = info["failure"]
            out[key] = {"message": f"job {f['job']} failed ({f['reason'] or f['state']}): inspect it on the MD page first",
                        "job": None, "new": False, "blocked": True}
        elif not info["generated"]:
            out[key] = {"message": "not generated (press Generate runs)", "job": None, "new": False}
        elif dry:
            out[key] = {"message": "will be submitted", "job": None, "new": True}
        else:
            _live_code(system, os.path.join(info["dir"], "md.sh"))
            jid, msg = _sbatch("md.sh", info["dir"])
            out[key] = {"message": msg, "job": jid, "new": jid is not None}
    return out


def api_submit(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """sbatch run.sh of every generated run that has not started, after the MD jobs of its states.

    States without MD get their MD job submitted first; the run waits for
    them (--dependency=afterok).  States whose MD is done (or put there by
    hand) need no job.
    """
    with SUBMIT_LOCK:
        return _submit(body, default_workdir)


def _submit(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    system = body["system"]
    workdir = _workdir(system, default_workdir)
    wanted = set(body.get("runs") or [])
    dry = bool(body.get("dry"))
    cancelled = {int(j) for j in body.get("assume_cancelled") or []}   # Restart: jobs it cancels first
    st = {x["id"]: x for x in gen.normalize(system)["states"]}
    out = {}
    new = 0
    md_jobs: Dict[str, Optional[int]] = {}   # state slug -> job id (None: done)
    md_msgs: Dict[str, str] = {}
    all_conv: Optional[bool] = None   # every run converged (asked only when a converged run comes up)
    for spec in gen.directions(system):
        key = spec["name"]
        if wanted and key not in wanted:
            continue
        tdir = os.path.join(workdir, "transitions", key)
        linked = gen.linked_run(tdir)
        script = gen.run_script(tdir)
        if linked and not script:
            out[key] = (f"linked run ({linked}): no start script set (start = \"<job script>\" in "
                        f"{gen.LINKED_CFG} of the project), so InfRETISsimo does not submit it")
            continue
        if gen.excluded(spec["t"]):
            out[key] = f"does not occur ({gen.excluded(spec['t'])}): no run"
            continue
        outcome = gen.run_outcome(tdir)
        if outcome:
            out[key] = f"does not occur in RETIS: {outcome.get('reason') or outcome.get('outcome')}"
            continue
        if not os.path.isfile(os.path.join(tdir, script)):
            out[key] = f"linked run: no {script} in {linked}" if linked else "not generated"
            continue
        active = gen.job_active(tdir)
        if active and int(active["job"]) not in cancelled:
            out[key] = f"job {active['job']} already {active['state'].lower()}: not submitted again"
            continue
        fail = gen.failure(tdir)
        if fail and not fail["inspected"] and not body.get("assume_inspected"):
            out[key] = f"job {fail['job']} failed ({fail['reason'] or fail['state']}): inspect it on the RETIS page first"
            continue
        conv = gen.run_converged(tdir)
        conv_now = None if conv else gen.analysis_converged(tdir)
        if (conv or conv_now) and not body.get("continue_converged"):
            if all_conv is None:
                all_conv = gen.all_runs_converged(system, workdir)
            if not all_conv:
                out[key] = ("converged (" + (conv.get("reason", "block error stable") if conv else conv_now) + "): ▶ Restart "
                            "on its RETIS sheet continues it" + (" without the automatic stop" if conv else "") +
                            "; Run / Restart RETIS take converged runs only once every run has converged")
                continue
        resume = ""
        if os.path.isdir(os.path.join(tdir, "load")):
            prog = gen.run_progress(tdir)
            if prog.get("failed_start"):
                out[key] = "failed before its first infinit round: press Generate runs (it writes this run anew), then Run RETIS"
                continue
            if prog.get("finished"):
                out[key] = f"finished (all {prog['rounds_total']} infinit rounds, production included)"
                continue
            resume = f"resume at infinit round {prog['cstep'] + 1} of {prog['rounds_total']}" + (
                f" (production round of {prog['production_steps']} steps added)"
                if len(prog["planned"]) > len(prog["rounds"]) else "")
        deps = []
        # the state MD only matters before a run starts and when its interfaces still come from it
        try:
            import tomli

            with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
                source = (tomli.load(fh).get("designer") or {}).get("interfaces_source", "")
        except (OSError, ValueError):
            source = ""
        needs_md = not linked and not resume and source not in ("hand", "md")
        blocked = []
        for sid in ([spec["from"]] + list(spec["targets"])) if needs_md else []:
            sslug = gen.slug(st[sid]["name"])
            if sslug not in md_jobs:
                r = _submit_md({"system": system, "states": [sid], "dry": dry, "assume_inspected": body.get("assume_inspected"),
                                "assume_cancelled": list(cancelled)}, default_workdir).get(sslug) or {}
                md_jobs[sslug] = "blocked" if r.get("blocked") else (r.get("job") or ("new" if r.get("new") else None))
                md_msgs[sslug] = r.get("message", "")
                new += 1 if r.get("new") else 0
            if md_jobs[sslug] == "blocked":
                blocked.append(st[sid]["name"])
            elif md_jobs[sslug]:
                deps.append(md_jobs[sslug])
        if blocked:
            out[key] = f"not submitted: the MD of {', '.join(blocked)} failed (inspect it on the MD page first)"
            continue
        after = ", ".join(str(j) for j in sorted(set(map(str, deps))))
        if conv:   # Restart after the automatic stop: it goes on without it
            resume = (resume + "; " if resume else "") + "continues after it converged, without the automatic stop"
        if dry:
            out[key] = (resume + ": will be submitted" if resume else "will be submitted") + (" (after the MD of its states)" if deps else "")
            new += 1
            continue
        extra = [f"--dependency=afterok:{':'.join(str(j) for j in sorted(set(deps)))}"] if deps else []
        if not linked:
            _live_code(system, os.path.join(tdir, script))
        jid, msg = _sbatch(script, linked or tdir, extra)
        if jid and conv:
            gen.continue_converged(tdir)
        new += 1 if jid else 0
        out[key] = (resume + ": " if resume else "") + msg + (f" (after MD job{'s' if len(set(deps)) > 1 else ''} {after})" if deps else "")
    if md_msgs:
        out["MD"] = "; ".join(f"{k}: {v}" for k, v in md_msgs.items())
    out["_new"] = new
    return out


def api_md_stats(body: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    """Order parameter of every run on the MD of its states: cached in <run>/md_stats.json, computed with compute=true.

    Per run: {"transition", "keys": {key: {"state_id", "state", trace, hist, percentiles ...}}, "interfaces",
    "proposed", "missing", "stale"}; a run without MD of any of its states has no keys.
    """
    from infretis.tools.designer import place_interfaces as P

    progress = progress or (lambda text: None)
    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    wanted = set(body.get("runs") or [])
    states_wanted = set(body.get("states") or [])
    md = gen.md_status(system, workdir)
    done_ids = {v["id"] for v in md.values() if v["done"]}
    out: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    if body.get("compute"):
        # lambda of every attached run on every frame of each finished state MD, in one pass per MD (md_lambdas);
        # an MD that ran with them already is skipped by md_lambdas itself
        for v in md.values():
            if not v["done"] or (states_wanted and v["id"] not in states_wanted):
                continue
            rundirs = []
            for spec in gen.directions(system):
                # all runs attached to this MD, also when only one was asked for: one pass serves them all
                if v["id"] in [spec["from"]] + list(spec["targets"]):
                    tdir = os.path.join(workdir, "transitions", spec["name"])
                    if os.path.isfile(os.path.join(tdir, "infretis.toml")):
                        rundirs.append(tdir)
            if not rundirs:
                continue
            progress(f"λ of {len(rundirs)} run(s) on every frame of the MD of {v['state']}")
            try:
                proc = subprocess.run([sys.executable, "-m", "infretis.tools.designer.md_lambdas", v["dir"], *rundirs],
                                      cwd=v["dir"], capture_output=True, text=True, timeout=float(body.get("timeout", 3600)))
                if proc.returncode != 0:
                    for rd in rundirs:
                        errors[os.path.basename(rd)] = f"λ on every frame of {v['state']} failed:\n" + proc.stderr[-3000:]
            except subprocess.TimeoutExpired:
                for rd in rundirs:
                    errors[os.path.basename(rd)] = f"λ on every frame of {v['state']} took too long"
    for spec in gen.directions(system):
        name = spec["name"]
        if wanted and name not in wanted:
            continue
        ids = [spec["from"]] + list(spec["targets"])
        if states_wanted and not states_wanted & set(ids):
            continue
        tdir = os.path.join(workdir, "transitions", name)
        if not os.path.isfile(os.path.join(tdir, "infretis.toml")):
            continue
        keymap = {"a": spec["from"], **{f"b{k}": x for k, x in enumerate(spec["targets"])}}
        cache = os.path.join(tdir, "md_stats.json")
        sig = P.md_signature(tdir)
        res = None
        if os.path.isfile(cache):
            with open(cache, encoding="utf-8") as fh:
                res = json.load(fh)
            if res.get("signature") != sig:
                res = {**res, "stale": True}
        has_md = bool(done_ids & set(ids))
        error = errors.get(name, "")
        if (res is None or res.get("stale")) and body.get("compute") and has_md:
            progress(f"λ of {name} on the MD of its states")
            # one run that fails must not stop the others: its error goes to its own card
            try:
                proc = subprocess.run([sys.executable, "-m", "infretis.tools.designer.place_interfaces", tdir, "--stats",
                                       cache], cwd=tdir, capture_output=True, text=True,
                                      timeout=float(body.get("timeout", 3600)))
                if proc.returncode != 0:
                    error = f"λ on the MD of {name} failed:\n" + proc.stderr[-3000:]
                else:
                    with open(cache, encoding="utf-8") as fh:
                        res = json.load(fh)
            except subprocess.TimeoutExpired:
                error = f"λ on the MD of {name} took longer than {body.get('timeout', 3600)} s"
        if res is not None and res.get("keys"):
            import tomli

            with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
                P.summarize(res, tomli.load(fh).get("designer") or {})
        if res is None:
            res = {"keys": {}, "missing": list(keymap), "needs_compute": has_md}
        elif res.get("stale"):
            res["needs_compute"] = has_md
        for key, v in (res.get("keys") or {}).items():
            v["state_id"] = keymap.get(key)
        res["state_ids"] = keymap
        res["transition"] = spec["t"]["id"]
        if error:
            res["error"] = error
        out[name] = res
    return out


def api_md_page(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """The MD page of a state: temperature, skip, failure and log; the lambda traces of its runs (cached md_stats)."""
    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    out = pages.md_page(system, workdir, body["state"])
    out["runs"] = api_md_stats({"system": system, "states": [body["state"]], "compute": body.get("compute")}, default_workdir)
    return out


def api_md_skip(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Store the skipped start of a state's MD; the runs that use it recompute their lambda statistics."""
    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    for spec in gen.directions(system):
        if body["state"] in [spec["from"]] + list(spec["targets"]):
            tdir = os.path.join(workdir, "transitions", spec["name"])
            if os.path.isdir(os.path.join(tdir, "load")):
                raise ValueError(f"{spec['name']} has started: its interfaces are fixed, the skip of this MD can no longer change")
    skip = pages.set_skip(system, workdir, body["state"], body["skip"])
    return {"skip": skip}


def api_retis_page(body: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    tdir = os.path.join(workdir, "transitions", body["run"])
    if progress:
        progress(f"inft wham on {body['run']}")
    out = pages.retis_page(system, tdir, compute=bool(body.get("compute")), fe2d=body.get("fe2d"))
    out["run"] = body["run"]
    return out


def api_predictive(body: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    """Predictive power of the CV columns of one run (cv-profet), written to the run's predictive.json."""
    from infretis.tools.designer import predictive

    system = gen.normalize(body["system"])
    tdir = os.path.join(_workdir(system, default_workdir), "transitions", body["run"])
    if body.get("read"):   # the stored result only (CV analysis page)
        return {"run": body["run"], "predictive": predictive.load_result(tdir), "cv_profet": bool(predictive.cv_profet_dir(system))}
    return predictive.analyse(system, tdir, lambda_r=body.get("lambda_r"), lambda_c=body.get("lambda_c"),
                              ppa=body.get("ppa"), progress=progress or (lambda s: None))


def api_cv_status(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """CV library per run: the CVs its order data carries (and since which path), how many stored paths still have
    their frames, what the evaluation afterwards has cached, its job."""
    from infretis.tools.designer import cvs as cvlib
    import tomli

    system = gen.normalize(body["system"])
    wd = _workdir(system, default_workdir)
    try:
        lib = cvlib.normalize(system)
        err = None
    except ValueError as exc:
        lib, err = [], str(exc)
    sigs = {c["name"]: cvlib.signature(c) for c in lib}
    runs = {}
    for spec in gen.directions(system):
        tdir = os.path.join(wd, "transitions", spec["name"])
        if not os.path.isfile(os.path.join(tdir, "infretis.toml")):
            continue
        with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
            cfg = tomli.load(fh)
        ent: Dict[str, Any] = {"in_order_data": [c["name"] for c in cvlib.run_cvs(cfg)],
                               "layouts": (cfg.get("designer") or {}).get("cv_layouts") or []}
        try:
            ent.update(cvlib.stored_paths(tdir))
        except Exception as exc:  # pylint: disable=broad-except
            ent["stored_error"] = str(exc)
        cache = cvlib.load_cache(tdir)
        ent["cached"] = {n: {"paths": c["n_paths"], "time": c["time"], "current": c["signature"] == sigs.get(n)}
                         for n, c in cache.items()}
        info = gen.slurm_info(os.path.join(tdir, cvlib.CACHE)) if os.path.isdir(os.path.join(tdir, cvlib.CACHE)) else None
        ent["job"] = info
        runs[spec["name"]] = ent
    return {"cvs": [c["name"] for c in lib], "error": err, "runs": runs}


def api_cv_evaluate(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Submit cv.sh (the CVs on the stored frames) for the runs named; never twice for one run."""
    from infretis.tools.designer import cvs as cvlib

    system = gen.normalize(body["system"])
    wd = _workdir(system, default_workdir)
    cvlib.normalize(system)   # a broken definition fails here, not in the job
    out = {}
    with SUBMIT_LOCK:
        for name in body.get("runs") or []:
            tdir = os.path.join(wd, "transitions", name)
            if not os.path.isdir(os.path.join(tdir, "load")):
                out[name] = "no stored paths yet"
                continue
            d = os.path.join(tdir, cvlib.CACHE)
            if os.path.isdir(d) and gen.job_active(d):
                out[name] = f"job {gen.job_active(d)['job']} queued or running"
                continue
            if body.get("dry"):
                out[name] = "would submit"
                continue
            script = cvlib.write_job(system, tdir, body.get("cvs"))
            jid, msg = _sbatch(os.path.basename(script), d)
            out[name] = msg
    return {"runs": out}


def api_analyse_all(body: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    """Analyse every run (inft wham, as the per-run Analyse button): runs whose analysis is up to date are
    skipped, at most 4 run at the same time. body['names'] limits it to these runs."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    tdirs = os.path.join(_workdir(system, default_workdir), "transitions")
    names = body.get("names") or sorted(
        d for d in os.listdir(tdirs) if os.path.isfile(os.path.join(tdirs, d, "infretis.toml"))) if os.path.isdir(tdirs) else []
    say = progress or (lambda s: None)
    out: Dict[str, Any] = {}

    def one(name: str) -> Dict[str, Any]:
        tdir = os.path.join(tdirs, name)
        before = pages.retis_page(system, tdir)
        if before and before.get("status") == "ok" and not before.get("stale"):
            return {"status": "ok", "up_to_date": True, "summary": before.get("summary"), "rel_err": before.get("rel_err"),
                    "n_paths": before.get("n_paths")}
        res = pages.retis_page(system, tdir, compute=True)
        out1 = {k: res.get(k) for k in ("status", "summary", "rel_err", "n_paths", "reactive")}
        out1["error"] = res.get("analysis_error")
        return out1

    say(f"analysing {len(names)} runs")
    with ThreadPoolExecutor(max_workers=max(1, min(4, len(names)))) as pool:
        futs = {pool.submit(one, n): n for n in names}
        for k, fut in enumerate(as_completed(futs), 1):
            n = futs[fut]
            try:
                out[n] = fut.result()
            except Exception as err:  # pylint: disable=broad-except
                out[n] = {"status": "failed", "error": str(err)[-500:]}
            say(f"{k} of {len(names)} analysed (last: {n}, {out[n].get('status')})")
    return {"runs": out}


def api_analyse_series(body: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    """Analyse every run of every temperature of the series at the same time (the rates of the Arrhenius fits): as
    Analyse all runs in each temperature, but in one pool (as many at once as the server has cores, at most 8)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from infretis.tools.designer import pages
    from infretis.tools.designer import temperature as TS

    base = TS.base_of(_workdir(gen.normalize(body["system"]), default_workdir))
    items = []
    for m in TS.members(base):
        tdirs = os.path.join(m["workdir"], "transitions")
        if not os.path.isdir(tdirs):
            continue
        sysm = gen.normalize(TS._load(m["workdir"]))   # pylint: disable=protected-access
        for n in sorted(os.listdir(tdirs)):
            if os.path.isfile(os.path.join(tdirs, n, "infretis.toml")):
                items.append((m["T"], n, sysm, os.path.join(tdirs, n)))
    say = progress or (lambda s: None)

    def one(system: Dict[str, Any], tdir: str) -> Dict[str, Any]:
        before = pages.retis_page(system, tdir)
        if before and before.get("status") == "ok" and not before.get("stale"):
            return {"status": "ok", "up_to_date": True, "summary": before.get("summary"), "rel_err": before.get("rel_err"),
                    "n_paths": before.get("n_paths")}
        res = pages.retis_page(system, tdir, compute=True)
        out1 = {k: res.get(k) for k in ("status", "summary", "rel_err", "n_paths", "reactive")}
        out1["error"] = res.get("analysis_error")
        return out1

    out: Dict[str, Dict[str, Any]] = {}
    say(f"analysing {len(items)} runs in {len({i[0] for i in items})} temperatures")
    with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 4, len(items)))) as pool:
        futs = {pool.submit(one, s, d): (T, n) for T, n, s, d in items}
        for k, fut in enumerate(as_completed(futs), 1):
            T, n = futs[fut]
            try:
                r = fut.result()
            except Exception as err:  # pylint: disable=broad-except
                r = {"status": "failed", "error": str(err)[-500:]}
            out.setdefault(TS.fmt_T(T), {})[n] = r
            say(f"{k} of {len(items)} analysed (last: T = {TS.fmt_T(T)} {n}, {r.get('status')})")
    return {"temperatures": out}


def api_state_network(body: Dict[str, Any]) -> Dict[str, Any]:
    """Free energies of the states from the rates in body['status'] (the page's last Status)."""
    from infretis.tools.designer import state_network

    return json_safe(state_network.analyse_states(gen.normalize(body["system"]), body.get("status") or {}))


def _project_facts(path: str, jobs: List[str]) -> Dict[str, Any]:
    """Name, engine, states, runs and SLURM jobs of a project for the landing page (cheap: no sacct)."""
    out: Dict[str, Any] = {"name": os.path.basename(path.rstrip("/"))}
    try:
        with open(os.path.join(path, "system.json"), encoding="utf-8") as fh:
            sysd = json.load(fh)
        out["states"] = len(sysd.get("states") or [])
        out["arrows"] = len(sysd.get("transitions") or [])
        eng = sysd.get("engine") or {}
        out["engine"] = eng.get("class", "")
        if eng.get("class") == "lammps" and str((eng.get("settings") or {}).get("atom_style", "")) == "oxdna":
            out["engine"] = "oxDNA (LAMMPS)"
        out["modules"] = list(sysd.get("modules") or [])
        for key in ("palette", "page_color", "temperature_palette", "temperature_of"):   # colours on the landing page
            if sysd.get(key) not in (None, ""):
                out[key] = sysd[key]
    except (OSError, ValueError):
        pass
    tdir = os.path.join(path, "transitions")
    try:
        out["runs"] = sum(os.path.isfile(os.path.join(tdir, d, "infretis.toml")) for d in os.listdir(tdir))
    except OSError:
        out["runs"] = 0
    out["outsourced"] = os.path.islink(tdir)
    real = os.path.realpath(path)
    roots = [real] + ([os.path.realpath(tdir)] if out["outsourced"] else [])
    out["jobs"] = sum(any(w == r or w.startswith(r + os.sep) for r in roots) for w in jobs)
    return out


def group_series(rec: List[Dict[str, Any]], jobs: List[str]) -> List[Dict[str, Any]]:
    """Recent projects with the members of a temperature series folded into one entry per series.

    The entry (``series``: True) stands where its newest visited member stood and carries the base project's facts
    and colours, ``path`` = the base, ``last`` = the member visited last, ``members`` = every temperature of the
    series (cold to warm: T, workdir, name, base, seen, page, runs, jobs) and ``runs`` / ``jobs`` summed over them,
    ``T_unit`` "K" or "". A member never shows twice; projects outside a series stay as they are. Cheap: system.json
    files and folder listings only.
    """
    from infretis.tools.designer import temperature as TS

    by_path = {os.path.realpath(x["path"]): x for x in rec}
    out: List[Dict[str, Any]] = []
    done = set()
    for r in rec:
        if not r.get("exists"):
            out.append(r)
            continue
        try:
            base = TS.base_of(r["path"])
            ms = TS.members(base)
            kel = TS.kelvin(TS._load(base))         # pylint: disable=protected-access
        except (OSError, ValueError):
            out.append(r)
            continue
        if len(ms) < 2:
            out.append(r)
            continue
        key = os.path.realpath(base)
        if key in done:
            continue
        done.add(key)
        members = []
        for m in ms:
            x = by_path.get(os.path.realpath(m["workdir"]))
            f = x if x is not None and "runs" in x else _project_facts(m["workdir"], jobs)
            members.append({"T": m["T"], "workdir": m["workdir"], "name": m["name"], "base": m["base"],
                            "seen": (x or {}).get("seen"), "page": (x or {}).get("page"),
                            "runs": f.get("runs", 0), "jobs": f.get("jobs", 0)})
        bf = by_path.get(key) if "runs" in (by_path.get(key) or {}) else _project_facts(base, jobs)
        out.append({**bf, "path": base, "exists": True, "series": True, "members": members, "last": r["path"],
                    "seen": r.get("seen"), "page": r.get("page"), "T_unit": "K" if kel else "",
                    "runs": sum(m["runs"] for m in members), "jobs": sum(m["jobs"] for m in members)})
    return out


def api_home(default_workdir: str) -> Dict[str, Any]:
    """The landing page: recent projects (newest first) with their facts."""
    from infretis.tools.designer import prefs

    from infretis.tools.designer import localjobs

    try:
        out = subprocess.run(["squeue", "--me", "-h", "-o", "%Z"], capture_output=True, text=True, timeout=30).stdout
        jobs = [os.path.realpath(x.strip()) for x in out.splitlines() if x.strip()]
    except (OSError, subprocess.SubprocessError):
        jobs = []
    jobs += [os.path.realpath(f) for f in localjobs.active_folders()]
    rec = []
    for r in prefs.recent():
        if r["exists"]:
            r.update(_project_facts(r["path"], jobs))
        else:
            r["name"] = os.path.basename(r["path"].rstrip("/"))
        rec.append(r)
    return {"recent": group_series(rec, jobs), "base": default_workdir}


def api_start(body: Dict[str, Any]) -> Dict[str, Any]:
    """Which project the page opens (prefs.start_project): the one named, else the last one, else the landing page."""
    from infretis.tools.designer import prefs

    return prefs.start_project(body.get("explicit"))


def api_remember(body: Dict[str, Any]) -> Dict[str, Any]:
    """The open project, its page and selection (run, state), so that the next start returns there."""
    from infretis.tools.designer import prefs

    project = body.get("project") or ""
    if not prefs.is_project(project):
        return {"remembered": False}
    page = body.get("page")
    prefs.remember(project, page if page in prefs.PAGES else None, body.get("selection"))
    return {"remembered": True}


def api_forget(body: Dict[str, Any]) -> Dict[str, Any]:
    from infretis.tools.designer import prefs

    prefs.forget(body["project"])
    return {"forgotten": body["project"]}


def api_temperatures(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """The temperature series the open project belongs to: its members, and which one is open."""
    from infretis.tools.designer import temperature as TS

    wd = _workdir(gen.normalize(body["system"]), default_workdir)
    if not os.path.isfile(os.path.join(wd, "system.json")):
        return {"members": [], "base": None, "open": wd}
    base = TS.base_of(wd)
    try:
        ms = TS.members(base)
    except ValueError as err:
        return {"members": [], "base": base, "open": wd, "problem": str(err)}
    for m in ms:
        tdir = os.path.join(m["workdir"], "transitions")
        m["runs"] = len([d for d in os.listdir(tdir) if os.path.isfile(os.path.join(tdir, d, "infretis.toml"))]) \
            if os.path.isdir(tdir) else 0
        m["open"] = os.path.realpath(m["workdir"]) == os.path.realpath(wd)
    sysb = json.load(open(os.path.join(base, "system.json"), encoding="utf-8"))
    return {"members": ms, "base": base, "open": wd, "kelvin": TS.kelvin(sysb),
            "T_unit": "K" if TS.kelvin(sysb) else "reduced units"}


def api_add_temperatures(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    from infretis.tools.designer import temperature as TS

    wd = _workdir(gen.normalize(body["system"]), default_workdir)
    if not os.path.isfile(os.path.join(wd, "system.json")):
        raise ValueError("save the project first (its system.json is copied for every temperature)")
    return {"made": TS.add_members(TS.base_of(wd), [float(x) for x in body.get("temperatures") or []])}


def api_temperature_palette(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """The cold -> warm palette of a temperature series (system.json "temperature_palette") into the project and every
    temperature member, so all of them colour the temperatures alike. The open one (body["system"]) is left out: the
    page saves it itself."""
    from infretis.tools.designer import temperature as TS

    name = str(body.get("palette") or "")
    if not name or len(name) > 40 or not all(c.isalnum() or c in "-_" for c in name):
        raise ValueError(f"not a palette name: {name!r}")
    wd = _workdir(gen.normalize(body["system"]), default_workdir)
    if not os.path.isfile(os.path.join(wd, "system.json")):
        raise ValueError("save the project first")
    written = []
    for m in TS.members(TS.base_of(wd)):
        if os.path.realpath(m["workdir"]) == os.path.realpath(wd):
            continue
        fname = os.path.join(m["workdir"], "system.json")
        with open(fname, encoding="utf-8") as fh:
            sysd = json.load(fh)
        if sysd.get("temperature_palette") == name:
            continue
        sysd["temperature_palette"] = name
        with open(fname, "w", encoding="utf-8") as fh:
            json.dump(sysd, fh, indent=1)
        written.append(m["workdir"])
    return {"palette": name, "written": written}


ENGINE_PER_TEMPERATURE = ("temperature",)   # engine settings each member of a temperature series keeps


def _short(value: Any, n: int = 60) -> Any:
    if value is None:
        return None
    text = value if isinstance(value, str) else json.dumps(value)
    return text if len(text) <= n else text[:n - 1] + "…"


def _key_diff(old: Dict[str, Any], new: Dict[str, Any], prefix: str) -> List[Dict[str, Any]]:
    return [{"key": prefix + k, "old": _short(old.get(k)), "new": _short(new.get(k))}
            for k in sorted(set(old) | set(new), key=str) if old.get(k) != new.get(k)]


def api_apply_settings_temperatures(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """The settings and the engine of the open project (body["system"]) into every other temperature of its series.

    Copied: ``settings`` (the RETIS / infinit / SLURM settings of the Settings panel, generate.DEFAULTS) as a whole,
    and ``engine`` (class, settings, files, ...) except the engine settings in ENGINE_PER_TEMPERATURE, which each
    member keeps. Not copied: name, workdir, temperature_of, colours, temperature_palette, modules, the drawing
    (states, transitions with their order parameters and interfaces) and everything else. ``dry``: nothing is
    written, the changes are listed. The open project is left out (the page saves it); runs are not touched (the
    settings apply at a run's next Regenerate / Restart). Returns ``members`` [{workdir, T, name, changes: [{key,
    old, new}]}] (values shortened), ``changed`` (members with changes) and ``source_T``.
    """
    import copy

    from infretis.tools.designer import temperature as TS

    src = gen.normalize(body["system"])
    wd = _workdir(src, default_workdir)
    if not os.path.isfile(os.path.join(wd, "system.json")):
        raise ValueError("save the project first")
    ms = TS.members(TS.base_of(wd))
    if len(ms) < 2:
        raise ValueError("this project is not part of a temperature series (add temperatures first)")
    dry = bool(body.get("dry"))
    chosen = body.get("members")   # the temperatures selected in the dialog (member folders); None: all
    chosen = None if chosen is None else {os.path.realpath(x) for x in chosen}
    src_settings = copy.deepcopy(src.get("settings") or {})
    src_eng = copy.deepcopy(src.get("engine") or {})
    try:
        source_T = TS.engine_T(src)
    except ValueError:
        source_T = None
    out = []
    for m in ms:
        if os.path.realpath(m["workdir"]) == os.path.realpath(wd):
            continue
        if chosen is not None and os.path.realpath(m["workdir"]) not in chosen:
            continue
        fname = os.path.join(m["workdir"], "system.json")
        with open(fname, encoding="utf-8") as fh:
            sysd = json.load(fh)
        eng = sysd.get("engine") or {}
        own = eng.get("settings") or {}
        new_eng = copy.deepcopy(src_eng)
        new_eng["settings"] = {k: v for k, v in (src_eng.get("settings") or {}).items() if k not in ENGINE_PER_TEMPERATURE}
        for k in ENGINE_PER_TEMPERATURE:
            if k in own:
                new_eng["settings"][k] = own[k]
        changes = _key_diff(sysd.get("settings") or {}, src_settings, "settings.")
        for k in sorted(set(eng) | set(new_eng), key=str):
            a, b = eng.get(k), new_eng.get(k)
            if isinstance(a, dict) and isinstance(b, dict):
                changes += _key_diff(a, b, f"engine.{k}.")
            elif a != b:
                changes.append({"key": f"engine.{k}", "old": _short(a), "new": _short(b)})
        if changes and not dry:
            sysd["settings"] = copy.deepcopy(src_settings)
            sysd["engine"] = new_eng
            with open(fname, "w", encoding="utf-8") as fh:
                json.dump(sysd, fh, indent=1)
        out.append({"workdir": m["workdir"], "T": m["T"], "name": m["name"], "changes": changes})
    return {"source": wd, "source_T": source_T, "dry": dry, "members": out,
            "changed": sum(1 for x in out if x["changes"])}


NETWORK_KEYS = ("states", "transitions", "layout", "cvs")   # the drawing: the same rate network at every temperature


def network_into(src: Dict[str, Any], sysd: Dict[str, Any]) -> List[str]:
    """The rate network of ``src`` (NETWORK_KEYS: states with their structures, arrows with their order parameters,
    label positions, CV library) into the system ``sysd`` of another temperature, in place. An arrow keeps its own
    ``probe`` (measured at that temperature) when it is still drawn; the interfaces are placed per temperature
    from its own state MDs anyway. Returns the changes, one short line each (names of states and arrows)."""
    import copy

    def names(d):
        return {s["id"]: s.get("name", s["id"]) for s in d.get("states") or []}

    def arrow(d, t):
        n = names(d)
        return f"{n.get(t.get('from'), t.get('from'))} → {'/'.join(n.get(x, x) for x in gen.targets_of(t))}"

    out: List[str] = []
    old_s, new_s = {s["id"]: s for s in sysd.get("states") or []}, {s["id"]: s for s in src.get("states") or []}
    out += [f"+ state {new_s[k].get('name', k)}" for k in new_s if k not in old_s]
    out += [f"− state {old_s[k].get('name', k)}" for k in old_s if k not in new_s]
    out += [f"state {new_s[k].get('name', k)} changed" + (f" (was {old_s[k].get('name')})" if old_s[k].get("name") != new_s[k].get("name") else "")
            for k in new_s if k in old_s and old_s[k] != new_s[k]]
    old_t, new_t = {t["id"]: t for t in sysd.get("transitions") or []}, {t["id"]: t for t in src.get("transitions") or []}
    strip = lambda t: {k: v for k, v in t.items() if k != "probe"}   # noqa: E731
    out += [f"+ arrow {arrow(src, new_t[k])}" for k in new_t if k not in old_t]
    out += [f"− arrow {arrow(sysd, old_t[k])}" for k in old_t if k not in new_t]
    out += [f"arrow {arrow(src, new_t[k])} changed" for k in new_t if k in old_t and strip(old_t[k]) != strip(new_t[k])]
    for k in ("layout", "cvs"):
        if (sysd.get(k) or None) != (src.get(k) or None):
            out.append(f"{'label positions' if k == 'layout' else 'CV library'} changed")
    if out:
        trans = copy.deepcopy(src.get("transitions") or [])
        for t in trans:
            if t["id"] in old_t:
                t["probe"] = copy.deepcopy(old_t[t["id"]].get("probe") or {})
            else:
                t["probe"] = {}
        sysd["states"], sysd["transitions"] = copy.deepcopy(src.get("states") or []), trans
        for k in ("layout", "cvs"):
            if src.get(k) is None:
                sysd.pop(k, None)
            else:
                sysd[k] = copy.deepcopy(src[k])
    return out


def api_exclude_temperatures(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """'does not occur' of one arrow (body: id, exclude = the reason, or empty / None: it occurs) into every other
    temperature of the series of the open project: whether a reaction occurs is the same at every temperature. The
    open project is left out (the page saves it). Members without that arrow are listed in ``missing``. Not in a
    series: nothing to do."""
    from infretis.tools.designer import temperature as TS

    src = body["system"]
    wd = _workdir(src, default_workdir)
    tid, why = body["id"], body.get("exclude") or None
    if not os.path.isfile(os.path.join(wd, "system.json")):
        return {"written": [], "missing": []}
    written, missing = [], []
    for m in TS.members(TS.base_of(wd)):
        if os.path.realpath(m["workdir"]) == os.path.realpath(wd):
            continue
        fname = os.path.join(m["workdir"], "system.json")
        with open(fname, encoding="utf-8") as fh:
            sysd = json.load(fh)
        t = next((x for x in sysd.get("transitions") or [] if x.get("id") == tid), None)
        if t is None:
            missing.append(m["T"])
            continue
        if (t.get("exclude") or None) == why:
            continue
        if why:
            t["exclude"] = why
        else:
            t.pop("exclude", None)
        with open(fname, "w", encoding="utf-8") as fh:
            json.dump(sysd, fh, indent=1)
        written.append(m["T"])
    return {"written": written, "missing": missing}


RUN_ALL_WHAT = ("md", "retis", "retis+restart", "restart", "stop", "generate")


def _never_generated(system: Dict[str, Any], workdir: str) -> bool:
    tdir = os.path.join(workdir, "transitions")
    runs = any(os.path.isfile(os.path.join(tdir, d, "infretis.toml")) for d in os.listdir(tdir)) if os.path.isdir(tdir) else False
    return not runs and not any(v.get("generated") for v in gen.md_status(system, workdir).values())


def _generate_blockers(system: Dict[str, Any]) -> List[str]:
    """What keeps Generate from writing a project: arrows without an order parameter, states without a structure."""
    st = {x["id"]: x for x in system["states"]}
    out = []
    for spec in gen.directions(system):
        if gen.excluded(spec["t"]) or spec.get("op"):
            continue
        out.append(f"the arrow {st[spec['from']]['name']} -> {'/'.join(st[x]['name'] for x in spec['targets'])} has no order parameter")
    for sid in gen.states_in_runs(system):
        if not st[sid].get("xyz"):
            out.append(f"the state {st[sid]['name']} has no structure")
    return out


def _run_all_member(system: Dict[str, Any], workdir: str, what: str, dry: bool, progress, label: str) -> Dict[str, Any]:
    """Run MD / Run RETIS (/ Restart) of one temperature, as its buttons do: Generate when it was never generated, the
    MDs that have none (_submit_md), the runs not started (_submit), what stopped (api_restart_all)."""
    res: Dict[str, Any] = {"actions": [], "blockers": [], "submitted": [], "error": None}
    if _never_generated(system, workdir):
        res["blockers"] = _generate_blockers(system)
        if res["blockers"]:
            return res
        n_md = len([s for s in gen.states_in_runs(system)
                    if any(x.get("op") and s in [x["from"]] + list(x["targets"]) for x in gen.directions(system))])
        n_runs = len([x for x in gen.directions(system) if not gen.excluded(x["t"])])
        res["actions"].append("generate")
        if dry:
            res["actions"].append(f"{n_md} MD job{'s' if n_md != 1 else ''}")
            if what != "md":
                res["actions"].append(f"{n_runs} RETIS run{'s' if n_runs != 1 else ''}")
            return res
        progress(f"{label}: Generate")
        made = gen.generate(system, workdir)
        res["submitted"].append(f"generated ({len(made)} folders)")
    progress(f"{label}: Run MD")
    with SUBMIT_LOCK:
        md = _submit_md({"system": system, "dry": dry}, workdir)
    for k, v in md.items():
        if v.get("blocked"):
            res["blockers"].append(f"MD {k}: {v['message']}")
        elif v.get("new") and not dry:
            res["submitted"].append(f"MD {k}: {v['message']}")
    n = sum(1 for v in md.values() if v.get("new"))
    if dry and n:
        res["actions"].append(f"{n} MD job{'s' if n != 1 else ''}")
    if what in ("retis", "retis+restart"):
        progress(f"{label}: Run RETIS")
        with SUBMIT_LOCK:
            r = _submit({"system": system, "dry": dry}, workdir)
        runs = {k: str(v) for k, v in r.items() if k not in ("MD", "_new")}
        new_runs = [k for k, v in runs.items() if ("will be submitted" in v if dry else "submitted job" in v)]
        for k, v in runs.items():
            if "inspect it" in v or "does not exist on this cluster" in v or v.startswith("not submitted"):
                res["blockers"].append(f"{k}: {v}")
            elif k in new_runs and not dry:
                res["submitted"].append(f"{k}: {v}")
        if dry and new_runs:
            res["actions"].append(f"{len(new_runs)} RETIS run{'s' if len(new_runs) != 1 else ''}")
    if what == "retis+restart":
        progress(f"{label}: Restart")
        plan = api_restart_all({"system": system, "dry": dry}, workdir)
        sub = {k: str(v) for k, v in (plan.get("submit") or {}).items() if k != "_new"}
        if dry:
            n = (plan.get("submit") or {}).get("_new", 0)
            if n:
                res["actions"].append(f"{n} restart{'s' if n != 1 else ''}")
        else:
            res["submitted"] += [f"restart {k}: {v}" for k, v in sub.items() if "submitted job" in v]
    return res


def _generate_member(src: Dict[str, Any], system: Dict[str, Any], workdir: str, here: bool, dry: bool, progress,
                     label: str) -> Dict[str, Any]:
    """Generate runs of one temperature with the rate network of the open project ``src`` (network_into: the other
    temperatures get its states, arrows, order parameters and CVs first, keeping their own temperature, settings and
    probes), as the Generate button does: missing folders are written, started runs are left as they are."""
    res: Dict[str, Any] = {"actions": [], "blockers": _generate_blockers(src), "submitted": [], "error": None}
    if res["blockers"]:
        return res
    changes = [] if here else network_into(src, system)
    if changes:
        res["actions"].append(f"rate network: {len(changes)} change{'s' if len(changes) != 1 else ''}")
        res["details"] = changes
    res["actions"].append("generate")
    if dry:
        return res
    progress(f"{label}: Generate")
    made = gen.generate(gen.normalize(system), workdir)
    res["submitted"].append((f"rate network updated ({len(changes)} change{'s' if len(changes) != 1 else ''}), " if changes else "")
                            + f"generated ({len(made)} folders)")
    if here:
        res["system"] = system
    return res


def _stop_member(system: Dict[str, Any], workdir: str, dry: bool, progress, label: str) -> Dict[str, Any]:
    """■ Stop all of one temperature: api_stop_all with its own rules (linked runs by the stop command of their
    linked_runs.toml, linked runs without one left to their own scripts, everything else scancel). Dry: the queued and
    running jobs it would stop, with their job ids."""
    res: Dict[str, Any] = {"actions": [], "blockers": [], "submitted": [], "error": None}
    linked_run, linked_cfg = getattr(gen, "linked_run", None), getattr(gen, "linked_cfg", None)
    tdir = os.path.join(workdir, "transitions")
    for name in sorted(os.listdir(tdir)) if linked_run and linked_cfg and os.path.isdir(tdir) else []:
        folder = os.path.join(tdir, name)
        if linked_run(folder) and not linked_cfg(folder).get("stop") and gen.job_active(folder):
            res["blockers"].append(f"{name}: linked run without a stop command (stop it with its own scripts)")
    if dry:
        jobs = api_stop_all({"system": system, "dry": True}, workdir)["jobs"]
        res["actions"] = [f"{j['what']}: job {j['job']}" + (f" ({j['state']})" if j.get("state") else "") for j in jobs]
        return res
    progress(f"{label}: Stop all")
    r = api_stop_all({"system": system}, workdir)
    if r["jobs"]:
        res["submitted"].append(r["message"])
    return res


def _restart_member(system: Dict[str, Any], workdir: str, dry: bool, progress, label: str) -> Dict[str, Any]:
    """↻ Restart RETIS of one temperature: api_restart_all with its own rules (what stopped resumes; queued, running,
    finished and converged runs and runs that never started are left alone). Dry: what would resume."""
    res: Dict[str, Any] = {"actions": [], "blockers": [], "submitted": [], "error": None}
    if not dry:
        progress(f"{label}: Restart")
    plan = api_restart_all({"system": system, "dry": dry}, workdir)
    sub = {k: str(v) for k, v in (plan.get("submit") or {}).items() if k != "_new"}
    why = {x["what"]: x["reason"] for x in plan.get("failed") or []}
    again = {x["what"]: x for x in plan.get("cancel") or []}
    for k, v in sub.items():
        if "inspect it" in v or "does not exist on this cluster" in v or v.startswith("not submitted"):
            res["blockers"].append(f"{k}: {v}")
            continue
        if not ("will be submitted" in v if dry else "submitted job" in v):
            continue
        note = [f"failed: {why[k]}, marked as inspected"] if k in why else []
        note += [f"job {again[k]['job']} never starts ({again[k]['reason']}): queued again"] if k in again else []
        if dry:
            how = v.split(": will be submitted")[0] if ": will be submitted" in v else ""
            res["actions"].append(k + (f": {how}" if how else "") + (f" ({'; '.join(note)})" if note else ""))
        else:
            res["submitted"].append(f"restart {k}: {v}" + (f" ({'; '.join(note)})" if note else ""))
    return res


def api_run_all_temperatures(body: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    """Run MD / Run RETIS / Restart / Stop all in every (selected) temperature of the series of the open project (the ▾
    of those buttons). ``what`` "restart" / "stop": ↻ Restart RETIS (_restart_member) / ■ Stop all (_stop_member) of
    each temperature, with the rules of the single-project buttons. ``what`` "generate" (▾ of Generate runs): the
    rate network of the open project into the other temperatures, then Generate in each (_generate_member); the
    open one comes back with its ``system``.

    ``what``: "md" (Generate where never generated, then the MDs that have none), "retis" (that, then the runs not
    started, after the MDs of their states) or "retis+restart" (and Restart what stopped). Everything else is left
    as the single-project buttons leave it (queued, running, finished, converged, failed and not inspected). ``dry``:
    the plan only. The open project is taken as the page has it (body["system"]), the others from their system.json.
    Per temperature, cold to warm: actions (dry), blockers, submitted (with job ids) and an error, if one came up:
    an error in one temperature does not stop the others.
    """
    from infretis.tools.designer import temperature as TS

    progress = progress or (lambda text: None)
    what = body.get("what") or "retis"
    if what not in RUN_ALL_WHAT:
        raise ValueError(f"what: one of {', '.join(RUN_ALL_WHAT)}, not {what!r}")
    dry = bool(body.get("dry"))
    src = gen.normalize(body["system"])
    wd = _workdir(src, default_workdir)
    if not os.path.isfile(os.path.join(wd, "system.json")):
        raise ValueError("save the project first")
    ms = TS.members(TS.base_of(wd))
    if len(ms) < 2:
        raise ValueError("this project is not part of a temperature series (add temperatures first)")
    chosen = body.get("members")   # the temperatures selected in the dialog (member folders); None: all
    chosen = None if chosen is None else {os.path.realpath(x) for x in chosen}
    out = []
    for m in ms:
        if chosen is not None and os.path.realpath(m["workdir"]) not in chosen:
            continue
        here = os.path.realpath(m["workdir"]) == os.path.realpath(wd)
        ent = {"T": m["T"], "workdir": m["workdir"], "name": m["name"], "open": here}
        try:
            system = src if here else gen.normalize(TS._load(m["workdir"]))     # pylint: disable=protected-access
            system["workdir"] = m["workdir"]
            one, label = {"stop": _stop_member, "restart": _restart_member}.get(what), f"T = {m['T']:g}"
            if what == "generate":
                ent.update(_generate_member(src, system, m["workdir"], here, dry, progress, label))
            else:
                ent.update(one(system, m["workdir"], dry, progress, label) if one
                           else _run_all_member(system, m["workdir"], what, dry, progress, label))
        except Exception as err:  # pylint: disable=broad-except
            ent.update({"actions": ent.get("actions", []), "blockers": ent.get("blockers", []),
                        "submitted": ent.get("submitted", []), "error": str(err).split("\n")[0]})
        out.append(ent)
    return {"what": what, "dry": dry, "members": out}


def api_temperature_series(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Rates per arrow and temperature, Arrhenius fits, free energies per temperature, prediction at body['at']."""
    from infretis.tools.designer import temperature as TS

    wd = _workdir(gen.normalize(body["system"]), default_workdir)
    at = body.get("at")
    return json_safe(TS.series(TS.base_of(wd), float(at) if at not in (None, "") else None,
                               components=body.get("components") or None))


def api_arrhenius_plot(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """The Arrhenius figure of the series as files (PDF, PNG, CSV) in <project>/plots/; GET /plot serves them."""
    from infretis.tools.designer import arrhenius_plot as AP
    from infretis.tools.designer import temperature as TS

    wd = _workdir(gen.normalize(body["system"]), default_workdir)
    base = TS.base_of(wd)
    at = body.get("at")
    at = float(at) if at not in (None, "") else None
    ts = TS.series(base, at, components=body.get("components") or None)
    return {**AP.save(ts, base, at), "workdir": base}


def restart_self(delay: float = 0.5) -> None:
    """Replace this server process by a fresh one with the same arguments (same pid, so ``infretissimo status``
    stays right): the newest code is loaded, as with ``infretissimo encore``. Background jobs of InfRETISsimo
    (analysis, generate) are cut off; the SLURM jobs of the runs go on."""
    def _go():
        time.sleep(delay)
        sys.stdout.flush()
        sys.stderr.flush()
        argv = list(getattr(sys, "orig_argv", []) or [sys.executable] + sys.argv)
        print(f"===== restart in place {time.strftime('%Y-%m-%d %H:%M:%S')} (button) =====", flush=True)
        try:
            workers.shutdown()     # the pool's processes would outlive the exec
        except Exception:  # pylint: disable=broad-except
            pass
        os.execv(sys.executable, [sys.executable] + argv[1:])
    threading.Thread(target=_go, daemon=True).start()


SERVER_STARTED = time.time()


def api_code_stale() -> Dict[str, Any]:
    """Code files of infretis / inftools this server has loaded and that changed after it started (F7 of FAULTS.md).

    The server keeps the code it loaded at its start: submit, repair and checks of a newer commit only act after
    ⟳ Server. The page asks every minute and marks the button.
    """
    import importlib

    roots = []
    for pkg in ("infretis", "inftools"):   # inftools is a namespace package: its __path__, no __file__
        try:
            mod = importlib.import_module(pkg)
        except ImportError:
            continue
        roots += [os.path.dirname(os.path.abspath(d)) + os.sep for d in list(getattr(mod, "__path__", []) or [])]
    roots = tuple(roots)
    stale = []
    for name, mod in list(sys.modules.items()):
        path = getattr(mod, "__file__", None) or ""
        if not path.startswith(roots):
            continue
        try:
            if os.path.getmtime(path) > SERVER_STARTED:
                stale.append(name)
        except OSError:
            pass
    return {"stale": sorted(stale), "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(SERVER_STARTED))}


def api_restart_server(dry: bool = False) -> Dict[str, Any]:
    """Restart in place; ``dry``: only what a restart would cut off (the page asks before it only then)."""
    with JOBS_LOCK:
        running = [j.get("label") for j in JOBS.values() if not j.get("done")]
    if dry:
        return {"cut_off": running}
    restart_self()
    return {"restarting": True, "pid": os.getpid(), "cut_off": running}


PLOT_TYPES = {".pdf": "application/pdf", ".png": "image/png", ".svg": "image/svg+xml", ".csv": "text/csv"}


def plot_file(workdir: str, name: str) -> Optional[str]:
    """A file of <project>/plots/ (plain name, known type), else None."""
    from infretis.tools.designer import temperature as TS

    name = os.path.basename(name or "")
    if not name or os.path.splitext(name)[1] not in PLOT_TYPES:
        return None
    path = os.path.join(TS.base_of(os.path.abspath(os.path.expanduser(workdir))), "plots", name)
    return path if os.path.isfile(path) else None


def api_adjust_run(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Change the infinit rounds still to come and maxlength of a stopped or failed run (RETIS sheet).

    A failed job counts as inspected afterwards: Run RETIS resumes the run with the new values.
    """
    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    tdir = os.path.join(workdir, "transitions", body["run"])
    with SUBMIT_LOCK:
        changes = pages.adjust_run(tdir, body.get("steps_per_iter"), body.get("maxlength"))
        fail = gen.failure(tdir)
        if changes and fail and not fail["inspected"]:
            pages.mark_inspected(tdir)
    return {"changes": changes}


def api_outsource_temperatures(body: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    """Outsource / bring back the RETIS runs of several temperatures of the series of the open project at once.

    Each temperature is a project of its own with its own transitions/, so this is outsource.py per member, as the
    single-project dialog does it. ``action``: "outsource" (``target``: one folder for the series; each member goes
    to <target>/<base project name>/<member folder name>, so they never collide) or "bring_back". ``dry``: the plan
    only (where the runs are now, the member's target, what would move with sizes, blockers such as queued or running
    jobs of that temperature), nothing moves. ``members``: the chosen member folders (None: all). Per temperature,
    cold to warm: location, target, actions, blockers, submitted (what moved) and an error, if one came up: an error in
    one temperature does not stop the others. The moves run under SUBMIT_LOCK (no submits meanwhile).
    """
    from infretis.tools.designer import outsource as O
    from infretis.tools.designer import prefs
    from infretis.tools.designer import temperature as TS

    progress = progress or (lambda text: None)
    action = body.get("action") or "outsource"
    if action not in ("outsource", "bring_back"):
        raise ValueError(f"action: outsource or bring_back, not {action!r}")
    dry = bool(body.get("dry"))
    wd = _workdir(gen.normalize(body["system"]), default_workdir)
    base = TS.base_of(wd)
    ms = TS.members(base)
    if len(ms) < 2:
        raise ValueError("this project is not part of a temperature series (add temperatures first)")
    target = str(body.get("target") or "").strip()
    if action == "outsource":
        if not target:
            raise ValueError("enter the folder the runs of the temperatures should move to")
        if not os.path.isabs(os.path.expanduser(target)):
            raise ValueError("enter an absolute path (starting with / or ~)")
        target = os.path.abspath(os.path.expanduser(target))
        if O._within(target, base):   # pylint: disable=protected-access
            raise ValueError("the folder lies inside the project: choose a folder on another storage area")
    chosen = body.get("members")
    chosen = None if chosen is None else {os.path.realpath(x) for x in chosen}
    out, moved_any = [], False
    for m in ms:
        mwd = m["workdir"]
        if chosen is not None and os.path.realpath(mwd) not in chosen:
            continue
        label = f"T = {m['T']:g}"
        ent: Dict[str, Any] = {"T": m["T"], "workdir": mwd, "name": m["name"], "open": os.path.realpath(mwd) == os.path.realpath(wd),
                               "location": "", "target": None, "actions": [], "blockers": [], "submitted": [], "error": None}
        try:
            st = O.status(mwd)
            ent["location"] = f"outsourced to {st['target']}" if st["outsourced"] else "in the project"
            if action == "outsource":
                dest = os.path.join(target, os.path.basename(base.rstrip(os.sep)), os.path.basename(mwd.rstrip(os.sep)))
                ent["target"] = dest
                pl = O.plan(mwd, dest, jobs_fn=O.running_jobs)
                ent["blockers"] = [p for p in pl["problems"] if not p.startswith("the RETIS runs are outsourced already")]
                ent["actions"] = [f"{mv['dir']}/: " + ("created empty" if mv["create"] else
                                  f"{O._gb(mv.get('bytes', 0))}, {mv.get('entries', 0)} entries") + f" -> {mv['dst']}"   # pylint: disable=protected-access
                                  for mv in pl["moves"]]
                if not dry and ent["actions"] and not ent["blockers"]:
                    with SUBMIT_LOCK:
                        r = O.outsource(mwd, dest, lambda s, label=label: progress(f"{label}: {s}"), jobs_fn=O.running_jobs)
                    ent["submitted"] = [f"{x['dir']}/ ({x['how']}) -> {os.path.join(r['target'], x['dir'])}" for x in r["moved"]]
                    moved_any = True
            elif st["outsourced"]:
                links = [d for d in O.RUN_DIRS if os.path.islink(os.path.join(mwd, d))]
                jobs = O._project_jobs(mwd, O.running_jobs)   # pylint: disable=protected-access
                if jobs:
                    ent["blockers"].append(f"{len(jobs)} SLURM job(s) of this temperature still queued or running ("
                                           + ", ".join(j["job"] for j in jobs[:5]) + "): stop them or wait")
                ent["actions"] = [f"{d}/ <- {os.path.realpath(os.path.join(mwd, d))}" for d in links]
                if not dry and ent["actions"] and not ent["blockers"]:
                    with SUBMIT_LOCK:
                        r = O.bring_back(mwd, lambda s, label=label: progress(f"{label}: {s}"), jobs_fn=O.running_jobs)
                    ent["submitted"] = [f"{x['dir']}/ ({x['how']}) <- {x['from']}" for x in r["moved"]]
        except Exception as err:  # pylint: disable=broad-except
            ent["error"] = str(err).split("\n")[0]
        out.append(ent)
    if moved_any:
        prefs.set_setting("outsource_parent", target)   # the next suggestion: this folder, not <target>/<base>
    return {"action": action, "dry": dry, "target": target or None, "members": out}


def api_outsource_status(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Where the RETIS runs of the project live, the space warning and the suggested folder of the dialog."""
    from infretis.tools.designer import outsource as O

    wd = _workdir(gen.normalize(body["system"]), default_workdir)
    out = O.status(wd)
    out["suggestion"] = O.suggestion(wd)
    from infretis.tools.designer import prefs   # pylint: disable=import-outside-toplevel
    out["last_parent"] = prefs.setting("outsource_parent")
    out["is_project"] = os.path.isfile(os.path.join(wd, "system.json"))
    return out


def api_outsource_plan(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """What outsourcing the runs into body['target'] would move, the free space there, and what forbids it."""
    from infretis.tools.designer import outsource as O

    wd = _workdir(gen.normalize(body["system"]), default_workdir)
    return O.plan(wd, str(body.get("target") or ""))


def api_outsource(body: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    """Move transitions/ + transitions_failed/ into body['target'] and leave symlinks (no submits meanwhile)."""
    from infretis.tools.designer import outsource as O

    wd = _workdir(gen.normalize(body["system"]), default_workdir)
    with SUBMIT_LOCK:
        return O.outsource(wd, str(body.get("target") or ""), progress or (lambda s: None))


def api_bring_back(body: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    """Move the outsourced runs back into the project folder."""
    from infretis.tools.designer import outsource as O

    wd = _workdir(gen.normalize(body["system"]), default_workdir)
    with SUBMIT_LOCK:
        return O.bring_back(wd, progress or (lambda s: None))


def api_stop_run(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """scancel the queued or running job of one run (RETIS sheet). infretis keeps restart.toml after every
    move, so Restart (or Run RETIS) resumes where it stopped; a cancelled job is no failure."""
    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    tdir = os.path.join(workdir, "transitions", body["run"])
    with SUBMIT_LOCK:
        active = gen.job_active(tdir)
        if not active:   # e.g. pressed again while the job syncs back and exits: nothing to do, no error
            return {"job": None, "message": f"{body['run']} has no queued or running job (already stopped)"}
        if gen.linked_run(tdir):
            return {"job": active["job"], "message": _stop_linked(tdir, active["job"])}
        _scancel([active["job"]])
    return {"job": active["job"], "message": f"job {active['job']} ({active['state'].lower()}) cancelled"}


def api_complete_path(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Folder completion of the path inputs (pathcomplete.py): ``path`` as typed, ``dirs_only`` (default true),
    ``limit``, ``base`` (the open project: relative paths start there, else in the start folder) and ``shortcuts``
    (also the shortcuts of an empty input: home, the open project, the start folder, project spaces, recent ones)."""
    from infretis.tools.designer import pathcomplete as PC

    base = str(body.get("base") or "")
    base = base if base and os.path.isabs(base) and os.path.isdir(base) else default_workdir
    out = PC.complete(str(body.get("path") or ""), base, dirs_only=body.get("dirs_only", True) is not False,
                      limit=int(body.get("limit") or PC.LIMIT))
    if body.get("shortcuts"):
        out["shortcuts"] = PC.shortcuts(base if os.path.isfile(os.path.join(base, "system.json")) else "", default_workdir)
    return out


def api_stop_all(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """scancel every queued or running job of this project: the state MDs (md/*) and the runs (transitions/*).

    dry: only list them (for the confirmation). Runs resume from restart.toml (Restart / Run RETIS);
    a cancelled MD is written again by Run MD. Cancelled jobs are no failures.
    """
    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    jobs = []
    for kind in ("md", "transitions"):
        root = os.path.join(workdir, kind)
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            folder = os.path.join(root, name)
            if gen.linked_run(folder) and not gen.linked_cfg(folder).get("stop"):
                continue   # a linked run without a stop command is not InfRETISsimo's to stop
            active = gen.job_active(folder) if os.path.isdir(folder) else None
            if active:
                jobs.append({"folder": folder, "what": ("MD " if kind == "md" else "") + name, "job": active["job"],
                             "state": (active.get("state") or "").split()[0].lower() if active.get("state") else ""})
    public = [{k: v for k, v in j.items() if k != "folder"} for j in jobs]
    if body.get("dry") or not jobs:
        return {"jobs": public, "message": "nothing queued or running" if not jobs else f"{len(jobs)} job(s)"}
    with SUBMIT_LOCK:
        _scancel([j["job"] for j in jobs if not gen.linked_run(j["folder"])])
        notes = [f"{j['what']}: {_stop_linked(j['folder'], j['job'])}" for j in jobs if gen.linked_run(j["folder"])]
    return {"jobs": public, "message": "cancelled: " + ", ".join(f"{j['what']} (job {j['job']})" for j in public)
            + ("; " + "; ".join(notes) if notes else "")}


def _stop_linked(tdir: str, job: Any) -> str:
    """Stop the job of a linked run with the stop command of linked_runs.toml (e.g. a script that lets the job
    sync its node scratch back first); never a plain scancel."""
    cmd = gen.linked_cfg(tdir).get("stop")
    if not cmd:
        raise ValueError(f"{os.path.basename(tdir)} is a linked run without a stop command (stop = \"...\" in "
                         f"{gen.LINKED_CFG} of the project): stop it with its own scripts")
    full = cmd.replace("{dir}", shlex.quote(gen.linked_run(tdir) or tdir)).replace("{job}", str(job))
    proc = subprocess.run(full, shell=True, capture_output=True, text=True, timeout=120)
    text = (proc.stdout + proc.stderr).strip().replace("\n", "; ")
    if proc.returncode != 0:
        raise ValueError(f"stop command failed ({full}): {text or proc.returncode}")
    return text or f"stop command run: {full}"


def _scancel(jobs: List[Any]) -> None:
    """Cancel jobs: local ones (localjobs.py) directly, SLURM ones with scancel."""
    from infretis.tools.designer import localjobs

    local = [j for j in jobs if localjobs.is_local(j)]
    slurm = [j for j in jobs if j not in local]
    localjobs.cancel(local)
    if not slurm:
        return
    try:
        proc = subprocess.run(["scancel"] + [str(j) for j in slurm], capture_output=True, text=True, timeout=60)
    except FileNotFoundError as exc:
        raise ValueError("scancel not found: is this a SLURM login node?") from exc
    if proc.returncode != 0:
        raise ValueError(f"scancel failed: {proc.stderr.strip() or proc.stdout.strip()}")


def _never_starts(job: int) -> str:
    """The squeue reason of a pending job that can never start (it waits for a job that failed), else ''."""
    from infretis.tools.designer import localjobs

    if localjobs.is_local(job):
        return localjobs.never_starts(job)
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T %r"], capture_output=True, text=True,
                             timeout=20).stdout.split()
    except Exception:  # pylint: disable=broad-except
        return ""
    return out[1] if len(out) > 1 and out[0] == "PENDING" and "NeverSatisfied" in out[1] else ""


def api_restart_all(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """The ↻ Restart RETIS button: restart what stopped, nothing new.

    - every RETIS run with a restart.toml that is not queued, running, finished or converged resumes where it
      stopped (a failed job is marked as inspected first; the plan lists its reason);
    - every state MD that stopped before its end (failed, not done) is submitted again: probe.py continues it
      from its last complete frame;
    - queued jobs that can never start (they wait for a job that failed: DependencyNeverSatisfied) are
      cancelled and queued again, after the MD that is continued now.
    Runs that never started are left to Run RETIS. dry: the plan only.
    """
    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    failed, dead, runs, md_states = [], [], [], []
    for kind in ("md", "transitions"):
        root = os.path.join(workdir, kind)
        for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            active = gen.job_active(os.path.join(root, name))
            why = _never_starts(active["job"]) if active else ""
            if why:
                dead.append({"what": ("MD " if kind == "md" else "") + name, "job": active["job"], "reason": why,
                             "folder": os.path.join(root, name)})
    dead_runs = {d["what"] for d in dead if not d["what"].startswith("MD ")}
    for key, info in gen.md_status(system, workdir).items():
        f = info.get("failure")
        if f and not info["done"]:
            md_states.append(info["id"])
            if not f["inspected"]:
                failed.append({"what": "MD " + key, "folder": info["dir"], "job": f["job"], "reason": f["reason"] or f["state"]})
    all_conv = gen.all_runs_converged(system, workdir)
    for spec in gen.directions(system):
        tdir = os.path.join(workdir, "transitions", spec["name"])
        if gen.linked_run(tdir) and not gen.run_script(tdir):
            continue
        if spec["name"] in dead_runs:
            runs.append(spec["name"])
            continue
        if not os.path.isfile(os.path.join(tdir, "restart.toml")):
            continue
        if gen.run_is_converged(tdir) and not all_conv:   # converged: only its own ▶ Restart continues it
            continue
        runs.append(spec["name"])
        f = gen.failure(tdir)
        if f and not f["inspected"]:
            failed.append({"what": spec["name"], "folder": tdir, "job": f["job"], "reason": f["reason"] or f["state"]})
    sub = {"system": body["system"], "assume_inspected": True, "assume_cancelled": [d["job"] for d in dead]}
    dry = body.get("dry", True)

    def submit(dry_run: bool) -> Dict[str, Any]:
        # the MDs first (a run that waits for one gets its new job as dependency), then the runs
        res: Dict[str, Any] = {}
        md = _submit_md({**sub, "states": md_states, "dry": dry_run}, default_workdir) if md_states else {}
        res.update({"MD " + k: v["message"] for k, v in md.items()})
        new = sum(1 for v in md.values() if v.get("new"))
        if runs:
            r = _submit({**sub, "runs": runs, "dry": dry_run}, default_workdir)
            new += r.pop("_new", 0)
            r.pop("MD", None)
            res.update(r)
        # one count per job (a dry plan would count the MD that the runs wait for twice)
        res["_new"] = sum(1 for k, v in res.items() if "will be submitted" in str(v) or "submitted job" in str(v))
        return res

    def public(lst):
        return [{k: v for k, v in x.items() if k != "folder"} for x in lst]

    with SUBMIT_LOCK:
        if dry:
            return {"failed": public(failed), "cancel": public(dead), "submit": submit(True)}
        for x in failed:
            pages.mark_inspected(x["folder"])
        if dead:
            _scancel([d["job"] for d in dead])
            for _ in range(15):   # sbatch afterwards must not see them as queued
                if not any(gen.job_active(d["folder"]) for d in dead):
                    break
                time.sleep(1)
        res = submit(False)
    return {"failed": public(failed), "cancel": public(dead), "submit": res}


def api_retis_anyway(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """RETIS anyway for a run the start state's MD declared too fast (outcome.json), or back (on = false).

    On: [designer] retis_anyway = true in the run's infretis.toml (place_interfaces then skips the too-fast check)
    and outcome.json is set aside (outcome_overridden.json), so Run RETIS takes the run. Off: the key goes, and
    the set-aside outcome comes back while the run has not started (else its next start decides again)."""
    import tomli

    system = gen.normalize(body["system"])
    tdir = os.path.join(_workdir(system, default_workdir), "transitions", str(body["run"]))
    if not os.path.isdir(tdir):
        raise ValueError(f"{body['run']}: no run folder (press Generate runs)")
    on = bool(body.get("on", True))
    notes = []
    toml = os.path.join(tdir, "infretis.toml")
    if os.path.isfile(toml):
        with open(toml, "rb") as fh:
            cfg = tomli.load(fh)
        d = cfg.setdefault("designer", {})
        if on != bool(d.get("retis_anyway")):
            if on:
                d["retis_anyway"] = True
            else:
                d.pop("retis_anyway", None)
            tmp = toml + ".tmp"
            with open(tmp, "wb") as fh:
                tomli_w.dump(cfg, fh)
            os.replace(tmp, toml)
            notes.append("infretis.toml: " + ("[designer] retis_anyway = true" if on else "retis_anyway removed"))
    oc, aside = os.path.join(tdir, "outcome.json"), os.path.join(tdir, "outcome_overridden.json")
    started = os.path.isfile(os.path.join(tdir, "restart.toml")) or os.path.isdir(os.path.join(tdir, "load"))
    if on and os.path.isfile(oc):
        os.replace(oc, aside)
        notes.append("outcome.json set aside (outcome_overridden.json): Run RETIS takes the run")
    elif not on and os.path.isfile(aside) and not started:
        os.replace(aside, oc)
        notes.append("outcome.json back: the run does not occur in RETIS again")
    return {"run": body["run"], "on": on, "notes": notes}


def api_regenerate(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Regenerate runs (mode settings: apply updated settings, keep progress; anew: start from zero) or the
    state MDs (mode md) for the names given; dry: the plan only. Folders with an active job are never touched."""
    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    dry = bool(body.get("dry", True))
    with SUBMIT_LOCK:
        out = pages.regenerate(system, workdir, body.get("mode", "settings"), body.get("names"), dry)
        if not dry:   # a regeneration clears every inspection request (all runs and MDs, every temperature)
            out["inspected"] = inspect_everywhere(system, workdir)
    return out


def api_restart_run(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """▶ Restart of one run: Run RETIS for this run only (resume where it stopped, never twice). A failed last job
    does not block it: pressing Restart is the inspection, the job is marked as inspected."""
    from infretis.tools.designer import pages

    tdir = os.path.join(_workdir(body["system"], default_workdir), "transitions", body["run"])
    with SUBMIT_LOCK:
        fail = gen.failure(tdir) if os.path.isdir(tdir) else None
        if fail and not fail["inspected"] and not body.get("dry"):
            pages.mark_inspected(tdir)
        r = _submit({"system": body["system"], "runs": [body["run"]], "dry": bool(body.get("dry")),
                     "continue_converged": True, "assume_inspected": True}, default_workdir)
        if fail and not fail["inspected"] and body["run"] in r:
            r[body["run"]] = f"after the failed job {fail['job']} ({fail['reason'] or fail['state']}): " + str(r[body["run"]])
    if body["run"] not in r and not os.path.isdir(os.path.join(_workdir(body["system"], default_workdir), "transitions", body["run"])):
        r[body["run"]] = "no run folder yet: press Generate first"
    return {"message": r.get(body["run"], "not found"), "new": r.get("_new", 0), "md": r.get("MD", "")}


def api_active_paths(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """lambda(t) of the active path of every ensemble of a run (RETIS sheet; read-only)."""
    from infretis.tools.designer import active

    tdir = os.path.join(_workdir(body["system"], default_workdir), "transitions", body["run"])
    out = active.active_paths(tdir)
    out["run"] = body["run"]
    return out


EXPORT_FRAMES = 2000   # an export without a stride keeps about this many frames (all of a shorter path)


def api_export_path(body: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    """Write one path to <run>/exports/ (extended XYZ for ase gui, oxDNA .dat/.top for oxView)."""
    from infretis.tools.designer import active

    tdir = os.path.join(_workdir(body["system"], default_workdir), "transitions", body["run"])
    every = body.get("every")
    if not every:
        n = int(body.get("length") or 0)
        every = max(1, -(-n // EXPORT_FRAMES)) if n else 1
    if progress:
        progress(f"writing path {body['pn']} of {body['run']}")
    out = active.export_path(tdir, int(body["pn"]), every=int(every), formats=body.get("formats"))
    out["run"] = body["run"]
    return out


def api_run_anew(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Put a run aside (transitions_failed/) so that Generate runs writes it anew (new lambda_A, order parameter ...)."""
    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    with SUBMIT_LOCK:
        return {"moved_to": pages.run_anew(workdir, body["run"])}


def api_check_paths(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Check paths (RETIS sheet): the broken active paths of a run; with fix, replace them as a restart would
    (repair.py; refused while the run has a queued or running job)."""
    from infretis.tools.designer import repair

    system = gen.normalize(body["system"])
    tdir = os.path.join(_workdir(system, default_workdir), "transitions", body["run"])
    if not body.get("fix"):
        return repair.check(tdir)
    gen.refuse_linked(tdir, "repair")
    with SUBMIT_LOCK:
        return repair.repair(tdir)


def api_inspect(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Mark the failed job of an MD folder (state) or run as inspected: its Run button may be pressed again."""
    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    if body.get("state"):
        state = next(x for x in system["states"] if x["id"] == body["state"])
        folder = gen.md_dir(workdir, state)
    else:
        folder = os.path.join(workdir, "transitions", body["run"])
    return {"job": pages.mark_inspected(folder)}


def api_job_script(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Save the #SBATCH lines of a run's run.sh or a state's md.sh (the SLURM input box)."""
    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    if body.get("state"):
        state = next(x for x in system["states"] if x["id"] == body["state"])
        folder, name = gen.md_dir(workdir, state), "md.sh"
    else:
        folder = os.path.join(workdir, "transitions", body["run"])
        name = gen.run_script(folder)
        if not name:
            gen.refuse_linked(folder, "edit the job script of")
    with SUBMIT_LOCK:
        changed = pages.set_job_header(folder, name, body["header"])
    return {"changed": changed, "script": pages.job_script(folder, name)}


def api_run_lambda(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """λ_B and λ cap of one run by hand (RETIS page)."""
    from infretis.tools.designer import pages

    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    tdir = os.path.join(workdir, "transitions", os.path.basename(body["run"]))
    with SUBMIT_LOCK:
        return pages.set_run_lambda(tdir, body.get("lambda_b"), body.get("interface_cap"))


def api_md_file(body: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """Put a trajectory made elsewhere into md/<state>/: a server path (copied) or an uploaded file."""
    system = gen.normalize(body["system"])
    workdir = _workdir(system, default_workdir)
    state = next(x for x in system["states"] if x["id"] == body["state"])
    mdir = gen.md_dir(workdir, state)
    os.makedirs(mdir, exist_ok=True)
    if body.get("path"):
        src = os.path.abspath(os.path.expanduser(body["path"]))
        if not os.path.isfile(src):
            raise ValueError(f"not a file on the server: {src}")
        dst = os.path.join(mdir, os.path.basename(src))
        if os.path.abspath(dst) != src:
            shutil.copy(src, dst)
    else:
        dst = os.path.join(mdir, os.path.basename(body["name"]))
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(body["content"])
    # a trajectory put there by hand replaces InfRETISsimo's MD
    fjson = os.path.join(mdir, "md_frames.json")
    if os.path.isfile(fjson):
        os.remove(fjson)
    fr = gen.md_frames(mdir, system["engine"]["class"])
    if not fr:
        raise ValueError(f"{os.path.basename(dst)} is not a trajectory the {system['engine']['class']} engine reads "
                         f"(expected {', '.join(gen.TRAJ_EXT.get(system['engine']['class'], ('.xyz',)))})")
    return {"file": dst, "frames": fr.get("n"), "md": gen.md_status(system, workdir)}


MAX_READ = 64 * 1024 * 1024


def api_files(path: str) -> Dict[str, Any]:
    """List a folder on the server (the browser runs elsewhere and cannot see these files)."""
    d = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(d):
        return {"dir": d, "exists": False, "parent": os.path.dirname(d), "dirs": [], "files": []}
    dirs, files = [], []
    for name in sorted(os.listdir(d), key=str.lower):
        if name.startswith("."):
            continue
        full = os.path.join(d, name)
        if os.path.isdir(full):
            dirs.append(name)
        else:
            files.append({"name": name, "size": os.path.getsize(full)})
    parent = os.path.dirname(d)
    return {"dir": d, "exists": True, "parent": parent if parent != d else None, "dirs": dirs, "files": files}


def api_read_file(body: Dict[str, Any]) -> Dict[str, Any]:
    """Return a text file of the server, for use as a structure, engine file or toml."""
    path = os.path.abspath(os.path.expanduser(str(body.get("path", ""))))
    if not os.path.isfile(path):
        raise ValueError(f"not a file: {path}")
    if os.path.getsize(path) > MAX_READ:
        raise ValueError(f"{path} is larger than {MAX_READ // 2**20} MB")
    with open(path, encoding="utf-8", errors="replace") as fh:
        return {"name": os.path.basename(path), "path": path, "content": fh.read()}


def api_import_toml(body: Dict[str, Any]) -> Dict[str, Any]:
    """Engine, settings and leftover keys of an uploaded infretis.toml."""
    return gen.import_toml(body["content"])


def _by_id(items: Any) -> Dict[str, Any]:
    return {x["id"]: x for x in items or [] if isinstance(x, dict) and "id" in x}


def network_delta_into(old: Dict[str, Any], new: Dict[str, Any], sysd: Dict[str, Any]) -> List[str]:
    """What changed in the rate network (NETWORK_KEYS) from ``old`` to ``new`` (one temperature saved by the page),
    into the system ``sysd`` of another temperature of the series, in place. Only the change travels: a state or
    arrow added, removed or edited, a label moved, the CV library; what the other temperature has and this save did
    not touch stays as it is there. An arrow keeps its own ``probe`` (measured at that temperature), as in
    network_into. Returns the changes made, one short line each."""
    import copy

    out: List[str] = []
    for key, keep in (("states", ()), ("transitions", ("probe", "retis_anyway"))):   # measured / decided per T
        o, n = _by_id(old.get(key)), _by_id(new.get(key))
        items = list(sysd.get(key) or [])
        pos = {x.get("id"): i for i, x in enumerate(items) if isinstance(x, dict)}
        what = "state" if key == "states" else "arrow"
        for k in [k for k in o if k not in n]:
            if k in pos:
                items = [x for x in items if not (isinstance(x, dict) and x.get("id") == k)]
                pos = {x.get("id"): i for i, x in enumerate(items) if isinstance(x, dict)}
                out.append(f"− {what} {o[k].get('name', k)}")
        for k, x in n.items():
            if k in o and o[k] == x:
                continue
            item = copy.deepcopy(x)
            here = items[pos[k]] if k in pos else None
            for kk in keep:
                item[kk] = copy.deepcopy((here or {}).get(kk) or {})
            if here is None:
                items.append(item)
                pos[k] = len(items) - 1
                out.append(f"+ {what} {x.get('name', k)}")
            elif here != item:
                items[pos[k]] = item
                out.append(f"{what} {x.get('name', k)} changed")
        if out or items != list(sysd.get(key) or []):
            sysd[key] = items
    o, n = old.get("layout") or {}, new.get("layout") or {}
    if o != n:
        lay = copy.deepcopy(sysd.get("layout") or {})
        for k in set(o) | set(n):
            if o.get(k) == n.get(k):
                continue
            ok, nk = o.get(k, {}), n.get(k, {})
            if isinstance(ok, dict) and isinstance(nk, dict) and isinstance(lay.get(k, {}), dict):
                sub = lay.setdefault(k, {})
                for kk in set(ok) | set(nk):   # e.g. labels: only the moved ones
                    if ok.get(kk) != nk.get(kk):
                        if kk in nk:
                            sub[kk] = copy.deepcopy(nk[kk])
                        else:
                            sub.pop(kk, None)
                if not sub:
                    lay.pop(k, None)
            elif k in n:
                lay[k] = copy.deepcopy(n[k])
            else:
                lay.pop(k, None)
        if lay != (sysd.get("layout") or {}):
            sysd["layout"] = lay
            out.append("label positions changed")
    if (old.get("cvs") or None) != (new.get("cvs") or None) and (sysd.get("cvs") or None) != (new.get("cvs") or None):
        if new.get("cvs") is None:
            sysd.pop("cvs", None)
        else:
            sysd["cvs"] = copy.deepcopy(new["cvs"])
        out.append("CV library changed")
    return out


def network_to_temperatures(old: Dict[str, Any], new: Dict[str, Any], wd: str) -> Dict[str, Any]:
    """The change of the rate network made by a save of ``wd`` (old -> new) into every other temperature of its
    series (network_delta_into), so the network is the same at all temperatures without an extra step. Not in a
    series, or nothing in the network changed: nothing to do. Returns {"T": [temperatures written], "problem"}."""
    from infretis.tools.designer import temperature as TS

    res: Dict[str, Any] = {"T": [], "problem": None}
    if all((old.get(k) or None) == (new.get(k) or None) for k in NETWORK_KEYS):
        return res
    try:
        ms = TS.members(TS.base_of(wd))
    except (OSError, ValueError) as err:
        res["problem"] = str(err)
        return res
    for m in ms:
        if os.path.realpath(m["workdir"]) == os.path.realpath(wd):
            continue
        fname = os.path.join(m["workdir"], "system.json")
        try:
            with open(fname, encoding="utf-8") as fh:
                sysd = json.load(fh)
            if not network_delta_into(old, new, sysd):
                continue
            tmp = fname + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(sysd, fh, indent=1)
            os.replace(tmp, fname)
            res["T"].append(m["T"])
        except (OSError, ValueError) as err:
            res["problem"] = f"{m['name']}: {err}"
    return res


def api_system_save(system: Dict[str, Any], default_workdir: str) -> Dict[str, Any]:
    """system.json of the project; in a temperature series the change of the rate network goes into the other
    temperatures as well (network_to_temperatures)."""
    wd = _workdir(system, default_workdir)
    os.makedirs(wd, exist_ok=True)
    fname = os.path.join(wd, "system.json")
    try:
        with open(fname, encoding="utf-8") as fh:
            old = json.load(fh)
    except (OSError, ValueError):
        old = None
    with open(fname, "w", encoding="utf-8") as fh:
        json.dump(system, fh, indent=1)
    out: Dict[str, Any] = {"saved": fname}
    if isinstance(old, dict) and old.get("temperature_of") == system.get("temperature_of"):
        out["network"] = network_to_temperatures(old, system, wd)
    return out


STATUS_CACHE = os.path.join(".infretissimo", "last_status.json")   # in the project folder
THEMES = ("auto", "light", "dark")   # the colour themes of the page (button ◐ ☀ ☾), the last one kept in the prefs


def status_cached(wd: str, key: str, payload: Any) -> Any:
    """``payload`` (the answer of /api/status or /api/md) also into STATUS_CACHE of the project ``wd``, so the page
    shows it at once when the project is opened again, while the current one loads (api_cached_status). Never
    fails the request; a folder without system.json gets no cache."""
    try:
        if os.path.isfile(os.path.join(wd, "system.json")):
            fname = os.path.join(wd, STATUS_CACHE)
            try:
                with open(fname, encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                data = {}
            data[key], data[key + "_at"] = json_safe(payload), time.time()
            os.makedirs(os.path.dirname(fname), exist_ok=True)
            tmp = f"{fname}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            os.replace(tmp, fname)
    except (OSError, TypeError, ValueError):
        pass
    return payload


def api_cached_status(workdir: str) -> Dict[str, Any]:
    """The last status and MD answers of the project (status_cached; {} when there are none): read at once."""
    try:
        with open(os.path.join(workdir, STATUS_CACHE), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def api_system_load(workdir: str) -> Dict[str, Any]:
    wd = os.path.abspath(os.path.expanduser(workdir))
    fname = os.path.join(wd, "system.json")
    if not os.path.isfile(fname):
        return {"system": None, "workdir": wd}
    with open(fname, encoding="utf-8") as fh:
        return {"system": gen.normalize(json.load(fh)), "workdir": wd}


# long requests (Generate probes every run end with a short MD; a probe alone can take a minute) run as
# background jobs the page polls, because port forwards and browsers drop connections that stay open for minutes
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def start_job(fn, label: str) -> str:
    """Run fn(progress) in a thread; progress(text) updates the job status the page shows."""
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "label": label, "status": "started", "done": False, "started": time.time()}
    with JOBS_LOCK:
        JOBS[jid] = job

    def progress(text: str) -> None:
        job["status"] = text

    def run() -> None:
        try:
            job["result"] = fn(progress)
        except Exception as err:  # pylint: disable=broad-except
            job["error"] = f"{err}\n{traceback.format_exc()[-3000:]}"
        job["done"] = True
        job["finished"] = time.time()

    threading.Thread(target=run, daemon=True).start()
    return jid


def api_job(jid: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(jid)
        # forget finished jobs after a while
        for k in [k for k, j in JOBS.items() if j.get("done") and time.time() - j.get("finished", 0) > 3600]:
            del JOBS[k]
    if not job:
        raise ValueError(f"unknown job {jid}")
    out = {"id": jid, "label": job["label"], "status": job["status"], "done": job["done"], "seconds": int(time.time() - job["started"])}
    if job["done"]:
        if "error" in job:
            out["error"] = job["error"]
        else:
            out["result"] = job["result"]
    return out


def api_generate(system: Dict[str, Any], default_workdir: str, progress=None) -> Dict[str, Any]:
    progress = progress or (lambda text: None)
    gen.normalize(system)
    wd = _workdir(system, default_workdir)
    # the interfaces are placed from the state MD when a run starts (place_interfaces
    # in run.sh); Generate only writes the folders, including md/<state>/
    progress("writing the MD and run directories")
    made = gen.generate(system, wd)
    made += inspect_everywhere(system, wd)
    made += generate_md_lambdas(system, wd, progress)
    return {"made": made, "system": system, "workdir": wd, "md": gen.md_status(system, wd)}


def generate_md_lambdas(system: Dict[str, Any], wd: str, progress) -> List[str]:
    """The order parameter of every run on every frame of its finished state MDs (md_stats.json in the run), so the
    MD page shows them right after Generate; an MD done with them already is skipped. A failure here never stops
    Generate: the MD page offers the computation again."""
    if not any(v["done"] for v in gen.md_status(system, wd).values()):
        return []
    try:
        progress("λ of every run on the frames of its state MDs")
        r = api_md_stats({"system": system, "compute": True}, wd, progress)
    except Exception as err:  # pylint: disable=broad-except
        return [f"λ on the state MDs not computed ({err}): the MD page offers it"]
    done = sorted(n for n, v in r.items() if isinstance(v, dict) and v.get("keys"))
    bad = sorted(n for n, v in r.items() if isinstance(v, dict) and v.get("error"))
    return ([f"λ on the state MDs (MD page): {len(done)} run(s)"] if done else []) + \
        [f"{n}: λ on the state MDs failed (see the MD page)" for n in bad]


def inspect_everywhere(system: Dict[str, Any], wd: str) -> List[str]:
    """After Generate or a Regenerate no inspection request is left: every failed last job of a run or state MD
    counts as inspected, in this project and in its other temperatures (generate_inspects per member)."""
    from infretis.tools.designer import temperature as TS   # pylint: disable=import-outside-toplevel

    notes = generate_inspects(system, wd)
    try:
        members = TS.members(TS.base_of(wd))
    except (OSError, ValueError, KeyError):
        members = []
    for m in members:
        if os.path.abspath(m["workdir"]) == os.path.abspath(wd):
            continue
        try:
            with open(os.path.join(m["workdir"], "system.json"), encoding="utf-8") as fh:
                msys = gen.normalize(json.load(fh))
        except (OSError, ValueError):
            continue
        notes += [f"{m['name']}: {n}" for n in generate_inspects(msys, m["workdir"])]
    return notes


def generate_inspects(system: Dict[str, Any], wd: str) -> List[str]:
    """Generate is the inspection of every failed last job (of a run or a state MD), as Restart is: afterwards
    Run MD / Run RETIS submit them again, with what Generate wrote, instead of waiting for a mark on their page."""
    from infretis.tools.designer import pages   # pylint: disable=import-outside-toplevel
    notes = []
    for key, info in gen.md_status(system, wd).items():
        f = info.get("failure")
        if f and not f["inspected"] and not info["done"]:
            pages.mark_inspected(info["dir"])
            notes.append(f"MD {key}: failed job {f['job']} ({f['reason'] or f['state']}) marked as inspected")
    for spec in gen.directions(system):
        tdir = os.path.join(wd, "transitions", spec["name"])
        f = gen.failure(tdir) if os.path.isdir(tdir) else None
        if f and not f["inspected"]:
            pages.mark_inspected(tdir)
            notes.append(f"{spec['name']}: failed job {f['job']} ({f['reason'] or f['state']}) marked as inspected")
    return notes


class Handler(BaseHTTPRequestHandler):
    """Routes: static page and the JSON API."""

    workdir = "."

    def log_message(self, fmt, *args):  # quieter
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _json(self, status: int, payload: Any) -> None:
        data = json.dumps(json_safe(payload)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):   # the page cancelled it (another project opened)
            pass

    def do_GET(self):
        path = self.path.split("?")[0]
        query = {}
        if "?" in self.path:
            for item in self.path.split("?", 1)[1].split("&"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    query[k] = unquote(v)
        try:
            if path in ("/", "/index.html"):
                with open(os.path.join(STATIC, "index.html"), "rb") as fh:
                    data = fh.read()
                from infretis.tools.designer import prefs   # pylint: disable=import-outside-toplevel
                theme = prefs.setting("theme")   # the last colour theme chosen, before the first paint
                if theme in THEMES:
                    data = data.replace(b"/*THEME*/null", json.dumps(theme).encode(), 1)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")   # the page changes with the code: never serve a stale copy
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/legend_icon":
                # your own picture for the folded legend: ~/.infretis_designer/legend_icon.{png,gif,svg,webp,jpg}
                # (kept outside the repository; without one the page draws its paperclip)
                types = {".png": "image/png", ".gif": "image/gif", ".svg": "image/svg+xml", ".webp": "image/webp", ".jpg": "image/jpeg"}
                base = os.path.join(os.path.expanduser("~"), ".infretis_designer", "legend_icon")
                found = next((base + ext for ext in types if os.path.isfile(base + ext)), None)
                if not found:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                with open(found, "rb") as fh:
                    data = fh.read()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", types[os.path.splitext(found)[1]])
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/plot":
                found = plot_file(query.get("workdir") or self.workdir, query.get("name", ""))
                if not found:
                    self._json(404, {"error": "no such plot"})
                    return
                with open(found, "rb") as fh:
                    data = fh.read()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", PLOT_TYPES[os.path.splitext(found)[1]])
                self.send_header("Cache-Control", "no-store")
                if query.get("download"):
                    self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(found)}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/engines":
                from infretis.tools.designer import cvs as cvlib
                from infretis.tools.designer import predictive as ppa_mod

                self._json(200, {"engines": ENGINES, "defaults": gen.DEFAULTS, "settings_help": gen.SETTINGS_HELP,
                                 "cv_kinds": cvlib.KINDS, "ppa_defaults": ppa_mod.PPA_DEFAULTS, "ppa_help": ppa_mod.PPA_HELP,
                                 "workdir": os.path.abspath(self.workdir), "partitions": api_partitions()})
            elif path == "/api/system":
                self._json(200, api_system_load(query.get("workdir") or self.workdir))
            elif path == "/api/cached_status":
                self._json(200, api_cached_status(query.get("workdir") or self.workdir))
            elif path == "/api/job":
                self._json(200, api_job(query.get("id", "")))
            elif path == "/api/files":
                self._json(200, api_files(query.get("dir") or self.workdir))
            elif path == "/api/old_files":   # folders kept aside (transitions_failed/, md_old/ ...) with sizes
                from infretis.tools.designer import oldfiles   # pylint: disable=import-outside-toplevel
                self._json(200, {"entries": oldfiles.old_entries(query.get("workdir") or self.workdir)})
            else:
                self._json(404, {"error": "not found"})
        except Exception as err:  # pylint: disable=broad-except
            self._json(500, {"error": str(err), "trace": traceback.format_exc()})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        try:
            if self.path == "/api/detect":
                self._json(200, api_detect(body))
            elif self.path == "/api/custom_op":
                self._json(200, api_custom_op(body))
            elif self.path == "/api/auto":
                self._json(200, api_auto(body["system"]))
            elif self.path == "/api/system":
                self._json(200, api_system_save(body["system"], self.workdir))
            elif self.path == "/api/delete_old":   # only folders on the old_files list of this project
                from infretis.tools.designer import oldfiles   # pylint: disable=import-outside-toplevel
                self._json(200, oldfiles.delete_old(body.get("workdir") or self.workdir, list(body.get("paths") or []),
                                                    dry=bool(body.get("dry", True))))
            elif self.path == "/api/theme":
                if body.get("theme") not in THEMES:
                    raise ValueError(f"not a colour theme: {body.get('theme')!r}")
                from infretis.tools.designer import prefs   # pylint: disable=import-outside-toplevel
                prefs.set_setting("theme", body["theme"])
                self._json(200, {"theme": body["theme"]})
            elif self.path == "/api/generate":
                if body.get("async"):
                    self._json(200, {"job": start_job(lambda progress: api_generate(body["system"], self.workdir, progress), "generate")})
                else:
                    self._json(200, api_generate(body["system"], self.workdir))
            elif self.path == "/api/convert_state":
                self._json(200, api_convert_state(body))
            elif self.path == "/api/import_toml":
                self._json(200, api_import_toml(body))
            elif self.path == "/api/read_file":
                self._json(200, api_read_file(body))
            elif self.path == "/api/probe":
                if body.get("async"):
                    self._json(200, {"job": start_job(lambda progress: api_probe(body, self.workdir), "probe")})
                else:
                    self._json(200, api_probe(body, self.workdir))
            elif self.path == "/api/md":
                self._json(HTTPStatus.OK, status_cached(_workdir(gen.normalize(body["system"]), self.workdir), "md",
                                                        workers.run(SRV, "api_md", body["system"], self.workdir)))
            elif self.path == "/api/submit_md":
                self._json(HTTPStatus.OK, api_submit_md(body, self.workdir))
            elif self.path == "/api/md_stats":
                if body.get("async"):
                    jid = start_job(lambda progress: api_md_stats(body, self.workdir, progress), "md_stats")
                    self._json(HTTPStatus.OK, {"job": jid})
                else:
                    self._json(HTTPStatus.OK, workers.run(SRV, "api_md_stats", body, self.workdir))
            elif self.path == "/api/md_page":
                if body.get("async"):
                    self._json(HTTPStatus.OK, {"job": start_job(lambda progress: api_md_page(body, self.workdir), "md_page")})
                else:
                    self._json(HTTPStatus.OK, workers.run(SRV, "api_md_page", body, self.workdir))
            elif self.path == "/api/md_skip":
                self._json(HTTPStatus.OK, api_md_skip(body, self.workdir))
            elif self.path == "/api/retis_page":
                if body.get("async"):
                    self._json(HTTPStatus.OK, {"job": start_job(lambda progress: api_retis_page(body, self.workdir, progress), "retis_page")})
                else:
                    self._json(HTTPStatus.OK, workers.run(SRV, "api_retis_page", body, self.workdir))
            elif self.path == "/api/job_mode":
                from infretis.tools.designer import localjobs

                self._json(HTTPStatus.OK, {"jobs": "local" if localjobs.use_local() else "slurm", "cores": os.cpu_count()})
            elif self.path == "/api/cv_status":
                self._json(HTTPStatus.OK, api_cv_status(body, self.workdir))
            elif self.path == "/api/cv_check":
                from infretis.tools.designer import cvs as cvlib

                self._json(HTTPStatus.OK, cvlib.check(gen.normalize(body["system"])))
            elif self.path == "/api/cv_functions":
                from infretis.tools.designer import cvs as cvlib

                self._json(HTTPStatus.OK, {"functions": cvlib.custom_functions(body.get("source") or "")})
            elif self.path == "/api/cv_suggest":
                from infretis.tools.designer import cv_suggest

                self._json(HTTPStatus.OK, cv_suggest.suggest(gen.normalize(body["system"])))
            elif self.path == "/api/cv_preview":
                from infretis.tools.designer import cv_suggest

                self._json(HTTPStatus.OK, cv_suggest.preview(gen.normalize(body["system"]), body.get("cv") or {}, body.get("state")))
            elif self.path == "/api/cv_evaluate":
                self._json(HTTPStatus.OK, api_cv_evaluate(body, self.workdir))
            elif self.path == "/api/predictive" and body.get("read"):
                self._json(HTTPStatus.OK, api_predictive(body, self.workdir))
            elif self.path == "/api/predictive":
                self._json(HTTPStatus.OK, {"job": start_job(lambda progress: api_predictive(body, self.workdir, progress), "predictive")})
            elif self.path == "/api/temperatures":
                self._json(HTTPStatus.OK, api_temperatures(body, self.workdir))
            elif self.path == "/api/exclude_temperatures":
                self._json(HTTPStatus.OK, api_exclude_temperatures(body, self.workdir))
            elif self.path == "/api/run_all_temperatures":
                if body.get("async"):
                    self._json(HTTPStatus.OK, {"job": start_job(lambda progress: api_run_all_temperatures(body, self.workdir, progress), "run all temperatures")})
                else:
                    self._json(HTTPStatus.OK, api_run_all_temperatures(body, self.workdir))
            elif self.path == "/api/apply_settings_temperatures":
                self._json(HTTPStatus.OK, api_apply_settings_temperatures(body, self.workdir))
            elif self.path == "/api/temperature_palette":
                self._json(HTTPStatus.OK, api_temperature_palette(body, self.workdir))
            elif self.path == "/api/add_temperatures":
                self._json(HTTPStatus.OK, api_add_temperatures(body, self.workdir))
            elif self.path == "/api/temperature_series":
                self._json(HTTPStatus.OK, workers.run(SRV, "api_temperature_series", body, self.workdir))
            elif self.path == "/api/restart_server":
                self._json(HTTPStatus.OK, api_restart_server(bool((body or {}).get("dry"))))
            elif self.path == "/api/code_stale":
                self._json(HTTPStatus.OK, api_code_stale())
            elif self.path == "/api/arrhenius_plot":
                self._json(HTTPStatus.OK, api_arrhenius_plot(body, self.workdir))
            elif self.path == "/api/home":
                self._json(HTTPStatus.OK, api_home(self.workdir))
            elif self.path == "/api/start":
                self._json(HTTPStatus.OK, api_start(body))
            elif self.path == "/api/remember":
                self._json(HTTPStatus.OK, api_remember(body))
            elif self.path == "/api/forget":
                self._json(HTTPStatus.OK, api_forget(body))
            elif self.path == "/api/state_network":
                self._json(HTTPStatus.OK, api_state_network(body))
            elif self.path == "/api/analyse_all":
                self._json(HTTPStatus.OK, {"job": start_job(lambda progress: api_analyse_all(body, self.workdir, progress), "analyse all")})
            elif self.path == "/api/analyse_series":
                self._json(HTTPStatus.OK, {"job": start_job(lambda progress: api_analyse_series(body, self.workdir, progress), "analyse series")})
            elif self.path == "/api/adjust_run":
                self._json(HTTPStatus.OK, api_adjust_run(body, self.workdir))
            elif self.path == "/api/outsource_temperatures":
                if body.get("async"):
                    self._json(HTTPStatus.OK, {"job": start_job(lambda progress: api_outsource_temperatures(body, self.workdir, progress), "outsource temperatures")})
                else:
                    self._json(HTTPStatus.OK, api_outsource_temperatures(body, self.workdir))
            elif self.path == "/api/outsource_status":
                self._json(HTTPStatus.OK, api_outsource_status(body, self.workdir))
            elif self.path == "/api/outsource_plan":
                self._json(HTTPStatus.OK, api_outsource_plan(body, self.workdir))
            elif self.path == "/api/outsource":
                self._json(HTTPStatus.OK, {"job": start_job(lambda progress: api_outsource(body, self.workdir, progress), "outsource")})
            elif self.path == "/api/bring_back":
                self._json(HTTPStatus.OK, {"job": start_job(lambda progress: api_bring_back(body, self.workdir, progress), "bring back")})
            elif self.path == "/api/stop_run":
                self._json(HTTPStatus.OK, api_stop_run(body, self.workdir))
            elif self.path == "/api/retis_anyway":
                self._json(HTTPStatus.OK, api_retis_anyway(body, self.workdir))
            elif self.path == "/api/regenerate":
                self._json(HTTPStatus.OK, api_regenerate(body, self.workdir))
            elif self.path == "/api/complete_path":
                self._json(HTTPStatus.OK, api_complete_path(body, self.workdir))
            elif self.path == "/api/stop_all":
                self._json(HTTPStatus.OK, api_stop_all(body, self.workdir))
            elif self.path == "/api/restart_all":
                self._json(HTTPStatus.OK, api_restart_all(body, self.workdir))
            elif self.path == "/api/restart_run":
                self._json(HTTPStatus.OK, api_restart_run(body, self.workdir))
            elif self.path == "/api/active_paths":
                self._json(HTTPStatus.OK, api_active_paths(body, self.workdir))
            elif self.path == "/api/export_path":
                self._json(HTTPStatus.OK, {"job": start_job(lambda progress: api_export_path(body, self.workdir, progress), "export_path")})
            elif self.path == "/api/run_anew":
                self._json(HTTPStatus.OK, api_run_anew(body, self.workdir))
            elif self.path == "/api/job_script":
                self._json(HTTPStatus.OK, api_job_script(body, self.workdir))
            elif self.path == "/api/run_lambda":
                self._json(HTTPStatus.OK, api_run_lambda(body, self.workdir))
            elif self.path == "/api/inspect":
                self._json(HTTPStatus.OK, api_inspect(body, self.workdir))
            elif self.path == "/api/check_paths":
                self._json(HTTPStatus.OK, api_check_paths(body, self.workdir))
            elif self.path == "/api/md_file":
                self._json(HTTPStatus.OK, api_md_file(body, self.workdir))
            elif self.path == "/api/submit":
                self._json(200, api_submit(body, self.workdir))
            elif self.path == "/api/status":
                system = body["system"]
                wd = _workdir(system, self.workdir)
                self._json(200, status_cached(wd, "status", workers.run("infretis.tools.designer.generate", "status", system, wd)))
            else:
                self._json(404, {"error": "not found"})
        except Exception as err:  # pylint: disable=broad-except
            self._json(500, {"error": str(err), "trace": traceback.format_exc()})


# the read-only computations of the page run in worker processes, one per core (workers.py)
from infretis.tools.designer import workers  # noqa: E402  pylint: disable=wrong-import-position
SRV = "infretis.tools.designer.server"

STATE_DIR = os.path.join(os.path.expanduser("~"), ".infretis_designer")
DEFAULT_PORT = 8765
COMMANDS = ("start", "stop", "restart", "status", "log", "serve", "play", "fine", "encore")
ALIASES = {"play": "start", "fine": "stop", "encore": "restart"}   # the musical names


def _state_file(port: int) -> str:
    return os.path.join(STATE_DIR, f"server-{port}.json")


def _log_file(port: int) -> str:
    return os.path.join(STATE_DIR, f"server-{port}.log")


def _host() -> str:
    import socket

    return socket.gethostname().split(".")[0]


def _alive(pid: int) -> bool:
    """True if pid is a running InfRETISsimo server (a reused pid of another program does not count)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            cmd = fh.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True   # no /proc (macOS): trust the pid
    return "designer.server" in cmd or "infretis-designer" in cmd or "infretissimo" in cmd


def _port_answers(port: int, host: str = "127.0.0.1") -> bool:
    import socket

    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _read_state(port: int) -> Optional[Dict[str, Any]]:
    try:
        with open(_state_file(port), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _all_states() -> List[Dict[str, Any]]:
    out = []
    if os.path.isdir(STATE_DIR):
        for name in sorted(os.listdir(STATE_DIR)):
            if name.startswith("server-") and name.endswith(".json"):
                try:
                    with open(os.path.join(STATE_DIR, name), encoding="utf-8") as fh:
                        out.append(json.load(fh))
                except (OSError, ValueError):
                    pass
    return out


def _write_state(port: int, state: Dict[str, Any]) -> None:
    """Write the state file whole or not at all (temp file, then rename): it is read from several machines."""
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = f"{_state_file(port)}.{_host()}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    os.replace(tmp, _state_file(port))


SLURM_LIVE = ("PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "REQUEUED", "RESIZING")


def _job_info(jobid: Any) -> Optional[Tuple[str, str, str]]:
    """(state, node, reason) of a SLURM job; state '' once squeue no longer lists it; None if squeue does not answer."""
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(jobid), "-o", "%T|%N|%r"], capture_output=True, text=True,
                             timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        # an id squeue no longer knows is an error ("Invalid job id"); anything else: cannot tell
        return ("", "", "") if "invalid job id" in (out.stderr or "").lower() else None
    line = (out.stdout or "").strip().splitlines()
    if not line:
        return ("", "", "")
    state, node, reason = (line[0].split("|") + ["", ""])[:3]
    return state.strip(), node.strip(), reason.strip()


def _where(st: Dict[str, Any]) -> str:
    """'running', 'gone' (stale entry) or 'elsewhere' (another machine: cannot be checked from here); for a server
    in a SLURM job (``play --slurm``, from any login node) also 'queued' and 'unknown' (squeue does not answer)."""
    if st.get("jobid"):
        info = _job_info(st["jobid"])
        if info is None:
            return "unknown"
        state, node, _ = info
        if state not in SLURM_LIVE:
            return "gone"
        if state == "PENDING" or not node:
            return "queued"
        st["host"] = node
        return "running"
    if st.get("host") != _host():
        return "elsewhere"
    return "running" if _alive(int(st["pid"])) else "gone"


def _how_to_open(port: int, host: str, job: bool = False) -> str:
    if job:   # the server is on a compute node; this login node holds the end of the ssh tunnel to it
        return (f"  open  http://localhost:{port}/   in your browser\n"
                f"  (it runs on {host}, reached through a tunnel from {_host()}: VS Code forwards the port by itself;\n"
                f"   otherwise first, on your own computer:  ssh -L {port}:localhost:{port} {_host()}.\n"
                f"   connected to another login node? infretissimo play there opens the tunnel from that one)")
    return (f"  open  http://localhost:{port}/   in your browser\n"
            f"  (VS Code forwards the port by itself; otherwise first, on your own computer:  ssh -L {port}:localhost:{port} {host})")


def _tunnel_pids(port: int) -> List[Tuple[int, str]]:
    """(pid, command line) of this user's ssh tunnels for the port on this machine (made by _tunnel)."""
    mark = f"127.0.0.1:{port}:localhost:{port}"
    found = []
    for name in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not name.isdigit():
            continue
        try:
            if os.stat(f"/proc/{name}").st_uid != os.getuid():
                continue
            with open(f"/proc/{name}/cmdline", "rb") as fh:
                args = fh.read().split(b"\0")
        except OSError:
            continue
        cmd = " ".join(a.decode(errors="replace") for a in args if a)
        if args and os.path.basename(args[0].decode(errors="replace")) == "ssh" and mark in cmd:
            found.append((int(name), cmd))
    return found


def _close_tunnels(port: int) -> None:
    import signal

    for pid, _ in _tunnel_pids(port):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def _tunnel(port: int, node: str) -> Optional[str]:
    """Make http://localhost:<port> of this (login) machine lead to the server on the compute node: an ssh tunnel in
    the background (a login node lets you in on a node where you have a job). None when it is open, else why not.
    The tunnel ends by itself with the job; one to another node (an earlier job) is closed first."""
    for pid, cmd in _tunnel_pids(port):
        if cmd.split()[-1] == node:
            return None
        _close_tunnels(port)
        time.sleep(0.5)
        break
    if _port_answers(port):
        return (f"port {port} on {_host()} is in use by another program: the tunnel needs it; "
                f"infretissimo fine, then play --slurm with another --port")
    log = os.path.join(STATE_DIR, f"tunnel-{port}.log")
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"===== tunnel {time.strftime('%Y-%m-%d %H:%M:%S')} {_host()} -> {node} =====\n")
        fh.flush()
        proc = subprocess.Popen(
            ["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30",
             "-o", "ServerAliveCountMax=4", "-o", "StrictHostKeyChecking=accept-new",
             "-L", f"127.0.0.1:{port}:localhost:{port}", node],
            stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(80):
        if proc.poll() is not None:
            with open(log, encoding="utf-8", errors="replace") as fh:
                tail = "".join(fh.readlines()[-5:])
            return f"the ssh tunnel to {node} did not open ({log}):\n{tail}"
        if _port_answers(port):
            return None
        time.sleep(0.25)
    return f"the ssh tunnel to {node} did not open within 20 s ({log})"


def _serve(workdir: str, port: int, host: str) -> int:
    import signal

    Handler.workdir = os.path.abspath(workdir)
    class _Server(ThreadingHTTPServer):
        request_queue_size = 64   # a page asks several things at once; the default 5 refuses connections while they run

    server = _Server((host, port), Handler)
    try:
        workers.reap_leftovers()   # workers an earlier image of this process (⟳ Server: exec in place) left
    except Exception as exc:  # pylint: disable=broad-except
        print(f"compute: could not check for leftover workers ({exc})", flush=True)
    job = os.environ.get("SLURM_JOB_ID")
    st = _read_state(port)
    if job and st and str(st.get("jobid")) == job:   # play --slurm: tell the login nodes that it listens, and where
        st.update(pid=os.getpid(), host=_host())
        _write_state(port, st)
    # stop on SIGTERM ('stop', scancel) as on Ctrl+C
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    print(f"InfRETISsimo - compose your rate network: http://{host}:{port}/  (workdir {Handler.workdir})", flush=True)
    if job:
        print(f"in SLURM job {job} on {_host()}: on a login node, infretissimo play opens the tunnel to it", flush=True)
    else:
        print(f"on a cluster: ssh -L {port}:localhost:{port} {_host()}, then open the address locally", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        st = _read_state(port)
        if st and int(st.get("pid", -1)) == os.getpid():
            try:
                os.remove(_state_file(port))
            except OSError:
                pass
    return 0


def _start(workdir: str, port: int, host: str, slurm: Optional[Dict[str, Any]] = None) -> int:
    """Start the server in the background here, or (``slurm``: partition, time, cpus, mem) in a SLURM job."""
    st = _read_state(port)
    if st:
        where = _where(st)
        if where == "running" and st.get("jobid"):
            return _connect_job(port, st, workdir)
        if where == "running":
            print(f"already playing on {st['host']} (pid {st['pid']}, folder {st['workdir']}, since {st['started']})")
            if os.path.abspath(workdir) != st["workdir"]:
                print(f"  that is not this folder ({os.path.abspath(workdir)}): to switch, infretissimo fine, then "
                      "infretissimo play here (or open this folder in the page's file list)")
            print(_how_to_open(port, st["host"]))
            return 0
        if where == "queued":
            print(f"queued as SLURM job {st['jobid']} (folder {st['workdir']}): once it runs, infretissimo play "
                  "opens the connection (infretissimo status: is it running?)")
            return 0
        if where == "unknown":
            print(f"squeue does not answer: cannot tell whether SLURM job {st['jobid']} (port {port}) still runs; "
                  "try again in a minute")
            return 1
        if where == "elsewhere":
            print(f"a server on port {port} was started on {st['host']} (pid {st['pid']}, since {st['started']}); this is "
                  f"{_host()}.\n  stop it there first (ssh {st['host']}, then: infretissimo stop), or use another port (--port)")
            return 1
        os.remove(_state_file(port))   # left over from a server that is gone (e.g. the machine restarted)
    if _port_answers(port):
        print(f"port {port} on {_host()} is in use by another program: choose another one with --port")
        return 1
    if slurm is not None:
        return _start_slurm(workdir, port, slurm)
    os.makedirs(STATE_DIR, exist_ok=True)
    log = _log_file(port)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== start {time.strftime('%Y-%m-%d %H:%M:%S')} on {_host()} =====\n")
        proc = subprocess.Popen([sys.executable, "-m", "infretis.tools.designer.server", "serve", "--workdir",
                                 os.path.abspath(workdir), "--port", str(port), "--host", host],
                                stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    state = {"pid": proc.pid, "host": _host(), "port": port, "workdir": os.path.abspath(workdir),
             "started": time.strftime("%Y-%m-%d %H:%M"), "log": log}
    _write_state(port, state)
    for _ in range(60):
        if proc.poll() is not None:
            os.remove(_state_file(port))
            print(f"the server did not start; the end of {log}:")
            with open(log, encoding="utf-8", errors="replace") as fh:
                print("".join(fh.readlines()[-15:]))
            return 1
        if _port_answers(port):
            break
        time.sleep(0.25)
    print(f"♪ InfRETISsimo is playing on {_host()} (pid {proc.pid}, folder {state['workdir']})")
    print(_how_to_open(port, _host()))
    print("  end it with:  infretissimo fine      (it keeps playing when you close the terminal)")
    return 0


SERVER_JOB = """#!/bin/bash
#SBATCH --job-name=infretissimo-{port}
{partition}#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output={log}
#SBATCH --open-mode=append
# InfRETISsimo's server in a SLURM job (infretissimo play --slurm): away from the login nodes, which are restarted
# and shared. The login node reaches it through an ssh tunnel (infretissimo play opens it).
echo
echo "===== start $(date '+%Y-%m-%d %H:%M:%S') on $(hostname -s) (SLURM job $SLURM_JOB_ID) ====="
# the environment of the runs (Settings: env_line), then that of the 'play' that submitted it (a compute node does
# not keep the library path of the login shell)
{env}
{exports}
cd {workdir}
exec {python} -m infretis.tools.designer.server serve --workdir {workdir} --port {port} --host 127.0.0.1
"""


def slurm_defaults(workdir: str) -> Dict[str, Any]:
    """Partition and time of the server job: those of the runs (Settings of the project's system.json), so the
    server lives as long as they may; partition '' = the cluster's default one."""
    s = {"partition": "", "time": gen.DEFAULTS.get("slurm_time", "24:00:00")}
    try:
        with open(os.path.join(os.path.abspath(workdir), "system.json"), encoding="utf-8") as fh:
            settings = json.load(fh).get("settings") or {}
    except (OSError, ValueError, AttributeError):
        settings = {}
    s["partition"] = settings.get("slurm_partition") or ""
    s["time"] = settings.get("slurm_time") or s["time"]
    s["env"] = settings.get("env_line") or ""
    return s


def _start_slurm(workdir: str, port: int, slurm: Dict[str, Any]) -> int:
    """play --slurm: submit the server as a SLURM job, wait (a while) until it listens, open the tunnel to it."""
    workdir = os.path.abspath(workdir)
    opts = {**slurm_defaults(workdir), **{k: v for k, v in slurm.items() if v not in (None, "")}}
    if not shutil.which("sbatch"):
        print("sbatch is not available here: play --slurm needs a SLURM cluster (play without --slurm runs it here)")
        return 1
    os.makedirs(STATE_DIR, exist_ok=True)
    log = _log_file(port)
    script = os.path.join(STATE_DIR, f"server-{port}.sbatch")
    partition = f"#SBATCH --partition={opts['partition']}\n" if opts.get("partition") else ""
    exports = "\n".join(f"export {k}={shlex.quote(os.environ[k])}" for k in
                        ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV") if os.environ.get(k))
    text = SERVER_JOB.format(port=port, partition=partition, cpus=int(opts.get("cpus") or 2),
                             mem=opts.get("mem") or "8G", time=opts["time"], log=log, env=opts.get("env") or "",
                             exports=exports, workdir=shlex.quote(workdir), python=shlex.quote(sys.executable))
    with open(script + ".tmp", "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(script + ".tmp", script)
    out = subprocess.run(["sbatch", "--parsable", script], capture_output=True, text=True, cwd=workdir)
    if out.returncode != 0:
        print(f"sbatch refused the server job:\n{(out.stderr or out.stdout).strip()}")
        return 1
    jobid = out.stdout.strip().split(";")[0]
    state = {"pid": 0, "host": "", "jobid": jobid, "port": port, "workdir": workdir,
             "started": time.strftime("%Y-%m-%d %H:%M"), "log": log,
             "slurm": {k: opts.get(k) for k in ("partition", "time", "cpus", "mem")}}
    _write_state(port, state)
    print(f"♪ submitted as SLURM job {jobid} (partition {opts.get('partition') or 'default'}, time {opts['time']})")
    return _connect_job(port, state, workdir, wait=90)


def _connect_job(port: int, st: Dict[str, Any], workdir: str, wait: float = 20) -> int:
    """The server job runs (or is about to): wait until it listens, then open the tunnel from this login node."""
    deadline = time.time() + wait
    while True:
        cur = _read_state(port) or {}
        if str(cur.get("jobid")) != str(st["jobid"]):
            print(f"SLURM job {st['jobid']} is no longer the server of port {port}; the end of {st['log']}:")
            with open(st["log"], encoding="utf-8", errors="replace") as fh:
                print("".join(fh.readlines()[-15:]))
            return 1
        where = _where(cur)
        if where == "gone":
            try:
                os.remove(_state_file(port))
            except OSError:
                pass
            print(f"the server job {st['jobid']} ended; the end of {st['log']}:")
            with open(st["log"], encoding="utf-8", errors="replace") as fh:
                print("".join(fh.readlines()[-15:]))
            return 1
        if where == "running" and cur.get("pid"):
            break
        if time.time() > deadline:
            if where == "queued":
                info = _job_info(st["jobid"]) or ("", "", "")
                print(f"  still queued ({info[2] or 'waiting'}): once it runs, infretissimo play opens the connection")
            else:
                print(f"  SLURM job {st['jobid']} runs, its server is not listening yet: infretissimo play again in "
                      f"a moment (infretissimo log shows how far it is)")
            return 0
        time.sleep(2)
    why = _tunnel(port, cur["host"])
    if why:
        print(why)
        return 1
    print(f"♪ InfRETISsimo is playing on {cur['host']} (SLURM job {cur['jobid']}, pid {cur['pid']}, "
          f"folder {cur['workdir']}, since {cur['started']})")
    if os.path.abspath(workdir) != cur["workdir"]:
        print(f"  that is not this folder ({os.path.abspath(workdir)}): to switch, infretissimo fine, then "
              "infretissimo play --slurm here (or open this folder in the page's file list)")
    print(_how_to_open(port, cur["host"], job=True))
    print("  end it with:  infretissimo fine      (cancels the job; the SLURM jobs of the runs go on without it)")
    return 0


def _stop(port: int) -> int:
    import signal

    st = _read_state(port)
    if not st:
        if _tunnel_pids(port):
            _close_tunnels(port)
            print(f"no server on port {port}; its leftover tunnel on {_host()} is closed")
            return 0
        if _port_answers(port):
            print(f"port {port} answers, but not a server started with 'start' (started by hand? stop it with Ctrl+C there)")
            return 1
        print(f"no server on port {port}")
        return 0
    where = _where(st)
    if st.get("jobid"):
        return _stop_job(port, st, where)
    if where == "elsewhere":
        print(f"the server runs on {st['host']}, this is {_host()}: ssh {st['host']}, then: infretissimo stop")
        return 1
    if where == "running":
        pid = int(st["pid"])
        os.kill(pid, signal.SIGTERM)
        for _ in range(40):
            if not _alive(pid):
                break
            time.sleep(0.25)
        else:
            os.kill(pid, signal.SIGKILL)
        print(f"♪ fine. (pid {pid} on {st['host']} stopped; the SLURM jobs of the runs go on without it)")
    else:
        print("the server had already ended")
    try:
        os.remove(_state_file(port))
    except OSError:
        pass
    return 0


def _stop_job(port: int, st: Dict[str, Any], where: str) -> int:
    """fine for play --slurm: scancel (SIGTERM: the server ends as on Ctrl+C), close this login node's tunnel (those
    of other login nodes end with the job)."""
    if where == "unknown":
        print(f"squeue does not answer: cannot tell whether SLURM job {st['jobid']} still runs; try again in a minute")
        return 1
    _close_tunnels(port)
    if where in ("running", "queued"):
        out = subprocess.run(["scancel", str(st["jobid"])], capture_output=True, text=True)
        if out.returncode != 0:
            print(f"scancel {st['jobid']} failed: {(out.stderr or out.stdout).strip()}")
            return 1
        for _ in range(30):
            if _where(dict(st)) == "gone":
                break
            time.sleep(1)
        print(f"♪ fine. (SLURM job {st['jobid']} on {st.get('host') or 'the queue'} cancelled; "
              "the SLURM jobs of the runs go on without it)")
    else:
        print("the server job had already ended")
    cur = _read_state(port)
    if cur and str(cur.get("jobid")) == str(st["jobid"]):
        try:
            os.remove(_state_file(port))
        except OSError:
            pass
    return 0


def _status(port: Optional[int]) -> int:
    states = [s for s in _all_states() if port is None or s.get("port") == port]
    if not states:
        print("no server running (start one with: infretissimo start)")
        return 0
    for st in states:
        where = _where(st)
        job = st.get("jobid")
        text = {"running": f"running on {st['host']}" if job else "running",
                "gone": "not running anymore (stale entry, removed)",
                "queued": "queued, not running yet",
                "unknown": "cannot be checked (squeue does not answer)",
                "elsewhere": f"started on {st['host']} (cannot be checked from {_host()})"}[where]
        if job:
            text += f" (SLURM job {job})"
        print(f"port {st['port']}: {text}; pid {st['pid']}, workdir {st['workdir']}, since {st['started']}, log {st['log']}")
        if where == "running" and job:
            tunnel = any(c.split()[-1] == st["host"] for _, c in _tunnel_pids(int(st["port"])))
            if tunnel:
                print(_how_to_open(int(st["port"]), st["host"], job=True))
            else:
                print(f"  no tunnel to it from {_host()} yet: infretissimo play --port {st['port']} opens one")
        elif where == "running":
            print(_how_to_open(int(st["port"]), st["host"]))
        if where == "gone":
            try:
                os.remove(_state_file(int(st["port"])))
            except OSError:
                pass
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv.pop(0) if argv and argv[0] in COMMANDS else None
    cmd = ALIASES.get(cmd, cmd)
    parser = argparse.ArgumentParser(
        prog="infretissimo", description="Graphical designer for RETIS rate systems (InfRETISsimo)",
        epilog="commands: play / start (in the background, survives closing the terminal), fine / stop, "
               "encore / restart, status, log; "
               "without a command it runs in the terminal until Ctrl+C")
    parser.add_argument("--workdir", default=".", help="where system.json and the runs live (default: cwd)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("INFRETISSIMO_PORT", DEFAULT_PORT)))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--slurm", action="store_true",
                        help="play / encore: run the server in a SLURM job on a compute node instead of here (login "
                             "nodes are restarted and shared); this login node reaches it through an ssh tunnel")
    parser.add_argument("--partition", default="", help="with --slurm: partition (default: that of the runs, Settings)")
    parser.add_argument("--time", default="", help="with --slurm: time limit (default: that of the runs, Settings)")
    parser.add_argument("--cpus", type=int, default=2, help="with --slurm: cores, also for its own jobs (default 2)")
    parser.add_argument("--mem", default="8G", help="with --slurm: memory (default 8G)")
    args = parser.parse_args(argv)
    slurm = ({"partition": args.partition, "time": args.time, "cpus": args.cpus, "mem": args.mem}
             if args.slurm else None)
    if cmd in (None, "serve"):
        return _serve(args.workdir, args.port, args.host)
    if cmd == "start":
        return _start(args.workdir, args.port, args.host, slurm)
    if cmd == "stop":
        return _stop(args.port)
    if cmd == "restart":
        st = _read_state(args.port)
        workdir = st["workdir"] if st and args.workdir == "." else args.workdir
        if slurm is None and st and st.get("jobid"):   # encore of a server job: again as a job, as it was
            slurm = dict(st.get("slurm") or {})
        rc = _stop(args.port)
        return rc or _start(workdir, args.port, args.host, slurm)
    if cmd == "status":
        return _status(None)
    if cmd == "log":
        log = _log_file(args.port)
        if not os.path.isfile(log):
            print(f"no log for port {args.port} ({log})")
            return 1
        with open(log, encoding="utf-8", errors="replace") as fh:
            print("".join(fh.readlines()[-40:]), end="")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
