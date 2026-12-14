"""Take over a linked run: InfRETISsimo continues a RETIS run that was made elsewhere.

    python -m infretis.tools.designer.adopt PROJECT RUN [RUN ...] [--submit] [--dry-run]

A linked run (``PROJECT/transitions/RUN`` is a symlink to a run folder with its own job scripts, see
``generate.linked_run``) is only followed. Taking it over makes it a run of the project like the ones
InfRETISsimo wrote itself, continued from where it stands:

* its classic ``load/`` (one folder per path) becomes a packed store (``infretis-store pack --remove``,
  every path verified before a folder is deleted; every active path of restart.toml must be in the store);
* infretis.toml and restart.toml get ``[output] storage = "packed"`` / ``chunk_size`` and a ``[designer]``
  section (start / end states, the production round = its last infinit round, interfaces kept as they are,
  the automatic stop when converged, ``project`` = this project, which marks the run as taken over);
  the old files are kept as ``*.before_infretissimo``;
* ``run.sh`` is written like for any run of the project (the larger of the project's --mem and the one of
  the run's own job script).

The run keeps its folder (the symlink stays), its order-parameter module, engine input, interfaces and
data. Nothing is done while a SLURM job runs in the folder. ``--submit`` submits run.sh when done.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import tomli
import tomli_w

from infretis.tools.designer import generate as gen

BACKUP = ".before_infretissimo"


def _log(msg: str) -> None:
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def jobs_in(folder: str) -> List[str]:
    """SLURM jobs of the user whose working directory is ``folder``."""
    try:
        out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i %Z"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    real = os.path.realpath(folder)
    return [ln.split()[0] for ln in out.splitlines() if len(ln.split()) > 1 and os.path.realpath(ln.split()[1]) == real]


def _mem_mb(value: str) -> int:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)B?", str(value).strip().upper())
    if not m:
        return 0
    return int(float(m.group(1)) * {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 1024 ** 2}[m.group(2)])


def own_job_mem(run_dir: str) -> Optional[str]:
    """--mem of the run's own job script(s) (the largest), e.g. '128G'."""
    best = None
    for f in sorted(os.listdir(run_dir)):
        if not f.endswith(".sh") or f == "run.sh":
            continue
        try:
            with open(os.path.join(run_dir, f), encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    m = re.match(r"#SBATCH\s+--mem[= ](\S+)", ln)
                    if m and (best is None or _mem_mb(m.group(1)) > _mem_mb(best)):
                        best = m.group(1)
        except OSError:
            continue
    return best


def designer_section(system: Dict[str, Any], spec: Dict[str, Any], cfg: Dict[str, Any], project: str,
                     run_dir: str) -> Dict[str, Any]:
    st = {x["id"]: x for x in system["states"]}
    s = {**gen.DEFAULTS, **system.get("settings", {})}
    op = cfg.get("orderparameter") or {}
    rounds = [int(x) for x in (cfg.get("infinit") or {}).get("steps_per_iter", [])]
    d = dict(cfg.get("designer") or {})
    d.update({
        "project": os.path.realpath(project),
        "adopted_from": run_dir,
        "adopted": time.strftime("%F %T"),
        "from": st[spec["from"]]["name"],
        "to": [st[x]["name"] for x in spec["targets"]],
        "transition": spec["t"].get("id", ""),
        "order_parameter": f"{op.get('class', '?')} ({op.get('module', '?')} of the run)",
        # its steps_per_iter is complete: the last round is its production round
        "production_steps": rounds[-1] if rounds else int(s["steps"]),
        "interfaces_source": "hand",
        "stop_when_converged": str(s.get("stop_when_converged", "yes")).lower() not in ("no", "false", "0"),
        "converge_every": float(s["converge_every"]), "converge_tol": float(s["converge_tol"]),
        "converge_checks": int(s["converge_checks"]),
        "md": {k: "../../md/" + gen.slug(st[sid]["name"])
               for k, sid in zip(["a"] + [f"b{i}" for i in range(len(spec["targets"]))],
                                 [spec["from"]] + list(spec["targets"]))},
    })
    top = spec["t"].get("op") or {}
    if len(spec["targets"]) > 1:
        for key in ("end_state_column", "end_state_codes", "end_state_columns", "end_state_rule"):
            if top.get(key) is not None:
                d[key] = top[key]
    return d


def _write_toml(path: str, cfg: Dict[str, Any]) -> None:
    tmp = path + ".adopt_tmp"
    with open(tmp, "wb") as fh:
        tomli_w.dump(cfg, fh)
    os.replace(tmp, path)


def pack(run_dir: str, dry: bool) -> None:
    from infretis.classes.packedstore import PackedStore
    from infretis.tools import packed_store

    load = os.path.join(run_dir, "load")
    # path folders as the packer sees them (with traj.txt); numbered folders without one are leftovers of
    # deleted paths (e.g. an empty accepted/), never a path
    classic = packed_store._path_dirs(load)
    if PackedStore.is_packed(load) and not classic:
        _log(f"  load/ is packed already")
        return
    _log(f"  packing load/ ({len(classic)} path folders)")
    if dry:
        return
    rc = packed_store.main(["pack", load, "--remove"])
    left = packed_store._path_dirs(load)
    if rc != 0 or left:
        raise RuntimeError(f"pack failed (exit {rc}, {len(left)} path folders left): load/ left as it is")
    if packed_store.main(["check", load]) != 0:
        raise RuntimeError("infretis-store check failed after packing")


def check_active(run_dir: str) -> None:
    from infretis.classes.packedstore import PackedStore

    with open(os.path.join(run_dir, "restart.toml"), "rb") as fh:
        cur = tomli.load(fh).get("current") or {}
    store = PackedStore(os.path.join(run_dir, "load"), readonly=True)
    missing = [p for p in cur.get("active", []) if not store.has_path(int(p))]
    if missing:
        raise RuntimeError(f"active paths not in the packed store: {missing}")


def adopt_run(project: str, name: str, submit: bool = False, dry: bool = False) -> str:
    tdir = os.path.join(project, "transitions", name)
    with open(os.path.join(project, "system.json"), encoding="utf-8") as fh:
        system = gen.normalize(json.load(fh))
    spec = next((x for x in gen.directions(system) if x["name"] == name), None)
    if spec is None:
        raise ValueError(f"{name}: no arrow of {project} has this run name")
    if not os.path.islink(tdir):
        raise ValueError(f"{tdir} is not a linked run (no symlink)")
    run_dir = os.path.realpath(tdir)
    jobs = jobs_in(run_dir)
    if jobs:
        raise RuntimeError(f"job(s) {' '.join(jobs)} run in {run_dir}: stop them first")
    _log(f"{name}: taking over {run_dir}")
    s = {**gen.DEFAULTS, **system.get("settings", {})}
    pack(run_dir, dry)
    for fname in ("infretis.toml", "restart.toml"):
        path = os.path.join(run_dir, fname)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as fh:
            cfg = tomli.load(fh)
        cfg.setdefault("output", {})["storage"] = "packed"
        cfg["output"]["chunk_size"] = gen.chunk_bytes(s)
        cfg["designer"] = designer_section(system, spec, cfg, project, run_dir)
        _log(f"  {fname}: storage packed, chunk {gen.mib_of(cfg['output']['chunk_size'])} MiB, [designer] written")
        if not dry:
            if not os.path.exists(path + BACKUP):
                shutil.copy2(path, path + BACKUP)
            _write_toml(path, cfg)
    if not dry:
        check_active(run_dir)
    with open(os.path.join(run_dir, "infretis.toml"), "rb") as fh:
        workers = int((tomli.load(fh).get("runner") or {}).get("workers", s["workers"]))
    mem = gen.slurm_mem(s["slurm_mem"])
    own = own_job_mem(run_dir)
    if own and _mem_mb(own) > _mem_mb(mem):
        mem = own
    partition = f"#SBATCH --partition={s['slurm_partition']}\n" if s.get("slurm_partition") else ""
    script = gen.SLURM_TEMPLATE.format(job=name, partition=partition, time=s["slurm_time"], mem=mem,
                                       env=s.get("env_line", ""), code=gen.code_line(s.get("run_code", "")),
                                       rundir=os.path.abspath(tdir), **gen.slurm_resources(s, workers))
    _log(f"  run.sh: {workers} workers, --mem={mem}")
    if dry:
        return "dry run: nothing changed"
    with open(os.path.join(run_dir, "run.sh"), "w", encoding="utf-8") as fh:
        fh.write(script)
    os.chmod(os.path.join(run_dir, "run.sh"), 0o755)
    with open(os.path.join(run_dir, "adjustments.log"), "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%F %T')} taken over by InfRETISsimo (project {os.path.realpath(project)}, run {name}): "
                 f"load/ packed, tomls kept as *{BACKUP}, run.sh written\n")
    msg = "taken over"
    if submit:
        out = subprocess.run(["sbatch", "--parsable", "run.sh"], cwd=tdir, capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            raise RuntimeError(f"sbatch failed: {out.stderr.strip()}")
        job = out.stdout.strip().split(";")[0]
        with open(os.path.join(run_dir, "job.txt"), "w", encoding="utf-8") as fh:
            fh.write(job + "\n")
        msg += f", job {job} submitted"
    _log(f"{name}: {msg}")
    return msg


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    flags = {a for a in argv if a.startswith("--")}
    args = [a for a in argv if not a.startswith("--")]
    if len(args) < 2:
        print(__doc__)
        return 2
    project, names = os.path.abspath(args[0]), args[1:]
    bad = 0
    for name in names:
        try:
            adopt_run(project, name, submit="--submit" in flags, dry="--dry-run" in flags)
        except Exception as err:  # pylint: disable=broad-except
            _log(f"{name}: NOT taken over: {err}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
