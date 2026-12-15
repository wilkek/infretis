"""Write the run directories of a rate system designed in the browser.

Layout of ``workdir``::

    system.json                 the design (states, transitions, engine, ...)
    states/<name>/structure.xyz the structures
    transitions/<A>_to_<B>/     one infinit run per direction
    transitions/<A>_to_<B>_or_<C>/  a run with two end states (the end
                                state of a path is read from order.txt)
        infretis.toml           [infinit] with initial_conf, [engine], [orderparameter], packed storage
        op_designer.py, op_spec.json
        input/                  engine input files
        initial.<ext>           the A structure in the engine's format
        run.sh                  SLURM script: inft infinit (restart aware)
    submit_all.sh, README.md
"""

from __future__ import annotations

import glob
import json
import subprocess
import math
import os
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import tomli_w

from infretis.tools.designer.engines import ENGINES, engine_section, write_engine_files, write_native_conf
from infretis.tools.designer import ops_oxdna
from infretis.tools.designer.ops import op_files
from infretis.tools.designer.xyz import parse_xyz

DEFAULTS = {
    "workers": 8,
    "worker_dir": "local",    # [runner] worker_dir: trial trajectories on the job's local scratch disk when it has one
    "maxlength": 20000,
    "steps_per_iter": "auto",   # auto_rounds(workers): 5 x workers, then progressively longer
    "steps": 10000,
    "pL": 0.3,
    "skip": 0.1,
    "interface_margin": 0.2,
    "n_jumps": 3,
    "seed": 0,
    "chunk_mib": 256,         # packed chunk size in MiB (written to [output] chunk_size in bytes)
    "slurm_partition": "",
    "slurm_time": "24:00:00",
    "slurm_mem": "4G",
    "omp_threads": "",        # OMP_NUM_THREADS of every worker / state MD; empty: slurm_cpus / workers, else 1
    "slurm_cpus": "",         # CPU cores of a run's job; empty: workers x omp_threads
    "slurm_gpus": "",         # GPUs of a job (#SBATCH --gres=gpu:N); empty: none
    "slurm_extra": "",        # uploaded file: extra #SBATCH lines and shell lines (modules, CUDA MPS, ...)
    "env_line": "",
    "run_code": "live",       # live: run.sh uses InfRETISsimo's checkout; frozen: a frozen copy of the committed code (codepin)
    "reference_structure": "",        # uploaded LAMMPS data file of the defect-free material: NPT cell per state MD
    "reference_structure_name": "",
    "reference_npt_steps": "10000 10000 10000",   # NVT, NPT, NPT averaged (MD steps)
    "reference_barostat": "aniso",    # iso, aniso, tri
    "reference_pressure": 1.0,        # in the units of the LAMMPS input (real: atm, metal: bar)
    "md_ensemble": "nvt",     # the state MDs: nvt (a thermostat is added when the engine input has none); nve only for special cases
    "keep_frames": "no",      # [output] delete_old = false: every path keeps its frames (CVs can be computed afterwards)
    "zero_momentum": True,
    "auto_lambda_b": "yes",   # infinit moves lambda_B into B when the paths reaching it are not committed
    "converged_tol": 0.2,     # setup rounds dropped once no interface moves by more than this x its spacing
    "extra_rounds": 5,        # most setup rounds added before production while P_cross does not reach lambda_B
    "md_nsteps": 2000,        # legacy: recorded frames; md_steps (MD steps) takes over when set
    "md_steps": "",           # empty: md_nsteps x md subcycles
    "md_skip": 0.2,
    "forbid_other_states": "yes",
    "stop_when_converged": "yes",   # run.sh: converge.py stops the run once the rate's block error does not move
    "converge_every": 30,           # minutes between two checks
    "converge_tol": 0.05,           # relative change of the block error that counts as "does not move"
    "converge_checks": 3,           # that many stable checks in a row
    "converge_max_err": 0.4,        # and the block error below this (relative)
    "md_time": "24:00:00",
    "probe_nsteps": 500,
    "probe_subcycles": "",
}

# time unit of the engine's time step, for rates per time
TIME_UNITS = {"ase": "fs", "turtlemd": "time units", "lammps": "time units", "gromacs": "ps", "cp2k": "fs"}

# explanations shown on the page (hover) for the RETIS / infinit settings
SETTINGS_HELP = {
    "workers": "Number of worker processes = CPU cores of the SLURM job; each worker propagates one path at a time "
               "(infinite swapping). Every ensemble should be served, so workers <= number of ensembles.",
    "maxlength": "tis_set.maxlength: longest path in phase points; longer paths are rejected (allowmaxlength = false). "
                 "Take it well above the longest expected A -> A excursion, otherwise the flux is biased.",
    "steps_per_iter": "[infinit] steps_per_iter: number of accepted-move cycles of every infinit round; after each round "
                      "the interfaces are re-placed (pL rule). Grow the rounds so the early, badly placed interfaces cost little. "
                      "auto (default): the first round is 5 x workers, then 4, 10, 25 and 50 times that "
                      "(8 workers: 40, 160, 400, 1000, 2000), then the production round.",
    "steps": "Length of the production run (accepted-move cycles): it is the last infinit round, after the short rounds "
             "that place the interfaces (as in [40, ..., 4000, 150000]). A run stopped before its end continues with Run RETIS.",
    "pL": "[infinit] pL: target crossing probability between neighbouring interfaces when infinit places them (0.3 = three "
          "of ten paths reach the next interface).",
    "skip": "[infinit] skip: fraction of each round's paths discarded as equilibration before the interfaces are re-placed.",
    "interface_margin": "Provisional interfaces (before the state MD exists): lambda_A and lambda_B are put this "
                        "fraction of the A -> B range inside it. The MD frames replace them (80/20 rule) when a run starts.",
    "n_jumps": "tis_set.n_jumps: number of subcycle jumps of a wire-fencing (wf) move; only for the wf shooting moves.",
    "seed": "simulation.seed of the random numbers.",
    "chunk_mib": "Packed path storage: chunk size in MiB (1 MiB = 1048576 bytes; default 256 MiB). A chunk file is closed and a new one started once it holds this much. A path is never split: a longer path makes a chunk of its own. Released frames in a chunk that is less than half used are compacted away during the run. Written to the run's [output] chunk_size in bytes.",
    "slurm_partition": "SLURM partition of run.sh (list from sinfo).",
    "slurm_time": "SLURM time limit of run.sh (hh:mm:ss).",
    "slurm_mem": "SLURM memory of run.sh and md.sh, e.g. 32G or 4000M. A number without a unit means GB (SLURM itself "
                 "would read it as MB, far too little for any job).",
    "omp_threads": "Threads per worker (OMP_NUM_THREADS in run.sh and md.sh) for engines that use OpenMP (LAMMPS with "
                   "the OMP/KOKKOS package, GROMACS, CP2K, ...). Empty: CPU cores per run / workers (1 by default). A "
                   "state MD job (md.sh, one simulation) gets this many cores.",
    "slurm_cpus": "CPU cores of a run's SLURM job (--cpus-per-task). Empty: workers x threads per worker. At least the "
                  "number of workers.",
    "slurm_gpus": "GPUs of every run and state MD job (#SBATCH --gres=gpu:N). Empty or 0: none. The workers share "
                  "them; to share one GPU between several workers efficiently start CUDA MPS in the extra options file.",
    "slurm_extra": "Advanced SLURM options: a text file whose #SBATCH lines are added to the header of run.sh and md.sh "
                   "(after InfRETISsimo's own, so they take precedence, e.g. --gres=gpu:a100:2, --constraint, --account, "
                   "--qos, --exclusive) and whose other lines run before the simulation (e.g. module load cuda, "
                   "nvidia-cuda-mps-control -d). Local jobs (laptop) count the cores only.",
    "keep_frames": "Keep the frames of every path ([output] delete_old = false). Default no: a path's frames are "
                   "released once no ensemble holds it any more, only its order data (λ and the CV columns) stays. "
                   "With yes the CVs of the CV library can also be computed afterwards on all paths (CV analysis: "
                   "Compute on the stored frames), at the cost of disk space: every accepted path stays on disk "
                   "(tens to hundreds of GB for a long run of a large system).",
    "env_line": "Shell line put into run.sh before the run, e.g. 'source /path/env.sh' or 'module load ...'.",
    "md_ensemble": "Ensemble of the state MDs (they give lambda_A / lambda_B and the starting frames, so they must sample "
                   "the state at the engine temperature). nvt (default, almost always): an engine input without a "
                   "thermostat (NVE, as the RETIS paths may use it) gets a Langevin thermostat in the MD folders only; an "
                   "input with its own thermostat is kept. nve: the engine input as it is, only for special cases (e.g. "
                   "nonadiabatic dynamics); the MD then does not hold the temperature. npt: not yet.",
    "run_code": "Code the jobs run with. live (default): InfRETISsimo's own checkout; every job start (Start, "
                "Restart, requeue) takes the code as it is then, uncommitted edits included, and a script still pinned "
                "to a frozen copy is switched to it when it is submitted. frozen: a copy of the committed infretis / "
                "inftools made once per commit; later edits never reach a run.",
    "worker_dir": "[runner] worker_dir: where the worker folders (the trial trajectories of the moves) are written. "
                  "local: the job's scratch folder ($TMPDIR) when it is on a local disk, in a subfolder per run, else "
                  "the run folder; empty: the run folder; or a folder of your choice. Accepted paths always go to load/, "
                  "so nothing is lost when the scratch folder is emptied after the job; rejected trials never reach the "
                  "shared disk.",
    "zero_momentum": "tis_set.zero_momentum: remove the total momentum when velocities are drawn (not for 1-D toy systems "
                     "or systems with frozen atoms/walls).",
    "auto_lambda_b": "infinit, after every short round: when the paths that reach lambda_B are not committed "
                     "(lambda_B check: P_cross still falls steeply right at lambda_B, lambda_B on the barrier), move "
                     "lambda_B one step further into B for the next round: the next low quantile of the end state's "
                     "MD (0.1, 0.5, 1, 2, 5, 10, 20 %). Only when at least 20 paths reach lambda_B, at most twice, "
                     "never during production. After such a move, lambda_B goes back once to an earlier (lower) "
                     "value when the paths turn out to be committed before it: shorter paths, the same rate.",
    "extra_rounds": "infinit: at most this many setup rounds (as long as the last one) added before the production "
                    "run while the crossing probability does not reach lambda_B yet, or right after lambda_B moved. "
                    "0: never.",
    "converged_tol": "infinit: the setup rounds still to come are dropped (straight on to the production run) once "
                     "the interfaces of a round agree with those it ran with: every interface moved by less than this "
                     "fraction of its spacing, P_cross reaches lambda_B and lambda_B is not moved. 0: never.",
    "interface_cap": "tis_set.interface_cap: lambda above which the [i+] ensembles stop (paths are cut) and no interfaces "
                     "are placed. Empty or 'auto': infinit sets it after every round at lambda_90, the lowest lambda from "
                     "which >= 90 % of the paths go on to lambda_B (none while no path reached lambda_B). A number: fixed "
                     "cap. 'none': no cap.",
    "md_nsteps": "Legacy: length of the state MD in recorded frames (use md_steps).",
    "md_steps": "Length of the state MD in MD steps (an integer; Run MD, md/<state>/md.sh). It records a frame every "
                "'MD subcycles' MD steps, so it has md_steps / subcycles frames. A RETIS run places lambda_A just above the 80th "
                "percentile of its start state's MD and lambda_B at the edge of its end state's MD towards A (the "
                "furthest that MD gets back towards A; its 20th percentile if it reaches lambda_A, i.e. has a transition "
                "already), and starts from a frame near lambda_A.",
    "md_time": "SLURM time limit of a state MD job (md.sh).",
    "reference_structure": "Reference structure (optional, LAMMPS): a data file of the defect-free material. When "
                           "set, every state MD first runs an NPT of it at the MD's temperature (md/<state>/reference/: "
                           "minimise, NVT, NPT, NPT averaged) and scales the state's start structure to the averaged "
                           "box, so that each temperature runs at the force field's own volume (thermal expansion). "
                           "Uses the force field lines of the engine's LAMMPS input. Applies to MDs generated from now on.",
    "reference_npt_steps": "MD steps of the reference run: NVT, NPT equilibration, NPT averaged (three numbers).",
    "reference_barostat": "Barostat of the reference NPT: aniso (each box length on its own, default), iso or tri.",
    "reference_pressure": "Pressure of the reference NPT in the units of the LAMMPS input (real: atm, metal: bar).",
    "md_skip": "Fraction of every state MD skipped at its start (equilibration) before lambda_A / lambda_B are taken "
               "from it; per state it can be dragged in the MD page of the state.",
    "stop_when_converged": "Stop a run by itself once the relative block error of its rate does not move anymore (yes, "
                           "default): run.sh checks it every converge_every minutes in the production round (the RETIS "
                           "page's analysis; at least 10 reactive paths) and stops the job after converge_checks checks in "
                           "a row that changed it by less than converge_tol, with the error below converge_max_err and "
                           "a skipped start that suffices, noting why in converged.json. Run RETIS skips "
                           "a converged run; ▶ Restart on its RETIS sheet continues it without this stop (to get the "
                           "error further down).",
    "converge_every": "Minutes between two convergence checks of a running run (each is an inft wham on its data).",
    "converge_tol": "Relative change of the rate's block error between two checks that counts as 'does not move' (0.05 = 5 %).",
    "converge_checks": "Number of stable checks in a row (each with new paths) before a run is stopped as converged.",
    "converge_max_err": "The automatic stop also needs the rate's relative block error below this (0.4 = 40 %): a "
                        "block error that stopped moving at 150 % is not a result yet. Each check also tests the "
                        "skipped start of the run (the first 10 % of the paths): the rate of the second half of "
                        "the paths alone must agree with it (within 2 sigma), else the start still biases the "
                        "rate and the run goes on. A run stopped earlier above this error counts as not "
                        "converged once Regenerate (settings) applies it: Run RETIS continues it.",
    "forbid_other_states": "Safeguard (default yes): a trial path of a run that enters another state of the scheme (neither "
                           "its start state nor one of its end states, e.g. mono9 in the run free -> mono7) is rejected. Each "
                           "other state is recognised by the order parameter of an arrow that ends in it (90 % of the way "
                           "from that arrow's start structure to this state's structure), checked to be off in the run's own "
                           "states.",
    "probe_nsteps": "Phase points of a probe (the short login-node MD of the Probe button in an arrow's panel).",
    "probe_subcycles": "MD subcycles: MD steps between two recorded frames of the state MD and of a probe (an integer, "
                       "at least the engine's subcycles: the RETIS runs need the finer resolution, the MD only the "
                       "statistics of lambda). Empty = the subcycles of the engine. GROMACS keeps the engine value (the "
                       "mdp fixes nstxout).",
}

SLURM_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job}
#SBATCH --output=slurm-%j.log
{partition}#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --time={time}
#SBATCH --mem={mem}
{extra_header}
# generated by InfRETISsimo: transition {job}
{env}
{extra_setup}{code}
export OMP_NUM_THREADS={threads}
# absolute path: under sbatch $0 is SLURM's spool copy of this script, not this folder
cd "{rundir}" || exit 1
# trial trajectories an earlier job of this run left in its worker folders: nothing reads them again (accepted
# paths are in load/; one job per run, so none is in use now)
find . -maxdepth 1 -type d -name 'worker[0-9]*' -exec rm -rf {{}} + 2>/dev/null
# interfaces and the starting frame from the state MD (md/<state>/, Run MD
# in InfRETISsimo, or trajectories put there by hand); a run that has
# started (load/) keeps what it has
python -m infretis.tools.designer.place_interfaces .
rc=$?
# 3: the transition happens in plain MD already (too fast for RETIS): see outcome.json
if [ $rc -eq 3 ]; then exit 0; fi
if [ $rc -ne 0 ]; then exit 1; fi
# memory of the job every 5 minutes (memory.log): what the programs hold (anon)
# and the file cache (file, of it dirty / being written back)
# (cgroup v2; elsewhere nothing is logged)
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup 2>/dev/null | tail -1); cg=${{cg%%/step_*}}
memlog=""
if [ -f "$cg/memory.stat" ]; then
  # "while true": a sleep that fails (it reports a failed close of its output on a full disk) must not end the log
  ( while true; do
      sleep 300 || sleep 60
      echo "$(date '+%F %T') $(awk '$1 ~ /^(anon|file|file_dirty|file_writeback)$/ {{printf "%s %.2f GB  ", $1, $2 / 2^30}}' "$cg/memory.stat" 2>/dev/null)"
    done >> memory.log ) &
  memlog=$!
fi
# infinit resumes by itself: it reuses restart.toml when it matches the
# current round, and continues from [infinit] cstep in infretis.toml
inft infinit -toml infretis.toml &
inf=$!
# stop by itself once the block error of the rate does not move anymore
# ([designer] stop_when_converged; not after a Restart that follows such a
# stop: autostop_off): converged.json says why
watcher=""
if python -m infretis.tools.designer.converge . --enabled; then
  python -m infretis.tools.designer.converge . --pid $inf &
  watcher=$!
fi
wait $inf
rc=$?
[ -n "$watcher" ] && kill $watcher 2>/dev/null
[ -n "$memlog" ] && kill $memlog 2>/dev/null
[ -f converged.json ] && exit 0
exit $rc
"""

MD_TEMPLATE = """#!/bin/bash
#SBATCH --job-name=md_{job}
#SBATCH --output=slurm-%j.log
{partition}#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={threads}
#SBATCH --time={time}
#SBATCH --mem={mem}
{extra_header}
# generated by InfRETISsimo: MD in state {job} ({nsteps} recorded frames)
{env}
{extra_setup}{code}
export OMP_NUM_THREADS={threads}
cd "{mddir}"
{refcell}python -m infretis.tools.designer.probe . {conf} {nsteps} probe.json {seed} --keep
"""

# trajectory files of an MD put into md/<state>/ by hand, per engine; the
# frames of a file are counted by its format (lammps dump, xyz)
TRAJ_EXT = {"lammps": (".lammpstrj", ".dump"), "turtlemd": (".xyz",), "ase": (".xyz", ".traj"),
            "cp2k": (".xyz",), "gromacs": (".trr", ".xtc", ".g96")}


def slug(name: str) -> str:
    """File-system safe version of a state name."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()) or "state"


def _round_sig(x: float, sig: int = 1) -> float:
    if x == 0:
        return 0.0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (sig - 1))


def _state_of_key(spec: Dict[str, Any], key: str) -> str:
    """State id of a probe / MD key of a run spec: "a" = start state, "b<k>" = k-th end state."""
    return spec["from"] if key == "a" else spec["targets"][int(key[1:] or 0)]


def _states(system: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {s["id"]: s for s in system["states"]}


def targets_of(t: Dict[str, Any]) -> List[str]:
    """End-state ids of a transition (``targets``; older designs used to/to2)."""
    if t.get("targets"):
        return [x for x in t["targets"] if x]
    out = [t["to"]] if t.get("to") else []
    if t.get("to2"):
        out.append(t["to2"])
    return out


def normalize(system: Dict[str, Any]) -> Dict[str, Any]:
    """Bring a design to the current layout (targets list, probe keys a/b0/b1/..., chunk size in MiB)."""
    settings = system.get("settings")
    if isinstance(settings, dict) and "chunk_size" in settings:
        old = settings.pop("chunk_size")   # bytes, before the setting became chunk_mib
        if "chunk_mib" not in settings and old not in (None, ""):
            settings["chunk_mib"] = mib_of(old)
    for t in system.get("transitions", []):
        t["targets"] = targets_of(t)
        t.pop("to", None)
        t.pop("to2", None)
        probe = t.get("probe") or {}
        if "b" in probe and "b0" not in probe:
            probe["b0"] = probe.pop("b")
        if "b2" in probe and "b1" not in probe:
            probe["b1"] = probe.pop("b2")
        t["probe"] = probe
        t.pop("interfaces_rev", None)
        t.pop("interfaces_rev2", None)
    # an old design with "both directions" on an arrow: one arrow per direction now
    extra = []
    for t in system["transitions"]:
        if t.pop("both", False):
            for target in targets_of(t):
                if not any(x["from"] == target and targets_of(x) == [t["from"]] for x in system["transitions"] + extra):
                    extra.append({"id": f"{t['id']}r{target}", "from": target, "targets": [t["from"]], "op": None,
                                  "candidates": [], "probe": {}})
    system["transitions"] += extra
    return system


def directions(system: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One run spec per arrow (= per run directory).

    Every arrow of the drawing is one RETIS run from its start state to its
    arrow heads (one or more end states); the opposite direction is its own
    arrow with its own order parameter, probes and interfaces.  A spec has
    ``t`` (the arrow), ``from``, ``targets`` (one or more state ids),
    ``sign`` (always +1: the order parameter of an arrow already increases
    from its start state to its heads), ``op`` (the candidate used),
    ``probe_keys`` (probe entry of the start state "a", entries of the end
    states "b<k>"), ``override`` (interfaces set by hand) and ``name``.
    """
    st = _states(system)
    out = []
    for t in system["transitions"]:
        targets = targets_of(t)
        if not targets:
            continue
        name = slug(st[t["from"]]["name"]) + "_to_" + "_or_".join(slug(st[x]["name"]) for x in targets)
        out.append({"t": t, "from": t["from"], "targets": targets, "sign": 1, "op": t.get("op"),
                    "probe_keys": ("a", [f"b{k}" for k in range(len(targets))]), "name": name,
                    "override": t.get("interfaces")})
    return out


def dir_name(system: Dict[str, Any], from_id: str, to_id: str) -> str:
    st = _states(system)
    return f"{slug(st[from_id]['name'])}_to_{slug(st[to_id]['name'])}"


LAMRES = 0.001   # interface resolution: at most 3 decimals


def interfaces_for(op: Dict[str, Any], probe: Dict[str, Any], sign: int, margin: float,
                   keys=("a", ["b0"]), override: Optional[List[float]] = None,
                   info: Optional[Dict[str, Any]] = None,
                   mirror: Optional[Sequence[float]] = None) -> Tuple[float, float, float]:
    """(lambda_A, lambda_B, lamres) of one run.

    ``op`` is the candidate of the run (its lambda_a / lambda_b refer to the
    forward direction A -> B of that candidate, ``lambda_bs`` the values in
    every end state); ``sign`` = -1 reverses it.  Interfaces: 20 % (margin)
    inside the A -> B range, or from the MD / probes of the states: lambda_A
    just above the 80th percentile of the start state, lambda_B at the edge
    of the end state towards A (the furthest its MD gets back towards A: every
    lambda the MD of B visits is B), the nearest end state when there are
    several.  When the MD of B already reaches lambda_A (a transition in that
    MD), lambda_B falls back to just below the 20th percentile of B.
    ``info`` (optional) gets ``lambda_b_rule`` ("edge", "p20", "margin" or
    "mirror") and a ``note`` on a fallback.

    ``mirror`` = (lambda of the start structure, lambda of the end structure)
    for a transition into a symmetry copy of the start state (A -> A' on
    another site): the end state is the start state, so its edge towards A
    comes from the start state's own MD, mirrored, not from the MD of B (that
    MD wanders on to further copies unseen when they all carry one label):
    lambda_B = lambda(B structure) - (edge of A's MD towards B - lambda(A
    structure)).
    """
    la, lb = float(op["lambda_a"]), float(op["lambda_b"])
    for x in op.get("lambda_bs") or []:
        lb = min(lb, float(x))
    if sign < 0:
        la, lb = -lb, -la
    delta = lb - la
    if delta <= 0:
        raise ValueError(f"lambda does not increase from A to B for {op.get('label')}")
    # interfaces have at most 3 decimals (infinit rounds them to lamres); a coarser lamres (it used to be
    # delta / 200) merges the closely spaced interfaces of the first infinit rounds and infinit then falls
    # back to unrounded ones
    lamres = LAMRES
    key_a, keys_b = keys
    pa = probe.get(key_a) or {}
    pbs = [probe[k] for k in keys_b if probe.get(k)]
    # start state: the 80th percentile of sign * lambda; end state: the 20th
    # (the main peak alone when the start state has a side peak beyond a valley that the plain percentile
    # falls into: place_interfaces.percentiles)
    main_a = pa.get("p80_main") if sign > 0 else pa.get("p20_main")
    if pa.get("p80") is not None:
        lam_a = pa.get("p80_main", pa["p80"]) if sign > 0 else -pa.get("p20_main", pa["p20"])
    else:
        lam_a = la + margin * delta
    # end state: the edge of its MD towards A (min of sign * lambda); the 20th percentile when an edge is
    # missing (probes of an older version) or when it shows a transition (see below)
    lam_b_p20 = min(p["p20"] if sign > 0 else -p["p80"] for p in pbs) if pbs else None
    # the edge of the main peak of the end state: a side peak or rare excursion towards A beyond a valley is not B
    edges = [p.get("min_main", p.get("min")) if sign > 0 else
             (-p.get("max_main", p["max"]) if p.get("max") is not None else None) for p in pbs]
    main_b = any((p.get("min_main") if sign > 0 else p.get("max_main")) is not None for p in pbs)
    rule = "margin"
    if pbs and all(e is not None for e in edges):
        lam_b, rule = min(edges), "edge"
    elif pbs:
        lam_b, rule = lam_b_p20, "p20"
    else:
        lam_b = lb - margin * delta
    from_a = pa.get("p80") is not None and not override
    from_b = bool(pbs) and not override
    if override:
        lam_a, lam_b = float(override[0]), float(override[1])
    # from an MD / probe: lambda_A strictly above the 80th percentile of the start state (a state whose order
    # parameter sits at a floor, e.g. 0 open pairs in most frames, would otherwise get lambda_A on that floor,
    # with its frames exactly on the interface, and infinit cannot start from there: "path lengths in one of
    # the ensembles != 1"); lambda_B at the edge of the end state towards A, or strictly below its 20th
    # percentile on the fallback
    lam_a = (math.floor(lam_a / lamres + 1e-9) + (1 if from_a else 0)) * lamres
    note = ""
    if from_b and rule == "edge":
        # on the lamres grid at or below the edge: every frame of the MD of B lies at or above lambda_B
        lam_b = math.floor(lam_b / lamres + 1e-9) * lamres
        if lam_b <= lam_a:
            # the MD of B gets back to lambda_A: it has a transition already, its edge is not B
            note = (f"the MD of the end state reaches back to lambda_A = {round(lam_a, 10)} (edge {round(lam_b, 10)}): "
                    "a transition in that MD; lambda_B from its 20th percentile instead")
            lam_b, rule = lam_b_p20, "p20"
    if from_b and rule == "p20":
        lam_b = (math.ceil(lam_b / lamres - 1e-9) - 1) * lamres
    elif not from_b:
        lam_b = math.floor(lam_b / lamres) * lamres
    if not from_b and rule != "margin":
        rule = "override"
    if mirror is not None and from_a and sign > 0 and pa.get("max") is not None:
        la_s, lb_s = float(mirror[0]), float(mirror[1])
        edge_a = float(pa.get("max_main", pa["max"]))
        m = math.floor((lb_s - (edge_a - la_s)) / lamres + 1e-9) * lamres
        if m > lam_a:
            lam_b, rule = m, "mirror"
        else:
            note = (f"the mirrored edge of the start state ({round(m, 10)}) is not above lambda_A: lambda_B from "
                    "the MD of the end state")
    if info is not None:
        info.update(lambda_b_rule=rule, note=note,
                    lambda_a_rule="main peak" if (from_a and main_a is not None) else ("p80" if from_a else "margin"),
                    lambda_b_main=bool(from_b and rule == "edge" and main_b))
    if lam_b <= lam_a:
        if pa and pbs and not override:
            raise ValueError(
                f"{op.get('label')}: the probes overlap in lambda (80th percentile of the start state {lam_a:.4g} >= "
                f"20th percentile of the end state {lam_b:.4g}): the end state is not (meta)stable with this engine "
                "and these settings, or the order parameter does not separate the states. Check the probe ranges, "
                "choose another candidate, or set the interfaces by hand.")
        raise ValueError(f"interfaces not increasing for {op.get('label')}: {lam_a} >= {lam_b}")
    return round(lam_a, 10), round(lam_b, 10), lamres


def mirror_of(system: Dict[str, Any], spec: Dict[str, Any]) -> Optional[List[float]]:
    """[lambda of the start structure, lambda of the nearest end structure] when every end state of the run is a
    symmetry copy of its start state (``equivalent_to``, A -> A' on another site), else None."""
    from infretis.tools.designer.own_op import root_of

    op = spec.get("op") or {}
    root = root_of(system, spec["from"])
    if not spec.get("targets") or any(root_of(system, x) != root for x in spec["targets"]):
        return None
    bs = [float(x) for x in (op.get("lambda_bs") or ([op["lambda_b"]] if op.get("lambda_b") is not None else []))]
    if op.get("lambda_a") is None or not bs:
        return None
    return [float(op["lambda_a"]), min(bs)]


ROUND_FACTORS = (1, 4, 10, 25, 50)   # auto infinit rounds, in units of the first round (5 x workers)


def auto_rounds(workers: int) -> List[int]:
    """Default infinit rounds: the first is 5 x workers moves, the next ones progressively longer."""
    first = 5 * max(1, int(workers))
    return [first * f for f in ROUND_FACTORS]


def rounds_setting(s: Dict[str, Any]) -> List[int]:
    """The infinit rounds of a settings dict ("auto", empty or missing: auto_rounds(workers))."""
    v = s.get("steps_per_iter")
    if v in (None, "", "auto") or (isinstance(v, list) and not v):
        return auto_rounds(int(s.get("workers") or DEFAULTS["workers"]))
    if isinstance(v, str):
        v = json.loads(v)
    return [int(x) for x in v]


# ----------------------------------------------------------------------------- settings from an infretis.toml
def cap_setting(val: Any) -> Any:
    """The interface_cap setting: 'auto' (empty, the default), None ('none'/'off': no cap) or a fixed float."""
    if val is None or str(val).strip().lower() in ("", "auto"):
        return "auto"
    if str(val).strip().lower() in ("none", "off", "no"):
        return None
    return float(val)


# designer setting <- (toml section path, key)
TOML_SETTINGS = {
    "workers": ("runner", "workers"), "worker_dir": ("runner", "worker_dir"), "steps": ("simulation", "steps"), "seed": ("simulation", "seed"),
    "maxlength": ("simulation.tis_set", "maxlength"), "zero_momentum": ("simulation.tis_set", "zero_momentum"),
    "n_jumps": ("simulation.tis_set", "n_jumps"), "interface_cap": ("simulation.tis_set", "interface_cap"),
    "pL": ("infinit", "pL"), "skip": ("infinit", "skip"), "steps_per_iter": ("infinit", "steps_per_iter"),
}
# the packed chunk size: MiB in InfRETISsimo (chunk_mib), bytes in the toml ([output] chunk_size)
MIB = 1 << 20
CHUNK_TOML = ("output", "chunk_size")


def chunk_bytes(s: Dict[str, Any]) -> int:
    """[output] chunk_size (bytes) of InfRETISsimo setting chunk_mib (MiB)."""
    val = s.get("chunk_mib")
    if val in (None, ""):
        val = DEFAULTS["chunk_mib"]   # empty field: the default
    try:
        mib = float(val)
    except (TypeError, ValueError):
        raise ValueError(f"packed chunk size must be a number of MiB, not {val!r}") from None
    if mib <= 0:
        raise ValueError(f"packed chunk size must be positive (MiB), not {mib:g}")
    return max(1, int(round(mib * MIB)))


def mib_of(nbytes: Any) -> Any:
    """chunk_mib of a byte count: an int when it is whole MiB."""
    mib = int(nbytes) / MIB
    return int(mib) if mib.is_integer() else mib
# keys of a toml that every generated run sets itself: never carried over from an uploaded toml
TOML_MANAGED = {"orderparameter", "designer", "current"}
TOML_MANAGED_KEYS = {("infinit", "initial_conf"), ("infinit", "auto_cap"), ("infinit", "auto_lambda_b"),
                     ("infinit", "extra_rounds"), ("infinit", "converged_tol"), ("infinit", "lambda_b_guesses"), ("infinit", "cstep"), ("infinit", "lamres"), ("infinit", "prev_Pcross"),
                     ("simulation", "interfaces"),
                     ("simulation", "load_dir"), ("engine", "input_path"), ("output", "data_dir"), ("runner", "wmdrun")}


def _get(d: Dict[str, Any], path: str):
    for part in path.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    """base updated by over, dict by dict; values of over win."""
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def import_toml(text: str) -> Dict[str, Any]:
    """Engine, settings and the remaining keys of an infretis.toml, for InfRETISsimo.

    Returns {"engine": {"class", "settings"}, "settings": {...}, "base": toml without the keys every run
    sets itself, "notes": [...]}.  Every key InfRETISsimo has no field for stays in ``base`` and is written
    into every generated infretis.toml (the generated values win where both set a key).
    """
    import tomli

    cfg = tomli.loads(text)
    notes: List[str] = []
    eng = cfg.get("engine", {})
    cls = str(eng.get("class", eng.get("engine", ""))).lower()
    engine: Dict[str, Any] = {"class": cls if cls in ENGINES else "", "settings": {}}
    if cls not in ENGINES:
        notes.append(f"engine class '{cls}' is not one of InfRETISsimo's engines: choose it by hand")
    else:
        schema = ENGINES[cls]
        used = {"class", "engine"}
        for field in schema["fields"]:
            key = field["key"]
            if key == "calculator_settings.extra":
                calc = dict(eng.get("calculator_settings") or {}); calc.pop("class", None); calc.pop("module", None)
                if calc:
                    engine["settings"][key] = json.dumps(calc)
                continue
            if key in ("builtin_module", "wall", "salt", "seqdep", "type_map", "cell", "pbc"):
                if key in eng:
                    engine["settings"][key] = eng[key]; used.add(key)
                continue
            val = _get(eng, key)
            if val is None:
                continue
            used.add(key.split(".")[0])
            if cls == "lammps" and key == "library":
                val = "library" if val else "executable"
            elif cls == "lammps" and key == "frozen":
                val = ",".join(str(int(x)) for x in (val if isinstance(val, list) else [val]))
            elif field["type"] == "json":
                val = json.dumps(val)
            elif field["type"] == "select":
                if str(val) not in [str(o) for o in field.get("options", [])]:
                    notes.append(f"engine.{key} = {val!r} is not one of InfRETISsimo's choices; kept as written")
                val = str(val)
            engine["settings"][key] = val
        if cls == "ase":
            mod = (eng.get("calculator_settings") or {}).get("module")
            if mod:
                notes.append(f"the ASE calculator module '{mod}' must be uploaded as a file (the toml only names it)")
        leftover = sorted(k for k in eng if k not in used and k != "input_path")
        if leftover:
            notes.append("engine keys carried over unchanged into every run: " + ", ".join(leftover))
    settings: Dict[str, Any] = {}
    for name, (sec, key) in TOML_SETTINGS.items():
        val = _get(cfg, sec + "." + key)
        if val is not None:
            settings[name] = val
    if _get(cfg, ".".join(CHUNK_TOML)) is not None:
        settings["chunk_mib"] = mib_of(_get(cfg, ".".join(CHUNK_TOML)))
    # designer-only settings (SLURM, environment line, probe) may sit in a [designer] section of the toml
    for key, val in (cfg.get("designer") or {}).items():
        if key in DEFAULTS:
            settings[key] = val
    if "orderparameter" in cfg:
        notes.append("the [orderparameter] section is ignored: every arrow gets its own order parameter")
    base: Dict[str, Any] = {}
    for sec, val in cfg.items():
        if sec in TOML_MANAGED:
            continue
        if isinstance(val, dict):
            base[sec] = {k: v for k, v in val.items() if (sec, k) not in TOML_MANAGED_KEYS}
            if sec == "simulation" and isinstance(base[sec].get("tis_set"), dict):
                base[sec]["tis_set"] = dict(base[sec]["tis_set"])
        else:
            base[sec] = val
    if cls in ENGINES:
        files = [fl["key"] for fl in ENGINES[cls].get("files", []) if fl.get("required")]
        if files:
            notes.append("still to upload: " + ", ".join(files))
    return {"engine": engine, "settings": settings, "base": base, "notes": notes}


def build_config(system: Dict[str, Any], spec: Dict[str, Any], op_section: Dict[str, Any],
                 conf_name: str, from_xyz: Dict[str, Any]) -> Dict[str, Any]:
    """The infretis.toml of one run directory."""
    s = {**DEFAULTS, **system.get("settings", {})}
    t, sign = spec["t"], spec["sign"]
    lam_a, lam_b, lamres = interfaces_for(spec["op"], t.get("probe") or {}, sign, float(s["interface_margin"]),
                                          spec["probe_keys"], spec.get("override"))
    t = spec.get("t") or {}
    if t.get("lambda_b") not in (None, "") and not spec.get("override") and float(t["lambda_b"]) > lam_a:
        lam_b = round(float(t["lambda_b"]), 10)   # set by hand on the RETIS page
    workers = int(s["workers"])
    engine = engine_section(system["engine"], from_xyz)
    op = dict(op_section)
    if "sign" in op or sign != 1:     # an own class need not know a sign
        op["sign"] = float(op.get("sign", 1)) * sign
        if isinstance(op_section.get("sign"), int) and abs(op["sign"]) == 1:
            op["sign"] = int(op["sign"])
    config = {
        "infinit": {
            "pL": float(s["pL"]),
            "skip": float(s["skip"]),
            "lamres": lamres,
            "cstep": -1,
            "initial_conf": conf_name,
            "steps_per_iter": with_production(rounds_setting(s), int(s["steps"])),
        },
        "runner": {"workers": workers, "wmdrun": ["0"] * workers,
                   **({"worker_dir": str(s["worker_dir"]).strip()} if str(s.get("worker_dir") or "").strip() else {})},
        "simulation": {
            "interfaces": [lam_a, lam_b],
            "steps": int(s["steps"]),
            "seed": int(s["seed"]),
            "load_dir": "load",
            "shooting_moves": ["sh", "sh"],
            "tis_set": {
                "maxlength": int(s["maxlength"]),
                "allowmaxlength": False,
                "zero_momentum": bool(s["zero_momentum"]),
                "n_jumps": int(s["n_jumps"]),
            },
        },
        "engine": engine,
        "orderparameter": op,
        "output": {
            "data_dir": "./",
            "screen": 10,
            "pattern": False,
            "delete_old": True,
            "keep_maxop_trajs": True,
            "storage": "packed",
            "chunk_size": chunk_bytes(s),   # bytes (designer: chunk_mib in MiB)
        },
    }
    t = spec.get("t") or {}
    cap = cap_setting(t["interface_cap"] if t.get("interface_cap") not in (None, "") else s.get("interface_cap"))
    if str(s.get("auto_lambda_b", "yes")).lower() not in ("no", "false", "0"):
        config["infinit"]["auto_lambda_b"] = True
    config["infinit"]["extra_rounds"] = int(s.get("extra_rounds", 5) or 0)
    config["infinit"]["converged_tol"] = float(s.get("converged_tol", 0.2) or 0)
    if cap == "auto":
        config["infinit"]["auto_cap"] = True   # infinit sets it after every round at lambda_90
    elif cap is not None:
        config["simulation"]["tis_set"]["interface_cap"] = cap
    st = _states(system)
    designer = {"production_steps": int(s["steps"]),
                "from": st[spec["from"]]["name"], "to": [st[x]["name"] for x in spec["targets"]],
                "order_parameter": spec["op"].get("label", ""), "transition": spec["t"].get("id", ""),
                "interface_margin": float(s["interface_margin"]), "md_skip": float(s["md_skip"]),
                "stop_when_converged": str(s.get("stop_when_converged", "yes")).lower() not in ("no", "false", "0"),
                "converge_every": float(s["converge_every"]), "converge_tol": float(s["converge_tol"]),
                "converge_checks": int(s["converge_checks"]), "converge_max_err": float(s["converge_max_err"])}
    if t.get("lambda_b") not in (None, "") and not spec.get("override"):
        designer["lambda_b_hand"] = float(t["lambda_b"])   # place_interfaces keeps it (lambda_A from the MD)
    mirror = mirror_of(system, spec)
    if mirror is not None:
        designer["mirror"] = mirror   # A -> A' (a symmetry copy): lambda_B from A's statistics (interfaces_for)
    if t.get("retis_anyway"):
        designer["retis_anyway"] = True   # chosen on the state / arrow: no too-fast check at the start
    # where place_interfaces finds the state MD (relative to the run directory) and what the interfaces came from
    probe = spec["t"].get("probe") or {}
    keys = [spec["probe_keys"][0]] + list(spec["probe_keys"][1])
    designer["md"] = {k: "../../md/" + slug(st[_state_of_key(spec, k)]["name"]) for k in keys}
    designer["interfaces_source"] = ("hand" if spec.get("override") else
                                     "probe" if all(probe.get(k) for k in keys) else "margin")
    if len(spec["targets"]) > 1 and spec["op"].get("end_state_columns"):
        # column of order.txt (after lambda) that names the end state of a frame: 1..N, 0 = none
        designer["end_state_column"] = int(spec["op"].get("end_state_column", 1))
        designer["end_state_columns"] = [int(c) for c in spec["op"]["end_state_columns"]]
        designer["end_state_rule"] = spec["op"].get("end_state_rule", "max")
    elif len(spec["targets"]) > 1 and isinstance(op_section.get("end_states"), list):
        # an own class with END_STATES (own_op.py): column 1 holds the code of the head, 1..N in head order
        designer["end_state_column"] = 1
        designer["end_state_codes"] = list(range(1, len(spec["targets"]) + 1))
        designer["end_state_labels"] = [str(x) for x in op_section["end_states"][:len(spec["targets"])]]
    config["designer"] = designer
    if system.get("toml_base"):
        # an uploaded infretis.toml is the source of every key InfRETISsimo does not manage itself:
        # its values win, except the run-specific keys, the engine section built from the form and
        # the settings shown in the form (they were read from the toml and may have been edited since)
        base = {k: v for k, v in system["toml_base"].items() if k not in TOML_MANAGED}
        merged = deep_merge(config, base)
        for sec, key in TOML_MANAGED_KEYS | set(TOML_SETTINGS.values()) | {CHUNK_TOML, ("output", "storage")}:
            src = _get(config, sec)
            if isinstance(src, dict) and key in src:
                dst = merged
                for part in sec.split("."):
                    dst = dst.setdefault(part, {})
                dst[key] = src[key]
            elif isinstance(src, dict):
                dst = _get(merged, sec)
                if isinstance(dst, dict):
                    dst.pop(key, None)
        merged["engine"] = deep_merge(merged.get("engine", {}), config["engine"])
        merged["orderparameter"] = config["orderparameter"]
        merged["designer"] = config["designer"]
        config = merged
    return config


# modules of InfRETISsimo that a custom order parameter may use (the edited settings of a detected one)
BUILTIN_OP_MODULES = ("op_oxdna.py", "op_designer.py")


def custom_op_files(op: Dict[str, Any]) -> Dict[str, Any]:
    """[orderparameter] section and files of a custom order parameter (kind "custom").

    ``op["section"]`` = class, module and the constructor arguments. The module is one of InfRETISsimo's own
    (BUILTIN_OP_MODULES: a detected order parameter with edited settings) or the user's Python file, whose
    text is ``op["source"]``.
    """
    from infretis.tools.designer.ops import MODULE_SOURCE

    sec = dict(op["section"])
    mod = sec.get("module") or ""
    if op.get("source"):
        if mod in BUILTIN_OP_MODULES:
            raise ValueError(f"an own order-parameter file must not be called {mod} (a module of InfRETISsimo)")
        return {"section": sec, "files": {mod: op["source"]}}
    if mod == "op_oxdna.py":
        return {"section": sec, "files": {mod: ops_oxdna.module_source()}}
    if mod == "op_designer.py":
        return {"section": sec, "files": {mod: MODULE_SOURCE}}
    raise ValueError(f"custom order parameter: module {mod or '(none)'} is neither InfRETISsimo's nor an uploaded file")


def op_family(op: Dict[str, Any]) -> str:
    """Which module family an order parameter belongs to: oxdna, generic (op_designer.py) or own:<file>.

    The safeguard (ForbiddenStates) lives in InfRETISsimo's modules and combines order parameters of one family
    only; an own file has none."""
    kind = op.get("kind")
    if kind == "oxdna":
        return "oxdna"
    if kind == "custom":
        mod = (op.get("section") or {}).get("module") or ""
        if op.get("source") or mod not in BUILTIN_OP_MODULES:
            return "own:" + mod
        return "oxdna" if mod == "op_oxdna.py" else "generic"
    return "generic"


def _op_files(system: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    """[orderparameter] section and module files of a run."""
    st = _states(system)
    op = spec["op"]
    if op.get("kind") == "oxdna":
        return ops_oxdna.op_files(op)
    if op.get("kind") == "custom":
        from infretis.tools.designer import own_op

        return own_op.complete(system, spec, custom_op_files(op))
    t = spec["t"]
    xa = parse_xyz(st[t["from"]]["xyz"])
    xbs = [parse_xyz(st[x]["xyz"]) for x in targets_of(t)]
    return op_files(op, xa, xbs[0], xbs[1:] or None)


def code_roots() -> List[str]:
    """Folders of the infretis and inftools packages InfRETISsimo runs with (the packed-store versions)."""
    roots = []
    import infretis

    roots.append(os.path.dirname(os.path.dirname(os.path.abspath(infretis.__file__))))
    try:
        import inftools

        # inftools is a namespace package (no __init__.py): the first folder on the path is the one imported
        first = inftools.__file__ or next(iter(inftools.__path__), None)
        if first:
            roots.append(os.path.dirname(os.path.abspath(first)) if inftools.__file__ is None else
                         os.path.dirname(os.path.dirname(os.path.abspath(first))))
    except ImportError:
        pass
    return roots


def packed_supported() -> bool:
    """Whether the infretis InfRETISsimo runs with has the packed path storage (few files per run)."""
    import importlib.util

    return importlib.util.find_spec("infretis.classes.packedstore") is not None


def code_line(mode: str = "") -> str:
    """Shell line of run.sh / md.sh: the jobs run the same infretis / inftools as InfRETISsimo (the packed-store
    versions, which keep a run in a few files) and InfRETISsimo's own helpers (place_interfaces, probe), whatever
    the environment line sets up."""
    live = code_roots()
    note = "frozen copy of the committed code (codepin.py): later edits of InfRETISsimo's checkout never reach this run"
    if str(mode or "").strip().lower() == "live":
        roots, note = live, "live checkout (setting run_code = live): edits there reach this run at its next start"
    elif os.environ.get("INFRETISSIMO_RUN_CODE", "").lower() == "live":
        roots, note = live, "live checkout (INFRETISSIMO_RUN_CODE=live): edits there reach this run at its next start"
    else:
        from . import codepin
        try:
            roots = codepin.frozen(live)
        except Exception as exc:    # noqa: BLE001 - no git, no space: run with the checkout, say so
            roots, note = live, f"live checkout, the frozen copy failed ({exc})"
    return (f"# the infretis / inftools of InfRETISsimo (packed path storage: few files per run); {note}\n"
            f"export PYTHONPATH={':'.join(roots)}${{PYTHONPATH:+:$PYTHONPATH}}")


def storage_for(config: Dict[str, Any]) -> Tuple[str, str]:
    """The most inode-efficient path storage this run can use, and why.

    packed: every path in a few shared files; LAMMPS dumps and xyz frames are
    copied into chunk files, other formats (trr, ASE traj, ...) are kept as
    whole segment files (opaque mode). Not possible: an infretis without the
    store, or extra per-segment files (keep_traj_fnames) next to dump / xyz
    frames.
    """
    if not packed_supported():
        return "dirs", "the infretis in use has no packed storage"
    keep = (config.get("engine") or {}).get("keep_traj_fnames") or []
    if keep and ENGINES.get(config["engine"].get("class"), {}).get("ext") in (".lammpstrj", ".xyz"):
        return "dirs", "keep_traj_fnames with text frames is not supported by the packed store"
    return "packed", "packed path storage (a few files per run)"


def _inline_kwargs(section: Dict[str, Any], files: Dict[str, str]) -> Dict[str, Any]:
    """Constructor arguments of an order parameter, with its spec file read in (so it can live inside another run)."""
    kwargs = {k: v for k, v in section.items() if k not in ("class", "module")}
    if isinstance(kwargs.get("spec"), str) and kwargs["spec"] in files:
        kwargs["spec"] = json.loads(files[kwargs["spec"]])
    return kwargs


def op_evaluator(system: Dict[str, Any], t: Dict[str, Any]):
    """f(state) -> first column of the order parameter of arrow t in a state's structure (guards off)."""
    spec = {"t": t, "op": t["op"], "from": t["from"], "targets": targets_of(t)}
    files = _op_files(system, spec)
    section = files["section"]
    if t["op"].get("kind") == "oxdna":
        sec = dict(section)

        def f(state):
            return float(ops_oxdna.evaluate(sec, ops_oxdna.structure(state, system["engine"]))[0])
        return f, section, files["files"]
    import importlib.util
    import tempfile

    kwargs = _inline_kwargs(section, files["files"])
    if "guard" in kwargs:
        kwargs["guard"] = False             # the structures are evaluated, not a dynamics: no guard
    tmp = tempfile.mkdtemp(prefix="designer_op_")
    try:
        for fname, content in files["files"].items():
            with open(os.path.join(tmp, fname), "w", encoding="utf-8") as fh:
                fh.write(content)
        mspec = importlib.util.spec_from_file_location(f"designer_op_{os.path.basename(tmp)}", os.path.join(tmp, section["module"]))
        mod = importlib.util.module_from_spec(mspec)
        mspec.loader.exec_module(mod)
        if not hasattr(mod, section["class"]):
            raise ValueError(f"{section['module']} has no class {section['class']}")
        op = getattr(mod, section["class"])(**kwargs)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    class _S:
        def __init__(self, xyz):
            self.pos, self.box, self.vel = xyz["pos"], xyz.get("box"), None
            self.quat = xyz.get("quat")

    oxdna = op_family(t["op"]) == "oxdna" or (
        system.get("engine", {}).get("class") == "lammps"
        and str(system.get("engine", {}).get("settings", {}).get("atom_style", "")).lower() == "oxdna")

    def f(state):
        if oxdna:       # positions + quaternions + box of the nucleotides
            return float(op.calculate(ops_oxdna._Sys(ops_oxdna.structure(state, system["engine"])))[0])
        return float(op.calculate(_S(parse_xyz(state["xyz"])))[0])
    return f, section, files["files"]


def evaluate_custom_op(system: Dict[str, Any], t: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, Any]:
    """A custom order parameter of arrow t, evaluated in the structures of its states: the candidate with
    lambda_a, lambda_b (smallest over the heads), lambda_bs, score and warnings, as the detector gives them."""
    st = _states(system)
    heads = targets_of(t)
    missing = [st[x]["name"] for x in [t["from"]] + heads if not st[x].get("xyz")]
    if missing:
        raise ValueError("no structure yet for " + ", ".join(missing))
    cand = {k: v for k, v in cand.items() if k in ("label", "section", "source")}
    sec = cand.get("section") or {}
    if not sec.get("class") or not sec.get("module"):
        raise ValueError("a custom order parameter needs a class and a module")
    cand["kind"] = "custom"
    cand["label"] = (cand.get("label") or "").strip() or f"custom: {sec['class']} ({sec['module']})"
    cand["end_state_columns"] = None
    cand["module"] = sec["module"]
    files = _op_files(system, {"t": t, "op": cand, "from": t["from"], "targets": heads})
    es = files.get("end_states")
    if len(heads) != 1 and not es:
        raise ValueError("a custom order parameter needs an arrow with one head, unless its class names the end "
                         "states: END_STATES = [labels] and calculate returning [lambda, end-state code] (own_op.py)")
    if es:
        cand["end_state_column"], cand["end_state_codes"] = 1, list(range(1, len(heads) + 1))
        cand["end_state_labels"], cand["start_labels"] = es["heads"], es["start"]
        cand["rejected_states"] = [f"{' / '.join(x['states'])} ({x['label']}, code {x['code']})" for x in es["forbidden"]]
    f, _section, _files = op_evaluator(system, {**t, "op": cand})
    va = f(st[t["from"]])
    vbs = [f(st[x]) for x in heads]
    cand["lambda_a"], cand["lambda_b"], cand["lambda_bs"] = va, min(vbs), vbs
    cand["score"] = cand["lambda_b"] - cand["lambda_a"]
    warn = []
    if not cand["score"] > 0:
        warn.append(f"λ in {st[heads[0]]['name']} ({cand['lambda_b']:.4g}) is not larger than in {st[t['from']]['name']} "
                    f"({va:.4g}): the order parameter must grow from the start state to the end state (flip its sign)")
    if op_family(cand).startswith("own:") and not es:
        warn.append("own module: the run gets no safeguard against the other states (ForbiddenStates lives in the "
                    "designer's modules; an own class with END_STATES gets one, see own_op.py)")
    if es:
        from infretis.tools.designer import own_op

        warn += own_op.structure_check(system, t, files)
        lam_b = float(t["lambda_b"]) if t.get("lambda_b") not in (None, "") else cand["lambda_b"]
        try:
            cand["crossover"] = own_op.crossover(system, t, files, lam_b)
            warn += cand["crossover"]["warnings"]
        except Exception as exc:  # pylint: disable=broad-except
            warn.append(f"crossover check on the state MDs failed: {exc}")
    cand["warnings"] = warn
    return cand


def custom_op_start(system: Dict[str, Any], t: Dict[str, Any]) -> Dict[str, Any]:
    """The chosen order parameter of arrow t as an editable custom one: class, module and its settings (spec
    files read in)."""
    if not t.get("op"):
        raise ValueError("the arrow has no order parameter yet: detect one first, or start from an own file")
    if t["op"].get("kind") == "custom":
        return {k: t["op"][k] for k in ("label", "section", "source") if k in t["op"]}
    files = _op_files(system, {"t": t, "op": t["op"], "from": t["from"], "targets": targets_of(t)})
    sec = files["section"]
    if sec.get("module") not in BUILTIN_OP_MODULES:
        raise ValueError(f"this order parameter ({sec.get('class')}) cannot be edited as a custom one")
    return {"label": "edited: " + str(t["op"].get("label", sec["class"])),
            "section": {"class": sec["class"], "module": sec["module"], **_inline_kwargs(sec, files["files"])}}


def forbidden_criteria(system: Dict[str, Any], spec: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """The safeguard of a run: for every other state of the scheme an order parameter that is on only there.

    A state C is recognised by the order parameter f of an arrow X -> C (one end state, X -> C of the same start
    state first): C = f >= f(X) + 0.9 (f(C) - f(X)) on the structures. It is used only when the run's own start
    and end states stay well below it (f < f(X) + 0.7 (f(C) - f(X))), so that their fluctuations stay off it. Returns (criteria for [orderparameter] forbidden, notes).
    """
    st = _states(system)
    own = [spec["from"]] + list(spec["targets"])
    kind = op_family(spec["op"])
    crit: List[Dict[str, Any]] = []
    notes: List[str] = []
    arrows = sorted((t for t in system["transitions"] if t.get("op") and t is not spec["t"] and len(targets_of(t)) == 1),
                    key=lambda t: t["from"] != spec["from"])
    for cid, c in st.items():
        if cid in own:
            continue
        why = []
        for t in arrows:
            if targets_of(t)[0] != cid or op_family(t["op"]) != kind or kind.startswith("own:"):
                continue
            label = f"{st[t['from']]['name']} -> {c['name']}"
            try:
                f, section, files = op_evaluator(system, t)
                va, vc = f(st[t["from"]]), f(c)
                if not vc > va:
                    why.append(f"{label}: its order parameter does not grow towards {c['name']}")
                    continue
                thr = va + 0.9 * (vc - va)
                # the run's own states have to stay clearly off (below 70 % of the way to C), not just below the threshold: a
                # state that differs from C in another part of the molecule would fluctuate across it
                fired = [st[x]["name"] for x in own if f(st[x]) >= va + 0.7 * (vc - va)]
            except Exception as exc:  # pylint: disable=broad-except
                why.append(f"{label}: {exc}")
                continue
            if fired:
                why.append(f"{label}: does not separate {c['name']} from {', '.join(fired)}")
                continue
            kwargs = _inline_kwargs(section, files)
            if kind == "oxdna":
                kwargs["guard"] = False
            crit.append({"state": c["name"], "class": section["class"], "kwargs": kwargs, "threshold": round(thr, 6),
                         "via": label + " (" + t["op"].get("label", "") + ")"})
            break
        else:
            notes.append(f"{c['name']}: not guarded" + (" (" + "; ".join(why) + ")" if why else
                                                       " (no arrow ends in it alone: draw one to guard it)"))
    return crit, notes


def excluded(t: Dict[str, Any]) -> str:
    """Reason an arrow is set to 'does not occur' (no run), or ''."""
    return str(t.get("exclude") or "")


def run_outcome(tdir: str) -> Optional[Dict[str, Any]]:
    """outcome.json of a run: the transition does not occur in RETIS (too fast, ...)."""
    try:
        with open(os.path.join(tdir, "outcome.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def run_converged(tdir: str) -> Optional[Dict[str, Any]]:
    """converged.json of a run: converge.py stopped it, the rate's block error did not move anymore."""
    try:
        with open(os.path.join(tdir, "converged.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def continue_converged(tdir: str) -> Optional[str]:
    """Restart of a converged run (to get the error further down): converged.json is kept as converged_<time>.json
    and autostop_off switches the stop off for this run."""
    import time as _time

    if not os.path.isfile(os.path.join(tdir, "converged.json")):
        return None
    kept = os.path.join(tdir, f"converged_{_time.strftime('%Y%m%d-%H%M%S')}.json")
    os.replace(os.path.join(tdir, "converged.json"), kept)
    with open(os.path.join(tdir, "autostop_off"), "w", encoding="utf-8") as fh:
        fh.write(f"restarted after it converged ({os.path.basename(kept)}): it runs without the automatic stop\n")
    return kept


FAIL_REASONS = [
    (re.compile(r"Too many workers defined", re.I),
     "infinit continued with only lambda_A and lambda_B after a round in which no path got past lambda_A, so there "
     "were fewer ensembles than workers (fixed in inftools_packed: it keeps the interfaces of that round). "
     "Its infretis.toml has only the two interfaces now: Generate runs and check this run to write it anew"),
    (re.compile(r"cannot convert float NaN|estimate_interface_positions|update_toml_interfaces", re.I),
     "infinit could not place interfaces (P_cross has not decayed yet)"),
    (re.compile(r"Disk quota exceeded|No space left on device", re.I),
     "the disk was full (quota): the job could not write its files"),
    (re.compile(r"active paths whose files are missing|lacks its files", re.I),
     "the saved state (restart.toml) and load/ do not match: active paths of the state have no files in load/"),
    (re.compile(r"Unphysical|guard|temperature|kinetic", re.I), "unstable dynamics (unphysical frames / temperature explosion)"),
    (re.compile(r"too many consecutive failures|LAMMPS \(library\) failed|Lost atoms|ERROR", re.I), "the MD engine failed"),
    (re.compile(r"Something fishy|interfaces are not sorted|interfaces not increasing", re.I), "infinit could not start (interfaces / initial paths)"),
    (re.compile(r"OUT_OF_ME|oom", re.I), "out of memory"),
    (re.compile(r"TIMEOUT|DUE TO TIME LIMIT", re.I), "time limit"),
]


def fail_reason(note: str, state: str = "") -> str:
    for rx, text in FAIL_REASONS:
        if rx.search(note or "") or rx.search(state or ""):
            return text
    return ""


FINAL_EXCEPTION = re.compile(r"^(?:[A-Za-z_][\w]*\.)*[A-Za-z_]\w*(?:Error|Exception|Exit)(?::|$)")
FAILED_STATES = ("FAILED", "TIMEOUT", "OUT_OF_ME", "NODE_FAIL", "BOOT_FAIL", "DEADLINE")


def failure(folder: str, info: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The newest SLURM job of a folder when it failed: {job, state, note, reason, inspected}; else None.

    A cancelled job is not a failure (someone stopped it on purpose): the run is
    open again and the Run button takes it. A failure from before the folder was written anew (its run.sh / md.sh
    is newer than the job's log: Generate, Regenerate, applied settings) counts as inspected: it belongs to the old
    setup ("rewritten": True), so the Run button takes the run again with the new one.
    """
    info = info if info is not None else slurm_info(folder)
    if not info or not (info.get("state") or "").startswith(FAILED_STATES):
        return None
    try:
        with open(os.path.join(folder, "inspected.txt"), encoding="utf-8") as fh:
            seen = fh.read().split()
    except OSError:
        seen = []
    rewritten = rewritten_since(folder, info.get("log", ""))
    return {"job": info["job"], "state": info["state"], "note": info.get("note", ""), "log": info.get("log", ""),
            "reason": fail_reason(info.get("note", ""), info.get("state", "")),
            "inspected": str(info["job"]) in seen or rewritten, "rewritten": rewritten}


def rewritten_since(folder: str, log: str) -> bool:
    """True when the job script of ``folder`` (run.sh or md.sh) was written after the job log ``log``: the folder was
    written anew since that job ran. Submitting touches the script only before sbatch, so never after its own log."""
    if not log:
        return False
    try:
        t_log = os.path.getmtime(os.path.join(folder, log))
    except OSError:
        return False
    for script in ("run.sh", "md.sh"):
        p = os.path.join(folder, script)
        if os.path.isfile(p) and os.path.getmtime(p) > t_log + 1:
            return True
    return False


def with_production(rounds: List[int], steps: int) -> List[int]:
    """The infinit rounds with the production run as the last, longest round.

    infinit runs exactly the rounds of steps_per_iter (``simulation.steps`` is
    overwritten with the size of each round), so the production length has to
    be a round of its own, as in the hand-made runs: [40, ..., 4000, 150000].
    """
    rounds = [int(x) for x in rounds]
    if steps and steps > 0 and (not rounds or steps > max(rounds)):
        rounds.append(int(steps))
    return rounds


def production_steps_of(tdir: str, cfg: Dict[str, Any]) -> int:
    """Production length of a run: [designer] production_steps, else (runs generated before it was written) the
    project's settings in ../../system.json."""
    prod = int((cfg.get("designer") or {}).get("production_steps") or 0)
    if prod:
        return prod
    if linked_run(tdir):   # a linked run's steps_per_iter is complete as it is (its own production round)
        return 0
    try:
        from infretis.tools.designer.converge import project_dir

        with open(os.path.join(project_dir(tdir), "system.json"), encoding="utf-8") as fh:
            return int({**DEFAULTS, **(json.load(fh).get("settings") or {})}["steps"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def run_progress(tdir: str) -> Dict[str, Any]:
    """Where a run directory stands: infinit round (cstep) of its rounds, finished, failed before its first round."""
    info: Dict[str, Any] = {"started": os.path.isdir(os.path.join(tdir, "load"))}
    try:
        import tomli

        with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
            cfg = tomli.load(fh)
    except (OSError, ValueError):
        return info
    rounds = [int(x) for x in cfg.get("infinit", {}).get("steps_per_iter", [])]
    cstep = int(cfg.get("infinit", {}).get("cstep", -1))
    prod = production_steps_of(tdir, cfg)
    planned = with_production(rounds, prod)
    info.update(cstep=cstep, rounds=rounds, planned=planned, production_steps=prod,
                rounds_done=max(cstep, 0), rounds_total=len(planned),
                failed_start=info["started"] and cstep < 0,       # the zero paths never completed
                finished=info["started"] and cstep >= len(planned))
    return info


def md_dir(workdir: str, state: Dict[str, Any]) -> str:
    """The MD folder of a state: <workdir>/md/<state>/."""
    return os.path.join(workdir, "md", slug(state["name"]))


def count_frames(path: str) -> Optional[int]:
    """Frames of a trajectory file (lammps dump or xyz); None when the format is unknown."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".lammpstrj", ".dump"):
            with open(path, encoding="utf-8", errors="replace") as fh:
                return sum(1 for ln in fh if ln.startswith("ITEM: TIMESTEP"))
        if ext == ".xyz":
            with open(path, encoding="utf-8", errors="replace") as fh:
                first = fh.readline()
                n = int(first.split()[0])
                lines = 1 + sum(1 for _ in fh)
            return lines // (n + 2)
        if ext == ".g96":
            with open(path, encoding="utf-8", errors="replace") as fh:
                return sum(1 for ln in fh if ln.startswith("POSITION"))
    except (OSError, ValueError, IndexError):
        return None
    return None


MD_COUNTS = "md_frame_counts.json"


def _cached_count(mdir: str, fname: str, cache: Dict[str, Any]) -> Optional[int]:
    """Frames of a trajectory put into an MD folder, counted once per file version (size, mtime): a production MD
    of several 10 GB files would otherwise be read again on every status call."""
    path = os.path.join(mdir, fname)
    try:
        st = os.stat(path)
    except OSError:
        return None
    old = cache.get(fname)
    if old and old.get("size") == st.st_size and old.get("mtime") == st.st_mtime:
        return old.get("n")
    n = count_frames(path)
    cache[fname] = {"size": st.st_size, "mtime": st.st_mtime, "n": n}
    cache["_changed"] = True
    return n


_MDF_SUMMARY: Dict[str, Any] = {}   # md_frames.json -> (size, mtime_ns, summary)
MDF_SUMMARY = ".md_frames_summary.json"   # next to it: a new process (a worker of the server) need not parse it either


def _md_frames_summary(fjson: str) -> Optional[Dict[str, Any]]:
    """{"source", "files", "n"} of an md_frames.json (whose frame, λ, temperature and energy lists make it MBs: one
    page refresh parsed all of them for these three values), cached by size and modification time."""
    try:
        st = os.stat(fjson)
    except OSError:
        return None
    key = (st.st_size, st.st_mtime_ns)
    hit = _MDF_SUMMARY.get(fjson)
    if hit and hit[0] == key:
        return dict(hit[1])
    side = os.path.join(os.path.dirname(fjson), MDF_SUMMARY)
    summ = None
    try:
        with open(side, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("key") == list(key):
            summ = d["summary"]
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    if summ is None:
        try:
            with open(fjson, encoding="utf-8") as fh:
                info = json.load(fh)
        except (OSError, ValueError):
            return None
        summ = {"source": info.get("source", "designer"), "files": info.get("files", []), "n": info.get("n")}
        try:
            tmp = f"{side}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"key": list(key), "summary": summ}, fh)
            os.replace(tmp, side)
        except OSError:
            pass
    _MDF_SUMMARY[fjson] = (key, summ)
    return dict(summ)


def md_frames(mdir: str, engine_class: str, with_frames: bool = True) -> Optional[Dict[str, Any]]:
    """The MD frames of a state folder: md_frames.json (designer MD) or trajectory files put there by hand.

    Returns {"source", "files", "n", "frames": [[file, idx], ...]} (frames may be None for a format whose
    frames cannot be counted, e.g. a GROMACS trr) or None when there is no MD. ``with_frames=False`` leaves
    out the frame list of hand-placed files (millions of entries for a long MD; the status needs only n).
    """
    if not os.path.isdir(mdir):
        return None
    fjson = os.path.join(mdir, "md_frames.json")
    if os.path.isfile(fjson):
        if not with_frames:   # the status: n, source, files of a file of up to 50 MB, read once per change
            summ = _md_frames_summary(fjson)
            if summ is not None:
                return summ
        with open(fjson, encoding="utf-8") as fh:
            info = json.load(fh)
        info["source"] = info.get("source", "designer")
        return info
    exts = TRAJ_EXT.get(engine_class, (".xyz",))
    files = sorted(f for f in os.listdir(mdir)
                   if f.lower().endswith(exts) and not f.startswith(("conf", "initial", "probe_", "md_")))
    if not files:
        return None
    cache: Dict[str, Any] = {}
    try:
        with open(os.path.join(mdir, MD_COUNTS), encoding="utf-8") as fh:
            cache = json.load(fh)
    except (OSError, ValueError):
        pass
    counts: List[Optional[int]] = [_cached_count(mdir, f, cache) for f in files]
    if cache.pop("_changed", False):
        try:
            with open(os.path.join(mdir, MD_COUNTS + ".tmp"), "w", encoding="utf-8") as fh:
                json.dump(cache, fh)
            os.replace(os.path.join(mdir, MD_COUNTS + ".tmp"), os.path.join(mdir, MD_COUNTS))
        except OSError:
            pass
    if any(n is None for n in counts):
        return {"source": "external", "files": files, "n": None, "frames": None}
    total = sum(int(n) for n in counts)
    frames = [[f, k] for f, n in zip(files, counts) for k in range(int(n))] if with_frames else None
    return {"source": "external", "files": files, "n": total, "frames": frames}


def states_in_runs(system: Dict[str, Any]) -> List[str]:
    """Ids of the states a run starts in or ends in (the ones that need an MD)."""
    seen: List[str] = []
    for spec in directions(system):
        if excluded(spec["t"]):
            continue
        for sid in [spec["from"]] + list(spec["targets"]):
            if sid not in seen:
                seen.append(sid)
    return seen


def engine_subcycles(system: Dict[str, Any]) -> int:
    """The subcycles of the engine (MD steps per phase point of the RETIS runs)."""
    e = system.get("engine") or {}
    v = (e.get("settings") or {}).get("subcycles")
    if v in (None, ""):
        f = next((x for x in ENGINES.get(e.get("class"), {}).get("fields", []) if x["key"] == "subcycles"), None)
        v = f.get("default") if f else 1
    return int(v)


def _as_int(value: Any, what: str) -> int:
    try:
        f = float(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{what} must be an integer, not {value!r}") from exc
    if f != int(f):
        raise ValueError(f"{what} must be an integer, not {value!r}")
    return int(f)


def md_output(system: Dict[str, Any]) -> Tuple[int, int, int]:
    """(subcycles, frames, MD steps) of the state MD. The MD subcycles are at least the engine's: the RETIS runs
    need the finer time resolution, the MD only the statistics of lambda."""
    s = {**DEFAULTS, **system.get("settings", {})}
    esub = engine_subcycles(system)
    sub = s.get("probe_subcycles")
    sub = esub if sub in (None, "") or system.get("engine", {}).get("class") == "gromacs" else _as_int(sub, "MD subcycles")
    if sub < esub:
        raise ValueError(f"MD subcycles ({sub}) must be at least the engine's subcycles ({esub}): the RETIS runs need "
                         "the finer resolution, not the MD")
    steps = s.get("md_steps")
    steps = int(s.get("md_nsteps") or 2000) * sub if steps in (None, "") else _as_int(steps, "MD steps")
    frames = steps // sub
    if frames < 10:
        raise ValueError(f"the state MD is too short: {steps} MD steps / {sub} subcycles = {frames} frames (at least 10)")
    return sub, frames, steps


def run_op_section(system: Dict[str, Any], spec: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """The order parameter of a run (sign of its direction included, no safeguard) and its module files."""
    files = _op_files(system, spec)
    op = dict(files["section"])
    if "sign" in op or spec["sign"] != 1:     # an own class need not know a sign
        op["sign"] = float(op.get("sign", 1)) * spec["sign"]
        if isinstance(files["section"].get("sign"), int) and abs(op["sign"]) == 1:
            op["sign"] = int(op["sign"])
    return op, files["files"]


def md_orderparameter(system: Dict[str, Any], state_id: str, first: Dict[str, Any], mdir: str) -> Dict[str, Any]:
    """[orderparameter] of a state MD: one lambda per arrow attached to the state (md_lambdas.RunOrderParameters).

    The modules of every run go to ops/<run>/ in the MD folder; ``first`` is lambda of the MD itself.
    """
    from infretis.tools.designer import md_lambdas as ML

    specs = [x for x in directions(system) if x.get("op") and state_id in [x["from"]] + list(x["targets"])]
    specs.sort(key=lambda x: x["name"] != first["name"])
    runs = []
    for sp in specs:
        sec, files = run_op_section(system, sp)
        odir = os.path.join(mdir, "ops", sp["name"])
        os.makedirs(odir, exist_ok=True)
        for fname, content in files.items():
            with open(os.path.join(odir, fname), "w", encoding="utf-8") as fh:
                fh.write(content)
        text = files.get(sec.get("module", ""), "")
        if sec.get("module"):
            sec["module"] = os.path.join("ops", sp["name"], sec["module"])
        runs.append({"name": sp["name"], "signature": ML.op_signature(sec, text), "orderparameter": sec})
    with open(os.path.join(mdir, "md_ops.py"), "w", encoding="utf-8") as fh:
        fh.write("# order parameter of the state MD: lambda of every run attached to the state (designer)\n"
                 "from infretis.tools.designer.md_lambdas import RunOrderParameters  # noqa: F401\n")
    return {"class": "RunOrderParameters", "module": "md_ops.py", "runs": runs}


# fixes that hold the temperature of a LAMMPS run (fix langevin, nvt, nve/dotc/langevin, temp/csvr, ...)
THERMOSTAT_FIXES = ("langevin", "nvt", "npt", "nph", "temp/berendsen", "temp/rescale", "temp/csvr", "temp/csld", "gld", "gle",
                    "rigid/nvt", "rigid/npt", "tgnvt", "tgnpt", "nvk")
MD_THERMOSTAT_ID = "infretissimo_nvt"


def _fixes(text: str) -> List[List[str]]:
    return [w for w in (ln.split("#", 1)[0].split() for ln in text.splitlines()) if len(w) >= 4 and w[0] == "fix"]


def has_thermostat(text: str) -> bool:
    """Whether a LAMMPS input holds the temperature (a fix of THERMOSTAT_FIXES)."""
    return any(any(k in w[3] for k in THERMOSTAT_FIXES) for w in _fixes(text))


def nvt_input(text: str) -> Tuple[str, bool]:
    """A LAMMPS input for the MD of a state: the state MD is always NVT. An input that holds the temperature already
    is returned as it is; otherwise (an NVE input, as the RETIS paths of the run use it) a Langevin thermostat at the
    engine temperature is added before the first ``run``: on the group of the integrator fix (nve, nve/asphere, ...;
    all without one), damping 100 time steps, seeded from the engine's seed. Returns (text, added)."""
    if has_thermostat(text):
        return text, False
    group = next((w[2] for w in _fixes(text) if "nve" in w[3]), "all")
    lines = text.splitlines(keepends=True)
    at = next((i for i, ln in enumerate(lines) if ln.split("#", 1)[0].split()[:1] == ["run"]), len(lines))
    add = ("# added by InfRETISsimo: the MD of a state is NVT (the input of the RETIS paths has no thermostat)\n"
           f"variable {MD_THERMOSTAT_ID}_seed equal ${{seed}}%900000000+1\n"
           f"fix {MD_THERMOSTAT_ID} {group} langevin ${{temperature}} ${{temperature}} $(100.0*dt) ${{{MD_THERMOSTAT_ID}_seed}}\n")
    if at and lines[at - 1] and not lines[at - 1].endswith("\n"):
        lines[at - 1] += "\n"
    lines.insert(at, add)
    return "".join(lines), True


def md_ensemble(system: Dict[str, Any]) -> str:
    """The ensemble of the state MDs (setting md_ensemble): nvt (default) or nve (special cases such as
    nonadiabatic dynamics: the engine input as it is); npt is not there yet."""
    ens = str({**DEFAULTS, **(system.get("settings") or {})}.get("md_ensemble") or "nvt").strip().lower()
    if ens not in ("nvt", "nve"):
        raise ValueError(f"md_ensemble = {ens}: nvt (default) or nve so far; npt is not there yet (Settings)")
    return ens


def write_md_input_nvt(system: Dict[str, Any], input_dir: str) -> bool:
    """The LAMMPS input of a state MD (input/<input file>) in the ensemble of the setting md_ensemble (nvt:
    nvt_input; nve: as it is); other engines are left as they are. Returns whether a thermostat was added."""
    if md_ensemble(system) != "nvt" or system["engine"].get("class") != "lammps":
        return False
    files = [os.path.join(input_dir, f) for f in sorted(os.listdir(input_dir))] if os.path.isdir(input_dir) else []
    added = False
    for f in files:
        if not (f.endswith((".input", ".in")) or os.path.basename(f).startswith("in.")):
            continue
        with open(f, encoding="utf-8") as fh:
            text = fh.read()
        new, did = nvt_input(text)
        if did:
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(new)
            added = True
    return added


def write_md_dir(system: Dict[str, Any], state_id: str, mdir: str) -> str:
    """Write the MD folder of a state (a run-like folder with md.sh); return the SLURM script path.

    Trajectory files already in the folder are kept; a folder whose MD is
    done (md_frames.json) is left alone.
    """
    st = _states(system)
    state = st[state_id]
    s = {**DEFAULTS, **system.get("settings", {})}
    script = os.path.join(mdir, "md.sh")
    if os.path.isfile(os.path.join(mdir, "md_frames.json")):
        return script
    spec = next((x for x in directions(system) if x.get("op") and state_id in [x["from"]] + list(x["targets"])), None)
    if spec is None:
        raise ValueError(f"state {state['name']} is in no run with an order parameter")
    os.makedirs(mdir, exist_ok=True)
    files = _op_files(system, spec)
    for fname, content in files["files"].items():
        with open(os.path.join(mdir, fname), "w", encoding="utf-8") as fh:
            fh.write(content)
    write_engine_files(system["engine"], os.path.join(mdir, "input"), state)
    write_md_input_nvt(system, os.path.join(mdir, "input"))   # the state MD is always NVT
    conf = write_native_conf(system["engine"], state, mdir, basename="conf")
    md_spec = dict(spec)
    md_spec["t"] = {**spec["t"], "probe": {}}
    md_spec["override"] = None
    config = build_config(system, md_spec, files["section"], os.path.basename(conf), parse_xyz(state["xyz"]))
    config.pop("designer", None)
    # lambda of every arrow attached to the state on every frame, while the MD runs (md_lambdas): the MD's
    # order parameter evaluates all of them, the first one (this spec) is lambda of the MD itself
    config["orderparameter"] = md_orderparameter(system, state_id, spec, mdir)
    sub, frames, _ = md_output(system)
    if system["engine"]["class"] != "gromacs":
        config["engine"]["subcycles"] = sub
    with open(os.path.join(mdir, "infretis.toml"), "wb") as fh:
        tomli_w.dump(config, fh)
    partition = f"#SBATCH --partition={s['slurm_partition']}\n" if s.get("slurm_partition") else ""
    res = slurm_resources(s, s.get("workers") or DEFAULTS["workers"])
    res.pop("cpus")
    refline = write_md_reference(system, mdir, config, conf)
    with open(script, "w", encoding="utf-8") as fh:
        fh.write(MD_TEMPLATE.format(refcell=refline, job=slug(state["name"]), partition=partition, time=s.get("md_time") or s["slurm_time"],
                                    mem=slurm_mem(s["slurm_mem"]), env=s.get("env_line", ""), code=code_line(s.get("run_code", "")), mddir=os.path.abspath(mdir),
                                    conf=os.path.basename(conf), nsteps=frames, seed=int(s["seed"]), **res))
    os.chmod(script, 0o755)
    return script


def write_md_reference(system: Dict[str, Any], mdir: str, config: Dict[str, Any], conf: str) -> str:
    """The reference NPT of a state MD (setting reference_structure, refcell.py): its folder and the md.sh line
    that runs it before the MD; "" without a reference structure."""
    s = {**DEFAULTS, **system.get("settings", {})}
    if not str(s.get("reference_structure") or "").strip():
        return ""
    if system["engine"].get("class") != "lammps":
        raise ValueError("reference structure: only with the LAMMPS engine so far (Settings)")
    from infretis.tools.designer import refcell

    inp = os.path.join(mdir, "input")
    names = [f for f in sorted(os.listdir(inp)) if f.endswith((".input", ".in")) or f.startswith("in.")]
    if not names:
        raise ValueError("reference structure: no LAMMPS input in " + inp)
    with open(os.path.join(inp, "lammps.input" if "lammps.input" in names else names[0]), encoding="utf-8") as fh:
        text = fh.read()
    eng = config["engine"]
    refcell.write_reference_dir(mdir, s, text, float(eng["temperature"]), float(eng["timestep"]), int(s["seed"]))
    return f"python -m infretis.tools.designer.refcell . {os.path.basename(conf)}\n"


def md_status(system: Dict[str, Any], workdir: str) -> Dict[str, Any]:
    """Per state (slug): the MD folder, its frames and the SLURM job, if any."""
    normalize(system)
    st = _states(system)
    out: Dict[str, Any] = {}
    for sid in states_in_runs(system):
        state = st[sid]
        mdir = md_dir(workdir, state)
        info: Dict[str, Any] = {"state": state["name"], "id": sid, "dir": mdir, "exists": os.path.isdir(mdir),
                                "generated": os.path.isfile(os.path.join(mdir, "md.sh")), "done": False, "frames": 0,
                                "source": ""}
        fr = md_frames(mdir, system["engine"]["class"], with_frames=False)
        if fr:
            info.update(done=True, frames=fr.get("n"), source=fr["source"], files=fr.get("files", []))
            try:   # time step / temperature of the MD (pages.md_stability; cached, from md_frames.json only)
                from infretis.tools.designer.pages import md_stability

                info["stability"] = md_stability(system, mdir)
            except Exception:  # pylint: disable=broad-except
                info["stability"] = None
        if info["exists"]:
            sl = slurm_info(mdir)
            if sl:
                info["slurm"] = sl
                info["active"] = (sl.get("state") or "").split(" ")[0] in ACTIVE_STATES
                fail = failure(mdir, sl)
                if fail and not info["done"]:
                    info["failure"] = fail
            if not info["done"]:
                try:
                    prog = md_progress(mdir)
                except (OSError, ValueError):
                    prog = None
                if prog:
                    info["progress"] = prog
        out[slug(state["name"])] = info
    return out


def _frame_bytes(path: str) -> int:
    """Bytes of the first frame of a LAMMPS dump (all frames of InfRETISsimo's MD have the same size, near enough)."""
    with open(path, "rb") as fh:
        head = fh.read(4 << 20)
    k = head.find(b"ITEM: TIMESTEP", 1)
    return k if k > 0 else 0


def md_progress(mdir: str) -> Optional[Dict[str, Any]]:
    """Frames of a running (or stopped) state MD so far: the salvaged parts and the trajectory being written.

    Only sizes are read (no frame is parsed): {done, total, frac, rate (frames/h of the current job), eta (s)}.
    """
    sh = os.path.join(mdir, "md.sh")
    if not os.path.isfile(sh):
        return None
    with open(sh, encoding="utf-8") as fh:
        m = re.search(r"designer\.probe\s+\S+\s+\S+\s+(\d+)", fh.read())
    if not m:
        return None
    total = int(m.group(1))
    done = 0
    parts = os.path.join(mdir, "md_parts.json")
    if os.path.isfile(parts):
        with open(parts, encoding="utf-8") as fh:
            done = sum(int(p.get("n", 0)) for p in json.load(fh).get("parts", []))
    rate = None
    new = 0
    for traj in sorted(glob.glob(os.path.join(mdir, "probe_tmp", "*_traj[FB].lammpstrj"))):
        size = os.path.getsize(traj)
        fb = _frame_bytes(traj) if size else 0
        if fb:
            new += size // fb
    if new:
        done += max(new - (1 if done else 0), 0)  # a continued trajectory repeats the last kept frame first
        confs = glob.glob(os.path.join(mdir, "probe_tmp", "*_conf.lammpstrj"))
        if confs:
            started = min(os.path.getmtime(c) for c in confs)
            secs = max(time.time() - started, 1.0)
            rate = new / secs * 3600
    if not done:
        return {"done": 0, "total": total, "frac": 0.0}
    out: Dict[str, Any] = {"done": int(done), "total": total, "frac": min(done / total, 1.0) if total else None}
    if rate:
        out["rate"] = round(rate)
        out["eta"] = max(total - done, 0) / rate * 3600
    return out


def write_transition(system: Dict[str, Any], spec: Dict[str, Any], tdir: str) -> Dict[str, Any]:
    """Write one run directory (toml, order parameter, engine input, run.sh)."""
    st = _states(system)
    s = {**DEFAULTS, **system.get("settings", {})}
    name = os.path.basename(tdir.rstrip(os.sep))
    if not spec.get("op"):
        raise ValueError(f"run {name} has no order parameter")
    os.makedirs(tdir, exist_ok=True)
    files = _op_files(system, spec)
    for fname, content in files["files"].items():
        with open(os.path.join(tdir, fname), "w", encoding="utf-8") as fh:
            fh.write(content)
    from_state = st[spec["from"]]
    write_engine_files(system["engine"], os.path.join(tdir, "input"), from_state)
    from_xyz = parse_xyz(from_state["xyz"])
    conf = write_native_conf(system["engine"], from_state, tdir)
    config = build_config(system, spec, files["section"], os.path.basename(conf), from_xyz)
    storage, why = storage_for(config)
    config["output"]["storage"] = storage
    config["designer"]["storage"] = why
    if str(s.get("forbid_other_states", "yes")) == "yes" and op_family(spec["op"]).startswith("own:") and files.get("end_states"):
        # an own class that names end states: the other states of the scheme by their end-state code (own_op.py)
        from infretis.tools.designer import own_op

        config["orderparameter"], guard_files, lines = own_op.guarded(config["orderparameter"], files)
        for fname, content in guard_files.items():
            with open(os.path.join(tdir, fname), "w", encoding="utf-8") as fh:
                fh.write(content)
        config["designer"]["safeguard"] = lines
    elif str(s.get("forbid_other_states", "yes")) == "yes" and op_family(spec["op"]).startswith("own:"):
        config["designer"]["safeguard_notes"] = ["none: the run uses an own order-parameter module "
                                                 f"({files['section'].get('module')}), which has no ForbiddenStates"]
    elif str(s.get("forbid_other_states", "yes")) == "yes":
        crit, notes = forbidden_criteria(system, spec)
        if crit:
            op = config["orderparameter"]
            config["orderparameter"] = {
                "class": "ForbiddenStates", "module": op["module"],
                "main": {"class": op["class"], "kwargs": {k: v for k, v in op.items() if k not in ("class", "module")}},
                "forbidden": [{k: v for k, v in c.items() if k != "via"} for c in crit]}
        config["designer"]["safeguard"] = [f"{c['state']}: {c['via']} >= {c['threshold']:.4g}" for c in crit]
        if notes:
            config["designer"]["safeguard_notes"] = notes
    # the CVs of the CV library: extra columns of the order data (λ and the interfaces stay)
    from infretis.tools.designer import cvs as cvlib

    config["orderparameter"], cv_files = cvlib.wrap(config["orderparameter"], system)
    if cvlib.run_cvs(config):
        config["designer"]["cv_layouts"] = [{"id": 0, "names": [c["name"] for c in cvlib.run_cvs(config)], "since_pn": 0}]
    for fname, content in cv_files.items():
        with open(os.path.join(tdir, fname), "w", encoding="utf-8") as fh:
            fh.write(content)
    if str(s.get("keep_frames", "no")) == "yes":
        config["output"]["delete_old"] = False
    with open(os.path.join(tdir, "infretis.toml"), "wb") as fh:
        tomli_w.dump(config, fh)
    partition = f"#SBATCH --partition={s['slurm_partition']}\n" if s.get("slurm_partition") else ""
    with open(os.path.join(tdir, "run.sh"), "w", encoding="utf-8") as fh:
        fh.write(SLURM_TEMPLATE.format(job=name, partition=partition, time=s["slurm_time"], mem=slurm_mem(s["slurm_mem"]),
                                       env=s.get("env_line", ""), code=code_line(s.get("run_code", "")), rundir=os.path.abspath(tdir),
                                       **slurm_resources(s, config["runner"]["workers"])))
    os.chmod(os.path.join(tdir, "run.sh"), 0o755)
    return config


def slurm_mem(value: Any) -> str:
    """The --mem of a job script: a number without a unit is GB (SLURM would take it as MB: '64' killed jobs at 64 MB);
    K/M/G/T (optionally with B) as given."""
    v = str(value or "").strip().upper().replace(" ", "")
    if re.fullmatch(r"\d+(\.\d+)?", v):
        return f"{v}G"
    m = re.fullmatch(r"(\d+)([KMGT])B?", v)
    if m:
        return m.group(1) + m.group(2)
    raise ValueError(f"SLURM memory {value!r}: give a number with a unit, e.g. 32G or 4000M")


def slurm_resources(s: Dict[str, Any], workers: int) -> Dict[str, Any]:
    """The resource lines of run.sh / md.sh from the settings: cores of a run (slurm_cpus, empty: one per worker),
    threads per worker, GPUs and the uploaded extra options file (its #SBATCH lines go into the header after the
    designer's own, which makes them win; its other lines run before the simulation)."""
    workers = max(1, int(workers or 1))
    def num(key):
        try:
            return max(0, int(str(s.get(key) or "").strip() or 0))
        except ValueError:
            return 0
    omp, cpus = num("omp_threads"), num("slurm_cpus")
    if not cpus:
        cpus = workers * (omp or 1)
    cpus = max(cpus, workers)
    threads = omp or max(1, cpus // workers)
    gpus = num("slurm_gpus")
    head, setup = [], []
    if gpus > 0:
        head.append(f"#SBATCH --gres=gpu:{gpus}")
    for line in str(s.get("slurm_extra") or "").replace("\r\n", "\n").split("\n"):
        if line.startswith("#!"):
            continue
        (head if re.match(r"\s*#SBATCH\b", line) else setup).append(line.rstrip())
    while setup and not setup[0].strip():
        setup.pop(0)
    while setup and not setup[-1].strip():
        setup.pop()
    return {"cpus": cpus, "threads": threads,
            "extra_header": "".join(x.strip() + "\n" for x in head),
            "extra_setup": ("# extra options file (Settings: advanced SLURM options)\n" + "\n".join(setup) + "\n") if setup else ""}


def generate(system: Dict[str, Any], workdir: str) -> List[str]:
    """Write everything; return the run directories created."""
    normalize(system)
    st = _states(system)
    os.makedirs(workdir, exist_ok=True)
    with open(os.path.join(workdir, "system.json"), "w", encoding="utf-8") as fh:
        json.dump(system, fh, indent=1)
    for state in system["states"]:
        sdir = os.path.join(workdir, "states", slug(state["name"]))
        os.makedirs(sdir, exist_ok=True)
        with open(os.path.join(sdir, "structure.xyz"), "w", encoding="utf-8") as fh:
            fh.write(state["xyz"])
        native = state.get("native") or {}
        if native.get("content"):
            with open(os.path.join(sdir, os.path.basename(native.get("name") or "native")), "w", encoding="utf-8") as fh:
                fh.write(native["content"])
    made = []
    for sid in states_in_runs(system):
        if any(x.get("op") and sid in [x["from"]] + list(x["targets"]) for x in directions(system)):
            mdir = md_dir(workdir, st[sid])
            # a designer MD (md_frames.json) or trajectories put there by hand (e.g. the MD of a taken-over run)
            done = os.path.isfile(os.path.join(mdir, "md_frames.json")) or bool(
                md_frames(mdir, system["engine"]["class"], with_frames=False))
            if done:   # never rewrite a finished MD folder (its frames, skip and the lambda caches stay valid)
                made.append(mdir + " (MD done, kept)")
                continue
            if os.path.isdir(mdir) and job_active(mdir):
                made.append(mdir + " (MD job queued or running, kept)")
                continue
            write_md_dir(system, sid, mdir)
            made.append(mdir)
    readme = ["# Rate system: " + system.get("name", ""), "", "| run | transition | order parameter | lambda_A | lambda_B |",
              "|---|---|---|---|---|"]
    st_names = {x["id"]: x["name"] for x in system["states"]}
    linked_any = False
    for spec in directions(system):
        tdir = os.path.join(workdir, "transitions", spec["name"])
        if excluded(spec["t"]):
            made.append(tdir + f" (does not occur: {excluded(spec['t'])}; no run)")
            continue
        if linked_run(tdir):
            made.append(tdir + f" (linked run {linked_run(tdir)}: not touched)")
            try:   # its own interfaces, from its own toml
                import tomli

                with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
                    intf = tomli.load(fh)["simulation"]["interfaces"]
                la, lb = intf[0], intf[-1]
            except (OSError, ValueError, KeyError, IndexError):
                la = lb = "?"
            trans = st_names[spec["from"]] + " -> " + " or ".join(st_names[x] for x in spec["targets"])
            readme.append(f"| {spec['name']} | {trans} | linked run: {linked_run(tdir)} (its own order parameter) | {la} | {lb} |")
            linked_any = True
            continue
        if not spec.get("op"):
            raise ValueError(f"run {spec['name']} has no order parameter (detect one for the transition first)")
        if os.path.isdir(tdir) and not os.path.isdir(os.path.join(tdir, "load")) and job_active(tdir):
            made.append(tdir + " (job queued or running, kept)")
            continue
        if os.path.isdir(os.path.join(tdir, "load")):
            prog = run_progress(tdir)
            if prog.get("failed_start") and not job_active(tdir):
                # it failed before its first infinit round (no paths worth keeping): keep it aside, write it anew
                import time as _time

                aside = os.path.join(workdir, "transitions_failed", f"{spec['name']}_{_time.strftime('%Y%m%d-%H%M%S')}")
                os.makedirs(os.path.dirname(aside), exist_ok=True)
                shutil.move(tdir, aside)
                made.append(tdir + f" (failed before its first round: moved to {aside}, written anew)")
            else:
                # never touch a run that has started
                made.append(tdir + " (exists, skipped)")
                continue
        config = write_transition(system, spec, tdir)
        made.append(tdir)
        la, lb = config["simulation"]["interfaces"]
        trans = st[spec["from"]]["name"] + " -> " + " or ".join(st[x]["name"] for x in spec["targets"])
        label = spec["op"]["label"]
        readme.append(f"| {spec['name']} | {trans} | {label} | {la} | {lb} |")
    with open(os.path.join(workdir, "submit_all.sh"), "w", encoding="utf-8") as fh:
        fh.write("#!/bin/bash\n# MD in every state that has none yet, then every transition that has not started\n"
                 "# (after the MD jobs)\ncd \"$(dirname \"$0\")\"\nids=\"\"\n"
                 "# a folder whose job (job.txt) is still queued or running is skipped: running this twice submits nothing twice\n"
                 "queued() { [ -f \"$1/job.txt\" ] && squeue -h -j \"$(cat \"$1/job.txt\")\" -o %T 2>/dev/null | grep -q .; }\n"
                 "for d in md/*/; do\n  if queued \"$d\"; then ids=\"$ids:$(cat \"$d/job.txt\")\"\n"
                 "  elif [ ! -f \"$d/md_frames.json\" ] && [ -f \"$d/md.sh\" ]; then\n"
                 "    id=$(cd \"$d\" && sbatch --parsable md.sh) && echo \"$id\" > \"$d/job.txt\" && ids=\"$ids:$id\"; fi\ndone\n"
                 "dep=\"\"; [ -n \"$ids\" ] && dep=\"--dependency=afterok${ids}\"\n"
                 "for d in transitions/*/; do\n  if [ ! -d \"$d/load\" ] && ! queued \"$d\"; then\n"
                 "    id=$(cd \"$d\" && sbatch --parsable $dep run.sh) && echo \"$id\" > \"$d/job.txt\"; fi\ndone\n")
    os.chmod(os.path.join(workdir, "submit_all.sh"), 0o755)
    if linked_any:
        readme += ["", "Runs marked *linked run* are symlinks to RETIS runs made elsewhere (e.g. production runs with",
                   "their own job scripts). InfRETISsimo follows and analyses them (Status, RETIS page, Rates) and never",
                   "writes into them; Restart / Stop use the start script and stop command of `linked_runs.toml` in this",
                   "folder (without that file they are only followed)."]
    readme += ["", f"Engine: {ENGINES[system['engine']['class']]['label']}",
               "The lambda values above are provisional. `md/<state>/md.sh` runs an MD in every state (Run MD in the",
               "designer); a trajectory made elsewhere can be put into `md/<state>/` instead. When a run starts, its",
               "`run.sh` places lambda_A just above the 80th percentile of the start state's MD and lambda_B at the",
               "edge of the end state's MD towards A, and starts from a frame near lambda_A (`place_interfaces`).",
               "Each run directory is an `inft infinit` run with packed path storage;",
               "`submit_all.sh` submits the ones that have not started (after the MD jobs). Rates: `inft wham` in each directory.",
               "A run with several end states (`<A>_to_<B>_or_<C>`) gives one rate k_A->(B or C); its order",
               "parameter writes a second column next to lambda, the end state a frame is in (1..N, 0 = none, see",
               "`[designer]` in the toml). The weighted share of each end state among the reactive paths splits the",
               "rate into k_A->B and k_A->C (Status / Output in InfRETISsimo, or",
               "`python -m infretis.tools.designer.endstates DIR`)."]
    with open(os.path.join(workdir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(readme) + "\n")
    return made


def end_state_split(tdir: str, nskip: int = 0, block: bool = True) -> Optional[Dict[str, Any]]:
    """Weighted share of the end states among the reactive paths (see endstates.analyse)."""
    from infretis.tools.designer.endstates import analyse

    return analyse(tdir, nskip, block)


def rate_info(system: Dict[str, Any], tdir: str) -> Optional[Dict[str, Any]]:
    """Total rate of a run from its WHAM result, per phase point and per time."""
    from infretis.tools.designer.endstates import wham_rate

    r = wham_rate(tdir)
    if not r:
        return None
    eng = system["engine"]
    vals = {f["key"]: f.get("default") for f in ENGINES[eng["class"]]["fields"]}
    vals.update(eng.get("settings") or {})
    out = {"per_phase_point": r["rate_per_phase_point"], "source": r["source"]}
    if r.get("rel_err") is not None:
        out["rel_err"] = r["rel_err"]
    try:
        dt = float(vals.get("timestep")) * float(vals.get("subcycles"))
        out["per_time"] = r["rate_per_phase_point"] / dt
        out["time_unit"] = TIME_UNITS.get(eng["class"], "time units")
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return out


SLURM_NOISE = re.compile(r"OOM Killed|OUT_OF_MEMORY|supercomputing\.tue|JOB STATISTICS|^=+$|^JobID|^-+|^\s*$")
SLURM_ERROR = re.compile(r"command not found|Traceback|Error|error:|No such file|Killed|CANCELLED|DUE TO TIME LIMIT|Permission denied", re.I)


def slurm_info(tdir: str) -> Optional[Dict[str, Any]]:
    """State of the newest SLURM job of a run directory (from its slurm-<id>.log and sacct), with the first error line."""
    logs = [f for f in os.listdir(tdir) if re.fullmatch(r"slurm-\d+\.log", f)] if os.path.isdir(tdir) else []
    jobs = {int(re.findall(r"\d+", f)[0]): f for f in logs}
    try:  # a job just submitted has no log yet: InfRETISsimo notes its id
        with open(os.path.join(tdir, "job.txt"), encoding="utf-8") as fh:
            jid = int(fh.read().split()[0])
        jobs.setdefault(jid, "")
    except (OSError, ValueError, IndexError):
        pass
    if not jobs:
        return None
    job = max(jobs)
    log = jobs[job]
    info: Dict[str, Any] = {"job": job, "log": log, "state": "", "note": ""}
    from infretis.tools.designer import localjobs   # pylint: disable=import-outside-toplevel

    if localjobs.is_local(job):   # a local job (no SLURM on this machine): its state is kept by InfRETISsimo
        info.update(localjobs.info(job))
    else:
        info.update(_sacct(job))
    if not log:
        return info
    return _log_note(tdir, log, info)


def _sacct(job: int) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    try:
        out = subprocess.run(["sacct", "-j", str(job), "-X", "-n", "-P", "-o", "State,ExitCode,Elapsed"], capture_output=True, text=True, timeout=20).stdout
        row = next((ln for ln in out.splitlines() if ln.strip()), "")
        if row:
            state, code, elapsed = (row.split("|") + ["", ""])[:3]
            info["state"] = state.strip()
            info["exit_code"] = code.strip()
            info["elapsed"] = elapsed.strip()
    except Exception:  # pylint: disable=broad-except
        pass
    return info


# the statistics a cluster appends to every job log (TU/e umbrella: "=====" / "JOB STATISTICS" / ... "information.")
SLURM_FOOTER = re.compile(r"^\s*JOB STATISTICS\s*$")


def _split_footer(lines: List[str]) -> Tuple[List[str], List[str]]:
    """(job output, cluster footer): the footer is never the job's own error message."""
    cut = next((i for i, ln in enumerate(lines) if SLURM_FOOTER.match(ln)), None)
    if cut is None:
        return lines, []
    if cut > 0 and re.fullmatch(r"=+", lines[cut - 1].strip()):
        cut -= 1
    return lines[:cut], lines[cut:]


def _run_log_note(tdir: str, job: Any) -> str:
    """The last ERROR (else WARNING) line that the job wrote into the run's own logs (linked_runs.toml: logs = [...],
    e.g. the scratch wrapper's scratch_sync.log): only the part after the line that names the job."""
    names = linked_cfg(tdir).get("logs") or []
    for name in [names] if isinstance(names, str) else names:
        try:
            with open(os.path.join(tdir, name), encoding="utf-8", errors="replace") as fh:
                lines = [ln.rstrip() for ln in fh.read()[-200000:].splitlines()]
        except OSError:
            continue
        mine = [i for i, ln in enumerate(lines) if re.search(rf"\b{job}\b", ln)]
        part = lines[mine[-1]:] if mine else lines[-50:]
        # up to the start of the next job ("job <id> ..." with another id)
        nxt = next((i for i, ln in enumerate(part[1:], 1) if re.search(r"\bjob (\d+)\b", ln)
                    and re.search(r"\bjob (\d+)\b", ln).group(1) != str(job)), None)
        part = part[:nxt] if nxt else part
        for word in ("ERROR", "WARNING"):
            hit = [ln for ln in part if word in ln]
            if hit:
                return f"{name}: {hit[-1].strip()}"[:400]
    return ""


def _log_note(tdir: str, log: str, info: Dict[str, Any]) -> Dict[str, Any]:
    try:
        with open(os.path.join(tdir, log), encoding="utf-8", errors="replace") as fh:
            lines = [ln.rstrip() for ln in fh.read()[-20000:].splitlines()]
        lines, footer = _split_footer(lines)
        errs = [ln for ln in lines if SLURM_ERROR.search(ln) and not SLURM_NOISE.search(ln)]
        # a Python traceback ends with the exception itself ("TOMLConfigError: ..."): that says more than the
        # first line that looks like an error (often source code quoted inside the traceback)
        final = [ln for ln in lines if FINAL_EXCEPTION.match(ln)]
        oom = info["state"].startswith("OUT_OF_ME") or any("oom_kill" in ln or "oom-kill" in ln for ln in lines + footer)
        own = _run_log_note(tdir, info.get("job")) if info["state"].startswith(FAILED_STATES) else ""
        if oom:
            mem = next((ln.strip() for ln in footer if ln.strip().startswith("Memory Utilized")), "")
            info["note"] = "out of memory (OOM kill)" + (f": {mem}" if mem else "") + (f"; {own}" if own else "")
        elif final:
            info["note"] = final[-1].strip()[:200]
        elif errs:
            info["note"] = errs[0].strip()[:200]
        elif own:
            info["note"] = own
        elif info["state"].startswith(("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEM", "NODE_FAIL")):
            last = [ln for ln in lines if not SLURM_NOISE.search(ln)]
            if last or not info.get("note"):
                info["note"] = (last[-1].strip() if last else "")[:200]
    except OSError:
        pass
    return info


def linked_run(tdir: str) -> Optional[str]:
    """The target of a linked run folder, else None.

    A run folder that is itself a symlink (transitions/<run> -> elsewhere) is a RETIS run InfRETISsimo did not
    write, e.g. a production run with its own job scripts on the project space, linked into a project to be
    followed and analysed here (Status, RETIS page, Rates). InfRETISsimo never writes into it, submits, stops,
    regenerates or moves it. (Outsourcing links the whole transitions/ folder, never a single run.)
    """
    if not os.path.islink(tdir) or adopted(tdir):
        return None
    return os.path.realpath(tdir)


def adopted(tdir: str) -> bool:
    """A linked run folder that InfRETISsimo has taken over (adopt.py): its infretis.toml names this project in
    [designer] project. From then on it is a run of the project like any other (run.sh, Restart / Stop, Adjust, the
    automatic stop when converged); its folder stays where it is (the symlink remains)."""
    import tomli

    try:
        with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
            proj = (tomli.load(fh).get("designer") or {}).get("project")
    except (OSError, ValueError):
        return False
    here = os.path.dirname(os.path.dirname(os.path.abspath(tdir)))
    return bool(proj) and os.path.realpath(str(proj)) == os.path.realpath(here)


LINKED_CFG = "linked_runs.toml"


def linked_cfg(tdir: str) -> Dict[str, Any]:
    """How InfRETISsimo starts and stops the linked runs of a project: <project>/linked_runs.toml with
    ``start`` (job script in the run folder, submitted with sbatch from there) and ``stop`` (shell command;
    {dir} = the run folder, {job} = its job id) and ``logs`` (the run's own log files, read for the reason when a job
    fails without an error in its SLURM log). Optional [runs.<name>] tables override them for one run.
    Without the file a linked run is only followed (no Restart / Stop from InfRETISsimo)."""
    import tomli

    f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(tdir))), LINKED_CFG)
    try:
        with open(f, "rb") as fh:
            cfg = tomli.load(fh)
    except (OSError, ValueError):
        return {}
    own = (cfg.get("runs") or {}).get(os.path.basename(os.path.normpath(tdir))) or {}
    return {k: own.get(k, cfg.get(k)) for k in ("start", "stop", "logs") if own.get(k, cfg.get(k))}


def run_script(tdir: str) -> str:
    """The job script of a run folder: run.sh, or the start script of a linked run ('' when none is set)."""
    return linked_cfg(tdir).get("start", "") if linked_run(tdir) else "run.sh"


def refuse_linked(tdir: str, what: str) -> None:
    """ValueError for an action that would change a linked run (see linked_run)."""
    target = linked_run(tdir)
    if target:
        raise ValueError(f"{os.path.basename(tdir)} is a linked run ({target}): InfRETISsimo only follows and "
                         f"analyses it; {what} it there, with its own scripts")


def archived_orders(tdir: str) -> bool:
    """Classic path storage whose retired paths live in a compressed archive (load/paths_archive*.txt.gz, written
    by infretis's delete_old archiving and gc_load.py): their order.txt files are gone, so a free energy over the
    reweighted path ensemble cannot be computed from load/ (the rate does not need them)."""
    load = os.path.join(tdir, "load")
    # a packed store keeps every path's order block, but a run packed after classic storage had archived its
    # retired paths (a taken-over run, adopt.py) still lacks those: the archive files tell
    return any(os.path.isfile(os.path.join(load, f)) for f in ("paths_archive.txt.gz", "paths_archive_gc.txt.gz"))


ACTIVE_STATES = ("RUNNING", "PENDING", "REQUEUED", "SUSPENDED", "COMPLETING", "CONFIGURING", "RESIZING", "STAGE_OUT")


def job_active(folder: str) -> Optional[Dict[str, Any]]:
    """The SLURM job of a folder (newest slurm-<id>.log or job.txt) when it is still queued or running, else None.

    sacct can lag behind a fresh submission: a job without a sacct row is
    asked for with squeue.
    """
    info = slurm_info(folder)
    if not info:
        return None
    state = (info.get("state") or "").split()
    if state:
        return info if state[0] in ACTIVE_STATES else None
    if info.get("local"):
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(info["job"]), "-o", "%T"], capture_output=True, text=True,
                             timeout=20).stdout.strip()
    except Exception:  # pylint: disable=broad-except
        return None
    if out and out.split()[0] in ACTIVE_STATES:
        info["state"] = out.split()[0]
        return info
    return None


# when the rate of a run's last analysis counts as converged (the rule of the hand-made rate figures)
CONVERGED_RULE = {"tail": 0.2, "max_drift": 0.3, "min_reactive": 100}


def run_max_err(tdir: str) -> float:
    """The block error a run must be below to count as converged: its [designer] converge_max_err, else the default."""
    from infretis.tools.designer import converge

    try:
        return float(converge.settings(tdir)["converge_max_err"])
    except (OSError, ValueError, KeyError):
        return float(converge.DEFAULTS["converge_max_err"])


def stale_converged(tdir: str, max_err: Optional[float] = None) -> Optional[str]:
    """Why the run's converged.json no longer counts (stopped above converge_max_err: the given one, else the run's,
    or while the skipped start still biased the rate), else None."""
    conv = run_converged(tdir)
    if not conv:
        return None
    last = (conv.get("checks") or [{}])[-1]
    err = last.get("rel_err")
    max_err = run_max_err(tdir) if max_err is None else float(max_err)
    if err is not None and err > max_err:
        return f"it stopped at a block error of {100 * err:.0f} %, above {100 * max_err:.0f} %"
    if last.get("skip_ok") is False:
        return "it stopped while the start of the run still biased the rate"
    return None


def analysis_converged(tdir: str) -> Optional[str]:
    """Why the rate of the run's last analysis (inspect.json, the RETIS page's Analyse) counts as converged, else None.

    In the production round, with the block error of the rate below the run's converge_max_err (default 40 %), the
    running average over the last 20 % of the paths within 30 % of the final value, at least 100 reactive paths and
    no sign that the skipped start of the run still biases the rate (skip_check). Unlike the automatic stop (converge.py,
    which needs checks of its own job) it works on any run, also a linked one or one that keeps running."""
    r = CONVERGED_RULE
    try:
        with open(os.path.join(tdir, "inspect.json"), encoding="utf-8") as fh:
            res = json.load(fh)
    except (OSError, ValueError):
        return None
    prog = run_progress(tdir)
    if res.get("status") != "ok" or not prog.get("rounds_total") or prog.get("cstep", -1) < prog["rounds_total"] - 1:
        return None
    rate = (res.get("summary") or {}).get("rate")
    rel = (res.get("rel_err") or {}).get("rate")
    reactive = int(res.get("reactive") or 0)
    pts = [(float(x), float(y)) for x, y in (res.get("rate") or []) if x is not None and y is not None]
    max_err = run_max_err(tdir)
    if not rate or rate <= 0 or rel is None or rel >= max_err or reactive < r["min_reactive"] or len(pts) < 5:
        return None
    if (res.get("skip_check") or {}).get("ok") is False:
        return None
    tail = [y for x, y in pts if x >= (1 - r["tail"]) * pts[-1][0]]
    drift = max(abs(y - rate) for y in tail) / rate
    if drift >= r["max_drift"]:
        return None
    return (f"block error {100 * rel:.0f} % (< {100 * max_err:.0f} %), the running rate stayed within "
            f"{100 * drift:.0f} % of its final value over the last {100 * r['tail']:.0f} % of the paths, "
            f"{reactive} reactive paths ({res.get('source', 'last analysis')})")


def run_is_converged(tdir: str) -> Optional[str]:
    """Why a run counts as converged: stopped by the automatic stop (converged.json) or by the rule on its last
    analysis (analysis_converged); None when not."""
    conv = run_converged(tdir)
    if conv:
        return conv.get("reason") or "the block error of the rate does not move anymore"
    return analysis_converged(tdir)


def all_runs_converged(system: Dict[str, Any], workdir: str) -> bool:
    """Every run that occurs is finished or converged: only then do the global buttons (Run RETIS, Restart RETIS)
    take converged runs as well (one by one, ▶ Restart on a run's RETIS sheet always continues it)."""
    dirs = [os.path.join(workdir, "transitions", sp["name"]) for sp in directions(system) if not excluded(sp["t"])]
    dirs = [d for d in dirs if os.path.isdir(d) and not run_outcome(d)]
    return bool(dirs) and all(run_progress(d).get("finished") or run_is_converged(d) for d in dirs)


def status(system: Dict[str, Any], workdir: str) -> Dict[str, Any]:
    """Progress of every run directory."""
    normalize(system)
    out = {}
    st = _states(system)
    s = {**DEFAULTS, **system.get("settings", {})}
    for spec in directions(system):
        name = spec["name"]
        tdir = os.path.join(workdir, "transitions", name)
        t = spec["t"]
        info: Dict[str, Any] = {"dir": tdir, "exists": os.path.isdir(tdir), "started": os.path.isdir(os.path.join(tdir, "load")),
                                "transition": t["id"], "from": st[spec["from"]]["name"],
                                "to": [st[x]["name"] for x in spec["targets"]],
                                "op": (spec["op"] or {}).get("label", ""), "workers": s.get("workers"),
                                "excluded": excluded(t), "outcome": run_outcome(tdir), "converged": run_converged(tdir),
                                "converged_stale": stale_converged(tdir),
                                "autostop_off": os.path.isfile(os.path.join(tdir, "autostop_off")),
                                "linked": linked_run(tdir)}
        if info["exists"] and os.path.isfile(os.path.join(tdir, "infretis.toml")):
            import tomli

            with open(os.path.join(tdir, "infretis.toml"), "rb") as fh:
                cfg = tomli.load(fh)
            info["interfaces"] = cfg["simulation"]["interfaces"]
            info["interfaces_source"] = cfg.get("designer", {}).get("interfaces_source", "")
            placed = os.path.join(tdir, "md_interfaces.json")
            if os.path.isfile(placed):
                with open(placed, encoding="utf-8") as fh:
                    info["md_interfaces"] = json.load(fh)
                info["interfaces_source"] = "md"
            info["engine"] = cfg["engine"]["class"]
            info["timestep"] = cfg["engine"].get("timestep")
            info["subcycles"] = cfg["engine"].get("subcycles")
        if info["exists"]:
            sl = slurm_info(tdir)
            if sl:
                info["slurm"] = sl
                info["active"] = (sl.get("state") or "").split(" ")[0] in ACTIVE_STATES
                fail = failure(tdir, sl)
                if fail:
                    info["failure"] = fail
        if info["started"]:
            info["rate"] = rate_info(system, tdir)
            rounds = [f for f in os.listdir(tdir) if re.fullmatch(r"restart_\d+\.toml", f)]
            info["rounds_done"] = len(rounds)
            prog = run_progress(tdir)
            info["rounds_total"] = prog.get("rounds_total")
            info["finished"] = bool(prog.get("finished"))
            info["failed_start"] = bool(prog.get("failed_start"))
            data = sorted((f for f in os.listdir(tdir) if re.fullmatch(r"infretis_data(_\d+)?\.txt", f)),
                          key=lambda f: int(re.findall(r"\d+", f)[0]) if re.findall(r"\d+", f) else -1)
            total = 0
            for fname in data:
                with open(os.path.join(tdir, fname), encoding="utf-8") as fh:
                    total += sum(1 for line in fh if line.strip() and not line.startswith("#"))
            info["accepted_paths"] = total
            if not info["converged"]:
                info["converged_now"] = analysis_converged(tdir)
            if data:
                info["data_file"] = data[-1]
            pcross = os.path.join(tdir, "last_infretis_pcross.txt")
            if os.path.isfile(pcross):
                with open(pcross, encoding="utf-8") as fh:
                    rows = [ln.split() for ln in fh if ln.strip() and not ln.startswith("#")]
                if rows:
                    # the last row is the furthest lambda the paths reached so far, which is lambda_B only once
                    # a path got there
                    info["pcross_end"] = float(rows[-1][1])
                    info["pcross_lambda"] = float(rows[-1][0])
                    info["lambda_b"] = float(cfg["simulation"]["interfaces"][-1]) if info.get("interfaces") else None
            # the step before production: are the paths committed before they reach λ_B? (commit.py)
            try:
                from infretis.tools.designer import commit

                chk = commit.run_check(tdir, cfg)
                if chk:
                    info["lambda_b_check"] = chk
            except Exception as err:  # pylint: disable=broad-except
                info["lambda_b_check"] = {"verdict": "error", "text": str(err)}
            # the comments of the RETIS sheet (what the moves did): a "!" on the run's tab and in Status
            try:
                from infretis.tools.designer import pages

                hints = pages.diagnose(tdir).get("hints", [])
                if hints:
                    info["hints"] = hints
            except Exception:  # pylint: disable=broad-except
                pass
            log = os.path.join(tdir, "sim.log")
            if os.path.isfile(log):
                with open(log, encoding="utf-8", errors="replace") as fh:
                    tail = fh.read()[-4000:].splitlines()
                info["last_log"] = tail[-1] if tail else ""
            if len(spec["targets"]) > 1:
                try:
                    info["end_states"] = end_state_split(tdir, block=False)   # never waits for an archive
                except Exception as err:  # pylint: disable=broad-except
                    info["end_states"] = {"error": str(err)}
        out[name] = info
    return out
