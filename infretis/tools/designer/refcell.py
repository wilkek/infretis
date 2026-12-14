"""Reference cell of a state MD: the box from an NPT run of a defect-free reference structure.

With the setting ``reference_structure`` (a LAMMPS data file of the defect-free material, Settings), every state MD
first runs an NPT of that reference at the MD's temperature, in ``md/<state>/reference/``:

    minimise -> NVT -> NPT (equilibration) -> NPT (the box averaged over this part)

(steps from ``reference_npt_steps``, barostat ``reference_barostat``, pressure ``reference_pressure`` in the units of
the LAMMPS input). The state's start structure is then scaled affinely to the averaged box before the MD starts, so
that every temperature of a series runs at the volume the force field gives at that temperature (thermal expansion),
not at the volume of the structure's own temperature. The force field part of the LAMMPS input (units, atom style,
pair style, charge equilibration, ...) is the engine's own input; its integrators, dumps and runs are replaced.

md.sh runs ``python -m infretis.tools.designer.refcell <mddir> <conf>``. The NPT runs once (reference/cell.json); a
conf written anew is scaled again from it. LAMMPS only so far; orthogonal boxes.
"""
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from typing import Any, Dict, List, Optional

import numpy as np

REF_DIR = "reference"
PARAMS = "params.json"
CELL = "cell.json"
DATA = "reference.data"
INPUT = "reference.in"
# lines of the engine input that are not wanted in the reference run (its own integration, output and start)
DROP = re.compile(r"^\s*(dump|dump_modify|undump|run|rerun|velocity|thermo|thermo_style|thermo_modify|timestep|"
                  r"write_data|write_dump|write_restart|restart|minimize|min_style|min_modify|reset_timestep|"
                  r"read_dump|read_restart|unfix|print|shell)\b")
# fix styles that integrate or hold T / P (the reference run sets its own)
INTEGRATOR = re.compile(r"(nve|nvt|npt|nph|langevin|berendsen|temp/|press/|rigid|gld|gle|baoab)")
DEFAULT_STEPS = (10000, 10000, 10000)


def steps_of(value: Any) -> List[int]:
    """reference_npt_steps: "NVT NPT AVERAGE" MD steps (three integers), e.g. "10000 10000 10000"."""
    parts = [int(float(x)) for x in str(value or "").replace(",", " ").split()]
    if not parts:
        return list(DEFAULT_STEPS)
    if len(parts) != 3 or any(x < 0 for x in parts) or parts[2] < 1:
        raise ValueError(f"reference_npt_steps = {value!r}: three step counts, NVT NPT AVERAGE (the last > 0)")
    return parts


def reference_input(template: str, steps: List[int], barostat: str = "aniso", pressure: float = 1.0) -> str:
    """The LAMMPS input of the reference NPT from the engine's input template: its set-up and force field lines are
    kept (read_data ${lammpsdata} reads the reference), its integrators, dumps and runs are replaced."""
    if barostat not in ("iso", "aniso", "tri"):
        raise ValueError(f"reference_barostat = {barostat!r}: iso, aniso or tri")
    kept = []
    for ln in template.splitlines():
        w = ln.split("#", 1)[0].split()
        if DROP.match(ln) or (len(w) >= 4 and w[0] == "fix" and INTEGRATOR.search(w[3])):
            kept.append("# (reference NPT) " + ln if ln.strip() else ln)
            continue
        kept.append(ln)
    n_nvt, n_npt, n_avg = steps
    p = f"{float(pressure):g}"
    kept += [
        "",
        "# ---- added by InfRETISsimo: NPT of the defect-free reference structure (refcell.py) ----",
        "timestep ${timestep}",
        "thermo 1000",
        "thermo_style custom step temp pe press vol lx ly lz",
        "min_style cg",
        "minimize 1e-6 1e-4 500 5000",
        "reset_timestep 0",
        "variable infretissimo_ref_seed equal ${seed}%900000000+1",
        "velocity all create ${temperature} ${infretissimo_ref_seed} dist gaussian mom yes rot yes",
        "fix infretissimo_ref_t all nvt temp ${temperature} ${temperature} $(100.0*dt)",
        f"run {n_nvt}",
        "unfix infretissimo_ref_t",
        f"fix infretissimo_ref_p all npt temp ${{temperature}} ${{temperature}} $(100.0*dt) {barostat} {p} {p} "
        "$(1000.0*dt)",
        f"run {n_npt}",
        "variable infretissimo_lx equal lx",
        "variable infretissimo_ly equal ly",
        "variable infretissimo_lz equal lz",
        "variable infretissimo_vol equal vol",
        "fix infretissimo_ref_av all ave/time 10 1 10 v_infretissimo_lx v_infretissimo_ly v_infretissimo_lz "
        "v_infretissimo_vol ave running",
        f"run {n_avg}",
        'print "REFERENCE_CELL $(f_infretissimo_ref_av[1]:%.8f) $(f_infretissimo_ref_av[2]:%.8f) '
        '$(f_infretissimo_ref_av[3]:%.8f) $(f_infretissimo_ref_av[4]:%.8f)" file reference_cell.txt',
        "",
    ]
    return "\n".join(kept)


def write_reference_dir(mdir: str, settings: Dict[str, Any], input_text: str, temperature: float,
                        timestep: float, seed: int) -> str:
    """The reference/ folder of a state MD (written with md.sh): the reference data file, the LAMMPS input and
    params.json. Returns the folder."""
    d = os.path.join(mdir, REF_DIR)
    os.makedirs(d, exist_ok=True)
    data = str(settings.get("reference_structure") or "")
    steps = steps_of(settings.get("reference_npt_steps"))
    barostat = str(settings.get("reference_barostat") or "aniso").strip().lower()
    pressure = float(settings.get("reference_pressure") or 1.0)
    text = reference_input(input_text, steps, barostat, pressure)
    for name, content in ((DATA, data), (INPUT, text)):
        _write(os.path.join(d, name), content)
    params = {"temperature": float(temperature), "timestep": float(timestep), "seed": int(seed), "steps": steps,
              "barostat": barostat, "pressure": pressure,
              "name": settings.get("reference_structure_name") or "reference",
              "key": _key(data, text, temperature, timestep, seed)}
    _write(os.path.join(d, PARAMS), json.dumps(params, indent=1))
    return d


def _write(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _key(*parts: Any) -> str:
    return hashlib.sha1("\0".join(str(p) for p in parts).encode()).hexdigest()[:16]


def lmp_command(mdir: str) -> str:
    """The LAMMPS command of the MD (infretis.toml [engine] lmp)."""
    import tomli

    with open(os.path.join(mdir, "infretis.toml"), "rb") as fh:
        eng = tomli.load(fh).get("engine") or {}
    cmd = str(eng.get("lmp") or "").strip()
    if not cmd:
        raise ValueError("no LAMMPS command ([engine] lmp) in infretis.toml")
    return cmd


def run_reference(mdir: str, log=print) -> Dict[str, Any]:
    """The averaged box of the reference NPT (reference/cell.json); runs LAMMPS when it is not there yet or its
    input changed."""
    d = os.path.join(mdir, REF_DIR)
    with open(os.path.join(d, PARAMS), encoding="utf-8") as fh:
        params = json.load(fh)
    cell_file = os.path.join(d, CELL)
    if os.path.isfile(cell_file):
        with open(cell_file, encoding="utf-8") as fh:
            cell = json.load(fh)
        if cell.get("key") == params["key"]:
            log(f"refcell: reference cell from before: {_fmt(cell['cell'])} at {params['temperature']:g}")
            return cell
    out = os.path.join(d, "reference_cell.txt")
    if os.path.exists(out):
        os.remove(out)
    variables = {"timestep": params["timestep"], "temperature": params["temperature"], "seed": params["seed"],
                 "lammpsdata": DATA, "name": "reference", "subcycles": 1, "nsteps": 0, "initconf": "none"}
    cmd = f"{lmp_command(mdir)} -in {INPUT} -log reference.log -screen none " + " ".join(
        f"-var {k} {shlex.quote(str(v))}" for k, v in variables.items())
    log(f"refcell: NPT of the reference structure ({params['name']}) at {params['temperature']:g}: "
        f"{params['steps']} steps (NVT, NPT, average), {params['barostat']} {params['pressure']:g}")
    proc = subprocess.run(cmd, shell=True, cwd=d, capture_output=True, text=True)
    if proc.returncode != 0 or not os.path.isfile(out):
        tail = ""
        try:
            with open(os.path.join(d, "reference.log"), encoding="utf-8", errors="replace") as fh:
                tail = "".join(fh.readlines()[-15:])
        except OSError:
            pass
        raise RuntimeError(f"refcell: the reference NPT failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}{tail}")
    with open(out, encoding="utf-8") as fh:
        vals = [float(x) for x in fh.read().split("REFERENCE_CELL", 1)[1].split()[:4]]
    cell = {"cell": vals[:3], "volume": vals[3], "temperature": params["temperature"], "key": params["key"],
            "steps": params["steps"], "barostat": params["barostat"], "pressure": params["pressure"]}
    _write(cell_file, json.dumps(cell, indent=1))
    log(f"refcell: averaged box {_fmt(vals[:3])} (volume {vals[3]:.6g})")
    return cell


def _fmt(v: List[float]) -> str:
    return " x ".join(f"{x:.4f}" for x in v)


def scale_frame(text: str, cell: List[float]) -> Optional[str]:
    """A dump frame scaled affinely to the box lengths ``cell`` (positions about the box's lower corner, velocities
    as they are); None when it has that box already."""
    from infretis.tools.designer.lammpsio import dump_frame_text, parse_dump_frame

    head = text.split("ITEM: ATOMS", 1)[0]
    m = re.search(r"ITEM: BOX BOUNDS([^\n]*)", head)
    if m and ("xy" in m.group(1) or "abc" in m.group(1)):
        raise ValueError("refcell: triclinic boxes are not supported yet")
    periodic = (m.group(1).strip() if m else "") or "pp pp pp"
    fr = parse_dump_frame(text)
    lo = np.array([b[0] for b in fr["box"]])
    length = np.array([b[1] - b[0] for b in fr["box"]])
    new = np.asarray(cell, float)
    if np.allclose(length, new, rtol=0, atol=1e-6):
        return None
    pos = lo + (np.asarray(fr["pos"]) - lo) * (new / length)
    quat = fr.get("quat")
    return dump_frame_text(fr["types"], pos, fr["vel"], [[a, a + b] for a, b in zip(lo, new)],
                           quat, fr["angmom"] if quat is not None else None, periodic)


def apply(mdir: str, conf: str, log=print) -> Dict[str, Any]:
    """Run (or reuse) the reference NPT and scale the MD's start structure ``conf`` to its box; the structure as
    written is kept as <conf>.unscaled."""
    cell = run_reference(mdir, log)
    path = os.path.join(mdir, conf)
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    new = scale_frame(text, cell["cell"])
    if new is None:
        log("refcell: the start structure has the reference box already")
        return cell
    _write(path + ".unscaled", text)
    _write(path, new)
    log(f"refcell: {conf} scaled to the reference box {_fmt(cell['cell'])}")
    return cell


def main(argv: Optional[List[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python -m infretis.tools.designer.refcell <md folder> <start structure>", file=sys.stderr)
        return 2
    apply(args[0], args[1], log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
