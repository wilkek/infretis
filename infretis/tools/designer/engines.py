"""Engine descriptions for the designer: form fields, input files and
conversion of a state's xyz structure to the engine's native format."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np

from infretis.tools.designer.xyz import parse_xyz, write_xyz

try:
    from ase.data import atomic_masses, atomic_numbers
except ImportError:  # pragma: no cover
    atomic_masses, atomic_numbers = None, {}


def _mass(name: str) -> float:
    sym = "".join(c for c in name if c.isalpha())
    sym = sym[:1].upper() + sym[1:2].lower() if sym else ""
    num = atomic_numbers.get(sym)
    return float(atomic_masses[num]) if (num and atomic_masses is not None) else 1.0


def F(key, label, type="number", default=None, help="", options=None, required=True, when=None):
    """Describe one form field.

    ``when`` = {other field key: [values]} shows the field only while the
    other field has one of those values (the page hides it otherwise and the
    generator ignores it).
    """
    out = {"key": key, "label": label, "type": type, "default": default, "help": help, "required": required}
    if options:
        out["options"] = options
    if when:
        out["when"] = when
    return out


def field_active(field: Dict[str, Any], values: Dict[str, Any], schema: Dict[str, Any]) -> bool:
    """Is a conditional field shown for the current values?"""
    when = field.get("when")
    if not when:
        return True
    defaults = {f["key"]: f.get("default") for f in schema["fields"]}
    for key, allowed in when.items():
        cur = values.get(key, defaults.get(key))
        if cur is None or str(cur) not in [str(a) for a in allowed]:
            return False
    return True


ENGINES: Dict[str, Dict[str, Any]] = {
    "ase": {
        "label": "ASE (internal integrator, any ASE calculator)",
        "ext": ".traj",
        "units": "Å, fs, K",
        "doc": "Internal engine: infretis integrates the equations of motion itself with ASE's Langevin or "
               "velocity-Verlet integrator and calls an ASE calculator for the forces (any calculator: built-in "
               "Lennard-Jones/EMT, machine-learning potentials, your own class). Use it for small systems or ML "
               "potentials where no external MD program is needed. Fixed by the engine: trajectories are ASE .traj "
               "files (packed storage keeps them as opaque chunks), velocities are drawn by infretis.",
        "fields": [
            F("timestep", "Time step (fs)", default=0.5, help="MD time step in fs (ASE units)."),
            F("temperature", "Temperature (K)", default=300,
              help="Temperature of the Langevin thermostat and of the velocity generation."),
            F("subcycles", "MD steps per phase point", default=10,
              help="Number of MD steps between two phase points of a path; the order parameter is evaluated once "
                   "per phase point. Choose it so that |Δλ| between phase points is small compared with the interface spacing."),
            F("integrator", "Integrator", "select", "langevin", options=["langevin", "velocityverlet"],
              help="langevin: stochastic dynamics, which is what every infretis example uses (ASE langevin, GROMACS sd, "
                   "CP2K Langevin, LAMMPS fix nve + fix langevin). velocityverlet: NVE between shooting points; also valid, "
                   "because velocities are redrawn from the Maxwell-Boltzmann distribution at every shooting point, but "
                   "the paths are then deterministic between those points."),
            F("langevin_friction", "Langevin friction (1/fs)", default=0.01, help="Friction of the Langevin integrator (1/fs).",
              when={"integrator": ["langevin"]}),
            F("langevin_fixcm", "Langevin: fix centre of mass", "bool", True,
              help="Remove the centre-of-mass motion. Do not use it for low-dimensional systems such as a double well.",
              when={"integrator": ["langevin"]}),
            F("calculator_settings.class", "Calculator class", "text", "LennardJones",
              "Class in the uploaded calculator module, or in the ASE module below"),
            F("builtin_module", "ASE module of a built-in calculator", "text", "ase.calculators.lj",
              "Only used when no calculator .py is uploaded, e.g. ase.calculators.emt", required=False),
            F("calculator_settings.extra", "Calculator keyword arguments (JSON)", "json", "{}",
              "Passed to the calculator constructor", required=False),
            F("cell", "Cell lengths a b c (Å) if the xyz has no box", "text", "20 20 20",
              "Used when the structure files carry no Lattice/Box"),
            F("pbc", "Periodic", "bool", False, help="Periodic boundary conditions of the ASE Atoms object."),
        ],
        "files": [
            {"key": "calculator.py", "label": "Calculator module (.py)", "required": False,
             "help": "Python file defining the calculator class; leave out for ase built-ins"},
        ],
    },
    "turtlemd": {
        "label": "TurtleMD (toy systems)",
        "ext": ".xyz",
        "units": "reduced / as in the potential",
        "doc": "Internal toy engine (pure Python): a few particles in a double well or Lennard-Jones potential, "
               "Langevin or velocity-Verlet integration. Use it to test a RETIS setup in minutes; not for real systems. "
               "Fixed by the engine: particles, masses and the box come from the structure, xyz trajectories.",
        "fields": [
            F("timestep", "Time step", default=0.002, help="MD time step in the units of the potential."),
            F("temperature", "Temperature", default=300, help="Thermostat temperature; beta = 1/(kB T) is derived from it."),
            F("subcycles", "MD steps per phase point", default=10,
              help="MD steps between two phase points of a path (the order parameter is evaluated once per phase point)."),
            F("boltzmann", "Boltzmann constant (units of the potential)", default=0.0083144621,
              help="kB in the units of the potential (0.0083144621 kJ/mol/K for the H2 example, 1.0 for reduced units)."),
            F("integrator", "Integrator (JSON)", "json",
              '{"class": "LangevinInertia", "settings": {"gamma": 10.0}}',
              "LangevinInertia (gamma = friction) or VelocityVerlet; beta = 1/(boltzmann*temperature) is filled in when missing"),
            F("potential", "Potential (JSON)", "json",
              '{"class": "LennardJones", "settings": {"parameters": {"1": {"sigma": 0.3, "epsilon": 25.0, "rcut": 1.2}}}}',
              "LennardJones (3-D, parameters per particle type), DoubleWell (1-D) or DoubleWellPair"),
            F("box", "Box (JSON)", "json", '{"periodic": [true, true, true]}',
              "low/high are taken from the structure's box when missing"),
        ],
        "files": [],
    },
    "lammps": {
        "label": "LAMMPS (incl. oxDNA: atom style oxdna)",
        "ext": ".lammpstrj",
        "units": "as set by the LAMMPS input (units command)",
        "doc": "External engine: every path segment is a LAMMPS run from the input template, which must use the "
               "infretis_* variables (timestep, subcycles, nsteps, initconf, name, lammpsdata, temperature, seed) and "
               "dump 'id type x y z vx vy vz [...] id' every subcycles steps. Use it for classical force fields "
               "(molecular, coarse-grained, oxDNA). Fixed by the engine: trajectories are text dumps (packed storage "
               "copies the frames into chunk files), the data file gives masses, topology and the box type "
               "(orthogonal or triclinic is read from it), velocities are drawn by infretis from the masses. "
               "oxDNA = atom style 'hybrid bond ellipsoid oxdna': the phase point also carries the quaternion and "
               "angular momentum of each nucleotide, restored through a data file with Ellipsoids.",
        "fields": [
            F("lmp", "LAMMPS executable", "text", "lmp",
              help="Name or path of the LAMMPS executable (executable mode) or the binary the Python module wraps (library mode)."),
            F("atom_style", "Atom style", "select", "full", options=["full", "molecular", "charge", "atomic", "oxdna"],
              help="The atom_style of the data file (column layout of the Atoms section). oxdna: hybrid bond ellipsoid oxdna, "
                   "the phase point carries quaternions and angular momenta; states must be dump frames with c_quat/angmom "
                   "columns or data files with Ellipsoids."),
            F("timestep", "Time step", default=0.001, help="MD time step in LAMMPS units (units command of the input)."),
            F("temperature", "Temperature", default=300,
              help="Temperature used for the velocity generation and passed to the input as infretis_temperature; "
                   "it must match the thermostat of the input template."),
            F("subcycles", "MD steps per phase point", default=10,
              help="MD steps between two phase points; the dump frequency of the template is set to it."),
            F("library", "LAMMPS interface", "select", "library", options=["library", "executable"],
              help="library: LAMMPS runs through its Python module; each worker keeps one LAMMPS instance alive for all its "
                   "path segments (no program start per segment, stops exactly at the end of a path). Needs the lammps "
                   "Python module, one process per worker, so no MPI; OpenMP/KOKKOS/GPU packages via the extra arguments. "
                   "Pick it for small or coarse-grained systems with many short segments (e.g. oxDNA). executable: one "
                   "LAMMPS program start per segment (works with MPI binaries, e.g. lmp_mpi)."),
            F("frozen", "Frozen atom ids (comma separated)", "text", "",
              "Atoms that are not integrated (e.g. a tethered nucleotide): their velocities and angular momenta are "
              "set to zero when velocities are generated and they are excluded from the temperature.", required=False),
            F("lmp_args", "Extra command line arguments", "text", "",
              "Command-line arguments of the LAMMPS instance in library mode, e.g. '-sf omp -pk omp 4'.", required=False,
              when={"library": ["library"]}),
            F("type_map", "Element to atom type map", "text", "",
              "e.g. C:1,H:2,O:3 ; empty: types in order of first appearance", required=False,
              when={"atom_style": ["full", "molecular", "charge", "atomic"]}),
            F("wall", "oxDNA: reflecting wall at z = 0 (tethered strand)", "select", "no", options=["no", "yes"],
              help="Only for the generated oxDNA2 input: boundary p p f with fix wall/reflect at z = 0; the frozen atom sits at the wall.",
              when={"atom_style": ["oxdna"]}),
            F("salt", "oxDNA: salt concentration (M)", default=0.5, required=False,
              help="Monovalent salt concentration of the oxDNA2 Debye-Hückel term (generated input only).",
              when={"atom_style": ["oxdna"]}),
            F("seqdep", "oxDNA: stacking/H-bond strengths", "select", "seqdep", options=["seqdep", "seqav"], required=False,
              help="seqdep: sequence-dependent stacking and H-bond strengths; seqav: sequence-averaged (generated input only).",
              when={"atom_style": ["oxdna"]}),
        ],
        "files": [
            {"key": "lammps.data", "label": "LAMMPS data file (topology, force field)", "required": True,
             "help": "Masses, bonds, box and the Atoms layout; its positions are replaced by the state's structure. "
                     "A state uploaded as a data file is used instead for the runs that start there."},
            {"key": "lammps.input", "label": "LAMMPS input template (infretis variables)", "required": False,
             "help": "Must use the infretis_* variables, see examples/lammps; generated for oxdna when left out"},
        ],
    },
    "gromacs": {
        "label": "GROMACS",
        "ext": ".g96",
        "units": "nm, ps, K",
        "doc": "External engine: every path segment is 'gmx grompp' + 'gmx mdrun' from the mdp/top files; the "
               "segment is read from the .trr. Use it for atomistic force fields. Fixed by the engine: configurations "
               "are .g96 files (the engine supports only g96), a state must be uploaded as .g96 (or .gro, converted), "
               "the mdp must write velocities (and the trr every nsteps = subcycles), GROMACS generates the velocities "
               "unless 'infretis draws velocities' is on (then masses come from the structure).",
        "fields": [
            F("gmx", "gmx executable", "text", "gmx", help="The GROMACS executable: gmx, gmx_mpi, gmx_2023.3, ..."),
            F("timestep", "Time step (ps)", default=0.002, help="Must equal dt of the mdp file."),
            F("temperature", "Temperature (K)", default=300,
              help="Temperature used when generating velocities and for the thermostat of the mdp (ref_t)."),
            F("subcycles", "MD steps per phase point", default=10,
              help="MD steps between two phase points (nsteps of each mdrun; the trr/edr output frequency is set to it)."),
            F("maxwarn", "grompp -maxwarn", default=0, help="Passed to gmx grompp -maxwarn."),
            F("write_vel", "Write velocities", "bool", True, help="Let GROMACS write velocities to the trr (needed to reverse paths)."),
            F("write_force", "Write forces", "bool", False, help="Let GROMACS write forces to the trr (not needed for RETIS)."),
            F("infretis_genvel", "Let infretis draw velocities", "bool", False,
              help="true: infretis draws Maxwell-Boltzmann velocities itself (masses from the structure); false: GROMACS "
                   "generates them (gen_vel in the mdp). Mostly for testing."),
        ],
        "files": [
            {"key": "grompp.mdp", "label": "mdp file", "required": True,
             "help": "Must contain nsteps, dt, nstxout/nstvout/nstenergy = subcycles; gen_vel and ref_t as wanted."},
            {"key": "topol.top", "label": "Topology", "required": True, "help": "The .top of the system (include files too)."},
            {"key": "index.ndx", "label": "Index file", "required": False, "help": "Optional index groups used by the mdp."},
        ],
        "native_required": True,
    },
    "cp2k": {
        "label": "CP2K",
        "ext": ".xyz",
        "units": "Å, fs, K",
        "doc": "External engine: every path segment is a CP2K run from the input template (the engine fills in the "
               "coordinates, velocities, step count and seed). Use it for ab initio MD. Fixed by the engine: xyz "
               "configurations, the template must contain the MOTION/MD and PRINT sections infretis expects "
               "(see examples/cp2k), velocities are drawn by infretis.",
        "fields": [
            F("cp2k", "CP2K command", "text", "cp2k.psmp",
              help="The CP2K executable incl. MPI launcher if needed, e.g. 'mpirun -np 8 cp2k.psmp'."),
            F("timestep", "Time step (fs)", default=0.5, help="MD time step in fs (MOTION/MD TIMESTEP)."),
            F("temperature", "Temperature (K)", default=300, help="Temperature for the velocity generation and the thermostat."),
            F("subcycles", "MD steps per phase point", default=5,
              help="MD steps between two phase points (CP2K steps per segment)."),
        ],
        "files": [
            {"key": "cp2k.inp", "label": "CP2K input template", "required": True,
             "help": "Force field / DFT setup; infretis sets COORD, VELOCITY, STEPS and the seed."},
        ],
    },
}


def coerce(field: Dict[str, Any], value: Any) -> Any:
    """Convert a form value to the type the engine expects."""
    kind = field["type"]
    if value is None or value == "":
        value = field.get("default")
    if kind == "number":
        if isinstance(value, bool):
            return value
        text = str(value)
        return int(text) if re.fullmatch(r"[-+]?\d+", text) else float(text)
    if kind == "bool":
        return value in (True, "true", "True", 1, "1", "on")
    if kind == "json":
        return json.loads(value) if isinstance(value, str) else value
    return value


def engine_section(engine: Dict[str, Any], state_xyz: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the [engine] toml section from the designer's engine spec."""
    name = engine["class"]
    schema = ENGINES[name]
    values = engine.get("settings", {})
    section: Dict[str, Any] = {"class": name, "engine": name}
    extra: Dict[str, Any] = {}
    for field in schema["fields"]:
        if not field_active(field, values, schema):
            continue
        val = coerce(field, values.get(field["key"]))
        if field["key"] in ("cell", "pbc", "type_map", "calculator_settings.extra", "builtin_module"):
            extra[field["key"]] = val
            continue
        if "." in field["key"]:
            top, sub = field["key"].split(".", 1)
            section.setdefault(top, {})[sub] = val
        else:
            section[field["key"]] = val
    if name == "ase":
        section["input_path"] = "input"
        calc = section.setdefault("calculator_settings", {})
        # a module file is always needed: the uploaded one, or a generated
        # wrapper that imports the built-in class (see write_engine_files)
        calc["module"] = "input/calculator.py"
        calc.update(extra.get("calculator_settings.extra") or {})
    elif name == "turtlemd":
        if state_xyz is None:
            raise ValueError("turtlemd needs a structure to define the particles")
        section["particles"] = {
            "mass": [_mass(n) for n in state_xyz["names"]],
            "name": list(state_xyz["names"]),
            "pos": state_xyz["pos"].tolist(),
        }
        if "high" not in section["box"]:
            if state_xyz.get("box"):
                section["box"]["high"] = list(state_xyz["box"])
                section["box"]["low"] = [0.0] * 3
            else:
                lo = state_xyz["pos"].min(axis=0) - 5.0
                hi = state_xyz["pos"].max(axis=0) + 5.0
                section["box"]["low"] = [float(x) for x in lo]
                section["box"]["high"] = [float(x) for x in hi]
                section["box"]["periodic"] = [False] * 3
        integ = section.setdefault("integrator", {})
        integ.setdefault("settings", {})
        if "langevin" in str(integ.get("class", "")).lower() and "beta" not in integ["settings"]:
            integ["settings"]["beta"] = 1.0 / (float(section["boltzmann"]) * float(section["temperature"]))
    elif name == "lammps":
        section["input_path"] = "input"
        section["library"] = values.get("library", "library") != "executable"
        frozen = str(values.get("frozen") or "").replace(";", ",").replace(" ", ",")
        section["frozen"] = [int(x) for x in frozen.split(",") if x.strip()]
        for key in ("wall", "salt", "seqdep"):
            section.pop(key, None)
    elif name == "gromacs":
        section["input_path"] = "input"
        if section.get("infretis_genvel") and state_xyz is not None:
            section["masses"] = [_mass(n) for n in state_xyz["names"]]
    elif name == "cp2k":
        section["input_path"] = "input"
    return section


def _data_with_box(data_text: str, box: List[List[float]]) -> str:
    """The data file with its xlo/xhi ... lines replaced by ``box`` ([lo, hi] x 3)."""
    for axis, (lo, hi) in zip("xyz", box):
        data_text, n = re.subn(rf"^[^\n]*\b{axis}lo\s+{axis}hi[^\n]*$", f"{lo:.10g} {hi:.10g} {axis}lo {axis}hi", data_text, count=1, flags=re.M)
        if n == 0:
            raise ValueError(f"data file: no {axis}lo {axis}hi line")
    return data_text


def lammps_data_for_state(engine: Dict[str, Any], state: Optional[Dict[str, Any]]) -> str:
    """The data file of a run that starts in ``state``."""
    from infretis.tools.designer.lammpsio import looks_like_data, looks_like_dump, parse_data, parse_dump_frame

    native = ((state or {}).get("native") or {}).get("content")
    if native and looks_like_data(native):
        return native
    data_text = engine.get("files", {}).get("lammps.data")
    if not data_text:
        raise ValueError("lammps: upload the data file under Engine, or give the states as data files")
    if state is None:
        return data_text
    style = str(engine.get("settings", {}).get("atom_style", "full"))
    box = None
    if native and looks_like_dump(native):
        box = parse_dump_frame(native)["box"]
    elif state.get("xyz"):
        xyz = parse_xyz(state["xyz"])
        if xyz.get("box"):
            lo = [b[0] for b in parse_data(data_text, style)["box"]]
            box = [[l, l + L] for l, L in zip(lo, xyz["box"])]
    if box is None:
        return data_text
    old = parse_data(data_text, style)["box"]
    if all(abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6 for a, b in zip(old, box)):
        return data_text
    return _data_with_box(data_text, box)


def oxdna_input_template(settings: Dict[str, Any]) -> str:
    """The oxDNA2 LAMMPS template with the frozen group and the wall of the settings."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "oxdna2_template.lammps"),
              encoding="utf-8") as fh:
        tmpl = fh.read()
    frozen = str(settings.get("frozen") or "").replace(";", ",").replace(" ", ",")
    ids = [x for x in frozen.split(",") if x.strip()]
    wall = str(settings.get("wall", "no")) == "yes"
    groups = []
    if ids:
        groups += [f"group fixed  id {' '.join(ids)}", "group mobile subtract all fixed",
                   "velocity fixed set 0.0 0.0 0.0", "set group fixed angmom 0.0 0.0 0.0",
                   "fix freeze fixed setforce 0.0 0.0 0.0"]
    else:
        groups.append("group mobile union all")
    if wall:
        groups.append("fix wall mobile wall/reflect zlo 0.0 zhi EDGE")
    return tmpl.format(seqspec=settings.get("seqdep") or "seqdep", salt=float(settings.get("salt") or 0.5),
                       tdamp=3.0, boundary="p p f" if wall else "p p p", groups="\n".join(groups))


def _type_map(engine: Dict[str, Any], names: List[str]) -> Dict[str, int]:
    text = (engine.get("settings", {}).get("type_map") or "").strip()
    if text:
        out = {}
        for item in text.split(","):
            key, val = item.split(":")
            out[key.strip()] = int(val)
        return out
    out = {}
    for n in names:
        out.setdefault(n, len(out) + 1)
    return out


def _box_from_lammps_data(text: str) -> Optional[List[float]]:
    box = []
    for axis in ("x", "y", "z"):
        m = re.search(rf"([-\d.eE+]+)\s+([-\d.eE+]+)\s+{axis}lo\s+{axis}hi", text)
        if not m:
            return None
        box.append(float(m.group(2)) - float(m.group(1)))
    return box


def write_native_conf(engine: Dict[str, Any], state: Dict[str, Any], out_dir: str, basename: str = "initial") -> str:
    """Write the state's structure in the engine's format; return the path."""
    name = engine["class"]
    xyz = parse_xyz(state["xyz"])
    native = state.get("native") or {}
    if native.get("content"):
        if name == "lammps":
            from infretis.tools.designer.lammpsio import dump_frame_text, looks_like_data, parse_data, parse_dump_frame

            settings = engine.get("settings", {})
            oxdna = str(settings.get("atom_style", "full")).lower() == "oxdna"
            text = native["content"]
            fname = os.path.join(out_dir, f"{basename}.lammpstrj")
            if looks_like_data(text):
                d = parse_data(text, str(settings.get("atom_style", "full")))
                if oxdna and d["quat"] is None:
                    raise ValueError(f"oxdna: the data file of state '{state['name']}' has no Ellipsoids section")
                periodic = "pp pp ff" if str(settings.get("wall", "no")) == "yes" else "pp pp pp"
                with open(fname, "w", encoding="utf-8") as fh:
                    fh.write(dump_frame_text(d["types"], d["pos"], d["vel"], d["box"],
                                             d["quat"] if oxdna else None, d["angmom"] if oxdna else None, periodic))
                return fname
            fr = parse_dump_frame(text)
            if oxdna and fr["quat"] is None:
                raise ValueError(f"oxdna: the dump frame of state '{state['name']}' has no c_quat columns")
            with open(fname, "w", encoding="utf-8") as fh:
                fh.write(dump_frame_text(fr["types"], fr["pos"], fr["vel"], fr["box"],
                                         fr["quat"] if oxdna else None, fr["angmom"] if oxdna else None,
                                         "pp pp ff" if str(settings.get("wall", "no")) == "yes" else "pp pp pp"))
            return fname
        # the user supplied the engine's own file: use it as it is
        fname = os.path.join(out_dir, native.get("name") or f"{basename}{ENGINES[name]['ext']}")
        with open(fname, "w", encoding="utf-8") as fh:
            fh.write(native["content"])
        return fname
    if ENGINES[name].get("native_required"):
        raise ValueError(f"{name}: upload the engine's own configuration file for state '{state['name']}'")
    if name == "ase":
        from ase import Atoms
        from ase.io.trajectory import Trajectory

        settings = engine.get("settings", {})
        cell = xyz["box"] or [float(x) for x in str(settings.get("cell", "20 20 20")).split()]
        atoms = Atoms(xyz["names"], positions=xyz["pos"], cell=cell, pbc=coerce({"type": "bool"}, settings.get("pbc", False)))
        atoms.set_velocities(np.zeros_like(xyz["pos"]))
        fname = os.path.join(out_dir, f"{basename}.traj")
        with Trajectory(fname, "w") as traj:
            traj.write(atoms)
        return fname
    if name in ("turtlemd", "cp2k"):
        fname = os.path.join(out_dir, f"{basename}.xyz")
        with open(fname, "w", encoding="utf-8") as fh:
            fh.write(write_xyz(xyz["names"], xyz["pos"], xyz["box"], np.zeros_like(xyz["pos"])))
        return fname
    if name == "lammps":
        from infretis.tools.designer.lammpsio import dump_frame_text, parse_data

        settings = engine.get("settings", {})
        oxdna = str(settings.get("atom_style", "full")).lower() == "oxdna"
        if oxdna:
            raise ValueError(f"oxdna: state '{state['name']}' needs a dump frame with quaternions or a data file with Ellipsoids")
        types = _type_map(engine, xyz["names"])
        data_text = engine.get("files", {}).get("lammps.data", "")
        box = xyz["box"] or _box_from_lammps_data(data_text)
        if box is None:
            raise ValueError("lammps: no box in the xyz file nor in the data file")
        lo = [0.0, 0.0, 0.0]
        if data_text:
            lo = [b[0] for b in parse_data(data_text, str(settings.get("atom_style", "full")))["box"]]
        fname = os.path.join(out_dir, f"{basename}.lammpstrj")
        tarr = np.array([types[n] for n in xyz["names"]])
        with open(fname, "w", encoding="utf-8") as fh:
            fh.write(dump_frame_text(tarr, xyz["pos"], np.zeros_like(xyz["pos"]), [[l, l + b] for l, b in zip(lo, box)]))
        return fname
    raise ValueError(f"unknown engine {name}")


def write_engine_files(engine: Dict[str, Any], input_dir: str, from_state: Optional[Dict[str, Any]] = None) -> None:
    """Write the uploaded engine input files (and the conf cp2k/gromacs need)."""
    os.makedirs(input_dir, exist_ok=True)
    for fname, content in engine.get("files", {}).items():
        with open(os.path.join(input_dir, os.path.basename(fname)), "w", encoding="utf-8") as fh:
            fh.write(content)
    if engine["class"] == "ase" and "calculator.py" not in engine.get("files", {}):
        settings = engine.get("settings", {})
        module = (settings.get("builtin_module") or "ase.calculators.lj").strip()
        klass = (settings.get("calculator_settings.class") or "LennardJones").strip()
        with open(os.path.join(input_dir, "calculator.py"), "w", encoding="utf-8") as fh:
            fh.write(
                '"""Generated by infretis-designer: built-in ASE calculator."""\n'
                f"from {module} import {klass}  # noqa: F401\n"
            )
    if engine["class"] == "lammps":
        settings = engine.get("settings", {})
        if "lammps.input" not in engine.get("files", {}):
            if str(settings.get("atom_style", "full")).lower() != "oxdna":
                raise ValueError("lammps: upload the LAMMPS input template (only the oxdna template is generated)")
            with open(os.path.join(input_dir, "lammps.input"), "w", encoding="utf-8") as fh:
                fh.write(oxdna_input_template(settings))
        # the data file (topology, masses, box) of a run comes from its start
        # state when that state was uploaded as a data file; otherwise the
        # engine's data file gets the box of the start state, so that A -> B
        # and B -> A may run in slightly different systems (e.g. box sizes)
        data_text = lammps_data_for_state(engine, from_state)
        with open(os.path.join(input_dir, "lammps.data"), "w", encoding="utf-8") as fh:
            fh.write(data_text)
    if from_state is not None and engine["class"] in ("cp2k", "gromacs"):
        write_native_conf(engine, from_state, input_dir, basename="conf")
