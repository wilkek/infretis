"""Define the engine for using LAMMPS."""

from __future__ import annotations

import io
import logging
import os
import shlex
import signal
import subprocess
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np

from infretis.classes.engines.enginebase import EngineBase
from infretis.classes.packedstore import read_frame_text
from infretis.classes.engines.engineparts import (
    ReadAndProcessOnTheFly,
    kinetic_energy,
    lammpstrj_reader,
    reset_momentum,
)

if TYPE_CHECKING:  # pragma: nocover
    from infretis.classes.formatter import FileIO
    from infretis.classes.path import Path as InfPath
    from infretis.classes.system import System

logger = logging.getLogger(__name__)  # pylint: disable=invalid-name
logger.addHandler(logging.NullHandler())


def write_lammpstrj(
    outfile: str,
    id_type: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    box: Optional[np.ndarray],
    append: bool = False,
    triclinic: bool = False,
    extra: Optional[np.ndarray] = None,
) -> None:
    """Write a LAMMPS trajectory frame in .lammpstrj format.

    This method assumes a dump format from LAMMPS of:
    `dump id type x y z vx vy vz`.

    Args:
        outfile: Path to the file to write.
        id_type:
        pos: The positions to write.
        vel: The velocities to write.
        box: The simulation box to write (if available).
        append: If True, the `outfile` will be appended to,
            otherwise, `outfile` will be overwritten.
        triclinic: If true, write in triclinic box format.
        extra: Extra per-atom columns written after the velocities,
            for oxDNA the quaternion and the angular momentum
            (see `OXDNA_EXTRA_COLUMNS`).
    """
    filemode = "a" if append else "w"
    box_header = "xy xz yz " if triclinic else ""
    with open(outfile, filemode) as writefile:
        to_write = f"ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n\
{pos.shape[0]}\nITEM: BOX BOUNDS {box_header}pp pp pp\n"

        if box is not None:
            for box_vector in box:
                to_write += " ".join(box_vector.astype(str)) + "\n"
        header = "ITEM: ATOMS id type x y z vx vy vz"
        if extra is not None:
            header += " " + OXDNA_EXTRA_COLUMNS
        to_write += header + "\n"
        if extra is None:
            extra = np.zeros((pos.shape[0], 0))
        for t, x, v, e in zip(id_type, pos, vel, extra):
            to_write += (
                " ".join(t.astype(int).astype(str))
                + " "
                + " ".join(x.astype(str))
                + " "
                + " ".join(v.astype(str))
                + ("" if e.size == 0 else " " + " ".join(e.astype(str)))
                + "\n"
            )
        writefile.write(to_write)


def read_lammpstrj_full(
    infile: str, frame: int, n_atoms: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Read a single frame from a LAMMPS trajectory, with extra columns.

    Args:
        infile: The path to the file to read.
        frame: The index of the frame to read from `infile`.
        n_atoms: The number of atoms to read.

    Returns:
        A tuple containing:
            - The id type for the particles.
            - The positions.
            - The velocities.
            - The simulation box.
            - The extra per-atom columns after the velocities (the
              quaternion and angular momentum for oxDNA, see
              `OXDNA_EXTRA_COLUMNS`), or None if there are none.

    Note:
        - The atoms are sorted according to their index, so that
            (index-based) order calculations are correct.
    """
    text = read_frame_text(infile, frame, n_atoms + 9)
    box = np.genfromtxt(io.StringIO(text), skip_header=5, max_rows=3)
    posvel = np.genfromtxt(io.StringIO(text), skip_header=9, max_rows=n_atoms)
    id_sorted = np.argsort(posvel[:, 0])
    pos = posvel[id_sorted, 2:5]
    vel = posvel[id_sorted, 5:8]
    id_type = posvel[id_sorted, :2]
    extra = None
    if posvel.shape[1] >= 8 + N_OXDNA_EXTRA:
        extra = posvel[id_sorted, 8 : 8 + N_OXDNA_EXTRA]
    return id_type, pos, vel, box, extra


def read_lammpstrj(
    infile: str, frame: int, n_atoms: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a single frame from a LAMMPS trajectory.

    Args:
        infile: The path to the file to read.
        frame: The index of the frame to read from `infile`.
        n_atoms: The number of atoms to read.

    Returns:
        A tuple containing:
            - The id type for the particles.
            - The positions.
            - The velocities.
            - The simulation box.

    Note:
        - The atoms are sorted according to their index, so that
            (index-based) order calculations are correct.
    """
    return read_lammpstrj_full(infile, frame, n_atoms)[:4]


def read_energies(filename: str) -> Dict[str, np.ndarray]:
    """Read energies from a LAMMPS log file.

    This method is used to read the thermodynamic output from a
    simulation (e.g., potential and kinetic energies).

    Args:
        filename: The path to the LAMMPS log file to read.

    Returns:
        A dictionary containing the data we found in the file.
    """
    energy_keys = []
    energy_data: Dict[str, List[Union[float, int]]] = {}
    read_energy = False
    with open(filename, encoding="utf-8") as logfile:
        for lines in logfile:
            if "Step" in lines.split():
                # Assume that this is the start of the thermo output.
                energy_keys = [i.strip() for i in lines.strip().split()]
                for key in energy_keys:
                    # Note: This will discard the previously read
                    # thermodynamic data. This is because we only want
                    # to read the final section of thermodynamic data,
                    # which, by construction of the LAMMPS input file,
                    # correspond to the output of the MD run.
                    energy_data[key] = []
                read_energy = True
                continue
            if lines.startswith("Loop time"):
                # Assume this marks the end of the thermo output.
                read_energy = False
                energy_keys = []
                continue
            if read_energy and energy_keys:
                # Assume that we are reading energies.
                try:
                    data = [float(i) for i in lines.strip().split()]
                except ValueError:
                    # Some text has snuck into the thermo output,
                    # ignore it:
                    continue
                for key, value in zip(energy_keys, data):
                    if key == "Step":
                        energy_data[key].append(int(value))
                    else:
                        energy_data[key].append(value)
    return {key: np.array(val) for key, val in energy_data.items()}


def write_for_run(
    infile: Union[str, Path],
    outfile: Union[str, Path],
    input_settings: Optional[Dict[str, Any]] = None,
) -> None:
    """Create input file to perform n steps with LAMMPS.

    Currently, we define a set of variables starting with `infretis_`
    at the beginning of the `lammps.input` template file, which are
    simply replaced in this function. See the examples for the
    `lammps.input` file structures.

    The variables to be replaced are:
        - `infretis_timestep`: the timestep.
        - `infretis_nsteps`: number of infretis steps, equals
            `path.maxlen * self.subcycles`.
        - `infretis_subcycles`: The number of subcycles
        - `infretis_initconf`: The path to the initial configuration
            for the LAMMPS simulation.
        - `infretis_name`: name of the current project
        - `infretis_lammpsdata`: The path to the LAMMPS data file.
        - `infretis_temperature`: The temperature of the simulation.

    Args:
        infile: Path to the LAMMPS input template.
        outfile: Path to the LAMMPS file to create.
        input_settings: Dictionary with the input settings to use.
    """
    if input_settings is None:
        input_settings = {}
    not_found = {key: 0 for key in input_settings.keys()}
    with open(infile) as readfile:
        with open(outfile, "w") as writefile:
            for line in readfile:
                spl = line.split()
                for var in input_settings.keys():
                    if var in spl:
                        line = line.replace(var, str(input_settings[var]))
                        # remove found item from dict
                        not_found.pop(var)

                writefile.write(line)
    # check if we found all keys
    if len(not_found.keys()) != 0:
        raise ValueError(
            "Did not find the following keys"
            + f"{not_found.keys()} in {os.path.abspath(infile)}"
        )


def get_atom_masses(lammps_data: Union[str, Path], atom_style) -> np.ndarray:
    """Read atom masses from a LAMMPS data file.

    TODO: atom style dependent!!

    Args:
        lammps_data: Path to the LAMMPS data file to read.

        atom_style: The style used in lammps. Supports 'full', 'molecular',
            'charge', 'atomic' and 'oxdna' (`hybrid bond ellipsoid oxdna`).

    Returns:
        An array with the masses read from the file.
    """
    # column of the atom type in the Atoms section
    col = {"full": 2, "molecular": 2, "charge": 1, "atomic": 1, "oxdna": 1}
    if atom_style not in col:
        raise NotImplementedError(f"Style {atom_style}' not supported yet.")
    n_atoms = 0
    n_atom_types = 0
    atom_type_masses = np.empty((0, 2))
    atoms = np.empty(0)
    with open(lammps_data) as readfile:
        for i, line in enumerate(readfile):
            spl = line.split()
            # skip empty lines
            if not spl:
                continue
            # get number of atoms
            if len(spl) == 2 and "atoms" == spl[1]:
                n_atoms = int(spl[0])
            elif len(spl) == 3 and spl[1] == "atom" and spl[2] == "types":
                n_atom_types = int(spl[0])
            elif spl and spl[0] == "Masses":
                atom_type_masses = np.genfromtxt(
                    lammps_data, skip_header=i + 1, max_rows=n_atom_types
                ).reshape(-1, 2)
            elif spl[0] == "Atoms":
                atoms = np.genfromtxt(
                    lammps_data, skip_header=i + 1, max_rows=n_atoms
                )
                # sort atoms according to index
                idx = np.argsort(atoms[:, 0])
                atoms = atoms[idx]

    # if we did not find all of the information
    if n_atoms == 0 or n_atom_types == 0:
        raise ValueError(f"Could not read atom masses from {lammps_data}. \
                         Found {n_atoms} atoms and {n_atom_types} atom_types.")

    if np.shape(atoms)[0] == 0 or np.any(np.isnan(atoms)):
        raise ValueError(f"Could not read 'Atoms' from {lammps_data}")

    if np.shape(atom_type_masses)[0] == 0 or np.any(
        np.isnan(atom_type_masses)
    ):
        raise ValueError(f"Could not read 'Masses' from {lammps_data}")

    if np.shape(atoms)[0] != n_atoms:
        msg = (
            f"Found {n_atoms} atoms but read {np.shape(atoms)[0]} "
            f"from 'Atoms' in {lammps_data}"
        )
        raise ValueError(msg)

    if np.shape(atom_type_masses)[0] != n_atom_types:
        msg = (
            f"Found {n_atom_types} atom types but read "
            f"{np.shape(atom_type_masses)[0]} from 'Masses' in {lammps_data}"
        )
        raise ValueError(msg)

    masses = np.zeros((n_atoms, 1))
    for atom_type in range(1, n_atom_types + 1):
        idx = np.where(atoms[:, col[atom_style]] == atom_type)[0]
        masses[idx] = atom_type_masses[atom_type - 1, 1]
    return masses


def shift_boxbounds(
    xyz: np.ndarray, box: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Shift positions so that the lower box bounds are 0.

    Args:
        xyz: The positions to shift.
        box: The box boundaries.

    Returns:
        A tuple containing:
            - The shifted positions.
            - A flattended version of the upper box bounds.
    """
    xyz -= box[:, 0]
    box[:, 1] -= box[:, 0]
    return xyz, box[:, 1].flatten()


# Boltzmann constant (energy units / K), and the factor that converts velocities
# drawn as sqrt(energy / (g/mol)) to the LAMMPS velocity units, for the unit
# systems that the engine supports.
#   real:  kcal/mol, Å/fs:  uconvert((u"kcal/g")^0.5, 1u"Å/fs") = 48.888...
#   metal: eV, Å/ps:        sqrt(eV/amu) = 98.2269... Å/ps
LAMMPS_UNITS = {
    "real": {"kb": 1.987204259e-3, "vel": 1.0 / 48.88821290839617},
    "metal": {"kb": 8.617333262e-5, "vel": 98.22694788464063},
    "lj": {"kb": 1.0, "vel": 1.0},
}

# Extra dump columns of the oxDNA mode (`atom_style = "oxdna"`): the
# quaternion (w, i, j, k) and the angular momentum of every nucleotide.
# They follow `vx vy vz` in the dump of the input template, which needs
# `compute quat all property/atom quatw quati quatj quatk`.
OXDNA_EXTRA_COLUMNS = (
    "c_quat[1] c_quat[2] c_quat[3] c_quat[4] angmomx angmomy angmomz"
)
N_OXDNA_EXTRA = 7


def quat_to_rotmat(quat: np.ndarray) -> np.ndarray:
    """Rotation matrices (body -> lab) of quaternions (w, i, j, k).

    The columns of a matrix are the body axes (a1, a2, a3) of the
    nucleotide, as in LAMMPS' `MathExtra::q_to_exyz`.
    """
    q = np.asarray(quat, dtype=float).reshape(-1, 4)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    rot = np.empty((q.shape[0], 3, 3))
    rot[:, 0, 0] = w * w + x * x - y * y - z * z
    rot[:, 1, 0] = 2 * (x * y + w * z)
    rot[:, 2, 0] = 2 * (x * z - w * y)
    rot[:, 0, 1] = 2 * (x * y - w * z)
    rot[:, 1, 1] = w * w - x * x + y * y - z * z
    rot[:, 2, 1] = 2 * (y * z + w * x)
    rot[:, 0, 2] = 2 * (x * z + w * y)
    rot[:, 1, 2] = 2 * (y * z - w * x)
    rot[:, 2, 2] = w * w - x * x - y * y + z * z
    return rot


def _data_sections(lines: List[str]) -> Dict[str, Tuple[int, int]]:
    """Find the sections of a LAMMPS data file.

    Returns:
        {section name: (index of the first line of the body, number of
        lines of the body)}; the body ends at the next blank line.
    """
    names = ("Atoms", "Velocities", "Ellipsoids", "Masses", "Bonds")
    sections = {}
    i = 0
    while i < len(lines):
        spl = lines[i].split()
        if spl and spl[0] in names:
            name = spl[0]
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            first = j
            while j < len(lines) and lines[j].strip():
                j += 1
            sections[name] = (first, j - first)
            i = j
        else:
            i += 1
    return sections


def read_ellipsoid_inertia(
    lammps_data: Union[str, Path], masses: np.ndarray
) -> np.ndarray:
    """Principal moments of inertia of the ellipsoids of a data file.

    Args:
        lammps_data: The data file, with an `Ellipsoids` section giving
            the three diameters of every ellipsoidal atom.
        masses: The masses of all atoms (n_atoms, 1), see
            `get_atom_masses`.

    Returns:
        An (n_atoms, 3) array with the body-frame moments of inertia
        m/5 (b^2 + c^2), m/5 (a^2 + c^2), m/5 (a^2 + b^2) for the
        semi-axes (a, b, c); zero for atoms without ellipsoid.
    """
    with open(lammps_data) as rfile:
        lines = rfile.readlines()
    sections = _data_sections(lines)
    inertia = np.zeros((masses.shape[0], 3))
    if "Ellipsoids" not in sections:
        return inertia
    first, n_lines = sections["Ellipsoids"]
    for line in lines[first : first + n_lines]:
        spl = line.split()
        idx = int(spl[0]) - 1
        a, b, c = (float(spl[k]) / 2.0 for k in (1, 2, 3))
        m = masses[idx, 0]
        inertia[idx] = m / 5.0 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
    return inertia


def write_oxdna_data(
    template: Union[str, Path],
    outfile: Union[str, Path],
    pos: np.ndarray,
    vel: np.ndarray,
    quat: np.ndarray,
    angmom: np.ndarray,
) -> None:
    """Write a LAMMPS data file holding the given oxDNA phase point.

    The template data file (`atom_style hybrid bond ellipsoid oxdna`,
    with `Atoms`, `Velocities` and `Ellipsoids` sections, as written by
    `write_data`) is copied with the positions, velocities, quaternions
    and angular momenta replaced; image flags are reset to zero. All
    other information (types, molecules, masses, shapes, bonds) is kept.
    This is how a phase point is restored, since `read_dump` cannot set
    orientations and angular momenta.
    """
    with open(template) as rfile:
        lines = rfile.readlines()
    sections = _data_sections(lines)
    for name in ("Atoms", "Velocities", "Ellipsoids"):
        if name not in sections:
            raise ValueError(f"No {name} section in {template}")
    fmt = "{:.17g}".format

    first, n_lines = sections["Atoms"]
    for k in range(first, first + n_lines):
        spl = lines[k].split()
        idx = int(spl[0]) - 1
        # id type x y z mol ellipsoidflag density [ix iy iz]
        spl[2:5] = [fmt(x) for x in pos[idx]]
        if len(spl) >= 11:
            spl[8:11] = ["0", "0", "0"]
        lines[k] = " ".join(spl) + "\n"

    first, n_lines = sections["Velocities"]
    for k in range(first, first + n_lines):
        spl = lines[k].split()
        idx = int(spl[0]) - 1
        # id vx vy vz lx ly lz
        lines[k] = (
            " ".join([spl[0]] + [fmt(x) for x in vel[idx]] + [fmt(x) for x in angmom[idx]])
            + "\n"
        )

    first, n_lines = sections["Ellipsoids"]
    for k in range(first, first + n_lines):
        spl = lines[k].split()
        idx = int(spl[0]) - 1
        # id shapex shapey shapez quatw quati quatj quatk
        spl[4:8] = [fmt(x) for x in quat[idx]]
        lines[k] = " ".join(spl) + "\n"

    with open(outfile, "w") as wfile:
        wfile.writelines(lines)


# the variables of the input template (see check_lammps_input)
LIBRARY_VARIABLES = (
    "subcycles",
    "timestep",
    "nsteps",
    "initconf",
    "name",
    "lammpsdata",
    "temperature",
    "seed",
)


def read_lammps_units(lmp_inp) -> str:
    """Return the unit style set with `units` in a LAMMPS input (default lj)."""
    units = "lj"
    with open(lmp_inp) as rfile:
        for line in rfile:
            spl = line.split("#")[0].split()
            if len(spl) >= 2 and spl[0] == "units":
                units = spl[1]
    return units


def check_lammps_input(lmp_inp, oxdna: bool = False):
    """Check that the lammps input file contains the mandatory lines.

    We only check that each string of the mandatory list is contained
    within any of the lammps input lines.

    Note that it cannot correct for exotic situations such as e.g. line breaks
    in the lammps input file.

    In oxDNA mode the phase point is restored with `read_data ${initconf}`
    (a data file the engine writes for every propagation) instead of
    `read_dump`, and the dump holds the quaternions and angular momenta.
    """
    mandatory = [
        "variable subcycles index infretis_subcycles",
        "variable timestep index infretis_timestep",
        "variable nsteps index infretis_nsteps",
        "variable initconf index infretis_initconf",
        "variable name index infretis_name",
        "variable lammpsdata index infretis_lammpsdata",
        "variable temperature index infretis_temperature",
        "variable seed index infretis_seed",
        "dump 1 all custom ${subcycles} ${name}.lammpstrj"  # nocomma
        " id type x y z vx vy vz id",
        "read_dump ${initconf} 0 x y z vx vy vz box yes",
        "thermo ${subcycles}",
        "thermo_style custom step ke pe etotal temp",
        "timestep ${timestep}",
        "run ${nsteps}",
    ]
    if oxdna:
        mandatory[8] = (
            "dump 1 all custom ${subcycles} ${name}.lammpstrj"  # nocomma
            f" id type x y z vx vy vz {OXDNA_EXTRA_COLUMNS} id"
        )
        mandatory[9] = "read_data ${initconf}"

    with open(lmp_inp) as rfile:
        for line in rfile:
            curr_cmd = " ".join(line.split())
            for i, lmp_cmd in enumerate(mandatory):
                if lmp_cmd in curr_cmd:
                    mandatory.pop(i)
        if len(mandatory) != 0:
            raise ValueError(
                f"Did not find the following commands in {lmp_inp}:\n"
                f"{mandatory}"
            )


def check_lammps_data(lmp_data):
    """Perform checks on a lammps.data file.

    E.g. to retrieve the box type (triclinic or not).
    """
    important_info = {"triclinic": False}
    with open(lmp_data) as rfile:
        for line in rfile:
            processed_line = " ".join(line.split())
            if "xy xz yz" in processed_line:
                important_info["triclinic"] = True
    return important_info


class LAMMPSEngine(EngineBase):
    """Define a engine for running MD with LAMMPS.

    TO DO:
    * Add possibility to use LAMMPS internally to modify the velocities
    such that all constraints (e.g. between bonds) are fulfilled.
    external_orderparameter : boolean

    * Velocity generation depends on units... only 'real' atm

    * Fix "exe_path" and "exe_dir", use one but not both...

    * Fix mpi in cp2k?

    * For small systems the engine is so fast that whole trajectory
    finishes before we managed to check for a crossing, leading to
    large files.

    * Make LAMMPS remove and replace commands in input
    instead of making variables. Much easier to run md with
    the same input file

    * Periodicity in LAMMPS has to take into account hi and lo box bounds:
    As of now, we subtract the lower bounds from the positions and the box
    vectors to create a regular box with 0 lower bounds. This is hard coded
    in _propagate_from() when calculating, and also in _read_configuration().

    * external_orderparameter. If this is set to true, we read
    in the orderparameter from and external file. May be useful when the
    orderparameter is calculated internally in LAMMPS for expensive
    calculations such as in nucleation, or any other fancy stuff.
    """

    def __init__(
        self,
        lmp: str,
        input_path: Union[str, Path],
        timestep: float,
        subcycles: int,
        temperature: float,
        atom_style: str = "full",
        exe_path: Path = Path(".").resolve(),
        sleep: float = 0.1,
        triclinic: bool = False,
        library: bool = False,
        lmp_args: str = "",
        frozen: Optional[List[int]] = None,
    ):
        """Initialize the LAMMPS simulation engine.

        Args:
            lmp: The name of/path to the LAMMPS executable.
            input_path: The path to the directory containing the
                LAMMPS input files.
            timestep: The MD time step to use for LAMMPS.
            subcycles: The number of subcycles to use for each
                InfRetis step.
            temperature: The temperature of the simulation. Check that
                this is specified correctly.
            atom_style: The lammps atom_style, supported values are 'full',
                'molecular', 'charge', 'atomic' and 'oxdna'. The last one
                is the oxDNA mode for `atom_style hybrid bond ellipsoid
                oxdna`: the dump and the configuration files carry the
                quaternion and angular momentum of every nucleotide
                (`OXDNA_EXTRA_COLUMNS`), phase points are restored with
                a data file (`read_data ${initconf}`), velocity
                generation draws the angular momenta from the ellipsoid
                inertia, and the order parameter gets `system.quat` and
                `system.angmom`.
            exe_path: The path to the directory where `input_path` is,
                in case `input_path` is a relative path.
            sleep: A time in seconds used for waiting between attempts to read
                the LAMMPS output.
            triclinic: Not used, the box type is read from the data file.
            library: Run LAMMPS through its Python module instead of as an
                external program. Each worker process then keeps one LAMMPS
                instance alive for all its path segments (no program start
                per segment), runs `subcycles` steps at a time and stops
                exactly at the end of the path. Needs the `lammps` Python
                module; one process per worker, so no MPI (OpenMP, KOKKOS
                or GPU packages via `lmp_args` work).
            lmp_args: Command-line arguments for the LAMMPS instance in
                library mode, e.g. "-sf omp -pk omp 4".
            frozen: Atom ids (1-based, as in LAMMPS) of atoms that are
                not integrated (e.g. a tethered nucleotide); their
                velocities and angular momenta are set to zero when
                velocities are generated.
        """
        super().__init__("LAMMPS external engine", timestep, subcycles)
        self.lmp = shlex.split(lmp)
        self.name = "lammps"
        self.sleep = sleep
        self.exe_path = exe_path
        self.input_path = (Path(exe_path) / input_path).resolve()
        self.ext = "lammpstrj"

        self.input_files = {
            "data": self.input_path / "lammps.data",
            "input": self.input_path / "lammps.input",
        }
        self.atom_style = atom_style
        self.oxdna = atom_style.lower() == "oxdna"
        check_lammps_input(self.input_files["input"], oxdna=self.oxdna)
        self.mass = get_atom_masses(self.input_files["data"], self.atom_style)
        self.n_atoms = self.mass.shape[0]
        self.inertia = (
            read_ellipsoid_inertia(self.input_files["data"], self.mass)
            if self.oxdna
            else np.zeros((self.n_atoms, 3))
        )
        self.frozen = np.array(frozen or [], dtype=int) - 1
        # check lammps.data settings for box info
        data_info = check_lammps_data(self.input_files["data"])
        self.triclinic = data_info["triclinic"]
        self.temperature = temperature
        self.units = read_lammps_units(self.input_files["input"])
        if self.units not in LAMMPS_UNITS:
            raise NotImplementedError(
                f"LAMMPS units '{self.units}' are not supported by the engine,"
                f" use one of {list(LAMMPS_UNITS)}."
            )
        self.kb = LAMMPS_UNITS[self.units]["kb"]
        self._beta = 1 / (self.kb * self.temperature)
        self.library = library
        self.lmp_args = shlex.split(lmp_args)
        self._lmp = None  # LAMMPS instance in library mode, made on first use

    def calculate_order(
        self,
        system: System,
        xyz: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        box: Optional[np.ndarray] = None,
        extra: Optional[np.ndarray] = None,
    ) -> List[float]:
        """Calculate the order parameter, see `EngineBase.calculate_order`.

        In oxDNA mode the quaternions and angular momenta of the frame
        (`extra`, the columns after the velocities, read from the
        configuration file when not given) are stored in `system.quat`
        and `system.angmom` for the order parameter.
        """
        if self.oxdna:
            if any((xyz is None, vel is None, box is None)):
                _, xyz, vel, box, extra = read_lammpstrj_full(
                    system.config[0], 0, self.n_atoms
                )
                xyz, box = shift_boxbounds(xyz, box)
            if extra is not None:
                system.quat = extra[:, :4]
                angmom = extra[:, 4:7]
                system.angmom = angmom * -1.0 if system.vel_rev else angmom
        return super().calculate_order(system, xyz=xyz, vel=vel, box=box)

    def _initial_data_file(self, name: str, initial_conf: str) -> str:
        """Write the data file that restores an oxDNA phase point.

        Returns the path of the file, which is given to the input
        template as `infretis_initconf` (read with `read_data`).
        """
        _, pos, vel, _, extra = read_lammpstrj_full(
            initial_conf, 0, self.n_atoms
        )
        if extra is None:
            raise ValueError(
                f"No quaternions and angular momenta in {initial_conf}; "
                f"the oxDNA mode needs the columns {OXDNA_EXTRA_COLUMNS}."
            )
        data_file = os.path.join(self.exe_dir, f"{name}_init.data")
        write_oxdna_data(
            self.input_files["data"], data_file, pos, vel, extra[:, :4], extra[:, 4:7]
        )
        return data_file

    def _propagate_from(
        self,
        name: str,
        path: InfPath,
        system: System,
        ens_set: Dict[str, Any],
        msg_file: FileIO,
        reverse: bool = False,
    ) -> Tuple[bool, str]:
        if self.library:
            return self._propagate_from_library(
                name, path, system, ens_set, msg_file, reverse=reverse
            )
        status = f"propagating with LAMMPS (reverse = {reverse})"
        interfaces = ens_set["interfaces"]
        logger.debug(status)
        success = False
        left, _, right = interfaces
        initial_conf = system.config[0]

        # shift box such that lower bounds are zero
        order = self.calculate_order(system)
        msg_file.write(
            f'# Initial order parameter: {" ".join([str(i) for i in order])}'
        )

        traj_file = os.path.join(self.exe_dir, f"{name}.{self.ext}")
        msg_file.write(f"# Trajectory file is: {traj_file}")
        # the settings we need to write in the lammps input
        if hasattr(self, "rgen"):
            seed = self.rgen.integers(0, 1e7)
        else:
            raise ValueError("Missing random generator!")
        init_data = (
            self._initial_data_file(name, initial_conf) if self.oxdna else None
        )
        input_settings = {
            "infretis_timestep": self.timestep,
            "infretis_nsteps": path.maxlen * self.subcycles,
            "infretis_subcycles": self.subcycles,
            "infretis_initconf": init_data or initial_conf,
            "infretis_name": name,
            "infretis_lammpsdata": self.input_files["data"],
            "infretis_temperature": self.temperature,
            "infretis_seed": seed,
        }
        # write the file run.input from lammps input template
        run_input = os.path.join(self.exe_dir, "run.inp")
        write_for_run(self.input_files["input"], run_input, input_settings)
        # command to run lammps
        cmd = self.lmp + ["-i", run_input]
        out_name = os.path.join(self.exe_dir, "stdout.txt")
        err_name = os.path.join(self.exe_dir, "stderr.txt")
        cwd = self.exe_dir
        cmd2 = " ".join(cmd)
        # fire off lammps
        return_code = None
        lammps_was_terminated = False
        step_nr = 0
        with open(out_name, "wb") as fout, open(err_name, "wb") as ferr:
            exe = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=fout,
                stderr=ferr,
                shell=False,
                cwd=cwd,
                preexec_fn=os.setsid,
            )
            # wait for trajectories to appear
            while not os.path.exists(traj_file):
                sleep(self.sleep)
                if exe.poll() is not None:
                    logger.debug("LAMMPS execution stopped")
                    break

            # LAMMPS may have finished after last processing the files
            # or it may have crashed without writing to the files
            if exe.poll() is None or exe.returncode == 0:
                traj_reader = ReadAndProcessOnTheFly(
                    traj_file, lammpstrj_reader
                )
                # start reading on the fly as LAMMPS is still running
                # if it stops, perform one more iteration to read
                # the remaining content in the files.
                iterations_after_stop = 0
                step_nr = 0
                trajectory: list[np.ndarray] = []
                box_trajectory: list[np.ndarray] = []
                while exe.poll() is None or iterations_after_stop <= 1:
                    # we may still have some data in the trajectory
                    # so use += here
                    frames = traj_reader.read_and_process_content()
                    trajectory += frames[0]
                    box_trajectory += frames[1]
                    # loop over the frames that are ready
                    for frame in range(len(trajectory)):
                        posvel = trajectory.pop(0)
                        box = box_trajectory.pop(0)
                        pos = posvel[:, :3]
                        vel = posvel[:, 3:6]
                        extra = posvel[:, 6:] if self.oxdna else None
                        # shift the box bounds
                        pos, box = shift_boxbounds(pos, box)
                        # calculate order, check for crossings, etc
                        order = self.calculate_order(
                            system, xyz=pos, vel=vel, box=box, extra=extra
                        )
                        msg_file.write(
                            f'{step_nr} {" ".join([str(j) for j in order])}'
                        )
                        snapshot = {
                            "order": order,
                            "config": (traj_file, step_nr),
                            "vel_rev": reverse,
                        }
                        phase_point = self.snapshot_to_system(system, snapshot)
                        status, success, stop = self.add_to_path(
                            path, phase_point, left, right
                        )
                        if stop:
                            # process may have terminated since we last checked
                            if exe.poll() is None:
                                logger.debug("Terminating LAMMPS execution")
                                os.killpg(os.getpgid(exe.pid), signal.SIGTERM)
                                # wait for process to die, necessary for mpi
                                exe.wait(timeout=360)
                            logger.debug(
                                "LAMMPS propagation ended at %i. Reason: %s",
                                step_nr,
                                status,
                            )
                            # exit while loop without reading additional data
                            iterations_after_stop = 2
                            lammps_was_terminated = True
                            break

                        step_nr += 1
                    sleep(self.sleep)
                    # if LAMMPS finished, we run one more loop
                    if exe.poll() is not None and iterations_after_stop <= 1:
                        iterations_after_stop += 1

            return_code = exe.returncode
            if return_code != 0 and not lammps_was_terminated:
                logger.error(
                    "Execution of external program (%s) failed!",
                    self.description,
                )
                logger.error("Attempted command: %s", cmd2)
                logger.error("Execution directory: %s", cwd)
                logger.error(
                    "Return code from external program: %i", return_code
                )
                logger.error("STDOUT, see file: %s", out_name)
                logger.error("STDERR, see file: %s", err_name)
                msg = (
                    f"Execution of external program ({self.description}) "
                    f"failed with command:\n {cmd2}.\n"
                    f"Return code: {return_code}"
                )
                raise RuntimeError(msg)
        if (return_code is not None) and (
            return_code == 0 or lammps_was_terminated
        ):
            self._removefile(out_name)
            self._removefile(err_name)

        msg_file.write("# Propagation done.")
        energy_file = os.path.join(self.exe_dir, "log.lammps")
        msg_file.write(f"# Reading energies from: {energy_file}")
        energy = read_energies(energy_file)
        end = (step_nr + 1) * self.subcycles
        ekin: Union[np.ndarray, list[float]] = energy.get("KinEng", [])
        vpot: Union[np.ndarray, list[float]] = energy.get("PotEng", [])
        etot: Union[np.ndarray, list[float]] = energy.get("TotEng", [])
        temp: Union[np.ndarray, list[float]] = energy.get("Temp", [])
        path.update_energies(ekin[:end], vpot[:end], etot[:end], temp[:end])
        self._removefile(run_input)
        if init_data is not None:
            self._removefile(init_data)
        return success, status

    def _get_lammps(self):
        """The LAMMPS instance of this (worker) process, created on first use."""
        if self._lmp is None:
            from lammps import lammps  # pylint: disable=import-outside-toplevel

            self._lmp = lammps(
                cmdargs=["-log", "none", "-screen", "none"] + self.lmp_args
            )
        return self._lmp

    max_consecutive_errors = 10

    def _propagate_from_library(
        self,
        name: str,
        path: InfPath,
        system: System,
        ens_set: Dict[str, Any],
        msg_file: FileIO,
        reverse: bool = False,
    ) -> Tuple[bool, str]:
        """Propagate with a LAMMPS instance that is kept alive.

        For every path segment the instance is cleared and the input
        template is run with `run 0`, which sets up the system from the
        initial configuration and writes frame 0 with the template's dump
        command. Then `subcycles` steps are run at a time; each run writes
        one frame, which is read and added to the path, until the path is
        complete. The energies are taken from the thermo output of LAMMPS
        (keywords ke, pe, etotal and temp).
        """
        status = f"propagating with LAMMPS library (reverse = {reverse})"
        logger.debug(status)
        success = False
        left, _, right = ens_set["interfaces"]
        initial_conf = system.config[0]
        order = self.calculate_order(system)
        msg_file.write(
            f'# Initial order parameter: {" ".join([str(i) for i in order])}'
        )
        traj_file = os.path.join(self.exe_dir, f"{name}.{self.ext}")
        msg_file.write(f"# Trajectory file is: {traj_file}")
        if not hasattr(self, "rgen"):
            raise ValueError("Missing random generator!")
        init_data = (
            self._initial_data_file(name, initial_conf) if self.oxdna else None
        )
        input_settings = {
            "infretis_timestep": self.timestep,
            "infretis_nsteps": 0,
            "infretis_subcycles": self.subcycles,
            "infretis_initconf": init_data or initial_conf,
            "infretis_name": name,
            "infretis_lammpsdata": self.input_files["data"],
            "infretis_temperature": self.temperature,
            "infretis_seed": self.rgen.integers(0, 1e7),
        }
        run_input = os.path.join(self.exe_dir, "run.inp")
        write_for_run(self.input_files["input"], run_input, input_settings)

        lmp = self._get_lammps()
        ekin, vpot, etot, temp = [], [], [], []
        step_nr = 0
        cwd = os.getcwd()
        # relative file names of the template (dump, data) as for the
        # external program, which runs in exe_dir
        os.chdir(self.exe_dir)
        try:
            lmp.command("clear")
            # `clear` keeps variables, and an index variable that exists is
            # not redefined, so remove the ones of the previous segment
            for var in LIBRARY_VARIABLES:
                lmp.command(f"variable {var} delete")
            lmp.file(run_input)
            traj_reader = ReadAndProcessOnTheFly(traj_file, lammpstrj_reader)
            stop = False
            while not stop:
                frames, boxes = traj_reader.read_and_process_content()
                if len(frames) != 1:
                    raise RuntimeError(
                        f"Expected one new frame in {traj_file} after "
                        f"{step_nr} phase points, found {len(frames)}. "
                        "The dump interval should be ${subcycles}."
                    )
                pos, box = shift_boxbounds(frames[0][:, :3], boxes[0])
                vel = frames[0][:, 3:6]
                extra = frames[0][:, 6:] if self.oxdna else None
                ekin.append(lmp.get_thermo("ke"))
                vpot.append(lmp.get_thermo("pe"))
                etot.append(lmp.get_thermo("etotal"))
                temp.append(lmp.get_thermo("temp"))
                try:
                    order = self.calculate_order(
                        system, xyz=pos, vel=vel, box=box, extra=extra
                    )
                except Exception as err:  # pylint: disable=broad-except
                    if not getattr(err, "reject", False):
                        raise
                    # the order parameter's guard refuses this frame: the
                    # trial is rejected (status UNP), the run goes on
                    status = f"rejected by the order parameter: {err}"
                    path.rejected_by = str(err)
                    logger.warning("%s: %s", name, status)
                    msg_file.write(f"# {status}")
                    success, stop = False, True
                    break
                msg_file.write(f'{step_nr} {" ".join([str(j) for j in order])}')
                snapshot = {
                    "order": order,
                    "config": (traj_file, step_nr),
                    "vel_rev": reverse,
                }
                phase_point = self.snapshot_to_system(system, snapshot)
                status, success, stop = self.add_to_path(
                    path, phase_point, left, right
                )
                if not stop:
                    lmp.command(f"run {self.subcycles} pre no post no")
                    step_nr += 1
            logger.debug(
                "LAMMPS propagation ended at %i. Reason: %s", step_nr, status
            )
            # closes (and flushes) the dump files of this segment
            lmp.command("clear")
            self._consecutive_errors = 0
        except Exception as err:
            # the instance may be in an undefined state, start a new one next time
            try:
                lmp.close()
            except Exception:  # pylint: disable=broad-except
                pass
            self._lmp = None
            from infretis.classes.diskspace import is_disk_full  # pylint: disable=import-outside-toplevel

            # a full disk is not the engine's fault: the main process discards
            # unused data and waits (SpaceGuard), it does not count here
            if not is_disk_full(err):
                self._consecutive_errors = getattr(self, "_consecutive_errors", 0) + 1
            msg = (
                f"LAMMPS (library) failed for {name} at phase point "
                f"{step_nr}: {err}"
            )
            if getattr(self, "_consecutive_errors", 0) > self.max_consecutive_errors:
                raise RuntimeError(msg + " (too many consecutive failures)") from err
            # a failed propagation rejects the move (status ERR) instead of
            # ending the run; after max_consecutive_errors failures in a row
            # it is treated as a real problem
            logger.error("%s -> move rejected (%i in a row)", msg, getattr(self, "_consecutive_errors", 0))
            path.rejected_by = msg
            os.chdir(cwd)
            return False, msg
        finally:
            os.chdir(cwd)
        msg_file.write("# Propagation done.")
        path.update_energies(ekin, vpot, etot, temp)
        self._removefile(run_input)
        if init_data is not None:
            self._removefile(init_data)
        return success, status

    def _extract_frame(self, traj_file: str, idx: int, out_file: str) -> None:
        """Extract a frame from a trajectory to a new file."""
        id_type, pos, vel, box, extra = read_lammpstrj_full(
            traj_file, idx, self.n_atoms
        )
        write_lammpstrj(
            out_file, id_type, pos, vel, box, triclinic=self.triclinic,
            extra=extra if self.oxdna else None,
        )

    def _read_configuration(
        self, filename: str
    ) -> Tuple[
        np.ndarray, np.ndarray, Optional[np.ndarray], Optional[list[str]]
    ]:
        """Read a configuration (a single frame trajectory)."""
        id_type, pos, vel, box = read_lammpstrj(filename, 0, self.n_atoms)
        pos, box = shift_boxbounds(pos, box)
        return pos, vel, box, None

    def _reverse_velocities(self, filename: str, outfile: str) -> None:
        """Reverse the velocities (and angular momenta) of a configuration."""
        id_type, pos, vel, box, extra = read_lammpstrj_full(
            filename, 0, self.n_atoms
        )
        vel *= -1.0
        if extra is not None and self.oxdna:
            extra[:, 4:7] *= -1.0
        write_lammpstrj(
            outfile, id_type, pos, vel, box, triclinic=self.triclinic,
            extra=extra if self.oxdna else None,
        )

    def _kinetic_energy(
        self, vel: np.ndarray, extra: Optional[np.ndarray] = None
    ) -> float:
        """Kinetic energy (LAMMPS energy units) for velocities in LAMMPS units.

        In oxDNA mode the rotational kinetic energy of the angular
        momenta in `extra` (quaternion and angular momentum columns)
        is included.
        """
        scale = LAMMPS_UNITS[self.units]["vel"]
        kin = kinetic_energy(vel, self.mass)[0] / scale**2
        if self.oxdna and extra is not None:
            kin += self._rotational_energy(extra[:, :4], extra[:, 4:7])
        return kin

    def _rotational_energy(self, quat: np.ndarray, angmom: np.ndarray) -> float:
        """Rotational kinetic energy 1/2 sum_k L_k^2 / I_k (body frame)."""
        rot = quat_to_rotmat(quat)
        # lab -> body: multiply with the transpose
        l_body = np.einsum("nji,nj->ni", rot, angmom)
        has = self.inertia > 0
        return 0.5 * float(np.sum(l_body[has] ** 2 / self.inertia[has]))

    def _draw_angular_momenta(self, quat: np.ndarray) -> np.ndarray:
        """Draw angular momenta (lab frame) from the Maxwell-Boltzmann
        distribution for the ellipsoid inertia at the engine temperature."""
        sigma = np.sqrt(self.inertia / self._beta)
        l_body = self.rgen.normal(loc=0.0, scale=1.0, size=sigma.shape) * sigma
        rot = quat_to_rotmat(quat)
        return np.einsum("nij,nj->ni", rot, l_body)

    def modify_velocities(
        self, system: System, vel_settings: Dict[str, Any]
    ) -> Tuple[float, float]:
        """Modify the velocities of all particles.

        Args:
            system: The system whose particle velocities are to be modified.
            vel_settings: A dict containing
                'zero_momentum': boolean, if true we reset the linear momentum
                  to zero after generating velocities internally.

        Returns:
            A tuple containing:
                - dek: The change in kinetic energy as a result of
                    the velocity modification.
                - kin_new: The new kinetic energy of the system.

        Note:
            This method does **not** take care of constraints.
        """
        mass = self.mass
        # velocities drawn with masses in g/mol and kT in energy units are in
        # sqrt(energy/(g/mol)); convert them to the LAMMPS velocity units
        scale = LAMMPS_UNITS[self.units]["vel"]
        pos = self.dump_frame(system)
        id_type, xyz, vel, box, extra = read_lammpstrj_full(
            pos, 0, self.n_atoms
        )
        if not self.oxdna:
            extra = None
        kin_old = self._kinetic_energy(vel, extra)
        vel, _ = self.draw_maxwellian_velocities(vel, mass, self.beta)
        vel *= scale
        # reset momentum is not the default in LAMMPS
        if vel_settings.get("zero_momentum", False):
            vel = reset_momentum(vel, mass)
        if extra is not None:
            extra = extra.copy()
            extra[:, 4:7] = self._draw_angular_momenta(extra[:, :4])
        if self.frozen.size:
            vel[self.frozen] = 0.0
            if extra is not None:
                extra[self.frozen, 4:7] = 0.0

        conf_out = os.path.join(self.exe_dir, f"genvel.{self.ext}")
        write_lammpstrj(
            conf_out, id_type, xyz, vel, box, triclinic=self.triclinic,
            extra=extra,
        )
        kin_new = self._kinetic_energy(vel, extra)
        system.config = (conf_out, 0)
        system.ekin = kin_new
        if kin_old == 0.0:
            dek = float("inf")
            logger.debug(
                "Kinetic energy not found for previous point."
                "\n(This happens when the initial configuration "
                "does not contain energies.)"
            )
        else:
            dek = kin_new - kin_old
        return dek, kin_new

    def set_mdrun(self, md_items: Dict[str, Any]) -> None:
        """Set the executional directory for workers."""
        self.exe_dir = md_items["exe_dir"]
