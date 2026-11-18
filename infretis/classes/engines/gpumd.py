"""Define the engine for using GPUMD (https://gpumd.org).

The engine works like the LAMMPS engine: for every path segment GPUMD is started
once and asked for the maximum number of steps (``path.maxlen * subcycles``).
GPUMD writes every ``subcycles``-th frame to the trajectory with ``dump_xyz``,
which it flushes after each frame. The engine reads the frames while GPUMD is
running, calculates the order parameter and adds the phase points to the path,
and kills GPUMD as soon as the path is complete (an interface is crossed or the
maximum length is reached).

GPUMD only writes a frame after a step, never the starting configuration. As
``dump_xyz`` appends to an existing file, the engine writes the initial
configuration as frame 0 of the trajectory before GPUMD starts, so that the
trajectory has the same layout as for the other engines (phase point ``i`` is
frame ``i``).

Input: ``input_path`` contains a GPUMD ``run.in`` template with the potential(s)
and the integrator (e.g. ``ensemble nve``) and anything else to add to the run.
The engine appends ``time_step``, ``dump_xyz`` and ``run``, so these (and
``velocity``, which would overwrite the velocities of the initial
configuration) must not be in the template. The string ``infretis_temperature``
in the template is replaced by the engine temperature. Configurations are
extended xyz files (positions in Å, velocities in Å/fs), and the masses are
written to ``model.xyz`` so that GPUMD and infretis use the same masses.

Units: eV, Å, fs and amu, as in GPUMD.

Several GPUs: if ``[runner] wmdrun`` is given, the entry of a worker is used as
``CUDA_VISIBLE_DEVICES`` for its GPUMD runs (e.g. ``wmdrun = ["0", "1", "0", "1"]``
for four workers on two GPUs). Workers can share a GPU.

Optionally (``check_structure = true``), the engine calls
``order_function.check(positions, cell)`` for every phase point when the order
parameter class has such a method. A non-empty list of problems ends the path
with status ``"UNP"`` (unphysical), which infretis rejects; an order parameter
attribute ``max_temperature`` (K) is checked in the same way.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
from ase.data import atomic_masses, atomic_numbers

from infretis.classes.engines.enginebase import EngineBase
from infretis.classes.engines.engineparts import (
    ReadAndProcessOnTheFly,
    kinetic_energy,
    reset_momentum,
)

if TYPE_CHECKING:  # pragma: nocover
    from infretis.classes.formatter import FileIO
    from infretis.classes.path import Path as InfPath
    from infretis.classes.system import System

logger = logging.getLogger(__name__)  # pylint: disable=invalid-name
logger.addHandler(logging.NullHandler())

# sqrt(eV/amu) in Å/fs, and amu*(Å/fs)^2 in eV
VEL_UNIT = np.sqrt(1.602176634e-19 / 1.66053906660e-27) * 1e-5
EKIN_UNIT = 1.0 / VEL_UNIT**2
KB = 8.617333262e-5  # eV/K

# keywords that the engine writes itself
RESERVED = ("time_step", "dump_xyz", "run", "velocity")

_KEY_VALUE = re.compile(r'(\w+)=("[^"]*"|\S+)')


def _parse_header(header: str) -> Dict[str, str]:
    """Return the key=value pairs of an extended xyz comment line."""
    return {k.lower(): v.strip('"') for k, v in _KEY_VALUE.findall(header)}


def _parse_frame(header: str, body: List[str]) -> Dict[str, Any]:
    """Convert the lines of one extended xyz frame to a dict.

    Returns a dict with ``species`` (list), ``cell`` (3x3, rows are the
    lattice vectors), ``energy`` (float or None) and the per-atom columns
    of ``Properties`` (e.g. ``pos``, ``vel``, ``forces``) as arrays.
    """
    info = _parse_header(header)
    n_atoms = len(body)
    tokens = np.array(" ".join(body).split()).reshape(n_atoms, -1)
    frame: Dict[str, Any] = {
        "species": tokens[:, 0].tolist(),
        "cell": np.array(info["lattice"].split(), dtype=float).reshape(3, 3),
        "energy": float(info["energy"]) if "energy" in info else None,
    }
    props = info["properties"].split(":")
    col = 0
    for name, _, ncol in zip(props[0::3], props[1::3], props[2::3]):
        ncol = int(ncol)
        if name != "species":
            frame[name] = tokens[:, col : col + ncol].astype(float)
        col += ncol
    return frame


def gpumd_xyz_reader(reader_class: ReadAndProcessOnTheFly) -> List[Dict[str, Any]]:
    """Read the complete frames written since the last call.

    A frame is only returned when all its lines (with their newline) are
    in the file, and the file position is then moved past it, so frames
    that GPUMD is still writing are read in a later call.
    """
    frames: List[Dict[str, Any]] = []
    fobj = reader_class.file_object
    if fobj is None:
        return frames
    while True:
        line = fobj.readline()
        if not line.endswith("\n"):
            return frames
        if not line.strip():
            reader_class.current_position = fobj.tell()
            continue
        n_atoms = int(line)
        header = fobj.readline()
        if not header.endswith("\n"):
            return frames
        body = []
        for _ in range(n_atoms):
            atom_line = fobj.readline()
            if not atom_line.endswith("\n"):
                return frames
            body.append(atom_line)
        frames.append(_parse_frame(header, body))
        reader_class.previous_position = reader_class.current_position
        reader_class.current_position = fobj.tell()


def read_gpumd_xyz(filename: Union[str, Path], index: int = 0) -> Dict[str, Any]:
    """Read frame ``index`` of an extended xyz file (all frames have the same size)."""
    with open(filename) as rfile:
        n_atoms = int(rfile.readline())
        rfile.seek(0)
        for _ in range(index * (n_atoms + 2)):
            if not rfile.readline():
                raise IndexError(f"{filename} has no frame {index}")
        rfile.readline()
        header = rfile.readline()
        body = [rfile.readline() for _ in range(n_atoms)]
    if not header or not body[-1].endswith("\n"):
        raise IndexError(f"{filename} has no complete frame {index}")
    return _parse_frame(header, body)


def write_gpumd_xyz(
    filename: Union[str, Path],
    species: List[str],
    pos: np.ndarray,
    vel: np.ndarray,
    cell: np.ndarray,
    energy: Optional[float] = None,
    mass: Optional[np.ndarray] = None,
    append: bool = False,
) -> None:
    """Write one frame as extended xyz in the format GPUMD reads and writes.

    Args:
        filename: The file to write.
        species: The chemical symbols.
        pos: Positions (Å).
        vel: Velocities (Å/fs).
        cell: The lattice vectors as rows (Å).
        energy: The potential energy (eV), written to the header if given.
        mass: Masses (amu); if given, a mass column is written (model.xyz).
        append: Append to the file instead of overwriting it.
    """
    props = "species:S:1:pos:R:3" + (":mass:R:1" if mass is not None else "")
    props += ":vel:R:3"
    lattice = " ".join(f"{x:.17g}" for x in np.asarray(cell).ravel())
    header = f'pbc="T T T" Lattice="{lattice}"'
    if energy is not None and np.isfinite(energy):
        header += f" energy={energy:.17g}"
    lines = [f"{len(species)}\n", f"{header} Properties={props}\n"]
    for i, sym in enumerate(species):
        cols = [f"{x:.17g}" for x in pos[i]]
        if mass is not None:
            cols.append(f"{mass[i]:.17g}")
        cols += [f"{v:.17g}" for v in vel[i]]
        lines.append(f"{sym} {' '.join(cols)}\n")
    with open(filename, "a" if append else "w") as wfile:
        wfile.write("".join(lines))


def box_from_cell(cell: np.ndarray) -> np.ndarray:
    """Box as used by the order parameters: the lengths for an orthorhombic
    cell, otherwise the full 3x3 matrix (rows are the lattice vectors)."""
    cell = np.asarray(cell, dtype=float)
    if np.allclose(cell, np.diag(np.diagonal(cell))):
        return np.diagonal(cell).copy()
    return cell.copy()


class GPUMDEngine(EngineBase):
    """Run the MD with GPUMD, reading the trajectory on the fly."""

    def __init__(
        self,
        timestep: float,
        subcycles: int,
        temperature: float,
        gpumd: str = "gpumd",
        input_path: Union[str, Path] = "gpumd_input",
        exe_path: Union[str, Path] = Path(".").resolve(),
        sleep: float = 0.05,
        masses: Optional[Dict[str, float]] = None,
        check_structure: bool = False,
    ):
        """Initialize the GPUMD engine.

        Args:
            timestep: The time step (fs).
            subcycles: The number of MD steps between two phase points.
            temperature: The temperature (K), used for drawing velocities
                and for ``infretis_temperature`` in the template.
            gpumd: The GPUMD command (may include arguments).
            input_path: The directory with the ``run.in`` template.
            exe_path: The directory that a relative ``input_path`` is relative to.
            sleep: Seconds between two reads of the trajectory.
            masses: Masses (amu) per chemical symbol that replace the ASE
                values, e.g. ``{H = 1.008}``.
            check_structure: Call ``order_function.check`` (if it exists)
                for every phase point and end the path with status UNP when
                it reports problems.
        """
        super().__init__("GPUMD external engine", timestep, subcycles)
        self.gpumd = shlex.split(gpumd)
        self.name = "gpumd"
        self.ext = "xyz"
        self.sleep = sleep
        self.exe_path = exe_path
        self.input_path = (Path(exe_path) / input_path).resolve()
        self.input_files = {"input": self.input_path / "run.in"}
        self.template = self._read_template(self.input_files["input"])
        self.temperature = temperature
        self.kb = KB
        self._beta = 1.0 / (self.kb * self.temperature)
        self.masses = dict(masses or {})
        self.check_structure = check_structure
        self.cuda_devices: Optional[str] = None

    @staticmethod
    def _read_template(filename: Path) -> str:
        """Read the run.in template and check that it leaves the reserved keywords to us."""
        lines = []
        with open(filename) as rfile:
            for line in rfile:
                spl = line.split("#")[0].split()
                if spl and spl[0] in RESERVED:
                    raise ValueError(
                        f"{filename}: '{spl[0]}' is set by the GPUMD engine, "
                        "remove it from the template."
                    )
                lines.append(line.rstrip("\n"))
        if not any(l.split()[:1] == ["potential"] for l in lines):
            raise ValueError(f"{filename}: no 'potential' in the template.")
        return "\n".join(lines) + "\n"

    def _mass(self, species: List[str]) -> np.ndarray:
        """Masses (amu) for the chemical symbols."""
        return np.array(
            [
                self.masses.get(s, atomic_masses[atomic_numbers[s]])
                for s in species
            ]
        )

    def _energies(self, frame: Dict[str, Any], mass: np.ndarray) -> Tuple[float, float, float, float]:
        """Kinetic, potential and total energy (eV) and temperature (K) of a frame."""
        ekin = kinetic_energy(frame["vel"], mass)[0] * EKIN_UNIT
        vpot = frame["energy"] if frame["energy"] is not None else np.nan
        temp = 2.0 * ekin / (3 * len(mass) * self.kb)
        return ekin, vpot, ekin + vpot, temp

    def _structure_problems(self, frame: Dict[str, Any], mass: np.ndarray) -> List[str]:
        """Problems that ``order_function.check`` (and max_temperature) report for a frame."""
        problems: List[str] = []
        if not np.isfinite(frame["pos"]).all() or not np.isfinite(frame["vel"]).all():
            return ["non-finite positions or velocities"]
        t_max = getattr(self.order_function, "max_temperature", None)
        if t_max is not None:
            temp = self._energies(frame, mass)[3]
            if temp > t_max:
                problems.append(f"temperature {temp:.0f} K (> {t_max:.0f})")
        if hasattr(self.order_function, "check"):
            problems += list(self.order_function.check(frame["pos"], frame["cell"]) or [])
        return problems

    def _propagate_from(
        self,
        name: str,
        path: InfPath,
        system: System,
        ens_set: Dict[str, Any],
        msg_file: FileIO,
        reverse: bool = False,
    ) -> Tuple[bool, str]:
        status = f"propagating with GPUMD (reverse = {reverse})"
        logger.debug(status)
        success = False
        left, _, right = ens_set["interfaces"]
        initial_conf = system.config[0]

        frame0 = read_gpumd_xyz(initial_conf, 0)
        order = self.calculate_order(
            system, xyz=frame0["pos"], vel=frame0["vel"], box=box_from_cell(frame0["cell"])
        )
        msg_file.write(
            f'# Initial order parameter: {" ".join([str(i) for i in order])}'
        )
        traj_file = os.path.join(self.exe_dir, f"{name}.{self.ext}")
        msg_file.write(f"# Trajectory file is: {traj_file}")
        species = frame0["species"]
        mass = self._mass(species)

        # GPUMD runs in its own directory (it writes model.xyz, run.in, thermo files there)
        run_dir = os.path.join(self.exe_dir, "gpumd_run")
        shutil.rmtree(run_dir, ignore_errors=True)
        os.makedirs(run_dir)
        write_gpumd_xyz(
            os.path.join(run_dir, "model.xyz"), species, frame0["pos"],
            frame0["vel"], frame0["cell"], mass=mass,
        )
        # phase point 0; GPUMD appends the following frames
        write_gpumd_xyz(
            traj_file, species, frame0["pos"], frame0["vel"], frame0["cell"],
            energy=frame0["energy"],
        )
        template = self.template.replace("infretis_temperature", str(self.temperature))
        with open(os.path.join(run_dir, "run.in"), "w") as wfile:
            wfile.write(template)
            wfile.write(f"time_step {self.timestep}\n")
            wfile.write(
                f"dump_xyz {self.subcycles} {os.path.abspath(traj_file)} "
                "velocity force precision double\n"
            )
            wfile.write(f"run {path.maxlen * self.subcycles}\n")

        env = os.environ.copy()
        if self.cuda_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.cuda_devices
        out_name = os.path.join(run_dir, "stdout.txt")
        err_name = os.path.join(run_dir, "stderr.txt")
        cmd2 = " ".join(self.gpumd)
        gpumd_was_terminated = False
        unphysical = False
        step_nr = 0
        ekin, vpot, etot, temp = [], [], [], []
        with open(out_name, "wb") as fout, open(err_name, "wb") as ferr:
            exe = subprocess.Popen(
                self.gpumd,
                stdin=subprocess.PIPE,
                stdout=fout,
                stderr=ferr,
                shell=False,
                cwd=run_dir,
                env=env,
                preexec_fn=os.setsid,
            )
            traj_reader = ReadAndProcessOnTheFly(traj_file, gpumd_xyz_reader)
            # read while GPUMD runs; when it has stopped, read once more
            # to get the frames written after the last read
            iterations_after_stop = 0
            while exe.poll() is None or iterations_after_stop <= 1:
                for frame in traj_reader.read_and_process_content():
                    if self.check_structure:
                        problems = self._structure_problems(frame, mass)
                        if problems:
                            msg_file.write(
                                f"# Unphysical structure at phase point {step_nr}, "
                                f"path rejected: {'; '.join(problems)}"
                            )
                            logger.warning(
                                "GPUMD path %s unphysical at phase point %i: %s",
                                name, step_nr, "; ".join(problems),
                            )
                            status, success, stop = "UNP", False, True
                            unphysical = True
                    if not unphysical:
                        order = self.calculate_order(
                            system, xyz=frame["pos"], vel=frame["vel"],
                            box=box_from_cell(frame["cell"]),
                        )
                        msg_file.write(
                            f'{step_nr} {" ".join([str(j) for j in order])}'
                        )
                        for lst, val in zip(
                            (ekin, vpot, etot, temp), self._energies(frame, mass)
                        ):
                            lst.append(val)
                        snapshot = {
                            "order": order,
                            "config": (traj_file, step_nr),
                            "vel_rev": reverse,
                        }
                        phase_point = self.snapshot_to_system(system, snapshot)
                        status, success, stop, _ = self.add_to_path(
                            path, phase_point, left, right
                        )
                    if stop:
                        if exe.poll() is None:
                            logger.debug("Terminating GPUMD execution")
                            os.killpg(os.getpgid(exe.pid), signal.SIGTERM)
                            exe.wait(timeout=360)
                        logger.debug(
                            "GPUMD propagation ended at %i. Reason: %s",
                            step_nr, status,
                        )
                        iterations_after_stop = 2
                        gpumd_was_terminated = True
                        break
                    step_nr += 1
                if gpumd_was_terminated:
                    break
                sleep(self.sleep)
                if exe.poll() is not None and iterations_after_stop <= 1:
                    iterations_after_stop += 1

            return_code = exe.returncode
            if return_code != 0 and not gpumd_was_terminated:
                logger.error("Execution of external program (%s) failed!", self.description)
                logger.error("Attempted command: %s", cmd2)
                logger.error("Execution directory: %s", run_dir)
                logger.error("Return code from external program: %i", return_code)
                logger.error("STDOUT, see file: %s", out_name)
                logger.error("STDERR, see file: %s", err_name)
                raise RuntimeError(
                    f"Execution of external program ({self.description}) "
                    f"failed with command:\n {cmd2}.\nReturn code: {return_code}"
                )
        msg_file.write("# Propagation done.")
        path.update_energies(ekin, vpot, etot, temp)
        return success, status

    def _extract_frame(self, traj_file: str, idx: int, out_file: str) -> None:
        """Extract a frame from a trajectory to a new file."""
        frame = read_gpumd_xyz(traj_file, idx)
        write_gpumd_xyz(
            out_file, frame["species"], frame["pos"], frame["vel"],
            frame["cell"], energy=frame["energy"],
        )

    def _read_configuration(
        self, filename: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[List[str]]]:
        """Read a configuration (a single frame trajectory)."""
        frame = read_gpumd_xyz(filename, 0)
        return frame["pos"], frame["vel"], box_from_cell(frame["cell"]), frame["species"]

    def _reverse_velocities(self, filename: str, outfile: str) -> None:
        """Reverse the velocities of a configuration."""
        frame = read_gpumd_xyz(filename, 0)
        write_gpumd_xyz(
            outfile, frame["species"], frame["pos"], -frame["vel"],
            frame["cell"], energy=frame["energy"],
        )

    def modify_velocities(
        self, system: System, vel_settings: Dict[str, Any]
    ) -> Tuple[float, float]:
        """Draw new velocities from the Maxwell-Boltzmann distribution.

        Args:
            system: The system whose particle velocities are to be modified.
            vel_settings: A dict containing
                'zero_momentum': boolean, if true we reset the linear momentum
                  to zero after drawing the velocities.

        Returns:
            A tuple containing:
                - dek: The change in kinetic energy (eV).
                - kin_new: The new kinetic energy (eV).
        """
        conf = self.dump_frame(system)
        frame = read_gpumd_xyz(conf, 0)
        mass = self._mass(frame["species"])
        kin_old = kinetic_energy(frame["vel"], mass)[0] * EKIN_UNIT
        # with masses in amu and kT in eV the velocities are in sqrt(eV/amu)
        vel, _ = self.draw_maxwellian_velocities(frame["vel"], mass.reshape(-1, 1), self.beta)
        vel *= VEL_UNIT
        if vel_settings.get("zero_momentum", False):
            vel = reset_momentum(vel, mass.reshape(-1, 1))
        conf_out = os.path.join(self.exe_dir, f"genvel.{self.ext}")
        write_gpumd_xyz(
            conf_out, frame["species"], frame["pos"], vel, frame["cell"],
            energy=frame["energy"],
        )
        kin_new = kinetic_energy(vel, mass)[0] * EKIN_UNIT
        system.config = (conf_out, 0)
        system.ekin = kin_new
        if kin_old == 0.0:
            dek = float("inf")
            logger.debug(
                "Kinetic energy not found for previous point."
                "\n(This happens when the initial configuration "
                "does not contain velocities.)"
            )
        else:
            dek = kin_new - kin_old
        return dek, kin_new

    def set_mdrun(self, md_items: Dict[str, Any]) -> None:
        """Set the execution directory and, with wmdrun, the GPU of the worker."""
        self.exe_dir = md_items["exe_dir"]
        if md_items.get("wmdrun") not in (None, ""):
            self.cuda_devices = str(md_items["wmdrun"])
