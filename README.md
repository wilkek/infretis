# &infin;RETIS

![Tests](https://github.com/infretis/infretis/actions/workflows/test.yaml/badge.svg)
[![Coverage Status](https://coveralls.io/repos/github/infretis/infretis/badge.svg?branch=main)](https://coveralls.io/github/infretis/infretis?branch=main)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## Introduction

∞RETIS is a Python library designed to facilitate Replica Exchange Transition Interface Sampling (RETIS).
∞RETIS interfaces with molecular dynamics (MD) programs such as
[GROMACS](https://www.gromacs.org/), [LAMMPS](https://www.lammps.org/), [ASE](https://wiki.fysik.dtu.dk/ase/), and [CP2K](https://www.cp2k.org/), offering researchers an
efficient and flexible tool for advanced simulations.

Our recent publication
[Highly Parallelizable Path Sampling with Minimal Rejections Using Asynchronous Replica Exchange and Infinite Swaps](https://www.pnas.org/doi/10.1073/pnas.2318731121)
showcases the capabilities of ∞RETIS.
We are also in the process of preparing a detailed paper specifically about this software library.

## Features

- **Advanced Sampling Techniques**: Utilizes the [RETIS](https://doi.org/10.1103/PhysRevLett.98.268301) method
  and more specialized subtrajectory moves with high acceptance such as [Wire Fencing](https://doi.org/10.1063/5.0127249) for
  efficient sampling of rare events in molecular simulations.
- **Parallel sampling**: Utilizes a [asynchronous replica exchange scheme for parallelization with infinite swapping](https://doi.org/10.1021/acs.jpca.2c06004).
- **Seamless Integration**: Easy interfacing with popular MD programs like GROMACS, LAMMPS, and CP2K. Please see the [examples](#Examples).

## Installation

∞RETIS can be installed via [pip](https://pypi.org/project/infretis/):

```bash
pip install infretis
```

🚧👷 The latest development version can be installed with:

```bash
python -m pip install git+https://github.com/infretis/infretis.git@main
```

⚠️ **Note**: ∞RETIS does not manage the installation of external MD programs. Users are responsible for installing and configuring these programs independently.

## Examples

We have provided several examples to help you get started with ∞RETIS:

* [sugar puckering](https://github.com/infretis/infentory/tree/main/puckering), which is an in-depth tutorial
* [chignolin unfolding](https://github.com/infretis/infentory/tree/main/chignolin)
* .. and much more available on the [infentory](https://github.com/infretis/infentory/) repository!

## Packed path storage (fewer files)

By default every accepted path gets its own directory in `load/` with
`order.txt`, `energy.txt`, `traj.txt` and an `accepted/` directory holding
the trajectory files: 5-7 inodes per accepted path, which exhausts the inode
quota of many cluster file systems long before the disk is full. The packed
storage keeps the same information in a handful of append-only files:

```toml
[output]
storage = "packed"        # default: "dirs" (one directory per path)
chunk_size = 268435456    # a new chunk file starts after this size (default 256 MiB)
compact_below = 0.5       # compact a chunk whose live frames are below this fraction (0: never)
compact_max_copy = 536870912  # bytes copied at most per compaction (default 512 MiB)
```

The load directory then contains

| file | content |
|---|---|
| `index.txt` | commit log: one `P` line per stored path, `R` lines for released frames, `A` lines for aliases, `M` lines for paths whose frames compaction copied |
| `order.txt`, `energy.txt`, `traj.txt` | the per-path blocks of all paths, concatenated (same format as the per-path files) |
| `traj_000000.lammpstrj` (or `.xyz`) | trajectory chunk: the frames of the stored paths, verbatim, i.e. a valid multi-frame trajectory |
| `traj_000000.idx` | byte offset and length of every frame of the chunk |

Properties:

* Only the scheduler process writes, every write is an append, and a path
  exists only once its commit line is in `index.txt`, written after the
  frames and text blocks are fsynced. When the store is opened for writing,
  everything after the last complete commit is truncated away, so a killed
  job, a node failure or a full disk cannot leave an inconsistent store (at
  worst the path being committed is lost and redone). The recovery actions
  are reported in `sim.log`.
* Frames are copied verbatim into the current chunk in path order (a freshly
  shot path is one contiguous byte range); frames that already are in a
  chunk (after swaps, time reversals or partial reuse) are referenced, not
  copied or moved. Chunk files are deleted when no live path references them
  anymore (`delete_old`). The number of files is therefore bounded by the
  number of chunks still referenced by live paths, independent of the length
  of the run. A new chunk starts only between two paths, so a path longer
  than `chunk_size` is still one contiguous range of one (larger) chunk.
* Compaction: a chunk is deleted only once every path with frames in it is
  released, so one long-lived path would keep a whole chunk of released
  frames on disk. After the releases of a move, and at every start (and so
  at every infinit round), a chunk whose live frames take less than
  `compact_below` of it is compacted: its live frames are copied to the end
  of the current chunk, the paths that used them get a new `traj.txt` block
  and an `M` line, and the old chunk is deleted. Chunks used by a path that
  is out at a worker wait until it is back; at most `compact_max_copy` bytes
  are copied at a time (512 MiB take about 1.5 s on a cluster file system,
  in the scheduler only, the workers go on). A compaction cut off at any
  point leaves a consistent store: before its `M` lines the copied frames
  are truncated away, after them the old chunk is removed on opening.
* Shooting points are read with one seek through the `.idx` table instead of
  parsing the file from the start.
* Initial paths in the classic layout (`load/0`, `load/1`, ...) are imported
  into the store at the first start; the directories can be removed
  afterwards.
* Frames are byte-copied into chunks for the text formats LAMMPS dump and
  xyz. Every other format (ASE `.traj`, GROMACS `.trr`, ...) uses the
  *opaque* mode automatically: each segment file the engine writes is moved
  into the load directory as its own chunk (`traj_000123.traj`, side files
  from `keep_traj_fnames` become `traj_000123.edr` etc.) and the engines
  read it exactly as before. The text blocks, commit log, reference counting
  and deletion are the same; the only difference is that a shot path costs
  two files (its backward and forward segment) instead of seven, and those
  two disappear with `delete_old`.

The `infretis-store` command (`python -m infretis.tools.packed_store`) lists
and checks a store, converts a classic load directory (`pack --remove`),
writes classic path directories for selected paths (`unpack`, for tools
that expect them; `--start A --stop B` writes only those steps) and exports
the text blocks to a HDF5 archive in the
`inft store_txt` layout (`export-h5`). A read-only open never modifies the
files, so the analysis commands can be used while a simulation runs.

## InfRETISsimo: compose your rate network (graphical setup of MD/infinit runs)

`infretissimo` (also `infretis-designer`, or `python -m infretis.tools.designer.server`) starts a small
local web page in which a rate system is drawn by hand: boxes are states (each
with a structure), arrows are the transitions whose rates are wanted.
For every arrow the page detects an order parameter that separates the
structures, and it writes one `inft infinit` run directory per run.

Install (the designer and the packed storage live on the `packed_store_gui` branches; the runs also need
the matching inftools for `inft infinit`):

```
python -m venv ~/venvs/infretissimo && source ~/venvs/infretissimo/bin/activate
pip install "git+https://github.com/wilkek/infretis.git@packed_store_gui" \
            "git+https://github.com/wilkek/inftools.git@packed_store_gui"
```

The MD engine itself (LAMMPS, GROMACS, ...) is the cluster's own; name it in the engine fields or with
the `env_line` setting (e.g. `module load ...`), which is put into every job script.

```
infretissimo play --workdir my_system      # ♪ starts it (= start): in the background, also after the terminal is closed
infretissimo status                        # running? where, and how to open it
infretissimo fine                          # ends it (= stop); the SLURM jobs of the runs go on without it
infretissimo encore                        # once more (= restart), e.g. after a code update
infretissimo log                           # the last lines of its log
# then open http://localhost:8765 in your own browser; on a cluster first, on your computer:
#   ssh -L 8765:localhost:8765 <login node>      (VS Code remote forwards the port by itself)
# --port N for another port; without a command (infretissimo --workdir my_system) it runs in the
# terminal until Ctrl+C
infretissimo play --slurm                  # the same in a SLURM job on a compute node: login nodes are
                                           # restarted and shared, a job is not
```

With `--slurm` the server runs as a job (partition and time limit those of the runs, Settings, or
`--partition`, `--time`; `--cpus` 2 and `--mem` 8G for itself and its own jobs). `play` waits until it
listens and opens an ssh tunnel from the login node to it, so `http://localhost:<port>/` works as before
(VS Code forwards the port by itself). Connected to another login node later? `infretissimo play` there
opens a tunnel from that one; `fine` cancels the job, `encore` submits it again, `status` asks squeue.

`start` notes the process, machine and port in `~/.infretis_designer/server-<port>.json`: a second
`start` finds the running server, and on another login node `start` / `stop` say where it runs instead
of starting a second one on the same project.

Workflow on the page:

0. **Settings from a toml**: upload an existing `infretis.toml`. Its
   `[engine]` section fills the engine form, its RETIS keys (workers, steps,
   seed, maxlength, zero_momentum, n_jumps, interface_cap, pL, skip,
   steps_per_iter, and `[output] chunk_size`, shown in MiB as the designer
   setting `chunk_mib`) fill the settings, and every other key is
   written unchanged into every generated run (its `[orderparameter]` is
   ignored: each arrow gets its own; interfaces, initial path, load_dir and
   the engine fields are always the designer's). Files the toml only names
   (data files, calculator modules, mdp) still have to be uploaded.
1. **Engine** (left): choose the engine in the drop-down (ASE, TurtleMD, LAMMPS,
   GROMACS, CP2K) and fill its inputs; fixed choices are drop-downs (atom
   style, integrator, LAMMPS library/executable, ...). Engine files: ASE
   calculator module, LAMMPS data file (and input template; for oxDNA the
   oxDNA2 template is generated), GROMACS `.mdp/.top/.ndx`, CP2K template.
   Below it the RETIS/infinit settings (workers, path length, `steps_per_iter`,
   SLURM partition from `sinfo`, ...).
   **oxDNA** is the LAMMPS engine with atom style `oxdna`: the phase point
   carries quaternions and angular momenta, states are dump frames or data
   files with Ellipsoids, frozen atom ids and the reflecting wall are
   settings of the same entry.
2. **States** (canvas): `+ State`, drag the boxes, select one and upload its
   structure: extended xyz (`Lattice=` or `Box:` gives the periodic box) for
   every engine, and for LAMMPS also one dump frame or a data file. No
   separate initial configuration is needed: the run starts from the
   structure of its start state (`initial.<ext>`, written in the engine's
   format). For LAMMPS the data file of a run is the start state's own data
   file when the state was uploaded as one, otherwise the engine's data file
   with the box of the start state, so A -> B and B -> A may run in slightly
   different systems (different box sizes, as for an association rate).
   A strip under the header shows the workflow steps (engine, states,
   arrows, order parameters, interfaces, generate, run, rates), which are
   done, and what to do next; the panel on the right says the same for the
   selected state or arrow. `Del` deletes the selection, `Esc` leaves a tool.
   A right click unselects: on the canvas it clears the selection (and a
   pending arrow start), on a state of a lasso group it drops that state.
   `Ctrl+S` saves, `Ctrl+Z` undoes the last scheme edit (a move, a new or
   deleted state or arrow, a new arrow head), `Ctrl+Y` redoes it; the Undo
   button does the same. Load, Detect and Generate clear the undo history.
   Structure files can be dragged from the file manager onto the canvas:
   dropped on a state box the file becomes that state's structure, dropped on
   empty canvas every file becomes a new state (named after the file) at the
   drop point. A dropped `.toml` is read as settings, like the toml upload.
   The right panel takes drops too: with a state selected the file becomes
   its structure, otherwise it becomes a new state. A still unnamed state
   ("state 3") takes the file's name.
   The browser runs on your own computer and cannot see the cluster's files, so
   the left panel lists the folder the designer was started in ("Files on the
   server", with folder navigation). Drag an entry onto the canvas, a state, the
   right panel or an engine file line, or double-click it: a `.toml` is read as
   settings, a file named like an engine file (`lammps.data`) becomes that file,
   anything else a structure. Double-click a folder, or press its "use as project" button (or "use this
   folder" for the folder shown), to open it as the project (its name becomes the project name, its `system.json` is loaded, and a new
   name typed afterwards makes a sibling folder). The start folder's `system.json` is loaded as the
   template, with an empty project name. The project name names the work
   directory `<start folder>/<name>`: a new folder (created on Save / Generate)
   or an existing one that is written into (Load opens its system.json). Save
   and Generate refuse to run without a name, so nothing is created before
   one is given; a work directory typed by hand is kept as it is.
   Generate and the probes run as background jobs on the server; the page
   polls them and shows the step in progress (which state is being probed),
   so a port forward or browser that drops long connections does no harm.
   A `[designer]` section in the uploaded toml may carry the designer's own
   settings (`env_line`, `slurm_partition`, `slurm_time`, `slurm_mem`, probe
   settings): `env_line` is the shell line of run.sh that loads the environment,
   without it the SLURM job cannot find `inft`.
   Status also reports the newest SLURM job of every run (state from sacct,
   first error line of its log), in the log, the Output table and on the arrow.
   To reuse a design for another construct (e.g. a longer spacer): Load it,
   give a new project name, drop the new structure files on the states and
   the new data file on the engine line, then select an arrow and press
   'Detect all without one' next to Detect order parameter:
   replacing a structure resets the order parameters of the state's arrows.
   Cloning in general: Load a project, type a new project name, and Save or
   Generate create the new folder with everything as loaded (states, arrows,
   settings, structures); only the old folder's rates are dropped.
   A `settings.toml` (or `infretis.toml`) in the start folder is read by itself at
   startup, so are engine files named like their slot (`lammps.data`) when the
   template does not already hold them.
3. **Arrows**: `+ Arrow`, click the start state, then the end states (one
   arrow per click; the tool stays on until `Esc`). If a state is selected
   when the tool is switched on, it is the start. One arrow is one RETIS run
   in that direction, with its own order parameter, probes and interfaces;
   the opposite direction is a second arrow (the arrow panel offers
   `+ opposite arrow`). `Lasso`: drag a box around several states to select
   them together: drag one to move all, `Del` deletes them, and `+ Arrow`
   followed by a click on the start state draws one forked arrow from it to
   all of them. **Several arrow heads**: select
   the arrow, press `+ Arrow head` and click every other state the same run
   may end in (any number): one RETIS run from A whose paths may end in B,
   C, ... (an association that can bind any of several blocks, a complex
   that can open any block). Such a run is drawn as one trunk that forks
   (dot) into one branch per end state, so it cannot be confused with
   separate arrows. The order
   parameter combines the single-target ones (max of the normalised
   values, class `Combined`; for oxDNA `AnyBlockBinding` /
   `EitherBlockOpening` for two blocks and `MultiBlockOpening` beyond) and
   writes a second parameter next to λ in order.txt: the number of the end
   state a frame is in (1..N, 0 = none). The last frame of a reactive path
   names its end state, which splits the one RETIS rate of the run into
   k(A -> B), k(A -> C), ...
4. **Order parameter**: `Detect order parameter` lists candidates in a
   drop-down with the value they take in every structure:
   - a signed interatomic distance (the pair that changes most),
   - smooth contact count (formed minus broken contacts, by covalent radii),
   - projection on the A -> B displacement (after Kabsch alignment, or raw),
   - for one atom that hops between lattice sites (defect migration, ion
     transport): its distance to the site it occupies in B (the centre of
     the atoms around it there), the bipolar distance d(A-site) - d(B-site),
     the collective mean of its changing bonds (bond-switch sum) and its
     coordination number with the site atoms; all with minimum-image
     distances when the structures carry a box,
   - oxDNA: opening/closing of a base-paired block found from complementary
     H-bond sites in the structures (`op_oxdna.py`: `BlockOpening`,
     `AnyBlockBinding`, `EitherBlockOpening`, with the guard columns).
   The automatic rule picks the clearly changing distance, else contacts,
   else the aligned projection. `Detect all without one`, next to `Detect
   order parameter` in the arrow's panel, does this for every arrow
   without an order parameter.
   **Custom order parameter** (arrows with one head), below the list:
   `Edit the chosen one…` shows the chosen candidate's class, module and
   settings as JSON (e.g. the block's pairs, `d_c`, `r_lo`, `sign`);
   `Own Python file…` takes a file with an infretis `OrderParameter` class
   (`calculate(system)` returns `[λ, ...]`), whose constructor arguments
   go into the settings. `Check on the states` evaluates it in the
   structures (λ must grow from the start to the end state), `Use it for
   this arrow` makes it the arrow's order parameter (it joins the list).
   An own file is copied into the run folder; such a run gets no safeguard
   against the other states (`ForbiddenStates` lives in the designer's
   modules).
5. **Interfaces** come from an MD in every state (step 7); until then λ_A
   and λ_B are provisional (20 % inside the A -> B range, or from a `Probe
   <state>` in the arrow's panel: a short MD on the login node). An arrow
   whose order parameter decreases from start to end gets it negated
   (`sign = -1`) so that λ always grows along the arrow; interfaces typed
   by hand are kept as they are.
6. **Generate runs** writes `<workdir>/md/<state>/` for every state a run
   starts or ends in (a run-like folder with `md.sh`: the MD job of the
   state, `probe.py --keep`) and `<workdir>/transitions/<from>_to_<to>[_or_<to2>]/`
   with `infretis.toml` (`[infinit]` with `cstep = -1`, packed path storage, a
   `[designer]` section naming the states, the MD folders and the end-state
   columns), the initial configuration, the order-parameter module, the
   engine files in `input/` and a SLURM script `run.sh`; plus `states/`,
   `README.md` with the λ table, `submit_all.sh` and `system.json` (the
   drawing; reload it with `Load`). Directories that already contain `load/`
   are left alone, and so is an MD folder whose MD is done.
   **Without SLURM (laptop, Linux or WSL)** the same buttons run the jobs
   on the machine itself (`localjobs.py`, badge "💻 local jobs" in the
   toolbar): each job is a background process that waits for the jobs it
   depends on (as `--dependency=afterok`) and for free cores (the
   `#SBATCH --cpus-per-task` of the running jobs stay within the machine's
   cores), with its output in `slurm-<id>.log` and its id in `job.txt` as on
   a cluster; Stop ends its whole process group. `#SBATCH --time` and
   `--mem` do not apply. `INFRETISSIMO_JOBS=local` / `slurm` overrides the
   choice (default: local when `sbatch` is not found). Jobs are listed with
   `python -m infretis.tools.designer.localjobs list`.
   **Worker folders**: setting `worker_dir` (default `local`) writes
   `[runner] worker_dir` into infretis.toml: the trial trajectories of the
   moves go to the job's scratch folder (`$TMPDIR`) when it is on a local
   disk, else stay in the run folder; accepted paths always go to `load/`.
   `run.sh` writes `memory.log` every 5 minutes (programs vs. file cache,
   cgroup v2).
   **Cores, threads, GPUs**: *Threads per worker (OMP)* sets
   `OMP_NUM_THREADS` in run.sh and md.sh; *CPU cores per run* (empty:
   workers × threads) is `--cpus-per-task` of run.sh, a state MD gets the
   threads of one worker; *GPUs per job* adds `--gres=gpu:N`. *Advanced
   SLURM options* takes a text file: its `#SBATCH` lines go into the
   header after the designer's own (so they win, e.g. `--gres=gpu:a100:2`,
   `--account`, `--constraint`), its other lines run before the simulation
   (e.g. `module load cuda`, `nvidia-cuda-mps-control -d` for CUDA MPS).
   The explanations of all settings are on hover (ⓘ).
7. **Run MD** submits `md.sh` for every state whose MD is open (new, or
   failed and inspected). Button colours (Run RETIS alike): green = something
   to submit, amber = everything open is queued or running (not pressable),
   red = a job failed and has not been inspected (not pressable until it is
   marked as inspected on its page), white = nothing to do. Run RETIS turns
   green once every MD is done; Run MD then turns white. A trajectory made
   elsewhere can be used instead: drop it on the "MD of this state" line of
   the state's panel (a file from "Files on the server" is copied, one from
   your computer uploaded) or copy it into `md/<state>/` by hand; its frames
   are counted from the file (LAMMPS dump, xyz, g96).
8. **Run RETIS** runs `sbatch run.sh` for every generated run that has not
   started, with `--dependency=afterok` on the MD jobs of its states (states
   without MD get their MD job submitted first). `run.sh` starts with
   `python -m infretis.tools.designer.place_interfaces .`: it evaluates the
   run's order parameter on the MD frames, puts λ_A one λ step above the 80th
   percentile of the start state (strict, so that a state whose order
   parameter sits at a floor such as 0 open pairs still starts below λ_A) and
   λ_B at the edge of the end state towards A: the furthest its MD gets back
   towards A, on the λ grid at or below it, so that every frame of that MD
   counts as B (the nearest end state with several; when the MD of B reaches
   back to λ_A, a transition in that MD, one step below its 20th percentile
   instead). The λ grid (lamres) is 0.001: interfaces have at most 3
   decimals. It rewrites `infretis.toml` (`md_interfaces.json`
   keeps the percentiles) and starts infinit from the start-state frame
   closest to λ_A from below (`initial_md.<ext>`). `submit_all.sh` does the same from
   the shell. The production run (`Production steps`) is the last infinit
   round, after the short rounds that place the interfaces, as in
   `[40, ..., 4000, 150000]`; infinit runs exactly the rounds in
   `steps_per_iter`. A run that stopped before its last round (time limit,
   cancelled) is resumed by Run RETIS at the round it reached; a run that
   failed before its first round (no zero paths) is moved to
   `transitions_failed/` and written anew by Generate runs. Pressing Run MD or Run RETIS again submits nothing twice: a
   folder whose job (`job.txt`, `slurm-<id>.log`) is queued or running, whose
   MD is done or whose run has started is skipped (sacct, with squeue for a
   job sacct does not list yet); both buttons ask the server first and list
   what would be submitted before anything goes out.
   **λ in the state MD**: the panel of a state shows, for every arrow from or
   to it, that arrow's order parameter along the state's MD (trace and
   histogram, the 20–80 % band, the arrow's λ_A or λ_B); the panel of an arrow
   shows the λ range of each of its states (box 20th–80th percentile, bar
   5th–95th, median, min–max) with the interfaces in use and, while they are
   provisional, what the 80/20 rule on the MD gives. The values are computed
   on request (`place_interfaces RUN_DIR --stats OUT.json`, at most 400 frames
   per state) and cached in `<run>/md_stats.json` until the MD or the order
   parameter changes.
   **Status** shows the MD of every state (frames, job), then per run infinit rounds done, accepted paths, the current crossing
   probability, the rate once `inft wham` has been run in a directory
   (`wham/runav_rate.txt`), and for runs with several end states the share
   of each end state among the reactive paths, weighted by the path weight in
   the top ensemble. **Output** opens a window with the sorted MD setup of
   every run (states, order parameter, λ_A, λ_B, time step × subcycles,
   workers, progress) and the rate table; the rates are also written next
   to the arrows of the drawing (per time unit of the engine, branching
   runs split by end state). Command line: `python -m
   infretis.tools.designer.endstates RUN_DIR`.
9. **Pages (sheet tabs).** The step strip works like the sheets of a
   workbook: Engine … Generate show the drawing; **MD** has one sheet per
   state with its temperature (from the velocities, or the thermo output)
   and the λ of every run on the MD; a dark line in the plots marks the
   skipped start (equilibration, default 20 % = setting `md_skip`, stored per
   state in `md/<state>/md_skip.json`). Dragging it updates λ_A / λ_B of the
   runs live; it is fixed once a run of the state has started. **RETIS** has
   one sheet per run: setup (interfaces, safeguard, path storage), the
   failure box with the end of the SLURM log, and after `Update (inft wham)`
   (during the setup rounds all rounds so far combined as infinit combines
   them, i.e. its combo files plus the running round; in production the
   production round alone, from 200 paths on, else the last completed
   round; result cached in `<run>/inspect.json`) the running flux,
   P_cross(λ), the running rate and P_cross(λ_B), the block errors and the
   free energy F(λ). The MD of the start state is drawn into F(λ) only
   where the two disagree (> 1 k_BT, or a minimum above λ_A), with a note on
   how many independent MD samples it rests on. **Rates** shows
   the drawing read-only, with the rate of every arrow or, without one, the
   state of its run (running, failed, does not occur); a click opens the
   RETIS or MD sheet. **CV analysis → CV + predictive power** has one sheet
   per run: for every interface λ_c, cv-profet
   (https://github.com/wilkek/cv-profet; `[settings] cv_profet_dir`,
   `CV_PROFET_ROOT` or `../cv-profet` next to the checkout) scores every
   column of the order data by where the paths first cross λ_c, weighted
   as in the rate analysis: T_A, the reactive share P_A, the skill
   K = (T_A − P_A)/(1 − P_A) (a useless CV scores T_A ≈ P_A) and a noise
   level (outcomes shuffled). The densities of reactive and unreactive
   paths of the chosen CV, and K along λ. "compute" writes
   `<run>/predictive.json`.
   Panel 9 is the 2D free energy F(λ, y), y another column of order.txt
   (oxDNA: the other block's open pairs by default, or the segment
   distance, ...). Update computes it by itself once the rate has
   converged (block error <= 20 % from >= 10 reactive paths); "compute now"
   at any time. **Diagnosis** (from sim.log): moves per ensemble with their
   outcome (ACC, BTX = backward part hit maxlength, ERR, UNP, ...), mean path
   length against maxlength, the furthest λ, and hints (raise maxlength,
   longer first infinit rounds, λ_A rarely crossed in the start-state MD).
   **Stop / Restart** (Adjust card): Stop cancels the run's queued or
   running job (scancel; infretis resumes from restart.toml); Restart is
   Run RETIS for this run only (dry run and confirmation first; not after an
   uninspected failure or when finished).
   **Adjust this run** (no job queued or running): the infinit rounds still
   to come (preset: the default protocol 5 × workers, then × 4, 10, 25, 50,
   + production) and
   maxlength, written to infretis.toml and restart.toml
   (`adjustments.log`); infinit takes them over when Run RETIS resumes the
   run (a failed job counts as inspected). "Start this run anew" moves it to
   `transitions_failed/` and unlocks its arrow (λ_A by hand, another order
   parameter), then Generate runs writes it again.
   **Lock-in**: once the MD of a state has started, its name, structure and
   deletion are locked, and so is the engine; once a run has started (or
   has a job) its order parameter, arrow heads, interfaces and deletion are
   locked. New states and arrows can still be added. A changed setup is a
   new project name (copy).
10. **Defaults, Stop all, Regenerate.** Default maxlength 20000; default
   infinit rounds "auto": the first round is 5 × workers moves, then 4, 10,
   25 and 50 times that (8 workers: 40, 160, 400, 1000, 2000), then the
   production round. **■ Stop all** cancels every queued or running job of
   the project (state MDs and runs, one scancel, after a confirmation that
   lists them). The **▾** next to Generate runs opens **Regenerate**, which
   shows a plan with a checkbox per run / state first (folders with a job
   are never touched):
   *apply the current settings* to runs that have started, keeping their
   paths, interfaces and progress (rounds still to come, maxlength, pL,
   skip, n_jumps, zero_momentum, interface_cap; run.sh with the SLURM
   settings and environment; workers, seed, storage and order parameter
   stay; logged in `adjustments.log`); *from scratch* (old folder to
   `transitions_failed/`); *MD* (a done MD folder to `md_old/`, written
   anew with its skip kept; Run MD runs it again; runs that have started
   keep their interfaces). The RETIS sheet of a run has the same two
   Regenerate buttons for that run alone, and ▶ Start / ▶ Restart.

   **λ_B, λ cap and the setup rounds (infinit, after every short round).**
   *λ cap* (`interface_cap`, default *auto*): set at λ₉₀, the lowest λ
   from which ≥ 90 % of the paths go on to λ_B (none while no path has
   reached λ_B); a number fixes it, *none* switches it off. *λ_B check*:
   when the paths that reach λ_B are not committed (P_cross still falls
   steeply at λ_B), infinit moves λ_B further into B for the next round
   (setting "Move λ_B ...", default yes): one step, to the next low
   quantile (0.1, 0.5, 1, 2, 5, 10, 20 %) of the end state's MD
   (`[infinit] lambda_b_guesses`, written by place_interfaces); only when
   at least 20 paths reach λ_B (`lambda_b_min_paths`), at most twice
   (`lambda_b_max_moves`), never without those guesses.
   The rounds before a move are not combined with the later ones, and a
   path that stopped at the old λ_B is not picked again. *Extra rounds*
   (default at most 5, as long as the last setup round): added before
   production while P_cross does not reach λ_B or right after λ_B moved.
   *Converged*: the setup rounds still to come are dropped once every
   interface moved by less than 0.2 × its spacing (P_cross reaching λ_B,
   λ_B staying). Never during the production run. λ_B and the cap can be
   set by hand in the Setup card of the RETIS sheet: before the start into
   infretis.toml, afterwards as `infinit_edits.toml`, which infinit applies
   at the end of the current round.
11. **State MD settings.** "State MD length (MD steps)" and "MD subcycles"
   (MD steps between recorded frames) are typed integers; frames = MD steps
   / subcycles. The MD subcycles are at least the engine's subcycles (the
   RETIS runs need the finer resolution). Default workers: 8. SLURM
   partitions come from `sinfo` on the cluster the designer runs on; a saved
   partition that does not exist there is marked, and submitting a script
   that names it is refused.
12. **Stop when converged** (setting, default yes). `run.sh` starts
   `python -m infretis.tools.designer.converge . --pid <infinit>` next to
   infinit: every `converge_every` minutes (30) it runs the RETIS sheet's
   analysis and notes the rate's relative block error in `convergence.json`.
   In the production round, with at least 10 reactive paths, it stops the job
   (scancel) once that error changed by less than `converge_tol` (5 %) in
   `converge_checks` (3) checks in a row, each with new paths, the last one
   below `converge_max_err` (40 %), and the skipped start of the run suffices,
   and writes why in `converged.json`. The skip check: the analysis drops the
   first 10 % of the production paths; a second `inft wham` on the second
   half alone must give a rate within 2 sigma of it (nested samples: sigma =
   sqrt(err_half^2 - err^2), at least err_half / 2), else the start still
   biases the rate and the run goes on (more paths dilute the start). The
   RETIS sheet shows the result as "start of the run". A run stopped under an
   older rule above `converge_max_err` is flagged; Regenerate (settings) sets
   its `converged.json` aside and Run RETIS continues it with the automatic
   stop. Run RETIS skips a converged run; ▶ Continue on its
   RETIS sheet runs it on without the automatic stop (`autostop_off`), to get
   the error further down. Regenerate (apply the current settings) brings
   the new run.sh and these settings to runs that have started.
   **Transitions that do not occur**: an arrow can be marked "does not occur"
   (with a reason): no run is written or submitted, it is drawn grey and
   dashed. A run whose start state's MD (after the skip) already reaches
   λ_B is too fast for RETIS: `place_interfaces` writes `outcome.json` and
   ends without infinit (exit 3, the job succeeds), and the run is shown as
   "does not occur in RETIS". Unstable dynamics (unphysical frames,
   temperature explosion) end the job with an error, which shows up as a
   failure to inspect.
   **Safeguard** (`forbid_other_states = "yes"`, default): the order parameter
   of a run is wrapped in `ForbiddenStates`, which rejects a trial path
   (status UNP) as soon as a frame enters another state of the scheme (free ->
   mono9 in the run free -> mono7). Another state C is recognised by the
   order parameter of an arrow X -> C with one head (same start first):
   f >= f(X) + 0.9 (f(C) - f(X)) on the structures, used only when the run's
   own states stay below 70 % of that range; states without such an arrow
   are listed as not guarded (`[designer] safeguard_notes`). The engine
   rejects any order-parameter exception with `reject = True` this way.
   **Path storage**: packed (a few files per run) whenever the run can use
   it; `run.sh` and `md.sh` put the designer's infretis / inftools first on
   `PYTHONPATH`, so the jobs use the packed-store versions.

## Citation

If you use ∞RETIS in your research, please cite our paper:
[Highly Parallelizable Path Sampling with Minimal Rejections Using Asynchronous Replica Exchange and Infinite Swaps](https://www.pnas.org/doi/10.1073/pnas.2318731121)

To cite ∞RETIS in your work, please use the following BibTeX entry:

```bibtex
@article{zhang_highly_2024,
    title = {Highly parallelizable path sampling with minimal rejections using asynchronous replica exchange and infinite swaps},
    volume = {121},
    url = {https://www.pnas.org/doi/10.1073/pnas.2318731121},
    doi = {10.1073/pnas.2318731121},
    number = {7},
    journal = {Proceedings of the National Academy of Sciences},
    author = {Zhang, Daniel T. and Baldauf, Lukas and Roet, Sander and Lervik, Anders and van Erp, Titus S.},
    year = {2024},
    publisher = {Proceedings of the National Academy of Sciences},
}
```

## License

∞RETIS is licensed under the MIT License. Please see the file [`LICENSE`](LICENSE)
