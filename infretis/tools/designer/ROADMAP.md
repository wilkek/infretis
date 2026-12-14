# InfRETISsimo roadmap: modules, temperature series, CVs, predictive power, crystal defects

Status: plan agreed 2026-12-12; implemented step by step on branch `packed_store_gui` (one line of
development; a new branch only once the current approach is more or less complete).
This document is the reference for what is planned, in which order, and what is done.

## 0. Goal

InfRETISsimo today: one project = one rate network (states, directed arrows = RETIS runs,
several end states per run), pages Drawing → MD → RETIS → Rates. The extensions below make it
usable for

- temperature series with Arrhenius analysis (any system, also oxDNA),
- free-energy surfaces over user-chosen collective variables (CVs),
- predictive-power analysis of the transition mechanism,
- crystal point-defect migration networks (vacancies, interstitials, orientations, hops to
  symmetry copies of the start site), as in the CsPbBr3 paper,

without making the simple case (one network, one temperature) any more complicated.

## 1. Landing page, modules, remembered state

### 1.1 Landing page

Shown only when needed (see 1.3). Contents:

- **Open**: recent projects (path, template, modules, run counts: running / finished / failed)
  and the existing file browser.
- **New project from a template**: generic molecular transition, oxDNA (LAMMPS with
  `atom_style = oxdna`, block order parameters), crystal defect (host structure + defect type;
  site detection follows).
- **Modules**: check boxes, changeable later in the project (toolbar menu).

### 1.2 Modules

Always on (core): Drawing, MD, RETIS, Rates.

| Module id | Title | Requires | Adds |
|---|---|---|---|
| `temperature` | Temperature series + Arrhenius | – | temperature selector on all pages; Arrhenius plots on the Rates page |
| `crystal` | Crystal defects | host structure | site/hop detection, A→A′ loops, hop vectors, D tensor |
| `cv` | CVs + free energy | [0⁻] path weights (inftools upstream #68) | CV page, 1D/2D free energy |
| `predictive` | Predictive power | `cv` | predictive-power page |

- Stored as `"modules": [...]` in the project's `system.json`.
- The step bar shows only the pages of enabled modules (oxDNA projects stay as they are).
- A module whose requirement is missing is greyed out with the reason.
- Backend: `modules.py` (registry, dependency check, page list). **Done (backend).**

### 1.3 Remembered state (no landing page every time)

- The server stores the last project, the last page (sheet tab) and the last selection
  (run, state, temperature) in `~/.infretis_designer/last.json`: per user, not per server
  process, so it survives restarts and a change of login node (login001/002).
- Each project also keeps its own last page, so switching between projects returns to where
  one left each of them.
- Start rules:
  1. `infretissimo play` inside a project folder (or `--workdir`) opens that project (as now).
  2. Otherwise the last project opens directly on its last page.
  3. Landing page only on the very first start, when the last project folder is gone, via the
     **Home** button in the toolbar, or with `?home` in the URL.
- Backend: `prefs.py` (load/save, recent list, validation). **Done (backend).**

### 1.3b Laptops and local disks (done 2026-12-13)

- Local mode (`localjobs.py`): without `sbatch` the Run / Stop / Restart buttons run md.sh / run.sh as
  background processes (dependencies, core sharing, job.txt + slurm-<id>.log as on a cluster).
- infretis `[runner] worker_dir` (repex.py): "local" = trial trajectories on the job's local scratch disk
  ($TMPDIR, checked from /proc/mounts: no RAM disk, no network file system), per-run subfolder; designer
  setting `worker_dir`, default "local". Runs pinned to older frozen code ignore it.
- run.sh writes memory.log (anon vs file cache) to settle how much memory a run needs.

### 1.4 Outsourcing the RETIS runs (core feature, not a module)

Background: on 2026-12-12 InfRETISsimo runs of `b7n13b9` filled the 200 GB home quota and all
eight RETIS jobs failed. InfRETISsimo now offers to move the runs to a larger storage area.

- **Only the RETIS runs move**, never the project folder: `transitions/` and `transitions_failed/`
  go to the folder the user enters, and become symlinks in the project. `system.json`, the state
  files, `md/` and everything else stay. `transitions_failed/` moves along (created empty at the
  target when missing), because Generate / "run anew" put runs aside there with `shutil.move`:
  that must stay a rename on the target storage instead of copying a run back into home.
- **The user is asked each time where to**: a dialog with a text field for the path (absolute,
  `~` allowed), pre-filled with `<folder used last time>/<project name>` (empty the first time;
  only the parent is remembered, `prefs.setting("outsource_parent")`). While typing, the dialog
  shows what would move (sizes, entries), the free space and inodes there, same storage or not,
  and every reason that forbids it (`outsource.plan`); the move starts only with an explicit
  confirmation.
- Where: landing page (per recent project), toolbar menu of a project, and the space banner.
- **Bring back** reverses it (refused without room at home).
- Safety: refused while a SLURM job of the project (also in the outsourced folders) is queued
  or running; refused without room (+5 % and 1 GB) or inodes at the target, when the target lies
  inside the project, or holds `transitions`/`transitions_failed` already, or when the runs are
  already outsourced elsewhere; rename first (instant); across quota areas (EXDEV, as between home
  and project here) rsync twice, verify (rsync dry run without differences, equal entries and
  bytes), then delete and symlink; the server changes its working directory into the new place
  when it was inside a moved folder. Runs as a background job of the server with progress.
- **Space warning**: banner on every page when the storage area of the open project has less than
  10 GB or 5 % free (or 5 % of the inodes), with the Outsource button.
- Backend: `outsource.py` (space, warning, usage, running_jobs, status, suggestion, plan,
  outsource, bring_back). **Done (backend).**

## 2. Network core (shared by Rates, temperature, crystal)

One module, `network.py`, used by the Rates page for every project type. **Done (backend).**

- Input: states (id, optional class / representative, optional position) and edges
  (source, target, rate k, optional hop vector Δr, multiplicity m, origin: RETIS run, MD or
  typed-in value). A target may equal the source (A→A′ hop to a symmetry copy: a loop).
- Generator matrix K (columns = source), loops do not enter K (they only move the defect).
- Stationary populations p (null vector of K), free energies F_i = −k_BT ln p_i; for a
  network that is not strongly connected the populations are reported per connected
  component and flagged.
- Detailed-balance check: k_ij p_i vs k_ji p_j for every pair with both directions, ratio
  reported (a test of consistency of independent RETIS runs).
- Diffusion tensor for periodic networks (edges with Δr):
  - population-weighted estimator D_pw = ½ Σ_i p_i Σ_j k_ij Δr_ij Δr_ijᵀ (Eq. 1 of the letter),
  - exact long-time D from the second-order expansion of the zero eigenvalue of K(q)
    (K(q)_ji = Σ k_ij e^{i q·Δr_ij}): D = D_pw − sym(1ᵀ K₁ K₀^# K₁ p), with K₀^# the group
    inverse and K₁ the first moment matrix; plus the drift v = 1ᵀK₁p (must vanish),
  - the difference D_pw vs exact is shown (the SI shows D_pw is exact only for some networks).
- Molecular networks (no Δr): populations, free energies, detailed balance, mean first
  passage times between states (from K₀^#).
- Later: rate from network to network (e.g. effective A→C rate through intermediates), kMC
  cross-check.

### 2.1 Rates page view clean-up (user feedback 2026-12-12, first two points done)

Done (47a6779): the Rates page is a figure to publish. It fits the whole drawing (nothing
escapes at the edges); each arrow has one boxed label on its outer side that avoids the
states and the other boxes; the rate is shown as (m ± e) × 10ⁿ, with the units once in a
caption and the order parameter as hover text; arrows without a rate are dashed grey and
say why (no "0"). States and label boxes can be dragged (offsets in system.json
`layout.labels`; double-click resets a box), and Ctrl+A selects every state. Still open:
the free-energy level diagram and the barriers below.


- The network drawing on the Rates page is cluttered: labels (rates, F, errors) overlap
  each other and the arrows. Place labels so they do not overlap (offset along/away from
  the arrow, collision check, smaller secondary text, details on hover/click).
- Arrows without a rate: show no "0" (leave the arrow unlabelled or dashed/grey).
- A nicer free-energy display than numbers in the state boxes, for example a free-energy
  landscape/level diagram: states as horizontal levels at their F (± error band),
  connected through the barriers.
- Show barriers, not only states: an effective barrier per arrow from the rate,
  ΔF‡_ij = −k_BT ln(k_ij / k_0) (k_0 chosen/explained, e.g. from the TST prefactor or
  relative to the fastest arrow), or with a temperature series the Arrhenius E_a per
  arrow (3b); drawn as the tops between levels in the diagram above.

### 2.2 MD overlay in a run's free-energy plot, only when they disagree (user 2026-12-12, not started)

Case found in b7n13b9 free_to_mono7: the RETIS F(λ) dips by ~0.5 k_BT just after λ_A and rises
to +3 k_BT below it, while the 1M-frame MD in the start state (md_lambdas.npz, same OP column)
is flat from −45 to −23 and only rises above λ_A (unconverged [0⁻] in a broad, slow basin, not
a wrong λ_A). User: "only relevant in such a special case. only make an overlay then."

- Compute F_MD(λ) = −ln p(λ) from the start state's MD (already stored per run as a column of
  md/<state>/md_lambdas.npz) and compare it with the RETIS F(λ) where both have data (around
  λ_A, shifted to agree on the MD side's mean in the overlap).
- Show the MD curve in the RETIS page's free-energy plot only when they disagree by more than
  ~1 k_BT or the RETIS curve has a minimum above λ_A, with one line saying which one to
  trust and why (RETIS [0⁻] not converged / MD too short: correlation time vs MD length).
- Otherwise no overlay, nothing extra on the page.

## 3. Temperature series + Arrhenius (module `temperature`)

Not a separate page: the **Rates page gets a temperature axis**.

- Project: a list of temperatures, optionally grouped in **phases** (a phase = a temperature
  window with its own host structure / data file and, in crystal mode, its own detected network).
- Every state and every run exists once per temperature. **Implemented as one complete project per
  temperature** in `<project>/temperatures/T<value>/` (a copy of `system.json` with only the engine
  temperature changed, `temperature_of` pointing back; the project itself is the first member), instead
  of a T level inside every run folder: every page and button works on a member unchanged. Each
  temperature gets its own MD, its own λ_A (80/20 rule) and its own interfaces: nothing is copied between
  temperatures (time resolution and interface placement depend on T). Box per temperature: own data file
  or a scale factor (thermal expansion) — later.
- MD and RETIS pages: temperature selector; the run list becomes a grid runs × temperatures
  with the usual status colours.
- Rates page:
  - toolbar selector: each sampled T, and **fit** = values extrapolated to any typed-in T;
  - the network drawing shows the rates of the selected T next to the arrows (as now);
  - click an **arrow**: Arrhenius plot in the side panel (ln k vs 1/T, error bars, weighted fit,
    E_a, k₀, R², 1σ band); click a **state**: escape rate and population vs T; click the
    **background**: network quantities vs T (D tensor, D_z/D_xy, D₀);
  - phases: separate groups in the selector and separate fit segments in the plots;
    extrapolation of one phase into another's window (as for the cubic phase in the letter).
- Branching fractions: pooled over the window (inverse-variance) or fitted as
  ln[π/(1−π)] = c − ΔE/k_BT (ΔE between channels), both as in the SI.
- Errors: block errors of the RETIS sheet → weights of the fit; network quantities by bootstrap
  over the edge rates.
- Edges from MD (e.g. interstitial flips) can be given as E_a + k₀ and then follow T.
- Backend: `arrhenius.py` (weighted fit, extrapolation with error, pooled and logit branching).
  **Done (backend).**

## 4. CV panel + free energy (module `cv`)

- CV library per project, used for every run and temperature:
  - proposed automatically: the candidates of the OP detector (distances, bipolar distance,
    bond-switch sum, coordination numbers); for defects also centre-based CVs (distance to the
    defect centre, dimer orientation, Pb–Pb gate);
  - user-defined: a short Python function per CV (like `op_designer.py`).
- Evaluation: once per stored path, cached in a column file next to the packed store
  (`load/cv_<name>.txt`, one row per frame, keyed by path id). Frames are read through the
  `.idx` offset tables (no unpacking, no extra inodes per path). New paths append rows; adding a
  CV is a background job with a progress bar (like an MD job).
- Free energy: 1D and 2D over any CV (pair), from the reweighted path ensemble (RPE); forward
  and backward runs of a pair are combined (x_A/x_B = k_BA/k_AB), the MD basins of the states
  fill in the ends. Needs the [0⁻] weights (inftools upstream #68 `minus_path_weights`); without
  them only the [0⁺] side is shown, marked as such.
- Per temperature side by side with a common colour scale.
- Replaces the per-run 2D free-energy panel of the RETIS sheet (plan from 2026-12-12 night,
  points a–c).

## 5. Predictive power (module `predictive`)

- Input: the CV cache + outcome of every path (reaches B / returns to A) + its weight.
- Output: T_A and skill K per CV at λ_A and at chosen P_A levels (0.25 / 0.5 / 0.75), ranking by
  mechanism family, best CV pair, CV profiles of reactive vs unreactive paths; per temperature
  with the `temperature` module.
- Reuse the `cv-profet` code of the CsPbBr3 paper: https://github.com/wilkek/cv-profet, found via
  `[settings] cv_profet_dir`, `CV_PROFET_ROOT` or `../cv-profet` next to the checkout.

Done (2026-12-12, first part, without the CV cache of step 4): `predictive.py` scores the columns of
the run's order data (stored for every path, also after a release) at every current interface λ_c:
the CV row where a path first crosses λ_c, its WHAM weight (inftools `get_path_weights`, same paths
as the rate: setup rounds combined, production alone) and whether it reaches λ_r (default λ_B).
Per λ_c: T_A per CV, P_A, the skill K = (T_A − P_A)/(1 − P_A) (a useless CV scores T_A ≈ P_A) and a
noise level (best CV with the outcomes shuffled; with few reactive paths it is high, e.g. K ≈ 0.37
at λ_A of mono7_to_bivalent, so nothing beats noise there yet). Result in the run's
`predictive.json`; page: CV analysis → CV + predictive power, one sheet per run (λ_c chooser,
ranked table, reactive/unreactive densities of the chosen CV, K along λ with the noise level).
Open: chosen P_A levels (0.25/0.5/0.75), best CV pair, mechanism families, per temperature, and the
CVs of the library (step 4).

## 6. Crystal defects (module `crystal`)

### 6.1 Level 1: build by hand (always possible)

- State class: a state is a representative (e.g. P1, P1f, P2) or a symmetry copy of one
  ("equivalent to P1 via operation g"); runs only for representatives.
- A→A′ hops: drawn as a loop at the state, each with hop vector(s) Δr and multiplicity; the
  automatic reverse arrow is skipped for loops (the reverse is the loop itself).
- Several end states (existing `targets` + end-state column), some of which may be copies of
  the start state. Default run layout = one run per representative site with all neighbouring
  sites as end states (as in the letter: escape rate × branching); alternative = one run per
  channel with the other neighbours forbidden.
- Edges without RETIS: rate from unbiased MD or typed in (E_a + k₀ with `temperature`), drawn
  dashed; no run.
- Rates page: class-level rate matrix (loops do not change populations), populations,
  detailed balance, D tensor (D_pw and exact) via `network.py`.

### 6.2 Level 2: site detection on a sublattice

- Input: pristine host (CIF / POSCAR / LAMMPS data), defect species (vacancy X, interstitial X,
  substitution), RETIS supercell.
- Sites: Wyckoff orbits of the sublattice from spglib on the relaxed 0 K host; the detected
  space group is shown for confirmation (symprec adjustable). Alternative site definition as in
  the paper (midpoints of nearest-neighbour Pb–Pb pairs).
- Hops: nearest-neighbour shells within the sublattice from each representative; pairs grouped
  into orbits under the space group = hop channels with Δr and multiplicity (Cs in a tetragonal
  cage: 2 channels).
- The generated network fills the level-1 drawing; it stays editable (delete channels, merge or
  split states).
- Needs `spglib` in the environment (not installed yet in `DNA/venv`).

### 6.3 Level 3: orientations and void interstitials

- Orientations: from one relaxed defect structure supplied by the user, the tool finds its site
  and internal axis (Br–Br dimer); orientation classes = orbits of that axis under the site
  stabiliser / space group → (site orbit, orientation class) states (P1 / P1f / P2, P2 ≡ P2f).
  Missing orientations are proposed by rotating the dimer + short relaxation, confirmed by the user.
- Void interstitials (Voronoi): suggestions only.

### 6.4 Order parameter `DefectHop`

- Site based, not atom-index based: λ = −d_min (vacancy: nearest Br to the empty site centre)
  or d_max (split interstitial: farther of the two Br from the site centre).
- End-state column = index of the neighbouring site the defect arrives at, mapped to class and Δr
  → branching per channel with the existing `endstates.py` machinery.

Tests: `test/tools/designer/test_modules.py` (18 tests; the whole designer suite needs
`designer_demo/pkgs` on PYTHONPATH for turtlemd, as `infretissimo` sets it).

## 7. Order of work and status

| Step | Content | Status |
|---|---|---|
| 0 | this roadmap | done |
| 1a | `modules.py`, `prefs.py` (backend of landing page + remembered state + settings) | done |
| 1c | `outsource.py` (RETIS runs only, path asked each time; bring back; space warning) | done, with GUI: toolbar button 'Outsource runs…' / 'Runs outsourced ↗', dialog with path field + live check, space banner (/api/outsource_status, /api/outsource_plan, /api/outsource, /api/bring_back) |
| 2a | `network.py` (rate matrix, populations, detailed balance, D_pw + exact D, MFPT, bootstrap) | done; exact D checked against the alternating chain of the SI and against the eigenvalue of K(q) |
| 3a | `arrhenius.py` (fits, extrapolation, branching) | done |
| 1b | landing page + Home button + module switches in `server.py` / `index.html` | landing page (recent projects with facts, new project, open a folder, forget), ⌂ Home, remembered project/page/run/state done; module switches come with the first module (3b); templates (oxDNA / crystal) later |
| 2b | Rates page uses `network.py` (populations, F, detailed balance) | done (`state_network.py`): F ± error per state in the panel and the state boxes, groups + pairwise ΔF + missing arrows while incomplete, detailed-balance check; MFPTs not shown yet |
| 2c | Rates page view clean-up: no overlapping labels, no "0" rates, free-energy level diagram with barriers (§2.1) | labels, fit, no "0" rates, draggable boxes done (47a6779); level diagram + barriers open |
| 2e | custom order parameter per arrow: edit the chosen one (settings as JSON) or an own Python file, checked on the states (`/api/custom_op`, kind "custom"); Detect all moved from the toolbar into the arrow's panel | done 2026-12-12 (user request); own modules get no ForbiddenStates safeguard; one-head arrows only |
| 2d | MD F(λ) overlay in a run's free-energy plot, shown only when it disagrees with RETIS (§2.2) | noted 2026-12-12, not started |
| 3b | temperature axis: generate per-T folders, selector, Arrhenius plots | done (`temperature.py`): 🌡 dialog adds temperatures, toolbar selector switches, Rates card: k(T) with error bars + weighted fit per arrow (E_a as E_a/k_B, in k_BT_base, eV for K), F of the states per T, prediction of rates and F at any T. Later: phases, branching-fraction fits on the page, state/background plots vs T, drawing edits synced to members |
| 4 | CV cache + CV page + free energy | ready to start: [0-] weights available since the inftools upstream merge (fb0aa26) |
| 5 | predictive power page | first part done (order-data CVs, T_A, skill K, noise level); pairs, P_A levels, library CVs open |
| 6 | crystal mode: level 1 drawing → level 2 spglib detection → `DefectHop` OP → level 3 | last |

Upstream infretis main (2026.1.1) and inftools main are merged into `packed_store_gui`
(36f4a66, fb0aa26, 2026-12-12).

## 8. Open questions

1. Crystal run layout: one run per representative site with all neighbours as end states
   (default) vs one run per channel — confirm the default.
2. Flips: only typed in / from MD (as in the paper), or also a RETIS run with an orientation OP?
3. Where does `cv-profet` live?

## 9. Long-term projects (user 2026-12-14; after §1–§6)

Taken over from the MAPbI₃ work (claude.ai docs "MAPbI3" → Research plan, methods and software track,
and "MAPbI3 vacancy migration: two-paper plan"). Not started; each becomes an engine or run option of
InfRETISsimo, set in the GUI and written into the run's toml.

### 9.1 Machine learning on the run (active learning inside RETIS)
- **Guard as its own section.** Physical checks at every phase point (temperature, bond-length ranges,
  contact cutoffs, coordination; for MAPbI₃ C–H ≥ 1.30 Å, Pb–I coordination): a failing path is rejected,
  the run goes on. Today the checks live in the MAPbI₃ order parameter; move them into a `[guard]`
  section that works with any order parameter and any engine (InfRETISsimo: per-element-pair limits
  proposed from the state MDs).
- **Ensemble uncertainty.** An MLP ensemble (split or seed models) gives σ_F during the run; frames
  above a threshold are collected (MAPbI₃ test: every 5th phase point, 139 uncertain frames in 1 h,
  +37 % cost). Show σ_F along λ per run.
- **Active learning loop.** Uncertain frames → DFT single points (job per batch, settings from the
  project) → retrain → swap the model into the running runs at a path boundary (as MODEL_SWITCH.txt by
  hand for MAPbI₃), with a stopping rule: no new uncertain frames over a set number of cycles.
  Paths sampled with the old model stay; the switch point is recorded per run (like `cv_layouts`).
- **Multi-fidelity (in the spirit of Quantis).** A fast model (NEP) for [0⁻], exploration, interface
  placement and frame collection, the accurate one (Allegro) for the transition ensembles. Needs one
  engine per ensemble group in infretis (open: check what infretis supports; the "per-group engine"
  item of the designer).
- **Rate uncertainty from the potential:** the same run with two or three ensemble members, the spread
  of k next to its statistical error (Rates page).

### 9.2 Embedding
Placeholder: not described in the MAPbI₃ artifacts that could be read. To fill in with the user (which
embedding, e.g. a QM or accurate-MLP region around the defect inside a cheaper outer region, and where
it enters the run: engine, order parameter or guard).

### 9.3 Nonadiabatic RETIS
Placeholder: not described in the MAPbI₃ artifacts that could be read. To fill in with the user (which
electronic states, surface hopping or another scheme in the engine, and what changes in path sampling:
shooting with the electronic state, time reversal of the hopping, rates between electronic states).
