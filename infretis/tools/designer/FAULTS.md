# Fault log of the designer runs

Faults seen in real runs (b7n13b9 oxDNA, ...) that a plain Restart did not fix at the time, what caused
them, and how far they are fixed automatically. Rule: every new fault of this kind gets an entry here, and
the aim is an automatic fix (at restart, during the run, or a one-click fix in the GUI), not a hand edit of
the run.

Status: **auto** = fixed without user action; **button** = one click in the GUI; **code** = cause removed,
nothing to repair; **open** = only noted, an auto fix still to be built.

| # | Date | Symptom | Cause | Status |
|---|------|---------|-------|--------|
| F1 | 2026-12-13 | Runs killed OUT_OF_MEMORY at 64 GB after 8-17 h; `memory.log`: anon memory grows steadily | oxDNA mode: every stored phase point kept a view of the whole LAMMPS frame (`system.quat` / `angmom` through a shallow copy), ~9 kB instead of ~0.8 kB per point; paths of 1e5+ points | **code** 4d54f2e |
| F2 | 2026-12-13 | `ValueError: low >= high` in `get_shooting_point`; restart then refuses: "Active path ... incomplete, and no other active path is valid there" | A zero swap whose MD was stopped (ForbiddenStates guard) returned accept False with status ACC; `run_md` accepts on the status, so incomplete paths became active (mono7_to_free: 2-point [0^-] path 11235, earlier [0^+] path 9591 that sat in 001 for hours) | **code** 05a70e7; broken active paths: **auto** at restart (f518bab, incl. [0^-] rebuilt from stored frames) and **button** "Check & repair paths" (c254df3) |
| F3 | 2026-12-12/13 | All runs FAILED at once (22:44); later `OSError: [Errno 122] Disk quota exceeded` in logging, `Cannot allocate memory` writing LAMMPS dumps; one run died | Project quota (931 GiB, shared with all other data) full; space freed only gradually by a cleanup | **auto** (diskspace.py): discard the run's unused data (delete_old queue, unused chunks), retry once; still full: wait 10 min (doubling, max 1 h) before each next try, stop with a clear message after 2 h. Writes of restart.toml / the store can no longer be left half done |
| F4 | 2026-12-13 | Restarted jobs OUT_OF_MEMORY within seconds (MaxRSS ~64 MB) | Setting slurm_mem "64" written as `--mem=64` (SLURM: MB) | **code** `slurm_mem()` "GB if no unit" (other session; committed with its work) |
| F5 | 2026-12-13 | Fixes in the designer never reached the running runs | run.sh pinned to a frozen code copy; Regenerate keeps the pin | **button** setting `run_code = live` + Regenerate (9a1cae8) |
| F6 | 2026-12-13 | After a path repair the restart failed: `ValueError: 11235 is not in list` (pick_lock) | `[current] locked` (moves in flight at the stop) still named the replaced paths | **auto** at every restart and **button** (9478fba) |
| F7 | 2026-12-13 | A repair / restart "did not work" although the fix was committed | The designer server (started before the commit) and the runs (run.sh on a frozen copy) still ran older code | **button**: ⟳ Server turns orange "(new code)" when loaded infretis / inftools files changed after the server started (b61fa58); runs: `run_code = live` is the default and a frozen run.sh is switched to the checkout at every submit (08b0f18) |
| F8 | 2026-12-13 | mono7_to_free: the invalid [0^+] path 9591 sat in 001 for ~1900 cycles of the production round; its row in infretis_data_6.txt holds 30.5 % of the round's [0^+] weight (P(cross 0.243 \| 0^+) 0.877 instead of 0.823, mean [0^+] length 14.3 instead of 18.8 frames) | F2 (a failed zero swap accepted); nothing checked accepted paths while the run went on; the screen log shows every 10th cycle only, so its creation is not logged | **code** a418381: `run_md` turns any accepted path that is not valid in its ensemble into ERR (old path stays, warning in sim.log). Data already written: **button** "Check & repair paths" also checks every row of infretis_data against the stored order data (first / last order, max) and drops the weight of invalid paths (backup kept). Scan of b7n13b9: only mono7_to_free, 7 rows: 1482, 1521, 1529, 1545 (wf paths cut short, round 4, older code), 6577 ([0^-], round 5) and 9590 / 9591 (production) |
| F9 | 2026-12-13 | Linked runs T2, T6, T7, B7N11B9 (b7n11b9): no sync to /vast since 2026-12-12 ~23:00 while the jobs go on; a kill would lose a day of moves | retis_scratch.sh: `while sleep 600; do sync_back; done` ends for good when `sleep` fails (`sleep: write error: Disk quota exceeded`, F3) | **code** (retis_scratch.sh, 2026-12-13): the loop is `while true; do sleep \|\| sleep 60 \|\| true; sync_back; done`; the four jobs were stopped (final sync) and resubmitted. Watchdog in the designer still **open** |
| F10 | 2026-12-13 | Linked T5, T8 FAILED at start: "state file lists active paths whose files are missing in load/"; the same again for T1 and T6 at their final sync 2026-12-13 22:48 (EDQUOT while df showed 352 GB free) | Final sync during a quota error (F3): `cp restart.toml` failed, the `mv` was skipped silently (state stayed ~1 day old), then `rsync --delete` removed the path dirs the old state still needed | **code** (retis_scratch.sh): a failed toml copy logs ERROR and disables `--delete`. Repaired by hand: the complete `.restart.toml.tmp` of that sync became restart.toml (old one kept as restart.toml.stale_20261213). **auto** at start: `DNA_retis/recover_state.py` (called by retis_scratch.sh) installs `.restart.toml.tmp` when restart.toml lists missing paths and the tmp is newer and complete in load/ (old files kept as *.stale_<stamp>); used for T1, T6 |

## Open auto fixes (ideas, most useful first)

- **F3, storage full, rest.** Done: in-run discard / retry / wait (diskspace.py). Still open: a quota
  pre-check before submit / Restart, and a banner on the RETIS sheet when the project quota is above ~90 %.
- **F9, linked-run sync watchdog.** Read `scratch_status` / `scratch_sync.log` of linked runs and warn when the last
  sync is older than 3x SYNC_INTERVAL while the job runs ("Stop saves it; then Restart").
- **F1 follow-up, memory growth.** `memory.log` already records anon memory every 5 min: the RETIS sheet
  could warn when it grows steadily and would reach `--mem` within the next hours (with the estimated time),
  so a leak or too-small `--mem` shows before the OOM kill.
