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
| F7 | 2026-12-13 | A repair / restart "did not work" although the fix was committed | The designer server (started before the commit) and the runs (run.sh on a frozen copy) still ran older code | **open**: the page should say when the server is older than the checkout (⟳ Server) and when a run is pinned to an older copy than the current code (offer run_code = live / Regenerate) |

## Open auto fixes (ideas, most useful first)

- **F3, storage full, rest.** Done: in-run discard / retry / wait (diskspace.py). Still open: a quota
  pre-check before submit / Restart, and a banner on the RETIS sheet when the project quota is above ~90 %.
- **F2 follow-up, broken active paths while a run goes on.** 9591 was an invalid active path for hours
  before it crashed the run. The status poll of the RETIS sheet (or the convergence watcher in run.sh)
  could run `repair.check` (order data only, cheap) every few minutes and flag the run, so it is stopped
  and repaired before it crashes; infinit could also check at every round boundary.
- **F1 follow-up, memory growth.** `memory.log` already records anon memory every 5 min: the RETIS sheet
  could warn when it grows steadily and would reach `--mem` within the next hours (with the estimated time),
  so a leak or too-small `--mem` shows before the OOM kill.
