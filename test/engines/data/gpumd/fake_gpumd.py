#!/usr/bin/env python3
"""Stand-in for the gpumd executable in the tests: reads run.in and model.xyz,
moves the atoms with constant velocity (no forces) and appends every
dump_xyz-th step to the dump file, flushing each frame like GPUMD does.
With dump_observer, observer<k>.xyz gets the force (0.1 k, 0, 0) on every
atom for potential k (k = 0, 1, ... in run.in order)."""
import os
import sys
import time

import numpy as np

run = {}
for line in open("run.in"):
    spl = line.split("#")[0].split()
    if spl:
        run.setdefault(spl[0], []).append(spl[1:])
with open("cuda_visible_devices.txt", "w") as f:
    f.write(os.environ.get("CUDA_VISIBLE_DEVICES", "unset"))
dt = float(run["time_step"][0][0])
interval, dump_file = int(run["dump_xyz"][0][0]), run["dump_xyz"][0][1]
nsteps = int(run["run"][0][0])
n_pot = len(run["potential"])
observer = int(run["dump_observer"][0][2]) if "dump_observer" in run else 0
obs_files = [open(f"observer{k}.xyz", "a") for k in range(n_pot)] if observer else []
with open("model.xyz") as f:
    n = int(f.readline())
    header = f.readline()
    rows = [f.readline().split() for _ in range(n)]
lattice = header.split('Lattice="')[1].split('"')[0]
species = [r[0] for r in rows]
data = np.array([r[1:] for r in rows], dtype=float)
pos, vel = data[:, 0:3], data[:, 4:7]  # species pos mass vel
with open(dump_file, "a") as out:
    for step in range(nsteps):
        pos = pos + vel * dt
        if (step + 1) % interval == 0:
            out.write(f"{n}\n")
            out.write(f'pbc="T T T" Lattice="{lattice}" energy={-1.0 * (step + 1):.17g} '
                      "Properties=species:S:1:pos:R:3:vel:R:3:forces:R:3\n")
            for s, p, v in zip(species, pos, vel):
                out.write(f"{s} {p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {v[0]:.17g} {v[1]:.17g} {v[2]:.17g} 0 0 0\n")
            out.flush()
        if observer and (step + 1) % observer == 0:
            for k, obs in enumerate(obs_files):
                obs.write(f"{n}\n")
                obs.write(f'pbc="T T T" Lattice="{lattice}" Properties=species:S:1:pos:R:3:forces:R:3\n')
                for s_, p in zip(species, pos):
                    obs.write(f"{s_} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f} {0.1 * k:.8f} 0 0\n")
                obs.flush()
        if (step + 1) % interval == 0:
            time.sleep(0.002)
sys.exit(0)
