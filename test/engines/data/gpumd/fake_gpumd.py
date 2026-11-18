#!/usr/bin/env python3
"""Stand-in for the gpumd executable in the tests: reads run.in and model.xyz,
moves the atoms with constant velocity (no forces) and appends every
dump_xyz-th step to the dump file, flushing each frame like GPUMD does."""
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
            time.sleep(0.002)
sys.exit(0)
