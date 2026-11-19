# GPUMD engine

Runs the MD of each path segment in [GPUMD](https://gpumd.org) on a GPU, like the LAMMPS
engine: GPUMD is started once per segment for `maxlen * subcycles` steps, its `dump_xyz`
output is read on the fly, and GPUMD is killed as soon as the path is complete.

`infretis.toml`:

```toml
[engine]
class = "gpumd"
gpumd = "gpumd"            # command, e.g. the full path of the executable
input_path = "gpumd_input" # directory with the run.in template
timestep = 1               # fs
subcycles = 10
temperature = 300          # K
# check_structure = true   # finite values, order_function.max_temperature and
#                          # order_function.check() per phase point -> status UNP;
#                          # frames in unphysical_frames.extxyz / pre_break_frames.extxyz
# ensemble_models = ["split1/nep.txt", "split2/nep.txt", "split3/nep.txt"]
# ensemble_every = 5       # sigma_F of the ensemble every 5 phase points ->
# sigma_threshold = 0.6    #   ensemble_log/<worker>.dat, frames above the threshold
# min_spacing = 2          #   in uncertain_frames/<worker>.extxyz

[runner]
workers = 4
wmdrun = ["0", "0", "1", "1"]  # optional: CUDA_VISIBLE_DEVICES of each worker
```

`gpumd_input/run.in` holds the potential(s) and the integrator, for example

```
potential nep.txt
ensemble nve
```

The engine adds `time_step`, `dump_xyz` and `run`, so these (and `velocity`) must not be in
the template; `infretis_temperature` is replaced by the engine temperature (for thermostats).

Configurations (initial configuration, load paths) are extended xyz files with
`Properties=species:S:1:pos:R:3:vel:R:3`, positions in Å and velocities in Å/fs, e.g. written with
`infretis.classes.engines.gpumd.write_gpumd_xyz` (from ASE: `atoms.get_velocities() * ase.units.fs`).
