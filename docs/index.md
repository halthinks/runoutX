# Runout

Runout verifies assembly clearances, continuous straight-line withdrawal, discrete rigid
poses, and wall thickness on tessellated CAD. Export parts from CadQuery, build123d, or any
other CAD tool as STL or OBJ. Meshes should be watertight for solid checks, in a common
assembly frame, and in **millimeters** (STL and OBJ do not record units).

```bash
python -m pip install runout
runout doctor --device numpy --json
```

`numpy` is the pure NumPy/SciPy path; `cpu` requests Warp CPU. `auto` (the default) selects
CUDA when available, then Warp CPU, then NumPy. `RUNOUT_DISABLE_WARP=1` opts out of Warp.
Optional extras include `runout[boolean]` for volumetric Boolean intersections,
`runout[step]` for STEP tessellation where available, and `runout[mujoco]` for the simulation
bridge. These stacks are not imported by `import runout`.

## Python API

Load meshes once and reuse their BVHs for multiple checks:

```python
from runout import (
    check_removable_gpu,
    check_wall_thickness_gpu,
    load_part_from_file,
    pair_distance_gpu,
)

housing = load_part_from_file("housing.stl", device="numpy")
shaft = load_part_from_file("shaft.stl", device="numpy")

pair = pair_distance_gpu(shaft, housing, exact=True)
removal = check_removable_gpu(
    {"housing": housing, "shaft": shaft}, moving="shaft",
    outward=(0, 0, 1), travel_mm=50.0, min_clearance_mm=0.10,
)
wall = check_wall_thickness_gpu(housing, min_wall_mm=1.5, n_samples=60_000)
print(pair.signed_clearance_mm, pair.is_penetrating, removal.passed, wall.passed)
```

Use `check_assembly_geometry_gpu` for multi-part verification and
`pair_distance_poses_gpu` for a batch of rigid transforms. Discrete pose checks do not
certify the motion between poses. Wall thickness is measured by sampling opposing-wall
chords; it is not a proof of unsampled regions. The checks are against the input meshes,
not the underlying analytic CAD surfaces. Leave room for tessellation error in your
clearance budget.

See the [CLI and schemas](cli-and-schemas.md) for automation and offline reports, or
[MuJoCo Warp tuning](mujoco-tuning.md) for contact simulation.

## Build the docs locally

From the repository root:

```bash
python -m pip install mkdocs-material
mkdocs serve
```
