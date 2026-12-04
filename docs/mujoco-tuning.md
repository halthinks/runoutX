# MuJoCo Warp tuning

Install `runout[mujoco]` in a supported Python environment. `runout.mujoco` integrates
exact CAD mesh contacts into MuJoCo Warp; keep a reference to the bridge for the lifetime
of the rollout. Register only pairs that need exact CAD contact. Native collision handling
continues for unmanaged pairs. See `examples/mujoco_warp_insertion.py` in the repository
for an end-to-end example, including a `--allow-cpu` smoke run.

## Units: `part_unit`

MuJoCo uses meters. If your Runout mesh coordinates are in mm, keep `part_unit="mm"`
(the default, `1e-3` meters per mesh unit), and ensure MuJoCo's mesh assets represent the
same dimensions. Use `part_unit="m"` for meshes already in meters. A positive numeric
`part_unit` specifies meters per mesh unit. Use `ContactPairSpec(part_unit_a=...,
part_unit_b=...)` with the pair's geom identifiers only when an individual part needs an
override. Don't scale a mesh to meters yourself and then also pass `part_unit="mm"`.
Inspect contact depths and compare them to a known dimension before tuning the solver.

## Contact and constraint capacity

Allocate `mjw.make_data(model, nworld=..., nconmax=..., njmax=...)` before stepping.
Size `nconmax` for simultaneous **managed and native** contacts per world; size `njmax`
for solver constraints, not just the number of points (one contact can contribute multiple
constraints). `ContactPairSpec(max_contacts=...)` can limit points for an individual managed
pair; it does not limit other pairs or native contacts. For a simple insertion, `nconmax=32`
and `njmax=128` are starting points, not universal bounds.

Drive all worlds through representative high-contact cases, then use
`inspect_contacts(mjw_data, bridge)` **outside capture**. Check `contacts_per_world`,
`nacon_overflow` (global contact-buffer overflow), and `cand_overflow_total` (internal
candidate overflow). Leave headroom above the observed peaks and re-test. Larger `nconmax`
and `njmax` increase memory use. Reallocate data and re-capture whenever capacity or the
world count changes.

## CUDA graph capture

On CUDA, build parts and upload the model/data, attach the bridge, run `mjw.forward`, and
warm up the exact kernels you intend to capture. Synchronize before capture. For example,
with `mjw`, `mjw_model`, `mjw_data`, and the `bridge` already initialized on the same CUDA
Warp device:

```python
import warp as wp
from runout.mujoco import inspect_contacts

mjw.forward(mjw_model, mjw_data)
for _ in range(2):
    mjw.step(mjw_model, mjw_data)
wp.synchronize()

with wp.ScopedCapture() as capture:
    mjw.step(mjw_model, mjw_data)
for _ in range(100):
    wp.capture_launch(capture.graph)
wp.synchronize()

stats = inspect_contacts(mjw_data, bridge)
print(stats.nacon_overflow, stats.cand_overflow_total)
```

Keep allocation, host reads, synchronization, and diagnostics out of the capture block.
Use ordinary `mjw.step` calls on CPU. If you change devices, buffers, or contact setup,
warm up and capture a new graph against the new configuration.
