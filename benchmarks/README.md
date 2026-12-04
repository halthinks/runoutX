# ECF-09 provider qualification

From a source checkout (or an unpacked source distribution), with Runout installed:

```sh
python benchmarks/run_benchmarks.py --quick --device cuda:0 --json --out ecf09-receipt.json
RUNOUT_DISABLE_WARP=1 PYTHONPATH=src python benchmarks/run_benchmarks.py --quick --device numpy --json
```

`--device` accepts `auto`, `cuda:0`, `cpu` (Warp CPU where available), and
`numpy`. The receipt records the resolved backend. Request `cuda:0` explicitly
when qualifying a GPU; an automatic CPU fallback is not GPU evidence. No CAD
files or optional solid modeling package are needed. `--quick` uses 60 poses and
128 requested wall samples per fixture; the default uses 180 and 1,024.
`--json` prints the receipt; `--out` writes the same JSON to a file. Exit `0`
means all oracles passed, not that all fixture gates passed: the blocked shaft
and the thin wall are required negative controls. Exit `1` is a qualification
failure, including an unavailable explicitly requested backend.

| Case | Independent oracle |
| --- | --- |
| `static_clearance_fp64` | Two planar faces at x = 10,000 and 10,000.25 mm with overlapping YZ projections give exactly 0.25 mm clearance against a 0.20 mm floor. |
| `swept_thin_circlip_zero_tunneling` | The coaxial shaft's axial interval is `[t, t + 1]` mm and the 0.40 mm circlip spans `[6.6, 7]` mm. Their radial sections overlap, so contact is on `[5.6, 7]` mm although both endpoints of the 25 mm withdrawal are clear. The continuous solver works back from the withdrawn position and must report the far boundary at 7 mm within **strictly less than 1e-6 mm**. |
| `batched_se3_poses_sweep` | For the rotating four-tooth cross, its X support under rotation is `max(3|cos θ| + 0.75|sin θ|, 0.75|cos θ| + 3|sin θ|)`. The long bar covers the cross's YZ projection, so the exact gap is `5 - tx - support` mm. Every pose is checked, not just the minimum. |
| `wall_thickness_midpoint_confirmed` | Wide slotted ligaments make Z thickness the limiting inward-normal chord. A 0.50 mm plate fails the 1.0 mm floor; two 1.60 mm plates separated by 0.40 mm of air pass. The midpoint of each returned worst chord must be in material, not in the slot or the air gap. |

The three closed-form distance/chord comparisons use absolute error **strictly
less than 1e-9 mm**. Pose checks are discrete; the circlip check is continuous.
Wall qualification evaluates the sampled inward-normal measurements, not every
possible point in the solid.

The `runout/ecf09-benchmark-receipt/v1` receipt includes the measurements, oracle
verdicts, and normalized ECF-05/ECF-10 finding bundles. It omits timings and
machine identifiers. Fixture SHA-256s bind dtype, shape, and little-endian
contiguous vertex/index or pose bytes. To recompute a receipt's `receipt_sha256`,
remove only its top-level digest, serialize with Python `json.dumps` using
`sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=True`, `allow_nan=False`,
and hash the ASCII bytes. Repeat on each inner finding bundle to check its own
digest. Digests detect mismatched evidence; they do not authenticate a provider
or authorize physical clearance. Backend measurements and witnesses can differ
within the stated numerical bounds, so compare oracles rather than expecting
identical receipt digests across backends.

## Versioned gate contracts

Use `runout.schemas.list_schemas()`, `load_schema(name)` and
`validate_schema_payload(name, payload)`. The four gate schemas describe JSON
projections of Python `to_dict()` results, not CLI command output. Static uses
`StepAssemblyGeometryResult`, swept uses one `SequenceStepResult`, wall uses
`WallThicknessResult`, and poses uses `{"results": [...]}` containing ordered
`PairDistanceResult` objects. Replace any unavailable/non-finite measurements
in these projections with JSON `null`. Do not change existing API result types
or use JSON `NaN` / `Infinity` on the wire.

`runout.findings` emits `runout/engineering-finding-bundle/v1` receipts for
these four gates. A missing witness is `null` rather than an invented point.
An accepted gate is local evidence only; `physical_clearance_authorized` is
always `false`.
