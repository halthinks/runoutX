# CLI, schemas, and MCP

## CLI and JSON output

```bash
runout info housing.stl shaft.stl --device numpy --json
runout check housing.stl shaft.stl --no-volume --min-clearance 0.10 --device numpy --json
runout swept housing.stl shaft.stl --part shaft --dir 0,0,1 --travel 50 --device numpy --json
runout wall housing.stl --min-wall 1.5 --samples 60000 --device numpy --json
runout poses shaft.stl housing.stl --translate 0,0,10 --steps 11 --device numpy --json
```

Run `runout <command> --help` for flags. `--json` emits one strict JSON result to stdout
when the command completes, including when a verification gate fails. Missing or
nonfinite measurements are encoded as `null`. Do not treat `null` as zero. Values labeled
as bounds (such as pairs decided by `aabb_bound`) are not exact distances.

| Exit code | Meaning |
| --- | --- |
| `0` | Successful command, or all evaluated checks passed |
| `1` | A check ran and failed its acceptance criteria; JSON is still available |
| `2` | Invalid arguments/input, unavailable required backend, or execution error; read stderr |

### Verification manifest

Save this as `verify.json` beside the meshes. Relative mesh paths in a manifest resolve
from the manifest directory. Mesh names default to the file stems when `parts` is a list.

```json
{
  "name": "Example assembly",
  "device": "numpy",
  "parts": ["housing.stl", "shaft.stl"],
  "gates": [
    {"type": "static", "name": "Fit", "min_clearance_mm": 0.10, "no_volume": true},
    {"type": "wall", "name": "Housing wall", "part": "housing", "min_wall_mm": 1.5, "samples": 60000}
  ]
}
```

Run `runout verify verify.json --json > verify-result.json`. The top-level result includes
`passed` and `gates`; each gate has a `name`, `type`, `status`, and `result` (or `null`
when skipped). Gate types are `static`, `sequence`, `poses`, and `wall`. Static results
include `pairs` with `part_a`, `part_b`, and `signed_clearance_mm`; sequences include
`steps` with `moving`, `blocked_by`, and `failure_t_mm`; wall results include
`thinnest_measured_mm` and `n_valid_hits`.

### Offline reports and GitHub Actions

On exit `0` or `1`, render the JSON as a standalone report:

```bash
python -m runout.report_html verify-result.json verify-report.html
```

From Python, use `generate_html_report(payload)` for a string or
`write_html_report(payload, "verify-report.html")` for a file. Pass a decoded CLI or MCP
payload (or a verification result's `.to_dict()`). No browser network access is needed.

In Actions, check out your files first. If using the action from another repository, pin
`Axial-Compute/runout` to a trusted release commit instead of `.`.

```yaml
steps:
  - uses: actions/checkout@v4
  - uses: ./
    with:
      manifest: verify.json
      device: numpy
      html-report: verify-report.html
```

The action preserves the verification exit code and writes an optional report on either
pass or failure. The report's parent directory must exist. To upload the report even if
a gate fails, use a subsequent artifact upload step with `if: ${{ always() }}`.

## Local MCP server

Run `runout-mcp` (or `python -m runout.mcp_server`) as a **local stdio** MCP server. It
uses one UTF-8 JSON-RPC 2.0 message per line, with no server network listener or MCP SDK.
Connect only a trusted client: the process can read mesh files accessible to its user.
Use absolute paths if the client does not share the CAD export directory.

Start with `initialize` and `notifications/initialized`, discover schemas via `tools/list`,
and invoke a tool with `tools/call`. Every tool accepts `device: "numpy"`, `"cpu"`, or
`"auto"`. Local `.stl` and `.obj` paths are supported. For `paths` lists, use distinct file
stems so tools can unambiguously identify parts.

| Tool | Required arguments | Key optional arguments |
| --- | --- | --- |
| `runout_doctor` | none | `device` |
| `runout_info` | `paths` | `device` |
| `runout_check` | `paths` (at least two) | `min_clearance_mm` |
| `runout_swept` | `paths`, `moving` (file stem), `outward` (3-vector) | `travel_mm`, `min_clearance_mm` |
| `runout_wall` | `path` | `min_wall_mm`, `n_samples` |
| `runout_poses` | `path_a`, `path_b`, `transforms` | `transforms_b`, `min_clearance_mm` |

`transforms` is a nonempty array of row-major rigid 4×4 matrices with translations in mm.
`transforms_b`, if supplied, must have the same count. These are **discrete poses**; use
`runout_swept` to check continuous straight-line withdrawal. `runout_check` and
`runout_poses` return exact FP64 mesh clearance and reject penetration/crossing without
requiring a boolean overlap volume.

Example request (one line after initialization):

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"runout_check","arguments":{"paths":["housing.stl","shaft.stl"],"min_clearance_mm":0.1,"device":"numpy"}}}
```

Read the JSON payload from `result.content[0].text`. `result.isError: true` indicates an
invalid tool argument or an execution error, not an ordinary geometric failure. For
verification tools, inspect `passed` in the payload to determine the geometric outcome.
