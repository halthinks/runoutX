"""Live pure-NumPy federation contracts and ECF-09 qualification checks."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import runout
from runout.findings import (
    SCHEMA_FINDING_BUNDLE,
    TERMINAL_STATES,
    canonical_receipt_sha256,
    findings_from_assembly_result,
    findings_from_poses_result,
    findings_from_swept_result,
    findings_from_wall_result,
)
from runout.schemas import SchemaValidationError, list_schemas, load_schema, validate_schema_payload

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "run_benchmarks.py"
DEVICE = "numpy"

spec = importlib.util.spec_from_file_location("runout_wave_benchmarks", BENCHMARK)
assert spec is not None and spec.loader is not None
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.fixture(autouse=True)
def disable_warp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNOUT_DISABLE_WARP", "1")


@pytest.fixture
def parts() -> dict[str, runout.GpuBvhPart]:
    meshes = {"a": bench._box((0, 1), (0, 2), (0, 2)),
              "b": bench._box((1.25, 2.25), (0, 2), (0, 2))}
    return {name: runout.GpuBvhPart(name, *mesh, device=DEVICE) for name, mesh in meshes.items()}


def wire(value: Any) -> Any:
    """Project existing to_dict values into strict JSON without changing core APIs."""
    if isinstance(value, dict):
        return {key: wire(item) for key, item in value.items()}
    if isinstance(value, list):
        return [wire(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def assert_receipt(bundle: dict[str, Any], gate: str, state: str) -> None:
    validate_schema_payload("runout-finding-v1", bundle)
    assert bundle["schema"] == SCHEMA_FINDING_BUNDLE
    assert bundle["gate"] == gate
    assert bundle["terminal_state"] == state in TERMINAL_STATES
    assert bundle["passed"] is (state == "accepted")
    assert bundle["physical_clearance_authorized"] is False
    assert bundle["runout_version"] == runout.__version__
    assert bundle["device"] == DEVICE
    assert bundle["findings"]
    unsigned = deepcopy(bundle)
    digest = unsigned.pop("receipt_sha256")
    encoded = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    assert digest == hashlib.sha256(encoded).hexdigest() == canonical_receipt_sha256(bundle)


def test_schema_resources_and_lazy_optional_imports() -> None:
    names = list_schemas()
    assert names == tuple(f"runout-{gate}-v1" for gate in ("static", "swept", "wall", "poses", "finding"))
    for name in names:
        schema = load_schema(name)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert schema["$id"] == f"https://axial-compute.github.io/runout/schemas/{name}.schema.json"
        schema["$id"] = "changed"
        assert load_schema(name)["$id"] != "changed"
    with pytest.raises(KeyError, match="Unknown runout schema"):
        load_schema("../runout-static-v1")
    subprocess.run([sys.executable, "-c", '''
import sys

class NoOptionalImports:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'manifold3d', 'nanocct', 'OCP', 'mujoco', 'mujoco_warp'}:
            raise AssertionError(f'Unexpected optional import: {fullname}')

sys.meta_path.insert(0, NoOptionalImports())
import runout
import runout.findings
from runout.schemas import load_schema
assert load_schema('runout-finding-v1')['type'] == 'object'
'''], cwd=ROOT, check=True)


def test_static_boundary_and_canonical_source_digests(parts) -> None:
    result = runout.check_assembly_geometry_gpu(parts, min_clearance_mm=0.25, device=DEVICE,
                                               compute_overlap_volume=False)
    assert result.passed and result.min_clearance_mm == 0.25
    payload = wire(result.to_dict())
    validate_schema_payload("runout-static-v1", payload)
    d1, d2 = "a" * 64, "b" * 64
    accepted = findings_from_assembly_result(result, min_clearance_mm=0.25, source_digests={"b": d2, "a": d1})
    assert_receipt(accepted, "static", "accepted")
    same = findings_from_assembly_result(replace(result, wall_ms=123.0), min_clearance_mm=0.25,
                                         source_digests={"a": d1, "b": d2})
    assert accepted == same
    stricter = findings_from_assembly_result(result, min_clearance_mm=math.nextafter(0.25, math.inf))
    assert_receipt(stricter, "static", "repair_possible")
    assert stricter["findings"][0]["parts"] == ["a", "b"]
    with pytest.raises(ValueError, match="min_clearance_mm"):
        findings_from_assembly_result(result, min_clearance_mm=math.nan)
    changed = deepcopy(accepted)
    changed["findings"][0]["measured_mm"] += 0.01
    assert canonical_receipt_sha256(changed) != changed["receipt_sha256"]
    assert accepted["findings"][0]["measured_mm"] == 0.25


def test_static_penetration_and_unknown_volume(parts) -> None:
    parts["b"].translate((-0.5, 0, 0))
    result = runout.check_assembly_geometry_gpu(parts, device=DEVICE, compute_overlap_volume=False)
    assert not result.passed and result.min_clearance_mm < 0.0
    # NaN is a possible failed Boolean measurement; the finding must remain valid JSON.
    result = replace(result, pairs=[replace(result.pairs[0], overlap_mm3=math.nan)])
    bundle = findings_from_assembly_result(result)
    assert_receipt(bundle, "static", "repair_possible")
    assert bundle["findings"][0]["overlap_mm3"] is None
    assert bundle["findings"][0]["measured_mm"] < 0.0
    with pytest.raises(SchemaValidationError, match="finite"):
        validate_schema_payload("runout-static-v1", result.to_dict())
    validate_schema_payload("runout-static-v1", wire(result.to_dict()))


def test_swept_clear_path_and_checker_fail_closed(parts) -> None:
    good = runout.check_removable_gpu(parts, "a", (-1, 0, 0), travel_mm=25.0, device=DEVICE)
    assert good.passed
    validate_schema_payload("runout-swept-v1", wire(good.to_dict()))
    accepted = findings_from_swept_result(good, moving=["a"], travel_mm=25, device=DEVICE)
    assert_receipt(accepted, "swept", "accepted")
    assert abs(accepted["findings"][0]["measured_mm"] - 25.0) <= 1.0e-5
    for moving, travel in (("b", 25.0), ("a", 26.0)):
        unverified = findings_from_swept_result(good, moving=moving, travel_mm=travel, device=DEVICE)
        assert_receipt(unverified, "swept", "capability_unavailable")
    bad = runout.check_removable_gpu(parts, "a", (0, 0, 0), travel_mm=25.0, device=DEVICE)
    assert bad.status == "checker_error"
    assert_receipt(findings_from_swept_result(bad, moving="a", travel_mm=25, device=DEVICE),
                   "swept", "capability_unavailable")
    with pytest.raises(ValueError, match="travel_mm"):
        findings_from_swept_result(good, moving="a", travel_mm=0, device=DEVICE)


def test_poses_order_clearance_bounds_and_empty(parts) -> None:
    transforms = np.repeat(np.eye(4)[None, :, :], 2, axis=0)
    transforms[1, 0, 3] = 0.125
    poses = runout.pair_distance_poses_gpu(parts["a"], parts["b"], transforms, max_dist_mm=1.0)
    payload = {"results": [wire(pose.to_dict()) for pose in poses]}
    validate_schema_payload("runout-poses-v1", payload)
    assert [r.signed_clearance_mm for r in poses] == [0.25, 0.125]
    kwargs = dict(part_a="a", part_b="b", device=DEVICE)
    accepted = findings_from_poses_result(poses, min_clearance_mm=0.125, **kwargs)
    assert_receipt(accepted, "poses", "accepted")
    assert accepted["findings"][0]["measured_mm"] == 0.125
    violation = findings_from_poses_result(poses, min_clearance_mm=0.25, **kwargs)
    assert_receipt(violation, "poses", "repair_possible")
    assert "Pose 1" in violation["findings"][0]["message"]
    capped = runout.pair_distance_poses_gpu(parts["a"], parts["b"], transforms, max_dist_mm=0.0)
    assert capped[1].lower_bound_mm < 0.25 < capped[1].upper_bound_mm
    assert_receipt(findings_from_poses_result(capped, min_clearance_mm=0.25, **kwargs),
                   "poses", "capability_unavailable")
    assert_receipt(findings_from_poses_result([], **kwargs), "poses", "capability_unavailable")


def test_wall_witness_threshold_and_missing_evidence() -> None:
    plate = runout.GpuBvhPart("wall", *bench._box((0, 8), (0, 8), (0, 0.5)), device=DEVICE)
    result = runout.check_wall_thickness_gpu(plate, min_wall_mm=0.5, n_samples=64,
                                            confirm_midpoints=True, return_samples=True, device=DEVICE)
    assert result.passed is True and result.n_valid_hits > 0
    validate_schema_payload("runout-wall-v1", wire(result.to_dict()))
    good = findings_from_wall_result(result, part_name="wall", min_wall_mm=0.5)
    assert_receipt(good, "wall", "accepted")
    finding, = good["findings"]
    assert math.dist(finding["witness_a_mm"], finding["witness_b_mm"]) == pytest.approx(0.5, abs=1e-9)
    bad = findings_from_wall_result(result, part_name="wall", min_wall_mm=0.51)
    assert_receipt(bad, "wall", "repair_possible")
    no_hits = replace(result, n_valid_hits=0, thinnest_measured_mm=math.inf, worst_point_a=None, worst_point_b=None)
    missing = findings_from_wall_result(no_hits, part_name="wall", min_wall_mm=0.5)
    assert_receipt(missing, "wall", "capability_unavailable")
    assert missing["findings"][0]["measured_mm"] is None


@pytest.mark.parametrize(("field", "value", "message"), [
    ("physical_clearance_authorized", True, "expected False"),
    ("physical_clearance_authorized", 0, "expected False"),
    ("gate", "other", "expected one of"),
    ("terminal_state", "unknown", "expected one of"),
    ("passed", 1, "expected boolean"),
    ("findings", {}, "expected array"),
    ("source_digests", {"part": math.inf}, "finite"),
    ("receipt_sha256", "a" * 63 + "g", "matching"),
    ("extra", None, "unexpected property"),
])
def test_schema_invalid_envelope(field, value, message) -> None:
    bundle = findings_from_poses_result([], part_a="a", part_b="b", device=DEVICE)
    with pytest.raises(SchemaValidationError, match=message):
        validate_schema_payload("runout-finding-v1", dict(bundle, **{field: value}))


def test_schema_nested_violations(parts) -> None:
    bundle = findings_from_poses_result([], part_a="a", part_b="b", device=DEVICE)
    invalid = deepcopy(bundle)
    del invalid["findings"][0]["code"]
    with pytest.raises(SchemaValidationError, match=r"findings.*\[0\].*code"):
        validate_schema_payload("runout-finding-v1", invalid)
    for witness, match in (([0, 0], "array length"), ([0, math.nan, 0], "finite"), ([0, True, 0], "number")):
        invalid = deepcopy(bundle)
        invalid["findings"][0]["witness_a_mm"] = witness
        with pytest.raises(SchemaValidationError, match=match):
            validate_schema_payload("runout-finding-v1", invalid)
    payload = wire(runout.check_assembly_geometry_gpu(parts, device=DEVICE).to_dict())
    for count in (1.5, True, "1"):
        with pytest.raises(SchemaValidationError, match="expected integer"):
            validate_schema_payload("runout-static-v1", dict(payload, n_pairs_total=count))


def test_ecf09_live_quick_receipt_and_cli_failure(tmp_path, capsys) -> None:
    path = tmp_path / "qualification.json"
    assert bench.main(["--quick", "--device", DEVICE, "--json", "--out", str(path)]) == 0
    stdout = capsys.readouterr().out
    assert stdout == path.read_text()
    receipt = json.loads(stdout)
    assert receipt["schema"] == "runout/ecf09-benchmark-receipt/v1"
    assert receipt["all_oracle_checks_passed"] is True
    assert receipt["receipt_sha256"] == canonical_receipt_sha256(receipt)
    assert receipt["device"] == DEVICE
    cases = receipt["cases"]
    assert len(cases) == 4 and all(case["oracle_checks_passed"] for case in cases.values())
    static = cases["static_clearance_fp64"]["measurements"]
    swept = cases["swept_thin_circlip_zero_tunneling"]["measurements"]
    poses = cases["batched_se3_poses_sweep"]["measurements"]
    walls = cases["wall_thickness_midpoint_confirmed"]["measurements"]
    assert static["x_offset_mm"] == 10_000 and abs(static["measured_mm"] - 0.25) < 1e-9
    assert swept["clip_thickness_mm"] == 0.4 and swept["travel_mm"] == 25.0
    assert swept["contact_interval_mm"] == [5.6, 7.0] and abs(swept["failure_t_mm"] - 7.0) < 1e-6
    assert swept["blocked_by"] == "circlip" and min(swept["endpoint_clearance_mm"]) > 0
    assert poses["n_poses"] == 60 and abs(poses["minimum_mm"] - poses["expected_minimum_mm"]) < 1e-9
    assert poses["max_abs_error_mm"] < 1e-9
    assert walls["air_gap_mm"] == 0.4
    for name, thickness, passed in (("thin_plate", 0.50, False), ("twin_plate", 1.60, True)):
        assert abs(walls[name]["measured_mm"] - thickness) < 1e-9
        assert walls[name]["passed"] is passed
    gates = {
        "static_clearance_fp64": ("static", ["accepted"]),
        "swept_thin_circlip_zero_tunneling": ("swept", ["unsatisfiable"]),
        "batched_se3_poses_sweep": ("poses", ["accepted"]),
        "wall_thickness_midpoint_confirmed": ("wall", ["repair_possible", "accepted"]),
    }
    for case, (gate, states) in gates.items():
        digests = receipt["fixture_digests_sha256"][case]
        assert digests and all(len(digest) == 64 and int(digest, 16) >= 0 for digest in digests.values())
        for bundle, state in zip(cases[case]["finding_bundles"], states, strict=True):
            assert_receipt(bundle, gate, state)
            assert bundle["source_digests"] == digests
    assert bench.run_qualification(DEVICE, quick=True) == receipt
    assert bench.main(["--quick", "--device", "cuda:0", "--json"]) == 1
    failed = json.loads(capsys.readouterr().out)
    assert not failed["all_oracle_checks_passed"] and "device" in failed["errors"]
    assert failed["receipt_sha256"] == canonical_receipt_sha256(failed)


def test_procedural_geometry_winding_and_notebook() -> None:
    meshes = [bench._octagonal_prism(2, 0, 1), bench._octagonal_prism(2, 0, 1, inner=1),
              bench._extrude_grid((0, 1, 2, 3), (0, 1, 2, 3), {(i, j) for i in range(3) for j in range(3)} - {(1, 1)}, 0, 1)]
    for mesh in meshes:
        part = runout.GpuBvhPart("fixture", *mesh, device=DEVICE)
        assert part.watertight
        xyz = mesh[0][mesh[1]]
        assert np.sum(np.einsum("ij,ij->i", xyz[:, 0], np.cross(xyz[:, 1], xyz[:, 2]))) > 0.0
    notebook = json.loads((ROOT / "examples" / "runout_colab_gpu_quickstart.ipynb").read_text(encoding="utf-8"))
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 5)
    assert notebook["metadata"]["accelerator"] == "GPU"
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            ast.parse("".join(cell["source"]))
