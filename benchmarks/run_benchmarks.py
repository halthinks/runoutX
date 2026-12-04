#!/usr/bin/env python3
"""Procedural ECF-09 provider qualification against closed-form geometry."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

from runout import (
    GpuBvhPart,
    __version__,
    check_assembly_geometry_gpu,
    check_removable_gpu,
    check_wall_thickness_gpu,
    pair_distance_gpu,
    pair_distance_poses_batch_gpu,
    resolve_device,
)
from runout.findings import (
    canonical_receipt_sha256,
    findings_from_assembly_result,
    findings_from_poses_result,
    findings_from_swept_result,
    findings_from_wall_result,
)

RECEIPT_SCHEMA = "runout/ecf09-benchmark-receipt/v1"
DEVICES = ("auto", "cuda:0", "cpu", "numpy")
FP64_TOL_MM = 1.0e-9
SWEEP_TOL_MM = 1.0e-6
Mesh = tuple[np.ndarray, np.ndarray]
CaseOutput = tuple[dict[str, Any], dict[str, str]]


def _extrude_grid(xs: Sequence[float], ys: Sequence[float], cells: set[tuple[int, int]], z0: float, z1: float) -> Mesh:
    """Extrude the union of grid cells, triangulating only the exterior faces."""
    vertices: list[tuple[float, float, float]] = []
    indices: dict[tuple[int, int, int], int] = {}
    triangles: list[tuple[int, int, int]] = []

    def vertex(i: int, j: int, layer: int) -> int:
        key = (i, j, layer)
        if key not in indices:
            indices[key] = len(vertices)
            vertices.append((xs[i], ys[j], z1 if layer else z0))
        return indices[key]

    def quad(a: int, b: int, c: int, d: int) -> None:
        triangles.extend(((a, b, c), (a, c, d)))

    for i, j in sorted(cells):
        corner = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
        a, b, c, d = bottom = [vertex(x, y, 0) for x, y in corner]
        e, f, g, h = top = [vertex(x, y, 1) for x, y in corner]
        quad(d, c, b, a)
        quad(e, f, g, h)
        for k, (di, dj) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
            if (i + di, j + dj) not in cells:
                l = (k + 1) % 4
                quad(bottom[k], bottom[l], top[l], top[k])
    return np.array(vertices, dtype=np.float64), np.array(triangles, dtype=np.int32)


def _box(xs: tuple[float, float], ys: tuple[float, float], zs: tuple[float, float]) -> Mesh:
    return _extrude_grid(xs, ys, {(0, 0)}, *zs)


# Dyadic, counterclockwise octagon. No transcendental rounding in fixture bytes.
_OCTAGON = np.array([(1, .5), (.5, 1), (-.5, 1), (-1, .5),
                     (-1, -.5), (-.5, -1), (.5, -1), (1, -.5)], dtype=np.float64)


def _octagonal_prism(outer: float, z0: float, z1: float, *, inner: float = 0.0) -> Mesh:
    def layer(scale: float, z: float) -> np.ndarray:
        return np.column_stack((_OCTAGON * scale, np.full(len(_OCTAGON), z)))

    n = len(_OCTAGON)
    vertices = [layer(outer, z0), layer(outer, z1)]
    if inner:
        vertices.extend([layer(inner, z0), layer(inner, z1)])
    triangles = []
    for i in range(n):
        j = (i + 1) % n
        triangles.extend(((i, j, j+n), (i, j+n, i+n)))
        if inner:
            a, b, c, d = i+2*n, j+2*n, i+3*n, j+3*n
            triangles.extend(((a, d, b), (a, c, d),                 # bore
                              (i, b, j), (i, a, b),                 # bottom annulus
                              (i+n, j+n, d), (i+n, d, c)))          # top annulus
        elif 0 < i < n-1:
            triangles.extend(((0, j, i), (n, i+n, j+n)))
    return np.vstack(vertices), np.array(triangles, dtype=np.int32)


def _mesh_digest(mesh: Mesh) -> str:
    return _array_digest((mesh[0], "<f8"), (mesh[1], "<i4"))


def _array_digest(*arrays: tuple[np.ndarray, str]) -> str:
    digest = hashlib.sha256()
    for array, dtype in arrays:
        normalized = np.ascontiguousarray(array, dtype=dtype)
        digest.update(f"{dtype}:{','.join(map(str, normalized.shape))};".encode("ascii"))
        digest.update(normalized.tobytes())
    return digest.hexdigest()


def _fixtures(device: str, **meshes: Mesh) -> tuple[dict[str, GpuBvhPart], dict[str, str]]:
    parts = {name: GpuBvhPart(name, *mesh, device=device) for name, mesh in meshes.items()}
    return parts, {name: _mesh_digest(mesh) for name, mesh in meshes.items()}


def _finite(value: float | None) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


def _error(measured: float | None, exact: float) -> float | None:
    return _finite(abs(measured - exact)) if measured is not None else None


def _matches(error: float | None, tolerance: float) -> bool:
    return error is not None and error < tolerance


def _case(checks: dict[str, bool], measurements: dict[str, Any], *findings: dict[str, Any]) -> dict[str, Any]:
    return {"oracle_checks_passed": all(checks.values()), "oracle_checks": checks,
            "measurements": measurements, "finding_bundles": list(findings)}


def static_clearance_fp64(device: str) -> CaseOutput:
    """Parallel faces at x=10,000 mm with a 1/4 mm gap and overlapping YZ projections."""
    x, exact, threshold = 10_000.0, 0.25, 0.20
    parts, digests = _fixtures(device,
                               fit_base=_box((x-4, x), (-2, 2), (-1, 1)),
                               fit_insert=_box((x+exact, x+4), (-1, 1), (-.5, .5)))
    result = check_assembly_geometry_gpu(parts, min_clearance_mm=threshold, max_dist_mm=1.0,
                                         device=device, compute_overlap_volume=False)
    evidence = findings_from_assembly_result(result, min_clearance_mm=threshold, source_digests=digests)
    measured = _finite(result.min_clearance_mm)
    error = _error(measured, exact)
    checks = {"clearance_parity": _matches(error, FP64_TOL_MM), "static_pass": result.passed and evidence["passed"]}
    return _case(checks, {"x_offset_mm": x, "measured_mm": measured, "exact_mm": exact,
                          "abs_error_mm": error, "abs_error_limit_mm": FP64_TOL_MM,
                          "threshold_mm": threshold}, evidence), digests


def swept_thin_circlip_zero_tunneling(device: str) -> CaseOutput:
    """A shaft traverses a clip between two clear endpoints, with no sampled-path inference."""
    travel, clip_lo, clip_hi, shaft_hi = 25.0, 6.6, 7.0, 1.0
    parts, digests = _fixtures(device,
                               shaft=_octagonal_prism(2.0, 0.0, shaft_hi),
                               housing=_octagonal_prism(5.0, -2.0, 2.0, inner=3.0),
                               circlip=_octagonal_prism(4.0, clip_lo, clip_hi, inner=1.5))
    # The radial sections overlap over positive area. In +Z the contact interval
    # is [clip_lo - shaft_hi, clip_hi - shaft_lo]; runout certifies from the
    # withdrawn endpoint toward the seat, so it reports the 7 mm far boundary.
    enter, exit_at = clip_lo - shaft_hi, clip_hi
    start = pair_distance_gpu(parts["shaft"], parts["circlip"]).signed_clearance_mm
    finish = pair_distance_gpu(parts["shaft"], parts["circlip"], offset_a_mm=(0, 0, travel)).signed_clearance_mm
    result = check_removable_gpu(parts, "shaft", (0.0, 0.0, 1.0), travel_mm=travel, device=device)
    evidence = findings_from_swept_result(result, moving="shaft", travel_mm=travel, device=device, source_digests=digests)
    error = _error(result.failure_t_mm, exit_at)
    checks = {"endpoints_clear": _matches(_error(start, enter), FP64_TOL_MM)
              and _matches(_error(finish, travel - exit_at), FP64_TOL_MM),
              "continuous_blocked_by_circlip": not result.passed and result.reason == "blocked"
              and result.blocked_by == "circlip" and evidence["terminal_state"] == "unsatisfiable",
              "failure_position_parity": _matches(error, SWEEP_TOL_MM)}
    return _case(checks, {"clip_thickness_mm": 0.40, "travel_mm": travel,
                          "contact_interval_mm": [enter, exit_at], "failure_t_mm": _finite(result.failure_t_mm),
                          "abs_error_mm": error, "abs_error_limit_mm": SWEEP_TOL_MM,
                          "endpoint_clearance_mm": [_finite(start), _finite(finish)],
                          "blocked_by": result.blocked_by}, evidence), digests


def _poses(count: int) -> np.ndarray:
    quarter = count // 4
    q = np.arange(quarter, dtype=np.float64) / quarter  # tan(theta/2) on [0, pi/2)
    c, s = (1-q*q) / (1+q*q), 2*q / (1+q*q)
    c, s = np.concatenate((c, -s, -c, s)), np.concatenate((s, c, -s, -c))
    poses = np.repeat(np.eye(4, dtype=np.float64)[None], count, axis=0)
    poses[:, 0, 0] = poses[:, 1, 1] = c
    poses[:, 1, 0], poses[:, 0, 1] = s, -s
    poses[:, 0, 3] = (np.arange(count) % 9 - 4) / 16.0
    poses[:, 1, 3] = 0.5 * s
    return poses


def batched_se3_poses_sweep(device: str, count: int) -> CaseOutput:
    """Four-tooth cross rotating/translating against a long bar with constant X face."""
    if count < 4 or count % 4:
        raise ValueError("pose count must be a positive multiple of four")
    bar_x, arm, half_width, threshold = 5.0, 3.0, 0.75, 1.0
    coords = (-arm, -half_width, half_width, arm)
    cross = _extrude_grid(coords, coords, {(1, 0), (0, 1), (1, 1), (2, 1), (1, 2)}, -0.5, 0.5)
    parts, digests = _fixtures(device, teeth=cross, bar=_box((bar_x, 6.0), (-8, 8), (-1, 1)))
    poses = _poses(count)
    digests["poses"] = _array_digest((poses, "<f8"))
    a, b = parts["teeth"], parts["bar"]
    split = count // 2
    # The default zero search cap can return an AABB bound rather than distance.
    batches = pair_distance_poses_batch_gpu(
        [(a, b, poses[:split]), (a, b, poses[split:])], max_dist_mm=4.0, exact=True,
    )
    results = [r for batch in batches for r in batch]
    # The cross is the union of two centered rectangles. Their X support
    # functions under rotation give the distance to the bar face; YZ is covered.
    c, s = np.abs(poses[:, 0, 0]), np.abs(poses[:, 0, 1])
    expected = bar_x - poses[:, 0, 3] - np.maximum(arm*c + half_width*s, half_width*c + arm*s)
    observed = np.array([r.signed_clearance_mm for r in results], dtype=np.float64)
    valid = len(results) == count and bool(np.all(np.isfinite(observed)))
    measured = float(observed.min()) if valid else None
    max_error = _finite(float(np.max(np.abs(observed - expected)))) if valid else None
    evidence = findings_from_poses_result(results, part_a=a.name, part_b=b.name, min_clearance_mm=threshold,
                                          device=device, source_digests=digests)
    checks = {"pose_count": len(results) == count, "pose_clearance_parity": _matches(max_error, FP64_TOL_MM),
              "poses_pass": evidence["passed"]}
    return _case(checks, {"n_poses": len(results), "expected_n_poses": count, "threshold_mm": threshold,
                          "minimum_mm": measured, "expected_minimum_mm": float(expected.min()),
                          "max_abs_error_mm": max_error, "abs_error_limit_mm": FP64_TOL_MM}, evidence), digests


def wall_thickness_midpoint_confirmed(device: str, n_samples: int) -> CaseOutput:
    """Through-slotted plates with wide ligaments; the twin has a 0.40 mm air gap."""
    floor, thin_mm, thick_mm, air_gap = 1.0, 0.5, 1.6, 0.4
    cells = {(i, j) for i in range(3) for j in range(3)} - {(1, 1)}
    xs, ys = (0.0, 8.0, 12.0, 20.0), (0.0, 6.0, 14.0, 20.0)
    thin = _extrude_grid(xs, ys, cells, 0, thin_mm)
    lower = _extrude_grid(xs, ys, cells, 0, thick_mm)
    upper = _extrude_grid(xs, ys, cells, thick_mm + air_gap, 2*thick_mm + air_gap)
    thick = (np.vstack((lower[0], upper[0])), np.vstack((lower[1], upper[1] + len(lower[0]))))
    parts, digests = _fixtures(device, thin_plate=thin, twin_plate=thick)
    findings, measurements, checks = [], {}, {}
    for name, exact, expected_pass in (("thin_plate", thin_mm, False), ("twin_plate", thick_mm, True)):
        result = check_wall_thickness_gpu(parts[name], min_wall_mm=floor, n_samples=n_samples,
                                          confirm_midpoints=True, device=device)
        evidence = findings_from_wall_result(result, part_name=name, min_wall_mm=floor, source_digests=digests)
        findings.append(evidence)
        error = _error(result.thinnest_measured_mm, exact)
        # Check the actual reported witness, independently of the wall result's pass flag.
        midpoint = None
        inside = False
        a, b = result.worst_point_a, result.worst_point_b
        if a is not None and b is not None and all(math.isfinite(v) for v in (*a, *b)):
            midpoint = tuple(0.5*(u + v) for u, v in zip(a, b))
            x, y, z = midpoint
            in_plate = 0.0 < z < exact or (expected_pass and thick_mm + air_gap < z < 2*thick_mm + air_gap)
            inside = in_plate and xs[0] < x < xs[-1] and ys[0] < y < ys[-1] and not (
                xs[1] <= x <= xs[2] and ys[1] <= y <= ys[2]
            )
        checks[f"{name}_classification"] = result.passed is expected_pass and evidence["passed"] is expected_pass
        checks[f"{name}_chord_parity"] = _matches(error, FP64_TOL_MM)
        checks[f"{name}_material_midpoint"] = inside
        measurements[name] = {"measured_mm": _finite(result.thinnest_measured_mm), "exact_mm": exact,
                              "abs_error_mm": error, "midpoint_mm": list(midpoint) if midpoint else None,
                              "threshold_mm": floor, "passed": result.passed}
    return _case(checks, {"air_gap_mm": air_gap, "abs_error_limit_mm": FP64_TOL_MM, **measurements}, *findings), digests


def run_qualification(device: str = "auto", *, quick: bool = False) -> dict[str, Any]:
    """Run all four oracles. Return evidence without timings or environmental identifiers."""
    cases: dict[str, dict[str, Any]] = {}
    fixture_digests: dict[str, dict[str, str]] = {}
    runners: tuple[tuple[str, Callable[[], CaseOutput]], ...] = ()
    errors: dict[str, str] = {}
    try:
        active_device = resolve_device(device)
    except (ValueError, RuntimeError, ImportError) as exc:
        active_device = None
        errors["device"] = str(exc)
    else:
        runners = (
            ("static_clearance_fp64", lambda: static_clearance_fp64(active_device)),
            ("swept_thin_circlip_zero_tunneling", lambda: swept_thin_circlip_zero_tunneling(active_device)),
            ("batched_se3_poses_sweep", lambda: batched_se3_poses_sweep(active_device, 60 if quick else 180)),
            ("wall_thickness_midpoint_confirmed", lambda: wall_thickness_midpoint_confirmed(active_device, 128 if quick else 1024)),
        )
    for name, run in runners:
        try:
            cases[name], fixture_digests[name] = run()
        except (ValueError, RuntimeError, ImportError) as exc:
            errors[name] = str(exc)
            cases[name] = _case({"executed": False}, {})
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "all_oracle_checks_passed": not errors and all(case["oracle_checks_passed"] for case in cases.values()),
        "cases": cases,
        "fixture_digests_sha256": fixture_digests,
        "device": active_device or device,
        "runout_version": __version__,
    }
    if errors:
        receipt["errors"] = errors
    receipt["receipt_sha256"] = canonical_receipt_sha256(receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--quick", action="store_true", help="Use 60 poses and fewer wall samples.")
    parser.add_argument("--json", action="store_true", help="Print the JSON receipt to stdout.")
    parser.add_argument("--out", type=Path, help="Also write the JSON receipt to a file.")
    args = parser.parse_args(argv)
    # Keep backend startup/JIT logs out of machine-readable stdout.
    with redirect_stdout(sys.stderr):
        receipt = run_qualification(args.device, quick=args.quick)
    data = json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.write_bytes(data.encode("utf-8"))
    if args.json:
        sys.stdout.write(data)
    else:
        for name, case in receipt["cases"].items():
            print(f"{'PASS' if case['oracle_checks_passed'] else 'FAIL'} {name}")
        for where, error in receipt.get("errors", {}).items():
            print(f"ERROR {where}: {error}", file=sys.stderr)
        print(f"Receipt SHA-256: {receipt['receipt_sha256']}")
    return 0 if receipt["all_oracle_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
