"""Normalize engineering gate evidence for ECF-05 and ECF-10.

A local pass is not physical authorization. ``repair_possible`` describes a
confirmed violation that may warrant revision, not a proof of repairability;
``unsatisfiable`` applies only to the specified motion and constraints.
None means a measurement or witness is not available from the source check.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from . import __version__
from .schemas import validate_schema_payload
from .types import (
    AssemblyGeometryResult,
    PairDistanceResult,
    SequenceStepResult,
    WallThicknessResult,
)

SCHEMA_FINDING_BUNDLE = "runout/engineering-finding-bundle/v1"
TERMINAL_STATES = ("accepted", "repair_possible", "unsatisfiable", "capability_unavailable")


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def canonical_receipt_sha256(receipt: Mapping[str, Any]) -> str:
    """Hash compact, key-sorted ASCII JSON excluding top-level receipt_sha256."""
    unsigned = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    return hashlib.sha256(_canonical_json(unsigned).encode("ascii")).hexdigest()


def _finite(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value) if value else 0.0


def _threshold(value: float, label: str, *, positive: bool = False) -> float:
    limit = _finite(value)
    if limit is None or limit < 0.0 or (positive and limit == 0.0):
        raise ValueError(f"{label} must be finite and {'positive' if positive else 'non-negative'}")
    return limit


def _point(value: Sequence[float] | None) -> list[float] | None:
    if value is None or len(value) != 3 or not all(math.isfinite(x) for x in value):
        return None
    return [float(x) if x else 0.0 for x in value]


def _finding(
    code: str,
    parts: Sequence[str],
    message: str,
    *,
    accepted: bool = False,
    measured: float | None = None,
    threshold: float | None = None,
    overlap: float | None = None,
    witness_a: Sequence[float] | None = None,
    witness_b: Sequence[float] | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": "info" if accepted else "error",
        "parts": list(parts),
        "measured_mm": _finite(measured),
        "threshold_mm": _finite(threshold),
        "overlap_mm3": _finite(overlap),
        "witness_a_mm": _point(witness_a),
        "witness_b_mm": _point(witness_b),
        "message": message,
    }


def _bundle(
    gate: str,
    state: str,
    device: str,
    findings: list[dict[str, Any]],
    source_digests: Mapping[str, str] | None,
) -> dict[str, Any]:
    bundle = {
        "schema": SCHEMA_FINDING_BUNDLE,
        "gate": gate,
        "passed": state == "accepted",
        "terminal_state": state,
        "runout_version": __version__,
        "device": device,
        "findings": findings,
        "source_digests": dict(sorted((source_digests or {}).items())),
        "physical_clearance_authorized": False,
    }
    bundle["receipt_sha256"] = canonical_receipt_sha256(bundle)
    validate_schema_payload("runout-finding-v1", bundle)
    return bundle


def findings_from_assembly_result(
    result: AssemblyGeometryResult,
    *,
    min_clearance_mm: float = 0.0,
    device: str = "auto",
    source_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Preserve static checker failures and enforce the requested clearance floor."""
    threshold = _threshold(min_clearance_mm, "min_clearance_mm")
    issues, unavailable = [], []
    for pair in result.pairs:
        parts = sorted((pair.part_a, pair.part_b))
        measured = _finite(pair.signed_clearance_mm)
        if not pair.passed or (
            measured is not None and measured < threshold and pair.decided_by != "aabb_bound"
        ):
            issues.append(_finding(
                "static_pair_violation", parts, f"Pair failed the static gate ({pair.decided_by}).",
                measured=measured, threshold=threshold, overlap=pair.overlap_mm3,
            ))
        elif measured is None or measured < threshold:
            unavailable.append(_finding(
                "static_pair_unverified", parts, "Pair evidence does not certify the requested clearance.",
                measured=measured, threshold=threshold, overlap=pair.overlap_mm3,
            ))
    for keepout in result.keepout_clearances:
        if not keepout.passed:
            issues.append(_finding(
                "static_keepout_violation", [keepout.closest_part] if keepout.closest_part else [],
                f"Keep-out {keepout.name!r} failed.", measured=keepout.min_clearance_mm,
                threshold=keepout.required_clearance_mm, overlap=keepout.overlap_mm3,
            ))
    for coax in result.coaxial_results:
        if not coax.passed:
            issues.append(_finding(
                "static_coaxiality_violation", sorted((coax.part_a, coax.part_b)),
                f"Coaxiality check {coax.name!r} failed.", measured=coax.axis_offset_mm,
            ))
    for part in result.single_component_violations:
        issues.append(_finding("static_disconnected_part", [part], "Part is not a single connected component."))
    if not result.passed and not (issues or unavailable):
        unavailable.append(_finding("static_unverified", [], "Static checker failed without pair or feature evidence."))
    if issues or unavailable:
        state = "repair_possible" if issues else "capability_unavailable"
        findings = sorted(issues + unavailable, key=_canonical_json)
    else:
        state = "accepted"
        findings = [_finding(
            "static_accepted", [], "Assembly passed the static gate.", accepted=True,
            measured=result.min_clearance_mm, threshold=threshold, overlap=result.max_overlap_mm3,
        )]
    return _bundle("static", state, result.device if device == "auto" else device, findings, source_digests)


def findings_from_swept_result(
    result: SequenceStepResult,
    *,
    moving: str | Sequence[str],
    travel_mm: float,
    device: str = "auto",
    source_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Normalize a continuous withdrawal check; distance fields are travel along its path."""
    threshold = _threshold(travel_mm, "travel_mm", positive=True)
    names = (moving,) if isinstance(moving, str) else tuple(moving)
    certified = _finite(result.certified_travel_mm)
    measured = _finite(result.failure_t_mm)
    # At a zero-clearance seat the solver excludes a 1e-5 mm seating window.
    if not names or sorted(names) != sorted(result.moving):
        state, code, message = "capability_unavailable", "swept_moving_mismatch", "Requested moving group was not checked."
    elif result.passed and result.status == "pass" and certified is not None and threshold - certified <= 1.0e-5 + 1.0e-12:
        state, code, message = "accepted", "swept_accepted", "Continuous withdrawal passed with the checker's seating allowance."
        measured = certified
    elif result.passed:
        state, code, message = "capability_unavailable", "swept_travel_unverified", "Requested travel is not certified."
        measured = certified
    elif result.status == "fail" and result.reason in ("blocked", "welded"):
        state, code, message = "unsatisfiable", f"swept_{result.reason}", "Fixed withdrawal is blocked."
    elif result.status == "fail" and result.reason in ("clearance", "overlap"):
        state, code, message = "repair_possible", f"swept_{result.reason}", "Withdrawal violated the clearance or overlap condition."
    else:
        state, code, message = "capability_unavailable", "swept_unverified", "The checker did not certify withdrawal."
    if result.note:
        message += f" {result.note}"
    parts = sorted(set(names) | ({result.blocked_by} if result.blocked_by else set()))
    overlaps = [_finite(value) for value in result.final_overlap_mm3.values()]
    overlap = max((value for value in overlaps if value is not None), default=None)
    if result.blocked_by in result.final_overlap_mm3:
        overlap = _finite(result.final_overlap_mm3[result.blocked_by])
    return _bundle("swept", state, device, [_finding(
        code, parts, message, accepted=state == "accepted", measured=measured, threshold=threshold, overlap=overlap,
    )], source_digests)


def findings_from_wall_result(
    result: WallThicknessResult,
    *,
    part_name: str,
    min_wall_mm: float,
    device: str = "auto",
    source_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Check a sampled wall floor using the wall checker's numerical allowance."""
    threshold = _threshold(min_wall_mm, "min_wall_mm", positive=True)
    measured = _finite(result.thinnest_measured_mm)
    if result.n_valid_hits <= 0 or measured is None:
        state, code, message = "capability_unavailable", "wall_unverified", "No finite, valid inward-normal chord was measured."
    elif measured < threshold - min(1.0e-7, 1.0e-5 * threshold) or (
        result.min_wall_mm == threshold and result.passed is False
    ):
        state, code, message = "repair_possible", "wall_too_thin", "Measured wall is below the requested floor."
    else:
        state, code, message = "accepted", "wall_accepted", "Sampled wall meets the requested floor."
    return _bundle("wall", state, result.device if device == "auto" else device, [_finding(
        code, [part_name], message, accepted=state == "accepted", measured=measured, threshold=threshold,
        witness_a=result.worst_point_a, witness_b=result.worst_point_b,
    )], source_digests)


def findings_from_poses_result(
    results: Sequence[PairDistanceResult],
    *,
    part_a: str,
    part_b: str,
    min_clearance_mm: float = 0.0,
    device: str = "auto",
    source_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Normalize discrete pose clearance evidence (not continuous motion evidence)."""
    threshold = _threshold(min_clearance_mm, "min_clearance_mm")
    parts = [part_a, part_b]
    findings = []
    worst: tuple[float, int, PairDistanceResult] | None = None
    violation = False
    for index, result in enumerate(results):
        measured = _finite(result.signed_clearance_mm)
        lower = _finite(result.lower_bound_mm)
        upper = _finite(result.upper_bound_mm)
        if result.is_penetrating or (measured is not None and measured < 0.0) or (
            upper is not None and upper < threshold
        ):
            violation = True
            findings.append(_finding(
                "pose_clearance_violation", parts, f"Pose {index} failed the clearance gate.",
                measured=measured, threshold=threshold, overlap=result.overlap_mm3,
            ))
        elif measured is None or lower is None or lower < threshold or measured < threshold:
            findings.append(_finding(
                "pose_unverified", parts, f"Pose {index} does not certify the requested clearance.",
                measured=measured, threshold=threshold, overlap=result.overlap_mm3,
            ))
        elif worst is None or measured < worst[0]:
            worst = (measured, index, result)
    if not findings and worst is None:
        findings.append(_finding("poses_empty", parts, "No poses were checked.", threshold=threshold))
    if findings:
        state = "repair_possible" if violation else "capability_unavailable"
    else:
        assert worst is not None  # non-empty accepted batch
        state = "accepted"
        measured, index, result = worst
        findings = [_finding(
            "poses_accepted", parts, f"All sampled poses passed; minimum reported clearance at pose {index}.",
            accepted=True, measured=measured, threshold=threshold, overlap=result.overlap_mm3,
        )]
    return _bundle("poses", state, device, findings, source_digests)
