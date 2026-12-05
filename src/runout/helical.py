"""Continuous screw-motion certificates for triangle meshes, in a fixed world frame."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from operator import index
from typing import Literal, NamedTuple

import numpy as np

from .distance import pair_distance_poses_gpu
from .mesh_utils import _apply_transform_points, _unit_vec3
from .part import _normalize_parts_map
from .swept import _names_tuple

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class HelicalStageSpec:
    """World axis; specify pitch OR total angle. Handedness signs the rotation."""

    axis_origin_mm: Vec3
    axis_dir: Vec3
    travel_mm: float
    pitch_mm: float | None = None
    angle_deg: float | None = None
    handedness: Literal["right", "left"] = "right"


def _digest(data):
    encoded = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _receipt(result):
    evidence = {"schema": "deslopx.runout.helical-results.v1", "result": result.to_dict()}
    return {**evidence, "sha256": _digest(evidence)}


@dataclass(frozen=True)
class HelicalResult:
    passed: bool
    status: str
    blocked_by: str | None
    failure_t_mm: float | None
    failure_angle_deg: float | None
    min_gap_mm: float | None  # smallest sampled signed gap, not a continuous bound
    certified_gap_lower_bound_mm: float | None
    n_evals: int  # pair-poses
    max_radius_mm: float
    max_path_speed_mm: float  # mm per unit of normalized stage progress

    query_sha256: str

    def to_dict(self):
        return asdict(self)

    def receipt(self):
        return _receipt(self)


@dataclass(frozen=True)
class MultiStageHelicalResult:
    passed: bool
    status: str
    stages: list[HelicalResult]
    failed_stage_index: int | None
    blocked_by: str | None

    def to_dict(self):
        return asdict(self)

    def receipt(self):
        """Content-addressed result evidence (integrity digest, not authentication)."""
        return _receipt(self)


class _Motion(NamedTuple):
    axis: np.ndarray
    origin: np.ndarray
    travel: float
    angle: float
    pose: Callable[[float], np.ndarray]


def _motion(stage: HelicalStageSpec) -> _Motion:
    a = _unit_vec3(stage.axis_dir)
    o = np.asarray(stage.axis_origin_mm, dtype=np.float64)
    if o.shape != (3,) or not np.isfinite(o).all():
        raise ValueError("axis_origin_mm must be a finite world point")
    travel = float(stage.travel_mm)
    if not math.isfinite(travel) or travel < 0 or stage.handedness not in ("right", "left"):
        raise ValueError("require finite nonnegative travel_mm and right or left handedness")
    if stage.pitch_mm is not None:
        if (
            not math.isfinite(stage.pitch_mm)
            or stage.pitch_mm <= 0
            or travel == 0
            or stage.angle_deg is not None
        ):
            raise ValueError("pitch_mm requires positive pitch and travel and no angle_deg")
        theta = 2 * math.pi * (travel / stage.pitch_mm)
    else:
        theta = math.radians(stage.angle_deg if stage.angle_deg is not None else 0.0)
    if not math.isfinite(theta) or (travel == 0 and theta == 0):
        raise ValueError("stage must have finite nonzero motion")
    if stage.handedness == "left":
        theta = -theta
    x, y, z = a
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    K2 = K @ K

    def pose(u):
        angle = theta * u
        # R-I via the half-angle identity also for small off-origin twists.
        delta = math.sin(angle) * K + (2 * math.sin(angle / 2) ** 2) * K2
        T = np.eye(4)
        T[:3, :3] += delta
        T[:3, 3] = (travel * u) * a - delta @ o
        return T

    return _Motion(a, o, travel, theta, pose)


def _certify(parts, moving, placed, motion, base, clearance, tol, budget, geometry_digest):
    axis, origin, travel, theta, pose = motion
    query_digest = _digest(
        {
            "geometry": geometry_digest,
            "axis": axis.tolist(),
            "origin_mm": origin.tolist(),
            "base": base.tolist(),
            "angle_rad": theta,
            "travel_mm": travel,
            "clearance_mm": float(clearance),
            "tol_mm": float(tol),
            "budget": int(budget),
        }
    )
    # verts_mm already includes the part's constructor/set_transform pose. Norm of
    # radial projection is convex on each triangle, hence maximized at a vertex.
    radius = max(
        float(
            np.linalg.norm(
                np.cross(_apply_transform_points(base, parts[n].verts_mm) - origin, axis), axis=1
            ).max()
        )
        for n in moving
    )
    speed = math.hypot(travel, theta * radius)
    if not math.isfinite(speed):
        raise ValueError("unrepresentable screw velocity bound")
    # Guard strict comparisons at FP64 pose-coordinate precision. Include both
    # sides of an off-origin rotation, not just the (possibly tiny) radial gap.
    scale = max(
        [1.0, speed, float(np.max(np.abs(origin))), float(np.max(np.abs(base[:3, 3])))]
        + [float(np.max(np.abs(parts[n].verts_mm))) for n in moving + placed]
    )
    roundoff_mm = 64 * math.ulp(scale)
    # u in [0,1]. Pure twist has no axial coordinate; localize by rim arc length.
    tol_u = min(1.0, tol / (travel or speed)) if speed else 1.0
    pair_count = len(moving) * len(placed)
    n_evals = 0
    hit = math.inf
    blocker = None
    lowest = math.inf
    certified = math.inf

    def result(status):
        found = math.isfinite(hit)
        return HelicalResult(
            status == "pass",
            status,
            blocker,
            travel * hit if found else None,
            math.degrees(theta * hit) if found else None,
            lowest if n_evals else None,
            certified if status == "pass" and placed else None,
            n_evals,
            radius,
            speed,
            query_digest,
        )

    def sample(us):
        nonlocal n_evals, hit, lowest, blocker
        Ts = np.stack([pose(u) @ base for u in us])
        ds = np.full(len(us), np.inf)
        for n in moving:
            for obs in placed:
                rs = pair_distance_poses_gpu(
                    parts[n], parts[obs], Ts, exact=True, check_penetration=True
                )
                if len(rs) != len(us):
                    raise ArithmeticError("incomplete pose clearance batch")
                for i, r in enumerate(rs):
                    d = r.signed_clearance_mm
                    if not math.isfinite(d):
                        raise ArithmeticError("nonfinite pose clearance")
                    ds[i] = min(ds[i], d)
                    if (r.is_penetrating or d < clearance - 1e-9) and us[i] < hit:
                        hit, blocker = us[i], obs
                n_evals += len(us)
        lowest = min(lowest, float(ds.min()))
        return ds

    if not placed:
        return result("pass")
    grid_size = next((s for s in (9, 5, 3) if s * pair_count <= budget), 0)
    if not grid_size:
        return result("uncertified_budget_exhausted")
    grid = np.linspace(0.0, 1.0, grid_size).tolist()
    ds = sample(grid)
    queue = []

    def interval(a, b, d):
        nonlocal certified
        # min over all pairs remains Lipschitz with the largest moving speed.
        # From positive separation any crossing must first reach distance zero.
        lb = float(d) - speed * ((b - a) / 2) - roundoff_mm
        if lb > clearance:
            certified = min(certified, lb)
        elif a < hit - tol_u:
            heapq.heappush(queue, (lb, a, b))

    for i in range(1, grid_size, 2):
        interval(grid[i - 1], grid[i + 1], ds[i])
    while queue:
        # Never assume a clear sampled prefix excludes earlier disjoint collisions.
        # Even after a breach, certify every interval before hit - tol_u.
        capacity = min(8, (budget - n_evals) // (2 * pair_count))
        children = []
        while queue and len(children) < 2 * max(1, capacity):
            _, a, b = heapq.heappop(queue)
            if a >= hit - tol_u:
                continue
            if not capacity:
                return result(
                    "blocked_unlocalized" if blocker is not None else "uncertified_budget_exhausted"
                )
            m = (a + b) / 2
            if not a < (a + m) / 2 < m < (m + b) / 2 < b:
                return result(
                    "blocked_unlocalized" if blocker is not None else "uncertified_resolution_limit"
                )
            children.extend(((a, m), (m, b)))
        if children:
            ds = sample([(a + b) / 2 for a, b in children])
            for (a, b), d in zip(children, ds, strict=True):
                interval(a, b, d)
    return result("blocked" if blocker is not None else "pass")


def check_multi_stage_helical_gpu(
    parts,
    moving,
    stages: Sequence[HelicalStageSpec],
    *,
    placed=None,
    min_clearance_mm=0.0,
    tol_mm=0.001,
    max_evaluations=10000,
    device=None,
) -> MultiStageHelicalResult:
    """Certify in order, sharing one pair-pose budget. Failure coordinates are stage-local."""
    if not math.isfinite(tol_mm) or tol_mm <= 0 or index(max_evaluations) < 16:
        raise ValueError("require finite tol_mm > 0 and max_evaluations >= 16")
    if not math.isfinite(min_clearance_mm) or min_clearance_mm < 0:
        raise ValueError("min_clearance_mm must be finite and nonnegative")
    motions = [_motion(s) for s in stages]
    if not motions:
        raise ValueError("at least one stage is required")
    parts = _normalize_parts_map(parts, device=device)
    moving = _names_tuple(moving)
    placed = tuple(n for n in parts if n not in moving) if placed is None else _names_tuple(placed)
    names = moving + placed
    if not moving or len(set(names)) != len(names) or not set(names) <= parts.keys():
        raise ValueError("require known, distinct moving and placed part names")

    # Bind reports to the actual initial world meshes and group assignment, not
    # just human-readable part names. Canonical little-endian bytes, hashed once.
    def mesh_id(name):
        p = parts[name]
        return [
            name,
            hashlib.sha256(np.ascontiguousarray(p.verts_mm, dtype="<f8")).hexdigest(),
            hashlib.sha256(np.ascontiguousarray(p.tris, dtype="<i4")).hexdigest(),
        ]

    geometry_digest = _digest(
        {"moving": [mesh_id(n) for n in moving], "placed": [mesh_id(n) for n in placed]}
    )
    base = np.eye(4)
    results = []
    for i, motion in enumerate(motions):
        r = _certify(
            parts,
            moving,
            placed,
            motion,
            base,
            min_clearance_mm,
            tol_mm,
            max_evaluations,
            geometry_digest,
        )
        results.append(r)
        if not r.passed:
            return MultiStageHelicalResult(False, r.status, results, i, r.blocked_by)
        base = motion.pose(1.0) @ base
        max_evaluations -= r.n_evals
    return MultiStageHelicalResult(True, "pass", results, None, None)


def check_helical_removable_gpu(
    parts,
    moving,
    *,
    axis_origin_mm,
    axis_dir,
    pitch_mm,
    travel_mm,
    handedness="right",
    placed=None,
    min_clearance_mm=0.0,
    tol_mm=0.001,
    max_evaluations=10000,
    device=None,
) -> HelicalResult:
    """Certify a finite screw stroke (does not auto-extend travel past obstacles)."""
    if pitch_mm is None:
        raise ValueError("pitch_mm must be positive")
    spec = HelicalStageSpec(axis_origin_mm, axis_dir, travel_mm, pitch_mm, handedness=handedness)
    return check_multi_stage_helical_gpu(
        parts,
        moving,
        [spec],
        placed=placed,
        min_clearance_mm=min_clearance_mm,
        tol_mm=tol_mm,
        max_evaluations=max_evaluations,
        device=device,
    ).stages[0]
