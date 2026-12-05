"""Deterministic S² search. Failure excludes tested directions, not the whole sphere."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from operator import index
from time import perf_counter

import numpy as np

from .mesh_utils import _orthonormal_basis_from_z, _unit_vec3
from .part import _normalize_parts_map
from .swept import check_removable_gpu

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class EscapeCandidateResult:
    direction: Vec3
    passed: bool
    failure_t_mm: float | None
    min_gap_mm: float | None
    blocked_by: str | None


@dataclass(frozen=True)
class EscapeDirectionResult:
    escaped: bool
    direction: Vec3 | None
    travel_mm: float
    min_gap_mm: float | None
    n_directions_tested: int
    best_blocked_travel_mm: float
    best_blocked_direction: Vec3 | None
    blocked_by: str | None
    candidates: list[EscapeCandidateResult]
    wall_ms: float

    def to_dict(self):
        return asdict(self)


def fibonacci_sphere_directions(n_samples: int) -> np.ndarray:
    """Six cardinal axes first; remaining slots sample equal-area latitude bands."""
    count = index(n_samples) - 6
    if count < 0:
        raise ValueError("n_samples must be >= 6")
    axes = np.repeat(np.eye(3), 2, axis=0)
    axes[1::2] *= -1
    if not count:
        return axes
    i = np.arange(count) + 0.5
    z = 1 - 2 * i / count
    r = np.sqrt((1 - z) * (1 + z))
    # Half-index azimuth avoids duplicating +X for a single equatorial sample.
    phi = math.pi * (3 - math.sqrt(5)) * i
    return np.vstack((axes, np.column_stack((r * np.cos(phi), r * np.sin(phi), z))))


def find_escape_direction_gpu(
    parts,
    moving,
    *,
    placed=None,
    travel_mm: float = 200.0,
    min_clearance_mm: float = 0.0,
    n_samples: int = 32,
    refine_rounds: int = 2,
    refine_cone_deg: float = 20.0,
    prefer_directions: Sequence[Sequence[float]] = (),
    stop_on_first_escape: bool = True,
    device: str | None = None,
) -> EscapeDirectionResult:
    """Continuously check each withdrawal; rank blocked directions by reported travel."""
    start = perf_counter()
    if not math.isfinite(travel_mm) or travel_mm <= 0:
        raise ValueError("travel_mm must be finite and positive")
    if not math.isfinite(min_clearance_mm) or min_clearance_mm < 0:
        raise ValueError("min_clearance_mm must be finite and nonnegative")
    if index(refine_rounds) < 0 or not 0 < refine_cone_deg <= 180:
        raise ValueError("require refine_rounds >= 0 and 0 < refine_cone_deg <= 180")
    directions = fibonacci_sphere_directions(n_samples)
    preferred = [_unit_vec3(d) for d in prefer_directions]
    parts = _normalize_parts_map(parts, device=device)
    seen = set()
    evidence: list[EscapeCandidateResult] = []
    winner: EscapeCandidateResult | None = None

    def evaluate(d: np.ndarray) -> bool:
        nonlocal winner
        d = _unit_vec3(d)
        key = tuple(np.round(d, 14))
        if key in seen:
            return False
        seen.add(key)
        step = check_removable_gpu(
            parts,
            moving,
            d,
            placed=placed,
            travel_mm=travel_mm,
            min_clearance_mm=min_clearance_mm,
            device=device,
            chord_penetration_guard=False,
        )
        if step.status == "checker_error":
            raise ValueError(step.note)
        c = EscapeCandidateResult(
            (float(d[0]), float(d[1]), float(d[2])),
            step.passed, step.failure_t_mm, step.min_gap_mm, step.blocked_by
        )
        evidence.append(c)
        if c.passed and winner is None:
            winner = c
        return c.passed and stop_on_first_escape

    def progress(c: EscapeCandidateResult) -> float:
        return c.failure_t_mm if c.failure_t_mm is not None else -math.inf

    for d in (*preferred, *directions):
        if evaluate(d):
            break
    for k in range(refine_rounds):
        if winner:
            break
        alpha = math.radians(refine_cone_deg) * 0.5**k
        for c in sorted(evidence, key=progress, reverse=True)[:3]:
            x, y, z = _orthonormal_basis_from_z(np.array(c.direction))
            for j in range(8):
                phi = j * math.pi / 4
                tangent = math.cos(phi) * x + math.sin(phi) * y
                if evaluate(math.cos(alpha) * z + math.sin(alpha) * tangent):
                    break
            if winner and stop_on_first_escape:
                break
    best = max((c for c in evidence if not c.passed), key=progress, default=None)
    selected = winner or best
    return EscapeDirectionResult(
        bool(winner),
        winner.direction if winner else None,
        travel_mm,
        selected.min_gap_mm if selected else None,
        len(evidence),
        (best.failure_t_mm or 0.0) if best else 0.0,
        best.direction if best else None,
        best.blocked_by if best and not winner else None,
        evidence,
        (perf_counter() - start) * 1000,
    )
