"""FP64 active-witness gradients for world-frame perturbations of the first solid."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .cpu_bvh import _cpu_find_overlapping_tri_pairs
from .distance import _part_max_coord_mm, _relative_rigid_rt, pair_distance_gpu
from .mesh_utils import _apply_transform_points, _as_rigid_transform_4x4

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class PairGradientResult:
    signed_clearance_mm: float
    min_distance_mm: float
    max_penetration_mm: float
    is_penetrating: bool
    witness_a_mm: Vec3
    witness_b_mm: Vec3
    unit_normal_b_to_a: Vec3
    pivot_a_mm: Vec3
    grad_translation: Vec3
    grad_rotation_rad: Vec3
    tri_index_a: int
    tri_index_b: int
    degenerate_normal: bool
    wall_ms: float

    def to_dict(self):
        return asdict(self)


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0.0)


def _inside(p, t, n):
    return np.logical_and.reduce(
        [_dot(np.cross(t[:, (i + 1) % 3] - t[:, i], p - t[:, i]), n) >= 0 for i in range(3)]
    )


def _closest_features(A, B):
    """Vectorized exhaustive Voronoi features on paired triangles (including crossings)."""
    best = np.inf
    answer = None

    def offer(p, q, valid=None):
        nonlocal best, answer
        delta = p - q
        d2 = _dot(delta, delta)
        if valid is not None:
            d2 = np.where(valid, d2, np.inf)
        i = int(d2.argmin())
        if d2[i] < best:
            best, answer = d2[i], (i, p[i], q[i])

    for src, dst, swap in ((A, B, False), (B, A, True)):
        n = np.cross(dst[:, 1] - dst[:, 0], dst[:, 2] - dst[:, 0])
        nn = _dot(n, n)
        for i in range(3):
            p, end = src[:, i], src[:, (i + 1) % 3]
            height = _dot(p - dst[:, 0], n)
            q = p - _ratio(height, nn)[:, None] * n
            offer(q if swap else p, p if swap else q, (nn > 0) & _inside(q, dst, n))
            # Interior edge-face intersection is not in general a vertex or edge-edge pair.
            denom = _dot(p - end, n)
            s = _ratio(height, denom)
            cross = p + s[:, None] * (end - p)
            offer(cross, cross, (denom != 0) & (s >= 0) & (s <= 1) & _inside(cross, dst, n))
            for j in range(3):
                v = dst[:, j]
                e = dst[:, (j + 1) % 3] - v
                u = np.clip(_ratio(_dot(p - v, e), _dot(e, e)), 0.0, 1.0)
                q = v + u[:, None] * e
                offer(q if swap else p, p if swap else q)
    for i in range(3):
        p = A[:, i]
        u = A[:, (i + 1) % 3] - p
        for j in range(3):
            q = B[:, j]
            v = B[:, (j + 1) % 3] - q
            n = np.cross(u, v)
            nn = _dot(n, n)
            # Cross-product form avoids |u|²|v|²-(u.v)² cancellation.
            s = _ratio(_dot(np.cross(q - p, v), n), nn)
            t = _ratio(_dot(np.cross(q - p, u), n), nn)
            valid = (nn > 0) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
            offer(p + s[:, None] * u, q + t[:, None] * v, valid)
    return best, answer


def _witness(part_a, part_b, rotation, translation, target):
    # Reuse the original (not subdivided) triangle BVHs so reported face IDs
    # index part.tris. Relative coordinates avoid subtracting large shared poses.
    ta, ba = part_a._get_cpu_orig_bvh()
    tb, bb = part_b._get_cpu_orig_bvh()
    ai, bi = _cpu_find_overlapping_tri_pairs(
        ba, bb, rot_a=rotation, offset_a=translation, pad=target + 1.0e-6
    )
    best = np.inf
    result = None
    for k in range(0, len(ai), 512):
        a, b = ai[k : k + 512], bi[k : k + 512]
        d2, candidate = _closest_features(ta[a] @ rotation.T + translation, tb[b])
        if d2 < best:
            idx, p, q = candidate
            best, result = d2, (int(a[idx]), int(b[idx]), p, q)
            if d2 == 0.0:
                break
    if result is None:
        raise ArithmeticError("no triangle pair within distance query bound")
    return result


def pair_clearance_gradient_gpu(
    part_a, part_b, *, transform_a=None, transform_b=None, pivot_a_mm=None
) -> PairGradientResult:
    """Differentiate the active witness pair; ties need not have a unique derivative.

    Poses act on current world vertices as in pair_distance_gpu. The optional world
    pivot defaults to the posed vertex centroid. Undefined contact normals are zero.
    """
    start = perf_counter()
    r = pair_distance_gpu(
        part_a,
        part_b,
        transform_a=transform_a,
        transform_b=transform_b,
        check_penetration=True,
        exact=True,
    )

    scale_a, scale_b = _part_max_coord_mm(part_a), _part_max_coord_mm(part_b)
    Ta = _as_rigid_transform_4x4(transform_a, max_coord_mm=scale_a)
    Tb = _as_rigid_transform_4x4(transform_b, max_coord_mm=scale_b)
    if pivot_a_mm is None:
        pivot = Ta[:3, :3] @ part_a.verts_mm.mean(axis=0) + Ta[:3, 3]
    else:
        pivot = np.asarray(pivot_a_mm, dtype=np.float64)
    if pivot.shape != (3,) or not np.all(np.isfinite(pivot)):
        raise ValueError("pivot_a_mm must be a finite world point")
    rotation, translation = _relative_rigid_rt(
        Ta, Tb, np.zeros(3), max_coord_a_mm=scale_a, max_coord_b_mm=scale_b
    )
    ia, ib, p, q = _witness(part_a, part_b, rotation, translation, r.min_distance_mm)
    p, q = _apply_transform_points(Tb, np.asarray([p, q]))
    d = float(np.linalg.norm(p - q))
    if abs(d - r.min_distance_mm) >= 1.0e-9:
        raise ArithmeticError("witness distance inconsistent with exact pair query")
    degenerate = d <= 1.0e-12 or r.is_penetrating
    n = np.zeros(3) if degenerate else (p - q) / d

    def vec(x):
        return tuple(map(float, x))

    return PairGradientResult(
        r.signed_clearance_mm,
        r.min_distance_mm,
        r.max_penetration_mm,
        r.is_penetrating,
        vec(p),
        vec(q),
        vec(n),
        vec(pivot),
        vec(n),
        vec(np.cross(p - pivot, n)),
        ia,
        ib,
        degenerate,
        (perf_counter() - start) * 1000,
    )
