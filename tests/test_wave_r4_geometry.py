"""Live deterministic mesh queries on the FP64 NumPy backend (no oracle mocks)."""

import hashlib
import json
import math

import manifold3d as m3d
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from runout import (
    GpuBvhPart,
    HelicalStageSpec,
    check_helical_removable_gpu,
    check_multi_stage_helical_gpu,
    check_removable_gpu,
    fibonacci_sphere_directions,
    find_escape_direction_gpu,
    pair_clearance_gradient_gpu,
    pair_distance_gpu,
)


def box(size, center=(0.0, 0.0, 0.0)):
    return m3d.Manifold.cube(size, center=True).translate(center)


def part(name, shape, T=None):
    mesh = shape.to_mesh64()
    return GpuBvhPart(
        name, mesh.vert_properties[:, :3], mesh.tri_verts, transform_4x4=T, device="numpy"
    )


def pose(R=None, t=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = t
    return T


Z = (0.0, 0.0, 1.0)
O = (0.0, 0.0, 0.0)


def channel(angle=0.0, capped=False):
    # Five rectangular walls (or six for the cage), all closed watertight solids.
    inner = box((2.4, 2.4, 8.0), (0, 0, 2.0))
    channel = box((3.4, 3.4, 9.0 if capped else 8.5), (0, 0, 2.0 if capped else 1.75)) - inner
    T = pose(Rotation.from_euler("y", angle, degrees=True).as_matrix())
    return [part("key", box((1.0, 1.0, 1.0)), T), part("walls", channel, T)]


def test_escape_direction_u_channel_and_oblique_slot():
    straight = find_escape_direction_gpu(
        channel(), "key", travel_mm=10, n_samples=6, device="numpy"
    )
    assert straight.direction == Z and straight.escaped
    # The coarse golden-angle directions miss this narrow aperture. The tangent
    # ring around the leading blocked directions contains the diagonal.
    oblique = find_escape_direction_gpu(
        channel(45.0), "key", travel_mm=10, n_samples=8, refine_cone_deg=45.0, device="numpy"
    )
    assert all(not c.passed for c in oblique.candidates[:8])
    assert oblique.escaped and oblique.n_directions_tested > 8
    assert np.dot(oblique.direction, np.array([1, 0, 1]) / math.sqrt(2)) > 0.99
    assert oblique.candidates[-1].passed


def test_escape_direction_enclosed_cage_proves_trapped():
    r = find_escape_direction_gpu(
        channel(capped=True),
        "key",
        travel_mm=10,
        n_samples=6,
        refine_rounds=0,
        prefer_directions=[(0, 0, 2)],
    )
    assert not r.escaped and r.direction is None and r.blocked_by == "walls"
    assert r.n_directions_tested == 6 and r.candidates[0].direction == Z
    assert r.best_blocked_travel_mm == max(c.failure_t_mm for c in r.candidates)
    assert r.best_blocked_direction in [c.direction for c in r.candidates]


def test_helical_screw_lug_passes_matching_pitch_and_blocks_linear_and_wrong_pitch():
    # Two circumferential stops at 0 and -90 degrees. The right-hand lug is
    # near +90 degrees at their elevation. Offset the entire mechanism in world.
    origin = (13.0, -7.0, 0.0)
    T = pose(t=origin)
    shaft = box((1.0, 1.0, 3.0), (0, 0, -1.4)) + box((3.6, 0.45, 0.4), (1.55, 0, 0))
    stops = box((1.0, 1.2, 0.5), (3.0, 0.0, 2.0)) + box((1.2, 1.0, 0.5), (0.0, -3.0, 2.0))
    parts = [part("shaft", shaft, T), part("stops", stops, T)]
    kw = {
        "travel_mm": 5.0,
        "pitch_mm": 8.0,
        "axis_origin_mm": origin,
        "axis_dir": Z,
        "device": "numpy",
    }
    assert not check_removable_gpu(parts, "shaft", Z, travel_mm=5.0).passed
    right = check_helical_removable_gpu(parts, "shaft", **kw)
    assert right.passed and right.certified_gap_lower_bound_mm > 0
    assert 3.3 < right.max_radius_mm < 3.5  # world placement is not applied twice
    left = check_helical_removable_gpu(parts, "shaft", handedness="left", **kw)
    assert left.status == "blocked" and left.blocked_by == "stops"
    # At first contact the stop corner (+.6,-2.5) meets the side of the
    # rotating lug (local y=-.225); z slabs already overlap at this angle.
    theta = math.acos(0.225 / math.hypot(0.6, 2.5)) - math.atan2(0.6, 2.5)
    first = theta * 8 / (2 * math.pi)
    assert first <= left.failure_t_mm <= first + 0.001
    assert left.failure_angle_deg == pytest.approx(-45 * left.failure_t_mm)
    stages = [HelicalStageSpec(origin, Z, 0.0, angle_deg=90.0), HelicalStageSpec(origin, Z, 5.0)]
    seq = check_multi_stage_helical_gpu(parts, "shaft", stages, min_clearance_mm=0.1)
    assert seq.passed and len(seq.stages) == 2
    assert min(s.certified_gap_lower_bound_mm for s in seq.stages) > 0.1
    receipt = seq.receipt()
    digest = receipt.pop("sha256")

    def hash_receipt():
        return hashlib.sha256(
            json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    assert digest == hash_receipt()
    receipt["result"]["passed"] = False
    assert digest != hash_receipt()


def test_helical_thin_stop_zero_tunneling():
    lug = part("lug", box((0.5, 0.5, 0.2), (2.0, 0.0, 0.0)))
    # Ring occupies z=[6.23, 6.53]; first contact is at axial travel 6.13.
    ring = box((6.0, 6.0, 0.3), (0, 0, 6.38)) - box((1.0, 1.0, 1.0), (0, 0, 6.38))
    kw = {"axis_origin_mm": O, "axis_dir": Z, "pitch_mm": 40.0, "travel_mm": 20.0, "tol_mm": 0.002}
    r = check_helical_removable_gpu([lug, part("ring", ring)], "lug", **kw)
    assert not r.passed and r.blocked_by == "ring" and r.status == "blocked"
    assert 6.13 <= r.failure_t_mm <= 6.132
    assert r.failure_angle_deg == pytest.approx(9 * r.failure_t_mm)
    # Positive but very small clearance: not enough samples to prove the path.
    wall = part("wall", box((0.2, 12.0, 24.0), (2.48, 0.0, 10.0)))
    short = check_helical_removable_gpu([lug, wall], "lug", max_evaluations=16, **kw)
    assert not short.passed and short.status == "uncertified_budget_exhausted"
    assert short.failure_t_mm is None and short.n_evals <= 16


@pytest.mark.parametrize("shift", [0.0, 10000.0])
def test_pair_clearance_gradient_matches_central_finite_differences_6dof(shift):
    a = part("a", box((2.0, 3.0, 4.0)))
    b = part("b", box((2.2, 1.8, 2.6)))
    A = pose(Rotation.from_rotvec([0.21, -0.16, 0.38]).as_matrix(), [shift, 0.3, -0.4])
    B = pose(Rotation.from_rotvec([-0.12, 0.32, 0.41]).as_matrix(), [shift + 4.1, 2.2, 1.3])
    pivot = np.array([shift + 0.3, -0.6, 0.2])
    g = pair_clearance_gradient_gpu(a, b, transform_a=A, transform_b=B, pivot_a_mm=pivot)
    assert not g.degenerate_normal and np.linalg.norm(g.unit_normal_b_to_a) == pytest.approx(1.0)
    witness_delta = np.subtract(g.witness_a_mm, g.witness_b_mm)
    assert abs(np.linalg.norm(witness_delta) - g.min_distance_mm) < 1e-9
    eps = 5e-5
    for i, expected in enumerate(g.grad_translation + g.grad_rotation_rad):
        ds = []
        for sign in (1, -1):
            step = np.eye(3)[i % 3] * (sign * eps)
            T = A.copy()
            if i < 3:
                T[:3, 3] += step
            else:
                R = Rotation.from_rotvec(step).as_matrix()
                T[:3, :3] = R @ A[:3, :3]
                T[:3, 3] = pivot + R @ (A[:3, 3] - pivot)
            ds.append(pair_distance_gpu(a, b, transform_a=T, transform_b=B).signed_clearance_mm)
        assert abs((ds[0] - ds[1]) / (2 * eps) - expected) < 1e-7
    for dx, penetrating in ((2.0, False), (1.5, True)):
        r = pair_clearance_gradient_gpu(a, a, transform_b=pose(t=(dx, 0.0, 0.0)))
        assert r.degenerate_normal and r.is_penetrating == penetrating
        assert r.grad_translation == r.grad_rotation_rad == O


def test_validation_and_lattice():
    parts = [part("a", box((1.0, 1.0, 1.0)))]
    d = fibonacci_sphere_directions(32)
    assert d.shape == (32, 3) and np.unique(d, axis=0).shape == d.shape
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-15, rtol=0.0)
    for kwargs in (
        {"n_samples": 5},
        {"travel_mm": 0},
        {"refine_rounds": -1},
        {"prefer_directions": [O]},
    ):
        with pytest.raises(ValueError):
            find_escape_direction_gpu(parts, "a", **kwargs)
    kw = {"axis_origin_mm": O, "axis_dir": Z, "pitch_mm": 2.0, "travel_mm": 1.0}
    for args in (
        {"pitch_mm": 0},
        {"travel_mm": 0},
        {"axis_dir": O},
        {"tol_mm": -1},
        {"handedness": "up"},
        {"max_evaluations": 15},
    ):
        with pytest.raises(ValueError):
            check_helical_removable_gpu(parts, "a", **(kw | args))


def test_earliest_breach_not_first_coarse_hit():
    # The second stop overlaps a coarse seed at 5 mm. A bisection that assumes
    # monotonic collision would miss the first, disjoint breach near 1.35 mm.
    key = part("key", box((0.5, 0.5, 0.2)))
    early = part("early", box((2.0, 2.0, 0.1), (0, 0, 1.5)))
    late = part("late", box((2.0, 2.0, 0.5), (0, 0, 5.0)))
    r = check_helical_removable_gpu(
        [key, late, early],
        "key",
        axis_origin_mm=O,
        axis_dir=Z,
        pitch_mm=10.0,
        travel_mm=10.0,
        tol_mm=0.001,
    )
    assert r.status == "blocked" and r.blocked_by == "early"
    assert 1.35 <= r.failure_t_mm <= 1.351


def test_exhaustive_escape_and_vacuous_helical_stage():
    parts = [part("a", box((1.0, 1.0, 1.0)))]
    r = find_escape_direction_gpu(
        parts, "a", n_samples=9, stop_on_first_escape=False, prefer_directions=[(2.0, 0.0, 0.0)]
    )
    assert r.escaped and r.direction == (1.0, 0.0, 0.0) and r.n_directions_tested == 9
    assert all(c.passed for c in r.candidates)
    stage = HelicalStageSpec(O, Z, 0.0, angle_deg=30.0)
    seq = check_multi_stage_helical_gpu(parts, "a", [stage])
    assert seq.passed and seq.stages[0].n_evals == 0
