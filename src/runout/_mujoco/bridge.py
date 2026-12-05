"""Zero-copy GPU/Warp exact-CAD contact bridge for stock ``mujoco_warp``.

Drops raw concave CAD triangle meshes (:class:`runout.GpuBvhPart`) straight into
``mujoco_warp`` (``>= 4.0.0``) via ``m.callback.contactfilter`` with:

- Zero host-device transfers and zero BVH refits per physics step
- Full ``wp.ScopedCapture()`` CUDA-Graph compatibility
- Exact geom-frame pose recovery (``d.geom_xpos`` with ``d.geom_xquat`` on 4.1+ or
  ``d.geom_xmat`` on 4.0.x, plus FP64 ``mesh_pos``/``mesh_quat`` inverse compensation)
- Selective native broadphase pair suppression (non-overridden primitives,
  floors, walls, and robot links keep colliding natively)
- GPU-side sleep pass-2 duplicate-contact guard (zero host syncs, CUDA-Graph safe)
- Geometry-agnostic smaller-part-centered contact manifold deduplication
- Unit-invariant physical tolerances in meters (``mm``, ``m``, ``in``, etc.)
- Split zero-margin vs positive-margin screening kernels and O(1) shared
  scratch VRAM across multiple contact pairs

Core ``import runout.mujoco`` never imports ``mujoco`` or ``mujoco_warp``;
those optional dependencies are loaded lazily only when invoked.
"""
from __future__ import annotations

import importlib
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..part import GpuBvhPart
from ..runtime import warp_available
from .compat import (
    _MJGEOM_MESH_FALLBACK,
    _MJGEOM_SDF_FALLBACK,
    _geom_trid_index,
    _mesh_frame_inverse_f64,
    _model_sleep_enabled,
    _morton_order_3d,
    _require_mujoco,
    _require_mujoco_warp,
    _to_numpy,
    mujoco_available,
    resolve_unit_scale_to_m,
)
from .specs import (
    DEFAULT_CAND_CAP_PER_WORLD,
    DEFAULT_MAX_CONTACTS_PER_PAIR,
    ContactFilterStats,
    ContactPairSpec,
    _PreparedPair,
    _PreparedPart,
    _resolve_pair_material,
)

try:
    import warp as wp
except Exception:  # pragma: no cover - optional runtime fallback
    wp = None  # type: ignore[assignment]


# Sentinel geomcollisionid range [BASE, LIMIT) ("RN\0\0" + slot) tagging runout-emitted contacts
# so sleep pass-2 deduplication matches only runout contacts and never native MuJoCo contacts.
_RUNOUT_GEOMCOLLISIONID_BASE: int = 0x524E0000
_RUNOUT_GEOMCOLLISIONID_LIMIT: int = 0x524F0000


# =============================================================================
# Standalone NVIDIA Warp Device Functions & Kernels (Zero mujoco_warp Import!)
# =============================================================================

if wp is not None:
    # Keep Warp's public module name so existing wp.load_module calls still compile these kernels.
    wp.set_module_options({"enable_backward": False}, module=wp.get_module("runout.mujoco"))

    def _in_legacy_warp_module(func):
        func.__module__ = "runout.mujoco"
        return func
    _vec5 = wp.types.vector(length=5, dtype=wp.float32)

    @wp.func
    @_in_legacy_warp_module
    def _mj_quat_to_mat_rows_d(q: wp.quatf) -> tuple[wp.vec3d, wp.vec3d, wp.vec3d]:
        """Convert MuJoCo (w, x, y, z) quaternion to FP64 3x3 rotation matrix rows."""
        qw = wp.float64(q[0])
        qx = wp.float64(q[1])
        qy = wp.float64(q[2])
        qz = wp.float64(q[3])
        n2 = qw * qw + qx * qx + qy * qy + qz * qz
        if n2 > wp.float64(1.0e-30):
            inv_n = wp.float64(1.0) / wp.sqrt(n2)
            qw = qw * inv_n
            qx = qx * inv_n
            qy = qy * inv_n
            qz = qz * inv_n
        else:
            qw = wp.float64(1.0)
            qx = wp.float64(0.0)
            qy = wp.float64(0.0)
            qz = wp.float64(0.0)

        q00 = qw * qw
        q01 = qw * qx
        q02 = qw * qy
        q03 = qw * qz
        q11 = qx * qx
        q12 = qx * qy
        q13 = qx * qz
        q22 = qy * qy
        q23 = qy * qz
        q33 = qz * qz
        two = wp.float64(2.0)

        r0 = wp.vec3d(q00 + q11 - q22 - q33, two * (q12 - q03), two * (q13 + q02))
        r1 = wp.vec3d(two * (q12 + q03), q00 - q11 + q22 - q33, two * (q23 - q01))
        r2 = wp.vec3d(two * (q13 - q02), two * (q23 + q01), q00 - q11 - q22 + q33)
        return r0, r1, r2

    @wp.func
    @_in_legacy_warp_module
    def _mat33f_to_rows_d(m: wp.mat33f) -> tuple[wp.vec3d, wp.vec3d, wp.vec3d]:
        """Promote a Warp FP32 3x3 rotation matrix to orthonormal FP64 row vectors."""
        r0 = wp.vec3d(wp.float64(m[0, 0]), wp.float64(m[0, 1]), wp.float64(m[0, 2]))
        r1 = wp.vec3d(wp.float64(m[1, 0]), wp.float64(m[1, 1]), wp.float64(m[1, 2]))
        n0_sq = wp.dot(r0, r0)
        if n0_sq <= wp.float64(1.0e-30):
            return (
                wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0)),
                wp.vec3d(wp.float64(0.0), wp.float64(1.0), wp.float64(0.0)),
                wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(1.0)),
            )
        r0 = r0 / wp.sqrt(n0_sq)
        r1 = r1 - r0 * wp.dot(r1, r0)
        n1_sq = wp.dot(r1, r1)
        if n1_sq <= wp.float64(1.0e-30):
            return (
                wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0)),
                wp.vec3d(wp.float64(0.0), wp.float64(1.0), wp.float64(0.0)),
                wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(1.0)),
            )
        r1 = r1 / wp.sqrt(n1_sq)
        r2 = wp.cross(r0, r1)
        return r0, r1, r2

    @wp.func
    @_in_legacy_warp_module
    def _transpose_rows_d(
        r0: wp.vec3d, r1: wp.vec3d, r2: wp.vec3d
    ) -> tuple[wp.vec3d, wp.vec3d, wp.vec3d]:
        return (
            wp.vec3d(r0[0], r1[0], r2[0]),
            wp.vec3d(r0[1], r1[1], r2[1]),
            wp.vec3d(r0[2], r1[2], r2[2]),
        )

    @wp.func
    @_in_legacy_warp_module
    def _mul_mat3_rows_d(
        a0: wp.vec3d,
        a1: wp.vec3d,
        a2: wp.vec3d,
        b0: wp.vec3d,
        b1: wp.vec3d,
        b2: wp.vec3d,
    ) -> tuple[wp.vec3d, wp.vec3d, wp.vec3d]:
        bc0 = wp.vec3d(b0[0], b1[0], b2[0])
        bc1 = wp.vec3d(b0[1], b1[1], b2[1])
        bc2 = wp.vec3d(b0[2], b1[2], b2[2])
        return (
            wp.vec3d(wp.dot(a0, bc0), wp.dot(a0, bc1), wp.dot(a0, bc2)),
            wp.vec3d(wp.dot(a1, bc0), wp.dot(a1, bc1), wp.dot(a1, bc2)),
            wp.vec3d(wp.dot(a2, bc0), wp.dot(a2, bc1), wp.dot(a2, bc2)),
        )

    @wp.func
    @_in_legacy_warp_module
    def _xform_d(
        r0: wp.vec3d, r1: wp.vec3d, r2: wp.vec3d, t: wp.vec3d, p: wp.vec3d
    ) -> wp.vec3d:
        return wp.vec3d(wp.dot(r0, p) + t[0], wp.dot(r1, p) + t[1], wp.dot(r2, p) + t[2])

    @wp.func
    @_in_legacy_warp_module
    def _rot_d(r0: wp.vec3d, r1: wp.vec3d, r2: wp.vec3d, v: wp.vec3d) -> wp.vec3d:
        return wp.vec3d(wp.dot(r0, v), wp.dot(r1, v), wp.dot(r2, v))

    @wp.func
    @_in_legacy_warp_module
    def _closest_pt_tri_f64(
        p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d
    ) -> wp.vec3d:
        """Exact Christer Ericson (RTCD §5.1.5) closest-point-on-triangle in FP64."""
        zero = wp.float64(0.0)
        ab = b - a
        ac = c - a
        ap = p - a
        d1 = wp.dot(ab, ap)
        d2 = wp.dot(ac, ap)
        if d1 <= zero and d2 <= zero:
            return a
        bp = p - b
        d3 = wp.dot(ab, bp)
        d4 = wp.dot(ac, bp)
        if d3 >= zero and d4 <= d3:
            return b
        vc = d1 * d4 - d3 * d2
        if vc <= zero and d1 >= zero and d3 <= zero:
            return a + ab * (d1 / (d1 - d3))
        cp = p - c
        d5 = wp.dot(ab, cp)
        d6 = wp.dot(ac, cp)
        if d6 >= zero and d5 <= d6:
            return c
        vb = d5 * d2 - d1 * d6
        if vb <= zero and d2 >= zero and d6 <= zero:
            return a + ac * (d2 / (d2 - d6))
        va = d3 * d6 - d5 * d4
        if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero:
            return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
        denom = wp.float64(1.0) / (va + vb + vc)
        return a + ab * (vb * denom) + ac * (vc * denom)

    @wp.func
    @_in_legacy_warp_module
    def _closest_pt_tri_f32(
        p: wp.vec3f, a: wp.vec3f, b: wp.vec3f, c: wp.vec3f
    ) -> wp.vec3f:
        """Exact Christer Ericson (RTCD §5.1.5) closest-point-on-triangle in FP32 for d_hint tightening."""
        zero = wp.float32(0.0)
        ab = b - a
        ac = c - a
        ap = p - a
        d1 = wp.dot(ab, ap)
        d2 = wp.dot(ac, ap)
        if d1 <= zero and d2 <= zero:
            return a
        bp = p - b
        d3 = wp.dot(ab, bp)
        d4 = wp.dot(ac, bp)
        if d3 >= zero and d4 <= d3:
            return b
        vc = d1 * d4 - d3 * d2
        if vc <= zero and d1 >= zero and d3 <= zero:
            return a + ab * (d1 / (d1 - d3))
        cp = p - c
        d5 = wp.dot(ab, cp)
        d6 = wp.dot(ac, cp)
        if d6 >= zero and d5 <= d6:
            return c
        vb = d5 * d2 - d1 * d6
        if vb <= zero and d2 >= zero and d6 <= zero:
            return a + ac * (d2 / (d2 - d6))
        va = d3 * d6 - d5 * d4
        if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero:
            return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
        denom = wp.float32(1.0) / (va + vb + vc)
        return a + ab * (vb * denom) + ac * (vc * denom)

    @wp.func
    @_in_legacy_warp_module
    def _make_contact_frame(normal: wp.vec3f) -> wp.mat33f:
        """Build orthonormal MuJoCo contact frame matching ``mujoco_warp._src.math.make_frame``."""
        a = wp.normalize(normal)
        y = wp.vec3f(wp.float32(0.0), wp.float32(1.0), wp.float32(0.0))
        z = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(1.0))
        b = wp.where((wp.float32(-0.5) < a[1]) and (a[1] < wp.float32(0.5)), y, z)
        b = b - a * wp.dot(a, b)
        b = wp.normalize(b)
        if wp.length(a) == wp.float32(0.0):
            b = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        c = wp.cross(a, b)
        return wp.mat33f(
            a[0], a[1], a[2],
            b[0], b[1], b[2],
            c[0], c[1], c[2],
        )

    @wp.func
    @_in_legacy_warp_module
    def _write_contact_mjw(
        naconmax_in: wp.int32,
        id_: wp.int32,
        dist_in: wp.float32,
        pos_in: wp.vec3f,
        frame_in: wp.mat33f,
        margin_in: wp.float32,
        gap_in: wp.float32,
        condim_in: wp.int32,
        friction_in: _vec5,
        solref_in: wp.vec2f,
        solreffriction_in: wp.vec2f,
        solimp_in: _vec5,
        adhesion_in: wp.float32,
        geoms_in: wp.vec2i,
        worldid_in: wp.int32,
        contact_dist_out: wp.array(dtype=wp.float32),
        contact_pos_out: wp.array(dtype=wp.vec3f),
        contact_frame_out: wp.array(dtype=wp.mat33f),
        contact_includemargin_out: wp.array(dtype=wp.float32),
        contact_friction_out: wp.array(dtype=_vec5),
        contact_solref_out: wp.array(dtype=wp.vec2f),
        contact_solreffriction_out: wp.array(dtype=wp.vec2f),
        contact_solimp_out: wp.array(dtype=_vec5),
        contact_dim_out: wp.array(dtype=wp.int32),
        contact_geom_out: wp.array(dtype=wp.vec2i),
        contact_efc_address_out: wp.array2d(dtype=wp.int32),
        contact_worldid_out: wp.array(dtype=wp.int32),
        contact_type_out: wp.array(dtype=wp.int32),
        contact_geomcollisionid_out: wp.array(dtype=wp.int32),
        contact_adhesion_out: wp.array(dtype=wp.float32),
        nacon_out: wp.array(dtype=wp.int32),
    ) -> wp.int32:
        """Atomic GPU contact writer matching ``mujoco_warp._src.collision_core.write_contact``."""
        detected = dist_in < (margin_in + gap_in)
        if not detected:
            return wp.int32(0)

        active = (dist_in < margin_in) or ((adhesion_in != wp.float32(0.0)) and detected)
        condim = wp.where(
            (adhesion_in != wp.float32(0.0)) and (dist_in >= margin_in),
            wp.int32(1),
            condim_in,
        )

        cid = wp.atomic_add(nacon_out, 0, wp.int32(1))
        if cid < naconmax_in:
            contact_dist_out[cid] = dist_in
            contact_pos_out[cid] = pos_in
            contact_frame_out[cid] = frame_in
            contact_geom_out[cid] = geoms_in
            contact_worldid_out[cid] = worldid_in
            contact_includemargin_out[cid] = margin_in
            contact_dim_out[cid] = condim
            contact_friction_out[cid] = friction_in
            contact_solref_out[cid] = solref_in
            contact_solreffriction_out[cid] = solreffriction_in
            contact_solimp_out[cid] = solimp_in
            contact_adhesion_out[cid] = adhesion_in
            contact_type_out[cid] = wp.int32(1)  # ContactType.CONSTRAINT
            contact_geomcollisionid_out[cid] = wp.int32(0x524E0000) + wp.max(
                wp.int32(0), wp.min(id_, wp.int32(0xFFFF))
            )
            n_efc_cols = contact_efc_address_out.shape[1]
            for i in range(n_efc_cols):
                contact_efc_address_out[cid, i] = wp.int32(-1)
            return wp.int32(1) if active else wp.int32(0)
        return wp.int32(0)

    @wp.func
    @_in_legacy_warp_module
    def _slot_idx_general(
        p_ref: wp.vec3d,
        n_ref: wp.vec3d,
        slot_center: wp.vec3d,
        slot_axis: wp.int32,
        n_slots: wp.int32,
    ) -> wp.int32:
        """Geometry-agnostic smaller-part-centered spatial-directional contact slot hash.

        Centered on ``slot_center`` (AABB midpoint) and aligned to ``slot_axis`` (principal
        AABB axis) of the physically smaller part in each pair. Uses ``|n_ref[slot_axis]|``
        so swapping ``(geom_a, geom_b)`` yields identical contact slot bucketing.
        """
        if n_slots <= wp.int32(1):
            return wp.int32(0)

        dp = p_ref - slot_center
        u = dp[0]
        v = dp[1]
        w_ax = dp[2]
        n_ax = wp.abs(n_ref[2])
        if slot_axis == wp.int32(0):
            u = dp[1]
            v = dp[2]
            w_ax = dp[0]
            n_ax = wp.abs(n_ref[0])
        elif slot_axis == wp.int32(1):
            u = dp[2]
            v = dp[0]
            w_ax = dp[1]
            n_ax = wp.abs(n_ref[1])

        if n_slots == wp.int32(2):
            return wp.int32(0) if w_ax < wp.float64(0.0) else wp.int32(1)

        ang = wp.atan2(wp.float32(v), wp.float32(u))
        two_pi_inv = wp.float32(0.15915494309189535)
        u_az = (ang + wp.float32(3.141592653589793)) * two_pi_inv

        if n_slots < wp.int32(4):
            az3 = wp.int32(wp.floor(u_az * wp.float32(n_slots)))
            return wp.clamp(az3, wp.int32(0), n_slots - wp.int32(1))

        n_az = n_slots // wp.int32(4)
        az = wp.int32(wp.floor(u_az * wp.float32(n_az)))
        az = wp.clamp(az, wp.int32(0), n_az - wp.int32(1))
        zz = wp.int32(0) if w_ax < wp.float64(0.0) else wp.int32(1)
        nt = wp.int32(0) if n_ax >= wp.float64(0.55) else wp.int32(1)
        slot = (zz * wp.int32(2) + nt) * n_az + az
        return wp.clamp(slot, wp.int32(0), n_slots - wp.int32(1))

    @wp.func
    @_in_legacy_warp_module
    def _ray_check_watertight_f32(
        mesh_dst_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        pf: wp.vec3f,
        rdir: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_ray_r: wp.float32,
    ) -> wp.int32:
        """K4 skewed-ray watertight classifier: +1 clean outside, -1 clean inside, 0 ambiguous."""
        rq = wp.mesh_query_ray(mesh_dst_id, pf, rdir, max_ray_r)
        if not rq.result:
            return wp.int32(1)
        tb_r = tris_dst[rq.face]
        v0f = points_dst_f32[tb_r[0]]
        v1f = points_dst_f32[tb_r[1]]
        v2f = points_dst_f32[tb_r[2]]
        nf = wp.cross(v1f - v0f, v2f - v0f)
        nlen_f = wp.sqrt(wp.dot(nf, nf))
        if (
            nlen_f <= wp.float32(1.0e-12)
            or rq.t <= ray_near_eps_f
            or rq.u <= wp.float32(1.0e-3)
            or rq.v <= wp.float32(1.0e-3)
            or (rq.u + rq.v) >= wp.float32(0.999)
        ):
            return wp.int32(0)
        dn = wp.dot(rdir, nf)
        if dn < wp.float32(-1.0e-3) * nlen_f:
            return wp.int32(1)
        if dn > wp.float32(1.0e-3) * nlen_f:
            return wp.int32(-1)
        return wp.int32(0)

    @wp.func
    @_in_legacy_warp_module
    def _ray_check_watertight_nt_f32(
        mesh_dst_id: wp.uint64,
        tri_n_dst: wp.array(dtype=wp.vec3f),
        pf: wp.vec3f,
        rdir: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_ray_r: wp.float32,
    ) -> tuple[wp.int32, wp.float32]:
        """Fast precomputed-normal K4 ray classifier: returns (vote in {-1,0,+1}, hit_t_ub)."""
        rq = wp.mesh_query_ray(mesh_dst_id, pf, rdir, max_ray_r)
        if not rq.result:
            return wp.int32(1), max_ray_r
        nf = tri_n_dst[rq.face]
        if (
            wp.dot(nf, nf) < wp.float32(0.5)
            or rq.t <= ray_near_eps_f
            or rq.u <= wp.float32(1.0e-3)
            or rq.v <= wp.float32(1.0e-3)
            or (rq.u + rq.v) >= wp.float32(0.999)
        ):
            return wp.int32(0), rq.t
        dn = wp.dot(rdir, nf)
        if dn < wp.float32(-1.0e-3):
            return wp.int32(1), rq.t
        if dn > wp.float32(1.0e-3):
            return wp.int32(-1), rq.t
        return wp.int32(0), rq.t

    @wp.func
    @_in_legacy_warp_module
    def _closest_pt_sign_cert_f32(
        pf: wp.vec3f,
        qp: wp.vec3f,
        d_f: wp.float32,
        face: wp.int32,
        u: wp.float32,
        v: wp.float32,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        tri_n_dst: wp.array(dtype=wp.vec3f),
        tri_adj_dst: wp.array(dtype=wp.vec3i),
        aabb_eps_u_f: wp.float32,
    ) -> wp.int32:
        """Exact normal-cone sign certificate on face interiors AND manifold edges of outward watertight meshes.

        Returns ``+1`` (strictly OUTSIDE), ``-1`` (strictly INSIDE), or ``0`` (ambiguous vertex/non-manifold).
        Proof for manifold edge ``e = T0 ∩ T1``: whether ``e`` is convex, concave, or coplanar,
        ``H0+ ∩ H1+ ⊆ Exterior`` and ``H0- ∩ H1- ⊆ Interior`` hold unconditionally!
        """
        if d_f <= wp.float32(4.0) * aabb_eps_u_f + wp.float32(1.0e-4):
            return wp.int32(0)
        nf = tri_n_dst[face]
        if wp.dot(nf, nf) < wp.float32(0.5):
            return wp.int32(0)

        diff = pf - qp
        w_b = wp.float32(1.0) - u - v
        b_eps = wp.float32(2.0e-3)

        # 1. Strict face interior
        if u > b_eps and v > b_eps and w_b > b_eps:
            dn = wp.dot(diff, nf)
            if dn > wp.float32(0.5) * d_f:
                return wp.int32(1)
            if dn < wp.float32(-0.5) * d_f:
                return wp.int32(-1)
            return wp.int32(0)

        # 2. Strict interior of a manifold edge (v0-v1: w==0, v1-v2: u==0, v2-v0: v==0)
        tb = tris_dst[face]
        slot = wp.int32(-1)
        va_i = wp.int32(0)
        vb_i = wp.int32(0)
        if w_b <= b_eps and u > b_eps and v > b_eps:
            slot = wp.int32(0)
            va_i = tb[0]
            vb_i = tb[1]
        elif u <= b_eps and v > b_eps and w_b > b_eps:
            slot = wp.int32(1)
            va_i = tb[1]
            vb_i = tb[2]
        elif v <= b_eps and u > b_eps and w_b > b_eps:
            slot = wp.int32(2)
            va_i = tb[2]
            vb_i = tb[0]

        if slot >= wp.int32(0):
            f_adj = tri_adj_dst[face][slot]
            if f_adj >= wp.int32(0):
                edge_v_pad = wp.float32(2.0) * aabb_eps_u_f + wp.float32(1.0e-4)
                if (
                    wp.length(qp - points_dst_f32[va_i]) > edge_v_pad
                    and wp.length(qp - points_dst_f32[vb_i]) > edge_v_pad
                ):
                    n1 = tri_n_dst[f_adj]
                    if wp.dot(n1, n1) > wp.float32(0.5):
                        dn0 = wp.dot(diff, nf)
                        dn1 = wp.dot(diff, n1)
                        thr = wp.float32(0.05) * d_f
                        if dn0 > thr and dn1 > thr:
                            return wp.int32(1)
                        if dn0 < -thr and dn1 < -thr:
                            return wp.int32(-1)
        return wp.int32(0)

    @wp.kernel
    @_in_legacy_warp_module
    def _build_part_sdf_grid_kernel(
        mesh_id: wp.uint64,
        points_f32: wp.array(dtype=wp.vec3f),
        verts_f64: wp.array(dtype=wp.vec3d),
        tris_i32: wp.array(dtype=wp.vec3i),
        tri_n_f32: wp.array(dtype=wp.vec3f),
        tri_adj_i32: wp.array(dtype=wp.vec3i),
        orig_d: wp.vec3d,
        lo_rel_f: wp.vec3f,
        dx_f: wp.vec3f,
        res: wp.int32,
        max_r: wp.float32,
        safety_pad: wp.float32,
        out_sdf: wp.array(dtype=wp.float32),
        out_face: wp.array(dtype=wp.int32),
    ) -> None:
        """Precompute exact conservative lower-bound signed distance + closest face hint on a res^3 grid."""
        gid = wp.tid()
        res2 = res * res
        iz = gid // res2
        rem = gid - iz * res2
        iy = rem // res
        ix = rem - iy * res

        c_rel = wp.vec3f(
            lo_rel_f[0] + wp.float32(ix) * dx_f[0],
            lo_rel_f[1] + wp.float32(iy) * dx_f[1],
            lo_rel_f[2] + wp.float32(iz) * dx_f[2],
        )
        pq = wp.mesh_query_point_no_sign(mesh_id, c_rel, max_r)
        if not pq.result:
            out_sdf[gid] = wp.float32(0.0)
            out_face[gid] = wp.int32(-1)
            return

        out_face[gid] = pq.face
        c_w = orig_d + wp.vec3d(wp.float64(c_rel[0]), wp.float64(c_rel[1]), wp.float64(c_rel[2]))
        tb = tris_i32[pq.face]
        v0, v1, v2 = verts_f64[tb[0]], verts_f64[tb[1]], verts_f64[tb[2]]
        q_w = _closest_pt_tri_f64(c_w, v0, v1, v2)
        diff = c_w - q_w
        d_f64 = wp.sqrt(wp.max(wp.float64(0.0), wp.dot(diff, diff)))
        d_safe = wp.float32(d_f64) - safety_pad
        if d_safe <= wp.float32(0.0):
            out_sdf[gid] = wp.float32(0.0)
            return

        qp_f = (
            points_f32[tb[0]] * pq.u
            + points_f32[tb[1]] * pq.v
            + points_f32[tb[2]] * (wp.float32(1.0) - pq.u - pq.v)
        )
        sc = _closest_pt_sign_cert_f32(
            c_rel, qp_f, wp.float32(d_f64), pq.face, pq.u, pq.v,
            points_f32, tris_i32, tri_n_f32, tri_adj_i32, safety_pad * wp.float32(0.25),
        )
        is_in = wp.int32(-1)
        if sc == wp.int32(1):
            is_in = wp.int32(0)
        elif sc == wp.int32(-1):
            is_in = wp.int32(1)
        else:
            r_t = wp.min(max_r, wp.float32(d_f64) * wp.float32(1.05) + wp.float32(1.0e-3))
            wq = wp.mesh_query_point_sign_winding_number(
                mesh_id, c_rel, r_t, wp.float32(2.0), wp.float32(0.5)
            )
            if wq.result:
                is_in = wp.int32(1) if wq.sign < wp.float32(0.0) else wp.int32(0)
            else:
                out_sdf[gid] = wp.float32(0.0)
                return

        out_sdf[gid] = -d_safe if is_in != wp.int32(0) else d_safe

    @wp.kernel
    @_in_legacy_warp_module
    def _build_part_sdf_fine_kernel(
        mesh_id: wp.uint64,
        points_f32: wp.array(dtype=wp.vec3f),
        verts_f64: wp.array(dtype=wp.vec3d),
        tris_i32: wp.array(dtype=wp.vec3i),
        tri_n_f32: wp.array(dtype=wp.vec3f),
        tri_adj_i32: wp.array(dtype=wp.vec3i),
        coarse_sdf: wp.array(dtype=wp.float32),
        coarse_face: wp.array(dtype=wp.int32),
        coarse_res: wp.int32,
        coarse_dx: wp.vec3f,
        coarse_inv_dx: wp.vec3f,
        orig_d: wp.vec3d,
        lo_rel_f: wp.vec3f,
        dx_f: wp.vec3f,
        res: wp.int32,
        r_f_diag: wp.float32,
        max_r: wp.float32,
        safety_pad: wp.float32,
        out_sdf: wp.array(dtype=wp.float32),
        out_face: wp.array(dtype=wp.int32),
    ) -> None:
        """2-level coarse-to-fine 128^3 SDF + closest-face-hint build."""
        gid = wp.tid()
        res2 = res * res
        iz = gid // res2
        rem = gid - iz * res2
        iy = rem // res
        ix = rem - iy * res

        c_rel = wp.vec3f(
            lo_rel_f[0] + wp.float32(ix) * dx_f[0],
            lo_rel_f[1] + wp.float32(iy) * dx_f[1],
            lo_rel_f[2] + wp.float32(iz) * dx_f[2],
        )

        # Look up nearest coarse node for exact 1-Lipschitz exterior cull + tight d_hint search radius
        cm1 = coarse_res - wp.int32(1)
        cx = wp.clamp(wp.int32(wp.floor((c_rel[0] - lo_rel_f[0]) * coarse_inv_dx[0] + wp.float32(0.5))), wp.int32(0), cm1)
        cy = wp.clamp(wp.int32(wp.floor((c_rel[1] - lo_rel_f[1]) * coarse_inv_dx[1] + wp.float32(0.5))), wp.int32(0), cm1)
        cz = wp.clamp(wp.int32(wp.floor((c_rel[2] - lo_rel_f[2]) * coarse_inv_dx[2] + wp.float32(0.5))), wp.int32(0), cm1)
        cid = (cz * coarse_res + cy) * coarse_res + cx
        s_c = coarse_sdf[cid]
        f_c = coarse_face[cid]
        c_coarse = wp.vec3f(
            lo_rel_f[0] + wp.float32(cx) * coarse_dx[0],
            lo_rel_f[1] + wp.float32(cy) * coarse_dx[1],
            lo_rel_f[2] + wp.float32(cz) * coarse_dx[2],
        )
        d_cc = wp.length(c_rel - c_coarse)

        # Strict 1-Lipschitz exterior skip beyond the 6-cell gradient-probe band (keeps +2/+4 probes 100% exact!)
        if s_c > d_cc + wp.float32(6.0) * r_f_diag:
            out_sdf[gid] = s_c - d_cc
            out_face[gid] = f_c
            return

        r_loc = wp.min(max_r, wp.abs(s_c) + d_cc + safety_pad + wp.float32(2.0e-3))
        if f_c >= wp.int32(0):
            tfc = tris_i32[f_c]
            qc = _closest_pt_tri_f32(c_rel, points_f32[tfc[0]], points_f32[tfc[1]], points_f32[tfc[2]])
            r_loc = wp.min(r_loc, wp.length(c_rel - qc) * wp.float32(1.002) + wp.float32(1.0e-4))
        pq = wp.mesh_query_point_no_sign(mesh_id, c_rel, r_loc)
        if (not pq.result) and r_loc < max_r:
            pq = wp.mesh_query_point_no_sign(mesh_id, c_rel, max_r)
        if not pq.result:
            out_sdf[gid] = wp.float32(0.0)
            out_face[gid] = wp.int32(-1)
            return

        out_face[gid] = pq.face

        c_w = orig_d + wp.vec3d(wp.float64(c_rel[0]), wp.float64(c_rel[1]), wp.float64(c_rel[2]))
        tb = tris_i32[pq.face]
        v0, v1, v2 = verts_f64[tb[0]], verts_f64[tb[1]], verts_f64[tb[2]]
        q_w = _closest_pt_tri_f64(c_w, v0, v1, v2)
        diff = c_w - q_w
        d_f64 = wp.sqrt(wp.max(wp.float64(0.0), wp.dot(diff, diff)))
        d_safe = wp.float32(d_f64) - safety_pad
        if d_safe <= wp.float32(0.0):
            out_sdf[gid] = wp.float32(0.0)
            return

        qp_f = (
            points_f32[tb[0]] * pq.u
            + points_f32[tb[1]] * pq.v
            + points_f32[tb[2]] * (wp.float32(1.0) - pq.u - pq.v)
        )
        sc = _closest_pt_sign_cert_f32(
            c_rel, qp_f, wp.float32(d_f64), pq.face, pq.u, pq.v,
            points_f32, tris_i32, tri_n_f32, tri_adj_i32, safety_pad * wp.float32(0.25),
        )
        is_in = wp.int32(-1)
        if sc == wp.int32(1):
            is_in = wp.int32(0)
        elif sc == wp.int32(-1):
            is_in = wp.int32(1)
        else:
            r_t = wp.min(max_r, wp.float32(d_f64) * wp.float32(1.05) + wp.float32(1.0e-3))
            wq = wp.mesh_query_point_sign_winding_number(
                mesh_id, c_rel, r_t, wp.float32(2.0), wp.float32(0.5)
            )
            if wq.result:
                is_in = wp.int32(1) if wq.sign < wp.float32(0.0) else wp.int32(0)
            else:
                out_sdf[gid] = wp.float32(0.0)
                return

        out_sdf[gid] = -d_safe if is_in != wp.int32(0) else d_safe

    @wp.kernel
    @_in_legacy_warp_module
    def _prep_rel_xforms_kernel(
        xpos_in: wp.array2d(dtype=wp.vec3f),
        xquat_in: wp.array2d(dtype=wp.quatf),
        id_a: wp.int32,
        id_b: wp.int32,
        mesh_inv_a_r0: wp.vec3d,
        mesh_inv_a_r1: wp.vec3d,
        mesh_inv_a_r2: wp.vec3d,
        mesh_inv_a_t: wp.vec3d,
        mesh_inv_b_r0: wp.vec3d,
        mesh_inv_b_r1: wp.vec3d,
        mesh_inv_b_r2: wp.vec3d,
        mesh_inv_b_t: wp.vec3d,
        scale_a_to_m: wp.float64,
        scale_b_to_m: wp.float64,
        orig_a_d: wp.vec3d,
        orig_b_d: wp.vec3d,
        c_a_rel_f: wp.vec3f,
        h_a_rel_f: wp.vec3f,
        lo_a_rel_f: wp.vec3f,
        hi_a_rel_f: wp.vec3f,
        c_b_rel_f: wp.vec3f,
        h_b_rel_f: wp.vec3f,
        lo_b_rel_f: wp.vec3f,
        hi_b_rel_f: wp.vec3f,
        pad_a_u_f: wp.float32,
        pad_b_u_f: wp.float32,
        n_slots: wp.int32,
        # Outputs:
        #  xforms_d: 16 vec3d/world ([0..3]=A->B in u_b, [4..7]=B->A in u_a,
        #                            [8..10]=R_a, [11]=p_a_m, [12..14]=R_b, [15]=p_b_m)
        #  xforms_f:  8 vec3f/world ([0..2]=M_ab, [3]=t_ab_rel, [4..6]=M_ba, [7]=t_ba_rel)
        xforms_d: wp.array(dtype=wp.vec3d),
        xforms_f: wp.array(dtype=wp.vec3f),
        world_overlap: wp.array(dtype=wp.int32),
        slot_packed_i64: wp.array(dtype=wp.int64),
        cand_count: wp.array(dtype=wp.int32),
    ) -> None:
        """Zero-copy pose recovery (geom or body frame + FP64 mesh_pos/quat undo) & OBB broadphase."""
        w = wp.tid()
        if w == wp.int32(0):
            cand_count[0] = wp.int32(0)

        pga_f = xpos_in[w, id_a]
        pgb_f = xpos_in[w, id_b]
        qga = xquat_in[w, id_a]
        qgb = xquat_in[w, id_b]

        rga0, rga1, rga2 = _mj_quat_to_mat_rows_d(qga)
        rgb0, rgb1, rgb2 = _mj_quat_to_mat_rows_d(qgb)

        pga_d = wp.vec3d(wp.float64(pga_f[0]), wp.float64(pga_f[1]), wp.float64(pga_f[2]))
        pgb_d = wp.vec3d(wp.float64(pgb_f[0]), wp.float64(pgb_f[1]), wp.float64(pgb_f[2]))

        # Undo MuJoCo compiled mesh inertial frame: T_world<-raw = T_world<-geom * T_mesh^{-1}
        ra0, ra1, ra2 = _mul_mat3_rows_d(rga0, rga1, rga2, mesh_inv_a_r0, mesh_inv_a_r1, mesh_inv_a_r2)
        pa_m = pga_d + _rot_d(rga0, rga1, rga2, mesh_inv_a_t)

        rb0, rb1, rb2 = _mul_mat3_rows_d(rgb0, rgb1, rgb2, mesh_inv_b_r0, mesh_inv_b_r1, mesh_inv_b_r2)
        pb_m = pgb_d + _rot_d(rgb0, rgb1, rgb2, mesh_inv_b_t)

        rat0, rat1, rat2 = _transpose_rows_d(ra0, ra1, ra2)
        rbt0, rbt1, rbt2 = _transpose_rows_d(rb0, rb1, rb2)

        # Orthonormal relative rotations R_ab = R_b^T R_a, R_ba = R_ab^T
        rab0, rab1, rab2 = _mul_mat3_rows_d(rbt0, rbt1, rbt2, ra0, ra1, ra2)
        rba0, rba1, rba2 = _transpose_rows_d(rab0, rab1, rab2)

        alpha_ab = scale_a_to_m / scale_b_to_m
        alpha_ba = scale_b_to_m / scale_a_to_m
        inv_sb = wp.float64(1.0) / scale_b_to_m
        inv_sa = wp.float64(1.0) / scale_a_to_m

        mab0 = rab0 * alpha_ab
        mab1 = rab1 * alpha_ab
        mab2 = rab2 * alpha_ab
        t_ab_d = _rot_d(rbt0, rbt1, rbt2, pa_m - pb_m) * inv_sb

        mba0 = rba0 * alpha_ba
        mba1 = rba1 * alpha_ba
        mba2 = rba2 * alpha_ba
        t_ba_d = _rot_d(rat0, rat1, rat2, pb_m - pa_m) * inv_sa

        # Centered FP32 translations computed in FP64 first to avoid cancellation ULP loss
        t_ab_rel_d = _xform_d(mab0, mab1, mab2, t_ab_d, orig_a_d) - orig_b_d
        t_ba_rel_d = _xform_d(mba0, mba1, mba2, t_ba_d, orig_b_d) - orig_a_d
        t_ab_rel_f = wp.vec3f(
            wp.float32(t_ab_rel_d[0]), wp.float32(t_ab_rel_d[1]), wp.float32(t_ab_rel_d[2])
        )
        t_ba_rel_f = wp.vec3f(
            wp.float32(t_ba_rel_d[0]), wp.float32(t_ba_rel_d[1]), wp.float32(t_ba_rel_d[2])
        )

        mab0_f = wp.vec3f(wp.float32(mab0[0]), wp.float32(mab0[1]), wp.float32(mab0[2]))
        mab1_f = wp.vec3f(wp.float32(mab1[0]), wp.float32(mab1[1]), wp.float32(mab1[2]))
        mab2_f = wp.vec3f(wp.float32(mab2[0]), wp.float32(mab2[1]), wp.float32(mab2[2]))

        mba0_f = wp.vec3f(wp.float32(mba0[0]), wp.float32(mba0[1]), wp.float32(mba0[2]))
        mba1_f = wp.vec3f(wp.float32(mba1[0]), wp.float32(mba1[1]), wp.float32(mba1[2]))
        mba2_f = wp.vec3f(wp.float32(mba2[0]), wp.float32(mba2[1]), wp.float32(mba2[2]))

        # Two-way OBB-vs-AABB overlap broadphase cull in centered BVH frames
        c_ab = wp.vec3f(
            wp.dot(mab0_f, c_a_rel_f) + t_ab_rel_f[0],
            wp.dot(mab1_f, c_a_rel_f) + t_ab_rel_f[1],
            wp.dot(mab2_f, c_a_rel_f) + t_ab_rel_f[2],
        )
        h_ab = wp.vec3f(
            wp.abs(mab0_f[0]) * h_a_rel_f[0]
            + wp.abs(mab0_f[1]) * h_a_rel_f[1]
            + wp.abs(mab0_f[2]) * h_a_rel_f[2],
            wp.abs(mab1_f[0]) * h_a_rel_f[0]
            + wp.abs(mab1_f[1]) * h_a_rel_f[1]
            + wp.abs(mab1_f[2]) * h_a_rel_f[2],
            wp.abs(mab2_f[0]) * h_a_rel_f[0]
            + wp.abs(mab2_f[1]) * h_a_rel_f[1]
            + wp.abs(mab2_f[2]) * h_a_rel_f[2],
        )
        c_ba = wp.vec3f(
            wp.dot(mba0_f, c_b_rel_f) + t_ba_rel_f[0],
            wp.dot(mba1_f, c_b_rel_f) + t_ba_rel_f[1],
            wp.dot(mba2_f, c_b_rel_f) + t_ba_rel_f[2],
        )
        h_ba = wp.vec3f(
            wp.abs(mba0_f[0]) * h_b_rel_f[0]
            + wp.abs(mba0_f[1]) * h_b_rel_f[1]
            + wp.abs(mba0_f[2]) * h_b_rel_f[2],
            wp.abs(mba1_f[0]) * h_b_rel_f[0]
            + wp.abs(mba1_f[1]) * h_b_rel_f[1]
            + wp.abs(mba1_f[2]) * h_b_rel_f[2],
            wp.abs(mba2_f[0]) * h_b_rel_f[0]
            + wp.abs(mba2_f[1]) * h_b_rel_f[1]
            + wp.abs(mba2_f[2]) * h_b_rel_f[2],
        )

        ov = wp.int32(1)
        if (
            (c_ab[0] + h_ab[0] + pad_b_u_f) < lo_b_rel_f[0]
            or (c_ab[0] - h_ab[0] - pad_b_u_f) > hi_b_rel_f[0]
            or (c_ab[1] + h_ab[1] + pad_b_u_f) < lo_b_rel_f[1]
            or (c_ab[1] - h_ab[1] - pad_b_u_f) > hi_b_rel_f[1]
            or (c_ab[2] + h_ab[2] + pad_b_u_f) < lo_b_rel_f[2]
            or (c_ab[2] - h_ab[2] - pad_b_u_f) > hi_b_rel_f[2]
            or (c_ba[0] + h_ba[0] + pad_a_u_f) < lo_a_rel_f[0]
            or (c_ba[0] - h_ba[0] - pad_a_u_f) > hi_a_rel_f[0]
            or (c_ba[1] + h_ba[1] + pad_a_u_f) < lo_a_rel_f[1]
            or (c_ba[1] - h_ba[1] - pad_a_u_f) > hi_a_rel_f[1]
            or (c_ba[2] + h_ba[2] + pad_a_u_f) < lo_a_rel_f[2]
            or (c_ba[2] - h_ba[2] - pad_a_u_f) > hi_a_rel_f[2]
        ):
            ov = wp.int32(0)
        world_overlap[w] = ov

        xf = w * wp.int32(8)
        xforms_f[xf + 0] = mab0_f
        xforms_f[xf + 1] = mab1_f
        xforms_f[xf + 2] = mab2_f
        xforms_f[xf + 3] = t_ab_rel_f
        xforms_f[xf + 4] = mba0_f
        xforms_f[xf + 5] = mba1_f
        xforms_f[xf + 6] = mba2_f
        xforms_f[xf + 7] = t_ba_rel_f

        b = w * wp.int32(16)
        xforms_d[b + 0] = mab0
        xforms_d[b + 1] = mab1
        xforms_d[b + 2] = mab2
        xforms_d[b + 3] = t_ab_d

        xforms_d[b + 4] = mba0
        xforms_d[b + 5] = mba1
        xforms_d[b + 6] = mba2
        xforms_d[b + 7] = t_ba_d

        xforms_d[b + 8] = ra0
        xforms_d[b + 9] = ra1
        xforms_d[b + 10] = ra2
        xforms_d[b + 11] = pa_m

        xforms_d[b + 12] = rb0
        xforms_d[b + 13] = rb1
        xforms_d[b + 14] = rb2
        xforms_d[b + 15] = pb_m

        sb = w * n_slots
        for s in range(n_slots):
            slot_packed_i64[sb + s] = wp.int64(0)

    @wp.kernel
    @_in_legacy_warp_module
    def _prep_rel_xforms_xmat_kernel(
        xpos_in: wp.array2d(dtype=wp.vec3f),
        xmat_in: wp.array2d(dtype=wp.mat33f),
        id_a: wp.int32,
        id_b: wp.int32,
        mesh_inv_a_r0: wp.vec3d,
        mesh_inv_a_r1: wp.vec3d,
        mesh_inv_a_r2: wp.vec3d,
        mesh_inv_a_t: wp.vec3d,
        mesh_inv_b_r0: wp.vec3d,
        mesh_inv_b_r1: wp.vec3d,
        mesh_inv_b_r2: wp.vec3d,
        mesh_inv_b_t: wp.vec3d,
        scale_a_to_m: wp.float64,
        scale_b_to_m: wp.float64,
        orig_a_d: wp.vec3d,
        orig_b_d: wp.vec3d,
        c_a_rel_f: wp.vec3f,
        h_a_rel_f: wp.vec3f,
        lo_a_rel_f: wp.vec3f,
        hi_a_rel_f: wp.vec3f,
        c_b_rel_f: wp.vec3f,
        h_b_rel_f: wp.vec3f,
        lo_b_rel_f: wp.vec3f,
        hi_b_rel_f: wp.vec3f,
        pad_a_u_f: wp.float32,
        pad_b_u_f: wp.float32,
        n_slots: wp.int32,
        xforms_d: wp.array(dtype=wp.vec3d),
        xforms_f: wp.array(dtype=wp.vec3f),
        world_overlap: wp.array(dtype=wp.int32),
        slot_packed_i64: wp.array(dtype=wp.int64),
        cand_count: wp.array(dtype=wp.int32),
    ) -> None:
        """Zero-copy pose recovery from 3x3 ``geom_xmat`` (mujoco-warp 4.0.x) & OBB broadphase."""
        w = wp.tid()
        if w == wp.int32(0):
            cand_count[0] = wp.int32(0)

        pga_f = xpos_in[w, id_a]
        pgb_f = xpos_in[w, id_b]
        rga0, rga1, rga2 = _mat33f_to_rows_d(xmat_in[w, id_a])
        rgb0, rgb1, rgb2 = _mat33f_to_rows_d(xmat_in[w, id_b])

        pga_d = wp.vec3d(wp.float64(pga_f[0]), wp.float64(pga_f[1]), wp.float64(pga_f[2]))
        pgb_d = wp.vec3d(wp.float64(pgb_f[0]), wp.float64(pgb_f[1]), wp.float64(pgb_f[2]))

        # Undo MuJoCo compiled mesh inertial frame: T_world<-raw = T_world<-geom * T_mesh^{-1}
        ra0, ra1, ra2 = _mul_mat3_rows_d(rga0, rga1, rga2, mesh_inv_a_r0, mesh_inv_a_r1, mesh_inv_a_r2)
        pa_m = pga_d + _rot_d(rga0, rga1, rga2, mesh_inv_a_t)

        rb0, rb1, rb2 = _mul_mat3_rows_d(rgb0, rgb1, rgb2, mesh_inv_b_r0, mesh_inv_b_r1, mesh_inv_b_r2)
        pb_m = pgb_d + _rot_d(rgb0, rgb1, rgb2, mesh_inv_b_t)

        rat0, rat1, rat2 = _transpose_rows_d(ra0, ra1, ra2)
        rbt0, rbt1, rbt2 = _transpose_rows_d(rb0, rb1, rb2)

        # Orthonormal relative rotations R_ab = R_b^T R_a, R_ba = R_ab^T
        rab0, rab1, rab2 = _mul_mat3_rows_d(rbt0, rbt1, rbt2, ra0, ra1, ra2)
        rba0, rba1, rba2 = _transpose_rows_d(rab0, rab1, rab2)

        alpha_ab = scale_a_to_m / scale_b_to_m
        alpha_ba = scale_b_to_m / scale_a_to_m
        inv_sb = wp.float64(1.0) / scale_b_to_m
        inv_sa = wp.float64(1.0) / scale_a_to_m

        mab0 = rab0 * alpha_ab
        mab1 = rab1 * alpha_ab
        mab2 = rab2 * alpha_ab
        t_ab_d = _rot_d(rbt0, rbt1, rbt2, pa_m - pb_m) * inv_sb

        mba0 = rba0 * alpha_ba
        mba1 = rba1 * alpha_ba
        mba2 = rba2 * alpha_ba
        t_ba_d = _rot_d(rat0, rat1, rat2, pb_m - pa_m) * inv_sa

        # Centered FP32 translations computed in FP64 first to avoid cancellation ULP loss
        t_ab_rel_d = _xform_d(mab0, mab1, mab2, t_ab_d, orig_a_d) - orig_b_d
        t_ba_rel_d = _xform_d(mba0, mba1, mba2, t_ba_d, orig_b_d) - orig_a_d
        t_ab_rel_f = wp.vec3f(
            wp.float32(t_ab_rel_d[0]), wp.float32(t_ab_rel_d[1]), wp.float32(t_ab_rel_d[2])
        )
        t_ba_rel_f = wp.vec3f(
            wp.float32(t_ba_rel_d[0]), wp.float32(t_ba_rel_d[1]), wp.float32(t_ba_rel_d[2])
        )

        mab0_f = wp.vec3f(wp.float32(mab0[0]), wp.float32(mab0[1]), wp.float32(mab0[2]))
        mab1_f = wp.vec3f(wp.float32(mab1[0]), wp.float32(mab1[1]), wp.float32(mab1[2]))
        mab2_f = wp.vec3f(wp.float32(mab2[0]), wp.float32(mab2[1]), wp.float32(mab2[2]))

        mba0_f = wp.vec3f(wp.float32(mba0[0]), wp.float32(mba0[1]), wp.float32(mba0[2]))
        mba1_f = wp.vec3f(wp.float32(mba1[0]), wp.float32(mba1[1]), wp.float32(mba1[2]))
        mba2_f = wp.vec3f(wp.float32(mba2[0]), wp.float32(mba2[1]), wp.float32(mba2[2]))

        # Two-way OBB-vs-AABB overlap broadphase cull in centered BVH frames
        c_ab = wp.vec3f(
            wp.dot(mab0_f, c_a_rel_f) + t_ab_rel_f[0],
            wp.dot(mab1_f, c_a_rel_f) + t_ab_rel_f[1],
            wp.dot(mab2_f, c_a_rel_f) + t_ab_rel_f[2],
        )
        h_ab = wp.vec3f(
            wp.abs(mab0_f[0]) * h_a_rel_f[0]
            + wp.abs(mab0_f[1]) * h_a_rel_f[1]
            + wp.abs(mab0_f[2]) * h_a_rel_f[2],
            wp.abs(mab1_f[0]) * h_a_rel_f[0]
            + wp.abs(mab1_f[1]) * h_a_rel_f[1]
            + wp.abs(mab1_f[2]) * h_a_rel_f[2],
            wp.abs(mab2_f[0]) * h_a_rel_f[0]
            + wp.abs(mab2_f[1]) * h_a_rel_f[1]
            + wp.abs(mab2_f[2]) * h_a_rel_f[2],
        )
        c_ba = wp.vec3f(
            wp.dot(mba0_f, c_b_rel_f) + t_ba_rel_f[0],
            wp.dot(mba1_f, c_b_rel_f) + t_ba_rel_f[1],
            wp.dot(mba2_f, c_b_rel_f) + t_ba_rel_f[2],
        )
        h_ba = wp.vec3f(
            wp.abs(mba0_f[0]) * h_b_rel_f[0]
            + wp.abs(mba0_f[1]) * h_b_rel_f[1]
            + wp.abs(mba0_f[2]) * h_b_rel_f[2],
            wp.abs(mba1_f[0]) * h_b_rel_f[0]
            + wp.abs(mba1_f[1]) * h_b_rel_f[1]
            + wp.abs(mba1_f[2]) * h_b_rel_f[2],
            wp.abs(mba2_f[0]) * h_b_rel_f[0]
            + wp.abs(mba2_f[1]) * h_b_rel_f[1]
            + wp.abs(mba2_f[2]) * h_b_rel_f[2],
        )

        ov = wp.int32(1)
        if (
            (c_ab[0] + h_ab[0] + pad_b_u_f) < lo_b_rel_f[0]
            or (c_ab[0] - h_ab[0] - pad_b_u_f) > hi_b_rel_f[0]
            or (c_ab[1] + h_ab[1] + pad_b_u_f) < lo_b_rel_f[1]
            or (c_ab[1] - h_ab[1] - pad_b_u_f) > hi_b_rel_f[1]
            or (c_ab[2] + h_ab[2] + pad_b_u_f) < lo_b_rel_f[2]
            or (c_ab[2] - h_ab[2] - pad_b_u_f) > hi_b_rel_f[2]
            or (c_ba[0] + h_ba[0] + pad_a_u_f) < lo_a_rel_f[0]
            or (c_ba[0] - h_ba[0] - pad_a_u_f) > hi_a_rel_f[0]
            or (c_ba[1] + h_ba[1] + pad_a_u_f) < lo_a_rel_f[1]
            or (c_ba[1] - h_ba[1] - pad_a_u_f) > hi_a_rel_f[1]
            or (c_ba[2] + h_ba[2] + pad_a_u_f) < lo_a_rel_f[2]
            or (c_ba[2] - h_ba[2] - pad_a_u_f) > hi_a_rel_f[2]
        ):
            ov = wp.int32(0)
        world_overlap[w] = ov

        xf = w * wp.int32(8)
        xforms_f[xf + 0] = mab0_f
        xforms_f[xf + 1] = mab1_f
        xforms_f[xf + 2] = mab2_f
        xforms_f[xf + 3] = t_ab_rel_f
        xforms_f[xf + 4] = mba0_f
        xforms_f[xf + 5] = mba1_f
        xforms_f[xf + 6] = mba2_f
        xforms_f[xf + 7] = t_ba_rel_f

        b = w * wp.int32(16)
        xforms_d[b + 0] = mab0
        xforms_d[b + 1] = mab1
        xforms_d[b + 2] = mab2
        xforms_d[b + 3] = t_ab_d

        xforms_d[b + 4] = mba0
        xforms_d[b + 5] = mba1
        xforms_d[b + 6] = mba2
        xforms_d[b + 7] = t_ba_d

        xforms_d[b + 8] = ra0
        xforms_d[b + 9] = ra1
        xforms_d[b + 10] = ra2
        xforms_d[b + 11] = pa_m

        xforms_d[b + 12] = rb0
        xforms_d[b + 13] = rb1
        xforms_d[b + 14] = rb2
        xforms_d[b + 15] = pb_m

        sb = w * n_slots
        for s in range(n_slots):
            slot_packed_i64[sb + s] = wp.int64(0)

    @wp.kernel
    @_in_legacy_warp_module
    def _suppress_duplicate_sleep_worlds_kernel(
        nacon_in: wp.array(dtype=wp.int32),
        naconmax_in: wp.int32,
        grid_stride: wp.int32,
        contact_geom_in: wp.array(dtype=wp.vec2i),
        contact_worldid_in: wp.array(dtype=wp.int32),
        contact_type_in: wp.array(dtype=wp.int32),
        contact_geomcollisionid_in: wp.array(dtype=wp.int32),
        geom_a: wp.int32,
        geom_b: wp.int32,
        nworld: wp.int32,
        world_overlap_inout: wp.array(dtype=wp.int32),
    ) -> None:
        """Mask out worlds that already have runout-emitted constraint contacts for (geom_a, geom_b) on sleep pass 2."""
        n_active = wp.min(nacon_in[0], naconmax_in)
        i = wp.tid()
        while i < n_active:
            gcid = contact_geomcollisionid_in[i]
            if (
                contact_type_in[i] == wp.int32(1)
                and gcid >= wp.int32(0x524E0000)
                and gcid < wp.int32(0x524F0000)
            ):
                g = contact_geom_in[i]
                if (g[0] == geom_a and g[1] == geom_b) or (g[0] == geom_b and g[1] == geom_a):
                    w = contact_worldid_in[i]
                    if w >= wp.int32(0) and w < nworld:
                        world_overlap_inout[w] = wp.int32(0)
            i += grid_stride

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_screen_kernel(
        pts_src_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        dst_lo_rel_f: wp.vec3f,
        dst_hi_rel_f: wp.vec3f,
        aabb_eps_u_f: wp.float32,
        ray_dir0_f: wp.vec3f,
        ray_dir1_f: wp.vec3f,
        ray_dir2_f: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_ray_r: wp.float32,
        xforms_f: wp.array(dtype=wp.vec3f),
        world_overlap: wp.array(dtype=wp.int32),
        is_a_to_b: wp.int32,
        dst_watertight: wp.int32,
        cand_cap: wp.int32,
        cand_count: wp.array(dtype=wp.int32),
        cand_overflow: wp.array(dtype=wp.int32),
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
    ) -> None:
        """Pass 1A zero-margin fast path (pure FP32, minimal register pressure)."""
        w, pid = wp.tid()
        if world_overlap[w] == wp.int32(0):
            return

        xf = w * wp.int32(8) + (wp.int32(0) if is_a_to_b != wp.int32(0) else wp.int32(4))
        ps_f = pts_src_f32[pid]
        t_f = xforms_f[xf + 3]
        pf = wp.vec3f(
            wp.dot(xforms_f[xf + 0], ps_f) + t_f[0],
            wp.dot(xforms_f[xf + 1], ps_f) + t_f[1],
            wp.dot(xforms_f[xf + 2], ps_f) + t_f[2],
        )

        if (
            pf[0] <= dst_lo_rel_f[0] + aabb_eps_u_f
            or pf[0] >= dst_hi_rel_f[0] - aabb_eps_u_f
            or pf[1] <= dst_lo_rel_f[1] + aabb_eps_u_f
            or pf[1] >= dst_hi_rel_f[1] - aabb_eps_u_f
            or pf[2] <= dst_lo_rel_f[2] + aabb_eps_u_f
            or pf[2] >= dst_hi_rel_f[2] - aabb_eps_u_f
        ):
            return

        in_votes = wp.int32(0)
        if dst_watertight != wp.int32(0):
            c0 = _ray_check_watertight_f32(
                mesh_dst_id, points_dst_f32, tris_dst, pf, ray_dir0_f, ray_near_eps_f, max_ray_r
            )
            if c0 == wp.int32(1):
                return
            c1 = _ray_check_watertight_f32(
                mesh_dst_id, points_dst_f32, tris_dst, pf, ray_dir1_f, ray_near_eps_f, max_ray_r
            )
            if c1 == wp.int32(1):
                return
            if c0 == wp.int32(-1):
                in_votes += wp.int32(1)
            if c1 == wp.int32(-1):
                in_votes += wp.int32(1)
            if in_votes < wp.int32(2):
                c2 = _ray_check_watertight_f32(
                    mesh_dst_id, points_dst_f32, tris_dst, pf, ray_dir2_f, ray_near_eps_f, max_ray_r
                )
                if c2 == wp.int32(1):
                    return
                if c2 == wp.int32(-1):
                    in_votes += wp.int32(1)

        idx = wp.atomic_add(cand_count, 0, wp.int32(1))
        if idx < cand_cap:
            cand_w[idx] = w
            cand_pid_flags[idx] = (is_a_to_b << wp.int32(30)) | (in_votes << wp.int32(28)) | pid
            cand_pf[idx] = pf
        else:
            wp.atomic_add(cand_overflow, 0, wp.int32(1))

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_screen_margin_kernel(
        pts_src_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        dst_lo_rel_f: wp.vec3f,
        dst_hi_rel_f: wp.vec3f,
        aabb_eps_u_f: wp.float32,
        detect_pad_u_f: wp.float32,
        ray_dir0_f: wp.vec3f,
        ray_dir1_f: wp.vec3f,
        ray_dir2_f: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_ray_r: wp.float32,
        xforms_f: wp.array(dtype=wp.vec3f),
        world_overlap: wp.array(dtype=wp.int32),
        is_a_to_b: wp.int32,
        dst_watertight: wp.int32,
        cand_cap: wp.int32,
        cand_count: wp.array(dtype=wp.int32),
        cand_overflow: wp.array(dtype=wp.int32),
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
    ) -> None:
        """Pass 1A positive-margin/gap screening kernel (captures both penetrating & near-surface)."""
        w, pid = wp.tid()
        if world_overlap[w] == wp.int32(0):
            return

        xf = w * wp.int32(8) + (wp.int32(0) if is_a_to_b != wp.int32(0) else wp.int32(4))
        ps_f = pts_src_f32[pid]
        t_f = xforms_f[xf + 3]
        pf = wp.vec3f(
            wp.dot(xforms_f[xf + 0], ps_f) + t_f[0],
            wp.dot(xforms_f[xf + 1], ps_f) + t_f[1],
            wp.dot(xforms_f[xf + 2], ps_f) + t_f[2],
        )

        # Reject points outside the expanded AABB (destination AABB + margin + gap)
        if (
            pf[0] < dst_lo_rel_f[0] - detect_pad_u_f
            or pf[0] > dst_hi_rel_f[0] + detect_pad_u_f
            or pf[1] < dst_lo_rel_f[1] - detect_pad_u_f
            or pf[1] > dst_hi_rel_f[1] + detect_pad_u_f
            or pf[2] < dst_lo_rel_f[2] - detect_pad_u_f
            or pf[2] > dst_hi_rel_f[2] + detect_pad_u_f
        ):
            return

        in_tight = (
            pf[0] > dst_lo_rel_f[0] + aabb_eps_u_f
            and pf[0] < dst_hi_rel_f[0] - aabb_eps_u_f
            and pf[1] > dst_lo_rel_f[1] + aabb_eps_u_f
            and pf[1] < dst_hi_rel_f[1] - aabb_eps_u_f
            and pf[2] > dst_lo_rel_f[2] + aabb_eps_u_f
            and pf[2] < dst_hi_rel_f[2] - aabb_eps_u_f
        )

        in_votes = wp.int32(0)
        known_outside = wp.int32(0)
        if not in_tight:
            known_outside = wp.int32(1)
        elif dst_watertight != wp.int32(0):
            c0 = _ray_check_watertight_f32(
                mesh_dst_id, points_dst_f32, tris_dst, pf, ray_dir0_f, ray_near_eps_f, max_ray_r
            )
            if c0 == wp.int32(1):
                known_outside = wp.int32(1)
            else:
                if c0 == wp.int32(-1):
                    in_votes += wp.int32(1)
                c1 = _ray_check_watertight_f32(
                    mesh_dst_id, points_dst_f32, tris_dst, pf, ray_dir1_f, ray_near_eps_f, max_ray_r
                )
                if c1 == wp.int32(1):
                    known_outside = wp.int32(1)
                else:
                    if c1 == wp.int32(-1):
                        in_votes += wp.int32(1)
                    if in_votes < wp.int32(2):
                        c2 = _ray_check_watertight_f32(
                            mesh_dst_id,
                            points_dst_f32,
                            tris_dst,
                            pf,
                            ray_dir2_f,
                            ray_near_eps_f,
                            max_ray_r,
                        )
                        if c2 == wp.int32(1):
                            known_outside = wp.int32(1)
                        elif c2 == wp.int32(-1):
                            in_votes += wp.int32(1)

        if known_outside != wp.int32(0):
            pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, detect_pad_u_f)
            if not pq.result:
                return
            in_votes = wp.int32(3)  # Confirmed outside & within margin+gap

        idx = wp.atomic_add(cand_count, 0, wp.int32(1))
        if idx < cand_cap:
            cand_w[idx] = w
            cand_pid_flags[idx] = (is_a_to_b << wp.int32(30)) | (in_votes << wp.int32(28)) | pid
            cand_pf[idx] = pf
        else:
            wp.atomic_add(cand_overflow, 0, wp.int32(1))

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_screen_sdf_filter_kernel(
        pts_src_f32: wp.array(dtype=wp.vec3f),
        sdf_dst: wp.array(dtype=wp.float32),
        sdf_res: wp.int32,
        sdf_dx: wp.vec3f,
        sdf_inv_dx: wp.vec3f,
        sdf_safety_pad: wp.float32,
        dst_lo_rel_f: wp.vec3f,
        dst_hi_rel_f: wp.vec3f,
        aabb_eps_u_f: wp.float32,
        max_ray_r: wp.float32,
        max_query_u: wp.float32,
        xforms_f: wp.array(dtype=wp.vec3f),
        world_overlap: wp.array(dtype=wp.int32),
        is_a_to_b: wp.int32,
        shell_cap: wp.int32,
        shell_count: wp.array(dtype=wp.int32),
        shell_w: wp.array(dtype=wp.int32),
        shell_pid: wp.array(dtype=wp.int32),
        shell_r: wp.array(dtype=wp.float32),
        cand_cap: wp.int32,
        cand_count: wp.array(dtype=wp.int32),
        cand_overflow: wp.array(dtype=wp.int32),
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
        cand_t_ub: wp.array(dtype=wp.float32),
        cand_face: wp.array(dtype=wp.int32),
    ) -> None:
        """Pass 1A-SDF (ZERO BVH calls, minimal registers, 100% SM occupancy): L2 SDF filter + shell compaction."""
        w, pid = wp.tid()
        if world_overlap[w] == wp.int32(0):
            return

        xf = w * wp.int32(8) + (wp.int32(0) if is_a_to_b != wp.int32(0) else wp.int32(4))
        ps_f = pts_src_f32[pid]
        t_f = xforms_f[xf + 3]
        pf = wp.vec3f(
            wp.dot(xforms_f[xf + 0], ps_f) + t_f[0],
            wp.dot(xforms_f[xf + 1], ps_f) + t_f[1],
            wp.dot(xforms_f[xf + 2], ps_f) + t_f[2],
        )

        if (
            pf[0] <= dst_lo_rel_f[0] + aabb_eps_u_f
            or pf[0] >= dst_hi_rel_f[0] - aabb_eps_u_f
            or pf[1] <= dst_lo_rel_f[1] + aabb_eps_u_f
            or pf[1] >= dst_hi_rel_f[1] - aabb_eps_u_f
            or pf[2] <= dst_lo_rel_f[2] + aabb_eps_u_f
            or pf[2] >= dst_hi_rel_f[2] - aabb_eps_u_f
        ):
            return

        rm1 = sdf_res - wp.int32(1)
        ix = wp.clamp(wp.int32(wp.floor((pf[0] - dst_lo_rel_f[0]) * sdf_inv_dx[0] + wp.float32(0.5))), wp.int32(0), rm1)
        iy = wp.clamp(wp.int32(wp.floor((pf[1] - dst_lo_rel_f[1]) * sdf_inv_dx[1] + wp.float32(0.5))), wp.int32(0), rm1)
        iz = wp.clamp(wp.int32(wp.floor((pf[2] - dst_lo_rel_f[2]) * sdf_inv_dx[2] + wp.float32(0.5))), wp.int32(0), rm1)
        s = sdf_dst[(iz * sdf_res + iy) * sdf_res + ix]
        c_ijk = wp.vec3f(
            dst_lo_rel_f[0] + wp.float32(ix) * sdf_dx[0],
            dst_lo_rel_f[1] + wp.float32(iy) * sdf_dx[1],
            dst_lo_rel_f[2] + wp.float32(iz) * sdf_dx[2],
        )
        d_off = wp.length(pf - c_ijk) + aabb_eps_u_f
        if s > d_off:
            return
        if s < -(max_query_u + d_off):
            return

        if s < -d_off:
            # Certified strictly INSIDE: emit directly to witness candidate queue!
            idx = wp.atomic_add(cand_count, 0, wp.int32(1))
            if idx < cand_cap:
                cand_w[idx] = w
                cand_pid_flags[idx] = (is_a_to_b << wp.int32(30)) | (wp.int32(2) << wp.int32(28)) | pid
                cand_pf[idx] = pf
                cand_t_ub[idx] = wp.min(max_query_u, -s + d_off + sdf_safety_pad)
                cand_face[idx] = wp.int32(-1)
            else:
                wp.atomic_add(cand_overflow, 0, wp.int32(1))
            return

        r_shell = wp.min(max_ray_r, wp.abs(s) + d_off + sdf_safety_pad + wp.float32(1.0e-3))

        # Stage 1A-1B: Gradient-guided 1-Lipschitz empty-ball probes (6 face neighbors + ±2/+4 along ∇SDF)
        # Shrinks conservative shell from ~0.27 mm -> ~0.02 mm at any 3D orientation with ZERO BVH queries!
        ix_m = wp.max(wp.int32(0), ix - wp.int32(1))
        ix_p = wp.min(rm1, ix + wp.int32(1))
        iy_m = wp.max(wp.int32(0), iy - wp.int32(1))
        iy_p = wp.min(rm1, iy + wp.int32(1))
        iz_m = wp.max(wp.int32(0), iz - wp.int32(1))
        iz_p = wp.min(rm1, iz + wp.int32(1))

        s_xm = sdf_dst[(iz * sdf_res + iy) * sdf_res + ix_m]
        s_xp = sdf_dst[(iz * sdf_res + iy) * sdf_res + ix_p]
        s_ym = sdf_dst[(iz * sdf_res + iy_m) * sdf_res + ix]
        s_yp = sdf_dst[(iz * sdf_res + iy_p) * sdf_res + ix]
        s_zm = sdf_dst[(iz_m * sdf_res + iy) * sdf_res + ix]
        s_zp = sdf_dst[(iz_p * sdf_res + iy) * sdf_res + ix]

        dp0 = pf - c_ijk
        d_xm = wp.length(wp.vec3f(dp0[0] + wp.float32(ix - ix_m) * sdf_dx[0], dp0[1], dp0[2])) + aabb_eps_u_f
        d_xp = wp.length(wp.vec3f(dp0[0] - wp.float32(ix_p - ix) * sdf_dx[0], dp0[1], dp0[2])) + aabb_eps_u_f
        d_ym = wp.length(wp.vec3f(dp0[0], dp0[1] + wp.float32(iy - iy_m) * sdf_dx[1], dp0[2])) + aabb_eps_u_f
        d_yp = wp.length(wp.vec3f(dp0[0], dp0[1] - wp.float32(iy_p - iy) * sdf_dx[1], dp0[2])) + aabb_eps_u_f
        d_zm = wp.length(wp.vec3f(dp0[0], dp0[1], dp0[2] + wp.float32(iz - iz_m) * sdf_dx[2])) + aabb_eps_u_f
        d_zp = wp.length(wp.vec3f(dp0[0], dp0[1], dp0[2] - wp.float32(iz_p - iz) * sdf_dx[2])) + aabb_eps_u_f

        if (
            s_xm > d_xm or s_xp > d_xp or s_ym > d_ym or s_yp > d_yp or s_zm > d_zm or s_zp > d_zp
        ):
            return
        if (
            s_xm < -(max_query_u + d_xm)
            or s_xp < -(max_query_u + d_xp)
            or s_ym < -(max_query_u + d_ym)
            or s_yp < -(max_query_u + d_yp)
            or s_zm < -(max_query_u + d_zm)
            or s_zp < -(max_query_u + d_zp)
        ):
            return

        cert_in = wp.int32(0)
        in_tub = max_query_u
        if s_xm < -d_xm:
            cert_in = wp.int32(1)
            in_tub = wp.min(in_tub, -s_xm + d_xm + sdf_safety_pad)
        elif s_xp < -d_xp:
            cert_in = wp.int32(1)
            in_tub = wp.min(in_tub, -s_xp + d_xp + sdf_safety_pad)
        elif s_ym < -d_ym:
            cert_in = wp.int32(1)
            in_tub = wp.min(in_tub, -s_ym + d_ym + sdf_safety_pad)
        elif s_yp < -d_yp:
            cert_in = wp.int32(1)
            in_tub = wp.min(in_tub, -s_yp + d_yp + sdf_safety_pad)
        elif s_zm < -d_zm:
            cert_in = wp.int32(1)
            in_tub = wp.min(in_tub, -s_zm + d_zm + sdf_safety_pad)
        elif s_zp < -d_zp:
            cert_in = wp.int32(1)
            in_tub = wp.min(in_tub, -s_zp + d_zp + sdf_safety_pad)

        if cert_in == wp.int32(0):
            # Probe +2, +4 along +∇SDF (outside empty ball) and -2 along -∇SDF (inside empty ball)
            g_vec = wp.vec3f(s_xp - s_xm, s_yp - s_ym, s_zp - s_zm)
            gn = wp.length(g_vec)
            if gn > wp.float32(1.0e-5):
                gh = g_vec / gn
                # Probe +2 cells along +∇SDF
                px2 = wp.clamp(ix + wp.int32(wp.floor(gh[0] * wp.float32(2.0) + wp.float32(0.5))), wp.int32(0), rm1)
                py2 = wp.clamp(iy + wp.int32(wp.floor(gh[1] * wp.float32(2.0) + wp.float32(0.5))), wp.int32(0), rm1)
                pz2 = wp.clamp(iz + wp.int32(wp.floor(gh[2] * wp.float32(2.0) + wp.float32(0.5))), wp.int32(0), rm1)
                sp2 = sdf_dst[(pz2 * sdf_res + py2) * sdf_res + px2]
                cp2 = wp.vec3f(
                    dst_lo_rel_f[0] + wp.float32(px2) * sdf_dx[0],
                    dst_lo_rel_f[1] + wp.float32(py2) * sdf_dx[1],
                    dst_lo_rel_f[2] + wp.float32(pz2) * sdf_dx[2],
                )
                dp2 = wp.length(pf - cp2) + aabb_eps_u_f
                if sp2 > dp2:
                    return
                # Probe +4 cells along +∇SDF (transverse error <= 0.019 mm -> kills 0.05 mm bore gap!)
                px4 = wp.clamp(ix + wp.int32(wp.floor(gh[0] * wp.float32(4.0) + wp.float32(0.5))), wp.int32(0), rm1)
                py4 = wp.clamp(iy + wp.int32(wp.floor(gh[1] * wp.float32(4.0) + wp.float32(0.5))), wp.int32(0), rm1)
                pz4 = wp.clamp(iz + wp.int32(wp.floor(gh[2] * wp.float32(4.0) + wp.float32(0.5))), wp.int32(0), rm1)
                sp4 = sdf_dst[(pz4 * sdf_res + py4) * sdf_res + px4]
                cp4 = wp.vec3f(
                    dst_lo_rel_f[0] + wp.float32(px4) * sdf_dx[0],
                    dst_lo_rel_f[1] + wp.float32(py4) * sdf_dx[1],
                    dst_lo_rel_f[2] + wp.float32(pz4) * sdf_dx[2],
                )
                dp4 = wp.length(pf - cp4) + aabb_eps_u_f
                if sp4 > dp4:
                    return
                # Probe -2 cells along -∇SDF (interior empty ball!)
                mx2 = wp.clamp(ix - wp.int32(wp.floor(gh[0] * wp.float32(2.0) + wp.float32(0.5))), wp.int32(0), rm1)
                my2 = wp.clamp(iy - wp.int32(wp.floor(gh[1] * wp.float32(2.0) + wp.float32(0.5))), wp.int32(0), rm1)
                mz2 = wp.clamp(iz - wp.int32(wp.floor(gh[2] * wp.float32(2.0) + wp.float32(0.5))), wp.int32(0), rm1)
                sm2 = sdf_dst[(mz2 * sdf_res + my2) * sdf_res + mx2]
                cm2 = wp.vec3f(
                    dst_lo_rel_f[0] + wp.float32(mx2) * sdf_dx[0],
                    dst_lo_rel_f[1] + wp.float32(my2) * sdf_dx[1],
                    dst_lo_rel_f[2] + wp.float32(mz2) * sdf_dx[2],
                )
                dm2 = wp.length(pf - cm2) + aabb_eps_u_f
                if sm2 < -(max_query_u + dm2):
                    return
                if sm2 < -dm2:
                    cert_in = wp.int32(1)
                    in_tub = wp.min(in_tub, -sm2 + dm2 + sdf_safety_pad)

        if cert_in != wp.int32(0):
            idx = wp.atomic_add(cand_count, 0, wp.int32(1))
            if idx < cand_cap:
                cand_w[idx] = w
                cand_pid_flags[idx] = (is_a_to_b << wp.int32(30)) | (wp.int32(2) << wp.int32(28)) | pid
                cand_pf[idx] = pf
                cand_t_ub[idx] = wp.min(in_tub, r_shell)
                cand_face[idx] = wp.int32(-1)
            else:
                wp.atomic_add(cand_overflow, 0, wp.int32(1))
            return

        sidx = wp.atomic_add(shell_count, 0, wp.int32(1))
        if sidx < shell_cap:
            shell_w[sidx] = w
            shell_pid[sidx] = pid
            shell_r[sidx] = r_shell
        else:
            # Zero-loss overflow fallback: send straight to witness (in_votes=0 -> exact ray/winding)
            idx = wp.atomic_add(cand_count, 0, wp.int32(1))
            if idx < cand_cap:
                cand_w[idx] = w
                cand_pid_flags[idx] = (is_a_to_b << wp.int32(30)) | pid
                cand_pf[idx] = pf
                cand_t_ub[idx] = wp.min(max_query_u, r_shell)
                cand_face[idx] = wp.int32(-1)
            else:
                wp.atomic_add(cand_overflow, 0, wp.int32(1))

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_screen_shell_resolve_kernel(
        shell_count: wp.array(dtype=wp.int32),
        shell_cap: wp.int32,
        grid_stride: wp.int32,
        shell_w: wp.array(dtype=wp.int32),
        shell_pid: wp.array(dtype=wp.int32),
        shell_r: wp.array(dtype=wp.float32),
        pts_src_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        tri_n_dst: wp.array(dtype=wp.vec3f),
        tri_adj_dst: wp.array(dtype=wp.vec3i),
        sdf_face_dst: wp.array(dtype=wp.int32),
        sdf_res: wp.int32,
        sdf_inv_dx: wp.vec3f,
        dst_lo_rel_f: wp.vec3f,
        aabb_eps_u_f: wp.float32,
        ray_dir0_f: wp.vec3f,
        ray_dir1_f: wp.vec3f,
        ray_dir2_f: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_ray_r: wp.float32,
        max_query_u: wp.float32,
        xforms_f: wp.array(dtype=wp.vec3f),
        is_a_to_b: wp.int32,
        cand_cap: wp.int32,
        cand_count: wp.array(dtype=wp.int32),
        cand_overflow: wp.array(dtype=wp.int32),
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
        cand_t_ub: wp.array(dtype=wp.float32),
        cand_face: wp.array(dtype=wp.int32),
    ) -> None:
        """Pass 1A-Shell (100% full warps): d_hint-tightened r_shell closest-point + exact face/edge sign + face passthrough."""
        n_shell = wp.min(shell_count[0], shell_cap)
        idx = wp.tid()
        xoff = wp.int32(0) if is_a_to_b != wp.int32(0) else wp.int32(4)
        rm1 = sdf_res - wp.int32(1)

        while idx < n_shell:
            w = shell_w[idx]
            pid = shell_pid[idx]
            r_shell = shell_r[idx]

            xf = w * wp.int32(8) + xoff
            ps_f = pts_src_f32[pid]
            t_f = xforms_f[xf + 3]
            pf = wp.vec3f(
                wp.dot(xforms_f[xf + 0], ps_f) + t_f[0],
                wp.dot(xforms_f[xf + 1], ps_f) + t_f[1],
                wp.dot(xforms_f[xf + 2], ps_f) + t_f[2],
            )

            # Exact upper-bound d_hint tightening from cached voxel closest-triangle ID (shrinks BVH sphere 3-5x!)
            if sdf_res > wp.int32(0):
                ix = wp.clamp(wp.int32(wp.floor((pf[0] - dst_lo_rel_f[0]) * sdf_inv_dx[0] + wp.float32(0.5))), wp.int32(0), rm1)
                iy = wp.clamp(wp.int32(wp.floor((pf[1] - dst_lo_rel_f[1]) * sdf_inv_dx[1] + wp.float32(0.5))), wp.int32(0), rm1)
                iz = wp.clamp(wp.int32(wp.floor((pf[2] - dst_lo_rel_f[2]) * sdf_inv_dx[2] + wp.float32(0.5))), wp.int32(0), rm1)
                fh = sdf_face_dst[(iz * sdf_res + iy) * sdf_res + ix]
                if fh >= wp.int32(0):
                    tfh = tris_dst[fh]
                    qh = _closest_pt_tri_f32(pf, points_dst_f32[tfh[0]], points_dst_f32[tfh[1]], points_dst_f32[tfh[2]])
                    r_shell = wp.min(r_shell, wp.length(pf - qh) * wp.float32(1.002) + wp.float32(1.0e-4))

            in_votes = wp.int32(0)
            decided_in = wp.int32(0)
            killed = wp.int32(0)
            face_out = wp.int32(-1)
            t_ub = max_query_u

            pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, r_shell)
            if (not pq.result) and r_shell < shell_r[idx]:
                pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, shell_r[idx])
            if pq.result:
                tb = tris_dst[pq.face]
                qp = (
                    points_dst_f32[tb[0]] * pq.u
                    + points_dst_f32[tb[1]] * pq.v
                    + points_dst_f32[tb[2]] * (wp.float32(1.0) - pq.u - pq.v)
                )
                d_f = wp.length(pf - qp)
                if d_f >= max_query_u + aabb_eps_u_f + wp.float32(1.0e-3):
                    killed = wp.int32(1)
                else:
                    face_out = pq.face
                    t_ub = wp.min(t_ub, d_f)
                    sc = _closest_pt_sign_cert_f32(
                        pf, qp, d_f, pq.face, pq.u, pq.v,
                        points_dst_f32, tris_dst, tri_n_dst, tri_adj_dst, aabb_eps_u_f,
                    )
                    if sc == wp.int32(1):
                        killed = wp.int32(1)
                    elif sc == wp.int32(-1):
                        in_votes = wp.int32(2)
                        decided_in = wp.int32(1)

            # Fallback raycasts ONLY for the <0.5% vertex / sharp non-manifold edge shell points
            if killed == wp.int32(0) and decided_in == wp.int32(0):
                c0, t0 = _ray_check_watertight_nt_f32(
                    mesh_dst_id, tri_n_dst, pf, ray_dir0_f, ray_near_eps_f, max_ray_r
                )
                if c0 == wp.int32(1):
                    killed = wp.int32(1)
                else:
                    t_ub = wp.min(t_ub, t0)
                    c1, t1 = _ray_check_watertight_nt_f32(
                        mesh_dst_id, tri_n_dst, pf, ray_dir1_f, ray_near_eps_f, max_ray_r
                    )
                    if c1 == wp.int32(1):
                        killed = wp.int32(1)
                    else:
                        t_ub = wp.min(t_ub, t1)
                        if c0 == wp.int32(-1):
                            in_votes += wp.int32(1)
                        if c1 == wp.int32(-1):
                            in_votes += wp.int32(1)
                        if in_votes < wp.int32(2):
                            c2, t2 = _ray_check_watertight_nt_f32(
                                mesh_dst_id, tri_n_dst, pf, ray_dir2_f, ray_near_eps_f, max_ray_r
                            )
                            if c2 == wp.int32(1):
                                killed = wp.int32(1)
                            else:
                                t_ub = wp.min(t_ub, t2)
                                if c2 == wp.int32(-1):
                                    in_votes += wp.int32(1)

            if killed == wp.int32(0):
                cidx = wp.atomic_add(cand_count, 0, wp.int32(1))
                if cidx < cand_cap:
                    cand_w[cidx] = w
                    cand_pid_flags[cidx] = (is_a_to_b << wp.int32(30)) | (in_votes << wp.int32(28)) | pid
                    cand_pf[cidx] = pf
                    cand_t_ub[cidx] = t_ub
                    cand_face[cidx] = face_out
                else:
                    wp.atomic_add(cand_overflow, 0, wp.int32(1))

            idx += grid_stride

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_screen_sdf_margin_filter_kernel(
        pts_src_f32: wp.array(dtype=wp.vec3f),
        sdf_dst: wp.array(dtype=wp.float32),
        sdf_res: wp.int32,
        sdf_dx: wp.vec3f,
        sdf_inv_dx: wp.vec3f,
        sdf_safety_pad: wp.float32,
        dst_lo_rel_f: wp.vec3f,
        dst_hi_rel_f: wp.vec3f,
        aabb_eps_u_f: wp.float32,
        detect_pad_u_f: wp.float32,
        max_ray_r: wp.float32,
        max_query_u: wp.float32,
        xforms_f: wp.array(dtype=wp.vec3f),
        world_overlap: wp.array(dtype=wp.int32),
        is_a_to_b: wp.int32,
        shell_cap: wp.int32,
        shell_count: wp.array(dtype=wp.int32),
        shell_w: wp.array(dtype=wp.int32),
        shell_pid: wp.array(dtype=wp.int32),
        shell_r: wp.array(dtype=wp.float32),
        cand_cap: wp.int32,
        cand_count: wp.array(dtype=wp.int32),
        cand_overflow: wp.array(dtype=wp.int32),
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
        cand_t_ub: wp.array(dtype=wp.float32),
        cand_face: wp.array(dtype=wp.int32),
    ) -> None:
        """Pass 1A-SDF positive-margin filter (ZERO BVH calls): L2 SDF filter + shell compaction."""
        w, pid = wp.tid()
        if world_overlap[w] == wp.int32(0):
            return

        xf = w * wp.int32(8) + (wp.int32(0) if is_a_to_b != wp.int32(0) else wp.int32(4))
        ps_f = pts_src_f32[pid]
        t_f = xforms_f[xf + 3]
        pf = wp.vec3f(
            wp.dot(xforms_f[xf + 0], ps_f) + t_f[0],
            wp.dot(xforms_f[xf + 1], ps_f) + t_f[1],
            wp.dot(xforms_f[xf + 2], ps_f) + t_f[2],
        )

        if (
            pf[0] < dst_lo_rel_f[0] - detect_pad_u_f
            or pf[0] > dst_hi_rel_f[0] + detect_pad_u_f
            or pf[1] < dst_lo_rel_f[1] - detect_pad_u_f
            or pf[1] > dst_hi_rel_f[1] + detect_pad_u_f
            or pf[2] < dst_lo_rel_f[2] - detect_pad_u_f
            or pf[2] > dst_hi_rel_f[2] + detect_pad_u_f
        ):
            return

        in_tight = wp.int32(1) if (
            pf[0] > dst_lo_rel_f[0] + aabb_eps_u_f
            and pf[0] < dst_hi_rel_f[0] - aabb_eps_u_f
            and pf[1] > dst_lo_rel_f[1] + aabb_eps_u_f
            and pf[1] < dst_hi_rel_f[1] - aabb_eps_u_f
            and pf[2] > dst_lo_rel_f[2] + aabb_eps_u_f
            and pf[2] < dst_hi_rel_f[2] - aabb_eps_u_f
        ) else wp.int32(0)

        rm1 = sdf_res - wp.int32(1)
        ix = wp.clamp(wp.int32(wp.floor((pf[0] - dst_lo_rel_f[0]) * sdf_inv_dx[0] + wp.float32(0.5))), wp.int32(0), rm1)
        iy = wp.clamp(wp.int32(wp.floor((pf[1] - dst_lo_rel_f[1]) * sdf_inv_dx[1] + wp.float32(0.5))), wp.int32(0), rm1)
        iz = wp.clamp(wp.int32(wp.floor((pf[2] - dst_lo_rel_f[2]) * sdf_inv_dx[2] + wp.float32(0.5))), wp.int32(0), rm1)
        s = sdf_dst[(iz * sdf_res + iy) * sdf_res + ix]
        c_ijk = wp.vec3f(
            dst_lo_rel_f[0] + wp.float32(ix) * sdf_dx[0],
            dst_lo_rel_f[1] + wp.float32(iy) * sdf_dx[1],
            dst_lo_rel_f[2] + wp.float32(iz) * sdf_dx[2],
        )
        d_off = wp.length(pf - c_ijk) + aabb_eps_u_f
        if s > d_off + detect_pad_u_f:
            return
        if s < -(max_query_u + d_off):
            return

        if s < -d_off and in_tight != wp.int32(0):
            idx = wp.atomic_add(cand_count, 0, wp.int32(1))
            if idx < cand_cap:
                cand_w[idx] = w
                cand_pid_flags[idx] = (is_a_to_b << wp.int32(30)) | (wp.int32(2) << wp.int32(28)) | pid
                cand_pf[idx] = pf
                cand_t_ub[idx] = wp.min(max_query_u, -s + d_off + sdf_safety_pad)
                cand_face[idx] = wp.int32(-1)
            else:
                wp.atomic_add(cand_overflow, 0, wp.int32(1))
            return

        # Bit 30 of shell_pid = known_outside (s > d_off or not in_tight)
        known_out = wp.int32(1) if (s > d_off or in_tight == wp.int32(0)) else wp.int32(0)
        r_shell = detect_pad_u_f if known_out != wp.int32(0) else wp.min(
            max_ray_r, wp.abs(s) + d_off + sdf_safety_pad + wp.float32(1.0e-3)
        )
        sidx = wp.atomic_add(shell_count, 0, wp.int32(1))
        if sidx < shell_cap:
            shell_w[sidx] = w
            shell_pid[sidx] = (known_out << wp.int32(30)) | pid
            shell_r[sidx] = r_shell
        else:
            idx = wp.atomic_add(cand_count, 0, wp.int32(1))
            if idx < cand_cap:
                iv = wp.int32(3) if known_out != wp.int32(0) else wp.int32(0)
                cand_w[idx] = w
                cand_pid_flags[idx] = (is_a_to_b << wp.int32(30)) | (iv << wp.int32(28)) | pid
                cand_pf[idx] = pf
                cand_t_ub[idx] = wp.max(max_query_u, detect_pad_u_f)
                cand_face[idx] = wp.int32(-1)
            else:
                wp.atomic_add(cand_overflow, 0, wp.int32(1))

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_screen_shell_resolve_margin_kernel(
        shell_count: wp.array(dtype=wp.int32),
        shell_cap: wp.int32,
        grid_stride: wp.int32,
        shell_w: wp.array(dtype=wp.int32),
        shell_pid: wp.array(dtype=wp.int32),
        shell_r: wp.array(dtype=wp.float32),
        pts_src_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        tri_n_dst: wp.array(dtype=wp.vec3f),
        tri_adj_dst: wp.array(dtype=wp.vec3i),
        sdf_face_dst: wp.array(dtype=wp.int32),
        sdf_res: wp.int32,
        sdf_inv_dx: wp.vec3f,
        dst_lo_rel_f: wp.vec3f,
        aabb_eps_u_f: wp.float32,
        detect_pad_u_f: wp.float32,
        ray_dir0_f: wp.vec3f,
        ray_dir1_f: wp.vec3f,
        ray_dir2_f: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_ray_r: wp.float32,
        max_query_u: wp.float32,
        xforms_f: wp.array(dtype=wp.vec3f),
        is_a_to_b: wp.int32,
        cand_cap: wp.int32,
        cand_count: wp.array(dtype=wp.int32),
        cand_overflow: wp.array(dtype=wp.int32),
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
        cand_t_ub: wp.array(dtype=wp.float32),
        cand_face: wp.array(dtype=wp.int32),
    ) -> None:
        """Pass 1A-Shell positive-margin (100% full warps): d_hint-tightened r_shell closest-point + face/edge sign."""
        n_shell = wp.min(shell_count[0], shell_cap)
        idx = wp.tid()
        xoff = wp.int32(0) if is_a_to_b != wp.int32(0) else wp.int32(4)
        rm1 = sdf_res - wp.int32(1)

        while idx < n_shell:
            w = shell_w[idx]
            sp = shell_pid[idx]
            known_outside = (sp >> wp.int32(30)) & wp.int32(1)
            pid = sp & wp.int32(0x3FFFFFFF)
            r_shell = shell_r[idx]

            xf = w * wp.int32(8) + xoff
            ps_f = pts_src_f32[pid]
            t_f = xforms_f[xf + 3]
            pf = wp.vec3f(
                wp.dot(xforms_f[xf + 0], ps_f) + t_f[0],
                wp.dot(xforms_f[xf + 1], ps_f) + t_f[1],
                wp.dot(xforms_f[xf + 2], ps_f) + t_f[2],
            )

            in_votes = wp.int32(0)
            decided = wp.int32(0)
            killed = wp.int32(0)
            face_out = wp.int32(-1)
            t_ub = wp.max(max_query_u, detect_pad_u_f)

            if known_outside != wp.int32(0):
                pq_out = wp.mesh_query_point_no_sign(mesh_dst_id, pf, detect_pad_u_f)
                if not pq_out.result:
                    killed = wp.int32(1)
                else:
                    in_votes = wp.int32(3)
                    decided = wp.int32(1)
                    face_out = pq_out.face
                    t_ub = detect_pad_u_f
            else:
                if sdf_res > wp.int32(0):
                    ix = wp.clamp(wp.int32(wp.floor((pf[0] - dst_lo_rel_f[0]) * sdf_inv_dx[0] + wp.float32(0.5))), wp.int32(0), rm1)
                    iy = wp.clamp(wp.int32(wp.floor((pf[1] - dst_lo_rel_f[1]) * sdf_inv_dx[1] + wp.float32(0.5))), wp.int32(0), rm1)
                    iz = wp.clamp(wp.int32(wp.floor((pf[2] - dst_lo_rel_f[2]) * sdf_inv_dx[2] + wp.float32(0.5))), wp.int32(0), rm1)
                    fh = sdf_face_dst[(iz * sdf_res + iy) * sdf_res + ix]
                    if fh >= wp.int32(0):
                        tfh = tris_dst[fh]
                        qh = _closest_pt_tri_f32(
                            pf, points_dst_f32[tfh[0]], points_dst_f32[tfh[1]], points_dst_f32[tfh[2]]
                        )
                        r_shell = wp.min(r_shell, wp.length(pf - qh) * wp.float32(1.002) + wp.float32(1.0e-4))
                pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, r_shell)
                if (not pq.result) and r_shell < shell_r[idx]:
                    pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, shell_r[idx])
                if pq.result:
                    tb = tris_dst[pq.face]
                    qp = (
                        points_dst_f32[tb[0]] * pq.u
                        + points_dst_f32[tb[1]] * pq.v
                        + points_dst_f32[tb[2]] * (wp.float32(1.0) - pq.u - pq.v)
                    )
                    d_f = wp.length(pf - qp)
                    face_out = pq.face
                    t_ub = wp.min(t_ub, d_f)
                    sc = _closest_pt_sign_cert_f32(
                        pf, qp, d_f, pq.face, pq.u, pq.v,
                        points_dst_f32, tris_dst, tri_n_dst, tri_adj_dst, aabb_eps_u_f,
                    )
                    if sc == wp.int32(1):
                        if d_f > detect_pad_u_f:
                            killed = wp.int32(1)
                        else:
                            in_votes = wp.int32(3)
                            decided = wp.int32(1)
                    elif sc == wp.int32(-1):
                        if d_f >= max_query_u + aabb_eps_u_f + wp.float32(1.0e-3):
                            killed = wp.int32(1)
                        else:
                            in_votes = wp.int32(2)
                            decided = wp.int32(1)

                if killed == wp.int32(0) and decided == wp.int32(0):
                    c0, t0 = _ray_check_watertight_nt_f32(
                        mesh_dst_id, tri_n_dst, pf, ray_dir0_f, ray_near_eps_f, max_ray_r
                    )
                    if c0 == wp.int32(1):
                        known_outside = wp.int32(1)
                    else:
                        t_ub = wp.min(t_ub, t0)
                        if c0 == wp.int32(-1):
                            in_votes += wp.int32(1)
                        c1, t1 = _ray_check_watertight_nt_f32(
                            mesh_dst_id, tri_n_dst, pf, ray_dir1_f, ray_near_eps_f, max_ray_r
                        )
                        if c1 == wp.int32(1):
                            known_outside = wp.int32(1)
                        else:
                            t_ub = wp.min(t_ub, t1)
                            if c1 == wp.int32(-1):
                                in_votes += wp.int32(1)
                            if in_votes < wp.int32(2):
                                c2, t2 = _ray_check_watertight_nt_f32(
                                    mesh_dst_id, tri_n_dst, pf, ray_dir2_f, ray_near_eps_f, max_ray_r
                                )
                                if c2 == wp.int32(1):
                                    known_outside = wp.int32(1)
                                else:
                                    t_ub = wp.min(t_ub, t2)
                                    if c2 == wp.int32(-1):
                                        in_votes += wp.int32(1)
                    if known_outside != wp.int32(0):
                        if face_out >= wp.int32(0):
                            if t_ub > detect_pad_u_f:
                                killed = wp.int32(1)
                            else:
                                in_votes = wp.int32(3)
                        else:
                            pq_out2 = wp.mesh_query_point_no_sign(mesh_dst_id, pf, detect_pad_u_f)
                            if not pq_out2.result:
                                killed = wp.int32(1)
                            else:
                                in_votes = wp.int32(3)
                                face_out = pq_out2.face
                                t_ub = detect_pad_u_f

            if killed == wp.int32(0):
                cidx = wp.atomic_add(cand_count, 0, wp.int32(1))
                if cidx < cand_cap:
                    cand_w[cidx] = w
                    cand_pid_flags[cidx] = (is_a_to_b << wp.int32(30)) | (in_votes << wp.int32(28)) | pid
                    cand_pf[cidx] = pf
                    cand_t_ub[cidx] = t_ub
                    cand_face[cidx] = face_out
                else:
                    wp.atomic_add(cand_overflow, 0, wp.int32(1))

            idx += grid_stride

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_screen_sdf_kernel(
        pts_src_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        tri_n_dst: wp.array(dtype=wp.vec3f),
        tri_adj_dst: wp.array(dtype=wp.vec3i),
        sdf_dst: wp.array(dtype=wp.float32),
        sdf_res: wp.int32,
        sdf_dx: wp.vec3f,
        sdf_inv_dx: wp.vec3f,
        sdf_safety_pad: wp.float32,
        dst_lo_rel_f: wp.vec3f,
        dst_hi_rel_f: wp.vec3f,
        aabb_eps_u_f: wp.float32,
        ray_dir0_f: wp.vec3f,
        ray_dir1_f: wp.vec3f,
        ray_dir2_f: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_ray_r: wp.float32,
        max_query_u: wp.float32,
        xforms_f: wp.array(dtype=wp.vec3f),
        world_overlap: wp.array(dtype=wp.int32),
        is_a_to_b: wp.int32,
        dst_watertight: wp.int32,
        dst_outward_wt: wp.int32,
        cand_cap: wp.int32,
        cand_count: wp.array(dtype=wp.int32),
        cand_overflow: wp.array(dtype=wp.int32),
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
        cand_t_ub: wp.array(dtype=wp.float32),
        cand_face: wp.array(dtype=wp.int32),
    ) -> None:
        """Pass 1A zero-margin fallback for non-SDF / CPU / open parts."""
        w, pid = wp.tid()
        if world_overlap[w] == wp.int32(0):
            return

        xf = w * wp.int32(8) + (wp.int32(0) if is_a_to_b != wp.int32(0) else wp.int32(4))
        ps_f = pts_src_f32[pid]
        t_f = xforms_f[xf + 3]
        pf = wp.vec3f(
            wp.dot(xforms_f[xf + 0], ps_f) + t_f[0],
            wp.dot(xforms_f[xf + 1], ps_f) + t_f[1],
            wp.dot(xforms_f[xf + 2], ps_f) + t_f[2],
        )

        if (
            pf[0] <= dst_lo_rel_f[0] + aabb_eps_u_f
            or pf[0] >= dst_hi_rel_f[0] - aabb_eps_u_f
            or pf[1] <= dst_lo_rel_f[1] + aabb_eps_u_f
            or pf[1] >= dst_hi_rel_f[1] - aabb_eps_u_f
            or pf[2] <= dst_lo_rel_f[2] + aabb_eps_u_f
            or pf[2] >= dst_hi_rel_f[2] - aabb_eps_u_f
        ):
            return

        in_votes = wp.int32(0)
        decided_in = wp.int32(0)
        face_out = wp.int32(-1)
        t_ub = max_query_u
        r_shell = max_ray_r

        if sdf_res > wp.int32(0):
            rm1 = sdf_res - wp.int32(1)
            ix = wp.clamp(wp.int32(wp.floor((pf[0] - dst_lo_rel_f[0]) * sdf_inv_dx[0] + wp.float32(0.5))), wp.int32(0), rm1)
            iy = wp.clamp(wp.int32(wp.floor((pf[1] - dst_lo_rel_f[1]) * sdf_inv_dx[1] + wp.float32(0.5))), wp.int32(0), rm1)
            iz = wp.clamp(wp.int32(wp.floor((pf[2] - dst_lo_rel_f[2]) * sdf_inv_dx[2] + wp.float32(0.5))), wp.int32(0), rm1)
            s = sdf_dst[(iz * sdf_res + iy) * sdf_res + ix]
            c_ijk = wp.vec3f(
                dst_lo_rel_f[0] + wp.float32(ix) * sdf_dx[0],
                dst_lo_rel_f[1] + wp.float32(iy) * sdf_dx[1],
                dst_lo_rel_f[2] + wp.float32(iz) * sdf_dx[2],
            )
            d_off = wp.length(pf - c_ijk) + aabb_eps_u_f
            if s > d_off:
                return
            if s < -(max_query_u + d_off):
                return
            if s < -d_off:
                in_votes = wp.int32(2)
                decided_in = wp.int32(1)
                t_ub = wp.min(max_query_u, -s + d_off + sdf_safety_pad)
            else:
                r_shell = wp.min(max_ray_r, wp.abs(s) + d_off + sdf_safety_pad + wp.float32(1.0e-3))

        if decided_in == wp.int32(0) and dst_outward_wt != wp.int32(0) and sdf_res > wp.int32(0):
            pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, r_shell)
            if pq.result:
                tb = tris_dst[pq.face]
                qp = (
                    points_dst_f32[tb[0]] * pq.u
                    + points_dst_f32[tb[1]] * pq.v
                    + points_dst_f32[tb[2]] * (wp.float32(1.0) - pq.u - pq.v)
                )
                d_f = wp.length(pf - qp)
                if d_f >= max_query_u + aabb_eps_u_f + wp.float32(1.0e-3):
                    return
                face_out = pq.face
                t_ub = wp.min(t_ub, d_f)
                sc = _closest_pt_sign_cert_f32(
                    pf, qp, d_f, pq.face, pq.u, pq.v,
                    points_dst_f32, tris_dst, tri_n_dst, tri_adj_dst, aabb_eps_u_f,
                )
                if sc == wp.int32(1):
                    return
                if sc == wp.int32(-1):
                    in_votes = wp.int32(2)
                    decided_in = wp.int32(1)

        if decided_in == wp.int32(0) and dst_watertight != wp.int32(0):
            c0, t0 = _ray_check_watertight_nt_f32(
                mesh_dst_id, tri_n_dst, pf, ray_dir0_f, ray_near_eps_f, max_ray_r
            )
            if c0 == wp.int32(1):
                return
            t_ub = wp.min(t_ub, t0)
            c1, t1 = _ray_check_watertight_nt_f32(
                mesh_dst_id, tri_n_dst, pf, ray_dir1_f, ray_near_eps_f, max_ray_r
            )
            if c1 == wp.int32(1):
                return
            t_ub = wp.min(t_ub, t1)
            if c0 == wp.int32(-1):
                in_votes += wp.int32(1)
            if c1 == wp.int32(-1):
                in_votes += wp.int32(1)
            if in_votes < wp.int32(2):
                c2, t2 = _ray_check_watertight_nt_f32(
                    mesh_dst_id, tri_n_dst, pf, ray_dir2_f, ray_near_eps_f, max_ray_r
                )
                if c2 == wp.int32(1):
                    return
                t_ub = wp.min(t_ub, t2)
                if c2 == wp.int32(-1):
                    in_votes += wp.int32(1)

        idx = wp.atomic_add(cand_count, 0, wp.int32(1))
        if idx < cand_cap:
            cand_w[idx] = w
            cand_pid_flags[idx] = (is_a_to_b << wp.int32(30)) | (in_votes << wp.int32(28)) | pid
            cand_pf[idx] = pf
            cand_t_ub[idx] = t_ub
            cand_face[idx] = face_out
        else:
            wp.atomic_add(cand_overflow, 0, wp.int32(1))

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_screen_sdf_margin_kernel(
        pts_src_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        tri_n_dst: wp.array(dtype=wp.vec3f),
        tri_adj_dst: wp.array(dtype=wp.vec3i),
        sdf_dst: wp.array(dtype=wp.float32),
        sdf_res: wp.int32,
        sdf_dx: wp.vec3f,
        sdf_inv_dx: wp.vec3f,
        sdf_safety_pad: wp.float32,
        dst_lo_rel_f: wp.vec3f,
        dst_hi_rel_f: wp.vec3f,
        aabb_eps_u_f: wp.float32,
        detect_pad_u_f: wp.float32,
        ray_dir0_f: wp.vec3f,
        ray_dir1_f: wp.vec3f,
        ray_dir2_f: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_ray_r: wp.float32,
        max_query_u: wp.float32,
        xforms_f: wp.array(dtype=wp.vec3f),
        world_overlap: wp.array(dtype=wp.int32),
        is_a_to_b: wp.int32,
        dst_watertight: wp.int32,
        dst_outward_wt: wp.int32,
        cand_cap: wp.int32,
        cand_count: wp.array(dtype=wp.int32),
        cand_overflow: wp.array(dtype=wp.int32),
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
        cand_t_ub: wp.array(dtype=wp.float32),
        cand_face: wp.array(dtype=wp.int32),
    ) -> None:
        """Pass 1A positive-margin fallback for non-SDF / CPU / open parts."""
        w, pid = wp.tid()
        if world_overlap[w] == wp.int32(0):
            return

        xf = w * wp.int32(8) + (wp.int32(0) if is_a_to_b != wp.int32(0) else wp.int32(4))
        ps_f = pts_src_f32[pid]
        t_f = xforms_f[xf + 3]
        pf = wp.vec3f(
            wp.dot(xforms_f[xf + 0], ps_f) + t_f[0],
            wp.dot(xforms_f[xf + 1], ps_f) + t_f[1],
            wp.dot(xforms_f[xf + 2], ps_f) + t_f[2],
        )

        if (
            pf[0] < dst_lo_rel_f[0] - detect_pad_u_f
            or pf[0] > dst_hi_rel_f[0] + detect_pad_u_f
            or pf[1] < dst_lo_rel_f[1] - detect_pad_u_f
            or pf[1] > dst_hi_rel_f[1] + detect_pad_u_f
            or pf[2] < dst_lo_rel_f[2] - detect_pad_u_f
            or pf[2] > dst_hi_rel_f[2] + detect_pad_u_f
        ):
            return

        in_tight = (
            pf[0] > dst_lo_rel_f[0] + aabb_eps_u_f
            and pf[0] < dst_hi_rel_f[0] - aabb_eps_u_f
            and pf[1] > dst_lo_rel_f[1] + aabb_eps_u_f
            and pf[1] < dst_hi_rel_f[1] - aabb_eps_u_f
            and pf[2] > dst_lo_rel_f[2] + aabb_eps_u_f
            and pf[2] < dst_hi_rel_f[2] - aabb_eps_u_f
        )

        in_votes = wp.int32(0)
        known_outside = wp.int32(0)
        decided = wp.int32(0)
        face_out = wp.int32(-1)
        t_ub = wp.max(max_query_u, detect_pad_u_f)
        r_shell = max_ray_r

        if sdf_res > wp.int32(0):
            rm1 = sdf_res - wp.int32(1)
            ix = wp.clamp(wp.int32(wp.floor((pf[0] - dst_lo_rel_f[0]) * sdf_inv_dx[0] + wp.float32(0.5))), wp.int32(0), rm1)
            iy = wp.clamp(wp.int32(wp.floor((pf[1] - dst_lo_rel_f[1]) * sdf_inv_dx[1] + wp.float32(0.5))), wp.int32(0), rm1)
            iz = wp.clamp(wp.int32(wp.floor((pf[2] - dst_lo_rel_f[2]) * sdf_inv_dx[2] + wp.float32(0.5))), wp.int32(0), rm1)
            s = sdf_dst[(iz * sdf_res + iy) * sdf_res + ix]
            c_ijk = wp.vec3f(
                dst_lo_rel_f[0] + wp.float32(ix) * sdf_dx[0],
                dst_lo_rel_f[1] + wp.float32(iy) * sdf_dx[1],
                dst_lo_rel_f[2] + wp.float32(iz) * sdf_dx[2],
            )
            d_off = wp.length(pf - c_ijk) + aabb_eps_u_f
            if s > d_off + detect_pad_u_f:
                return
            if s < -(max_query_u + d_off):
                return
            if s < -d_off and in_tight:
                in_votes = wp.int32(2)
                decided = wp.int32(1)
                t_ub = wp.min(max_query_u, -s + d_off + sdf_safety_pad)
            elif s > d_off:
                known_outside = wp.int32(1)
                decided = wp.int32(1)
            else:
                r_shell = wp.min(max_ray_r, wp.abs(s) + d_off + sdf_safety_pad + wp.float32(1.0e-3))

        if decided == wp.int32(0):
            if not in_tight:
                known_outside = wp.int32(1)
            else:
                if dst_outward_wt != wp.int32(0) and sdf_res > wp.int32(0):
                    pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, r_shell)
                    if pq.result:
                        tb = tris_dst[pq.face]
                        qp = (
                            points_dst_f32[tb[0]] * pq.u
                            + points_dst_f32[tb[1]] * pq.v
                            + points_dst_f32[tb[2]] * (wp.float32(1.0) - pq.u - pq.v)
                        )
                        d_f = wp.length(pf - qp)
                        face_out = pq.face
                        t_ub = wp.min(t_ub, d_f)
                        sc = _closest_pt_sign_cert_f32(
                            pf, qp, d_f, pq.face, pq.u, pq.v,
                            points_dst_f32, tris_dst, tri_n_dst, tri_adj_dst, aabb_eps_u_f,
                        )
                        if sc == wp.int32(1):
                            if d_f > detect_pad_u_f:
                                return
                            in_votes = wp.int32(3)
                            decided = wp.int32(1)
                        elif sc == wp.int32(-1):
                            if d_f >= max_query_u + aabb_eps_u_f + wp.float32(1.0e-3):
                                return
                            in_votes = wp.int32(2)
                            decided = wp.int32(1)
                if decided == wp.int32(0) and dst_watertight != wp.int32(0):
                    c0, t0 = _ray_check_watertight_nt_f32(
                        mesh_dst_id, tri_n_dst, pf, ray_dir0_f, ray_near_eps_f, max_ray_r
                    )
                    if c0 == wp.int32(1):
                        known_outside = wp.int32(1)
                    else:
                        t_ub = wp.min(t_ub, t0)
                        if c0 == wp.int32(-1):
                            in_votes += wp.int32(1)
                        c1, t1 = _ray_check_watertight_nt_f32(
                            mesh_dst_id, tri_n_dst, pf, ray_dir1_f, ray_near_eps_f, max_ray_r
                        )
                        if c1 == wp.int32(1):
                            known_outside = wp.int32(1)
                        else:
                            t_ub = wp.min(t_ub, t1)
                            if c1 == wp.int32(-1):
                                in_votes += wp.int32(1)
                            if in_votes < wp.int32(2):
                                c2, t2 = _ray_check_watertight_nt_f32(
                                    mesh_dst_id, tri_n_dst, pf, ray_dir2_f, ray_near_eps_f, max_ray_r
                                )
                                if c2 == wp.int32(1):
                                    known_outside = wp.int32(1)
                                else:
                                    t_ub = wp.min(t_ub, t2)
                                    if c2 == wp.int32(-1):
                                        in_votes += wp.int32(1)

        if known_outside != wp.int32(0):
            pq_out = wp.mesh_query_point_no_sign(mesh_dst_id, pf, detect_pad_u_f)
            if not pq_out.result:
                return
            in_votes = wp.int32(3)
            face_out = pq_out.face
            t_ub = detect_pad_u_f

        idx = wp.atomic_add(cand_count, 0, wp.int32(1))
        if idx < cand_cap:
            cand_w[idx] = w
            cand_pid_flags[idx] = (is_a_to_b << wp.int32(30)) | (in_votes << wp.int32(28)) | pid
            cand_pf[idx] = pf
            cand_t_ub[idx] = t_ub
            cand_face[idx] = face_out
        else:
            wp.atomic_add(cand_overflow, 0, wp.int32(1))

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_witness_fast_dir_kernel(
        cand_count: wp.array(dtype=wp.int32),
        cand_cap: wp.int32,
        grid_stride: wp.int32,
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
        cand_t_ub: wp.array(dtype=wp.float32),
        cand_face: wp.array(dtype=wp.int32),
        pts_src_f64: wp.array(dtype=wp.vec3d),
        mesh_dst_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        verts_dst_f64: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        sdf_face_dst: wp.array(dtype=wp.int32),
        sdf_res: wp.int32,
        sdf_inv_dx: wp.vec3f,
        dst_lo_rel_f: wp.vec3f,
        scale_dst_to_m: wp.float64,
        inv_alpha_d2s: wp.float64,
        aabb_eps_dst_u: wp.float32,
        max_query_dst_u: wp.float32,
        x_s2d_off: wp.int32,
        x_d2s_off: wp.int32,
        dst_is_ref: wp.int32,
        dir_bit_i64: wp.int64,
        xforms_d: wp.array(dtype=wp.vec3d),
        max_query_m: wp.float64,
        min_depth_m: wp.float64,
        detect_dist_m: wp.float64,
        score_scale: wp.float64,
        slot_center: wp.vec3d,
        slot_axis: wp.int32,
        n_slots: wp.int32,
        slot_packed_i64: wp.array(dtype=wp.int64),
        ambig_cap: wp.int32,
        ambig_count: wp.array(dtype=wp.int32),
        ambig_idx: wp.array(dtype=wp.int32),
    ) -> None:
        """Pass 1B-Fast (single-direction, ZERO raycasts, ZERO winding, d_hint-tightened BVH, low register pressure)."""
        n_cands = wp.min(cand_count[0], cand_cap)
        idx = wp.tid()
        has_margin = detect_dist_m > wp.float64(0.0)
        rm1 = sdf_res - wp.int32(1)

        while idx < n_cands:
            fl = cand_pid_flags[idx]
            in_votes = (fl >> wp.int32(28)) & wp.int32(3)
            if in_votes < wp.int32(2):
                aidx = wp.atomic_add(ambig_count, 0, wp.int32(1))
                if aidx < ambig_cap:
                    ambig_idx[aidx] = idx
                idx += grid_stride
                continue

            is_inside = wp.int32(1) if in_votes == wp.int32(2) else wp.int32(0)
            w = cand_w[idx]
            pid = fl & wp.int32(0x0FFFFFFF)
            face_id = cand_face[idx]

            ok = True
            if face_id < wp.int32(0):
                pf = cand_pf[idx]
                q_rad = wp.min(
                    max_query_dst_u, cand_t_ub[idx] * wp.float32(1.01) + aabb_eps_dst_u + wp.float32(1.0e-4)
                )
                if sdf_res > wp.int32(0):
                    ix = wp.clamp(wp.int32(wp.floor((pf[0] - dst_lo_rel_f[0]) * sdf_inv_dx[0] + wp.float32(0.5))), wp.int32(0), rm1)
                    iy = wp.clamp(wp.int32(wp.floor((pf[1] - dst_lo_rel_f[1]) * sdf_inv_dx[1] + wp.float32(0.5))), wp.int32(0), rm1)
                    iz = wp.clamp(wp.int32(wp.floor((pf[2] - dst_lo_rel_f[2]) * sdf_inv_dx[2] + wp.float32(0.5))), wp.int32(0), rm1)
                    fh = sdf_face_dst[(iz * sdf_res + iy) * sdf_res + ix]
                    if fh >= wp.int32(0):
                        tfh = tris_dst[fh]
                        qh = _closest_pt_tri_f32(
                            pf, points_dst_f32[tfh[0]], points_dst_f32[tfh[1]], points_dst_f32[tfh[2]]
                        )
                        q_rad = wp.min(q_rad, wp.length(pf - qh) * wp.float32(1.002) + wp.float32(1.0e-4))
                pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, q_rad)
                if (not pq.result) and q_rad < max_query_dst_u:
                    pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, max_query_dst_u)
                if not pq.result:
                    ok = False
                else:
                    face_id = pq.face

            if ok:
                xb = w * wp.int32(16)
                p_src = pts_src_f64[pid]
                p_dst = _xform_d(
                    xforms_d[xb + x_s2d_off],
                    xforms_d[xb + x_s2d_off + 1],
                    xforms_d[xb + x_s2d_off + 2],
                    xforms_d[xb + x_s2d_off + 3],
                    p_src,
                )
                tb = tris_dst[face_id]
                v0, v1, v2 = verts_dst_f64[tb[0]], verts_dst_f64[tb[1]], verts_dst_f64[tb[2]]
                q_dst = _closest_pt_tri_f64(p_dst, v0, v1, v2)
                diff = q_dst - p_dst
                d_u = wp.sqrt(wp.max(wp.float64(0.0), wp.dot(diff, diff)))
                d_m = d_u * scale_dst_to_m

                valid = False
                signed_dist_m = d_m
                if is_inside != wp.int32(0):
                    signed_dist_m = -d_m
                    if d_m < max_query_m and (has_margin or d_m > min_depth_m):
                        valid = True
                else:
                    if d_m < detect_dist_m:
                        valid = True

                if valid:
                    if d_m > wp.float64(1.0e-10):
                        n_dst = (-diff / d_u) if is_inside != wp.int32(0) else (diff / d_u)
                    else:
                        fn = wp.cross(v1 - v0, v2 - v0)
                        n_dst = -fn / wp.sqrt(wp.max(wp.float64(1.0e-30), wp.dot(fn, fn)))

                    if dst_is_ref != wp.int32(0):
                        p_ref = p_dst
                        n_ref = n_dst
                    else:
                        p_ref = p_src
                        n_ref = _rot_d(
                            xforms_d[xb + x_d2s_off],
                            xforms_d[xb + x_d2s_off + 1],
                            xforms_d[xb + x_d2s_off + 2],
                            n_dst,
                        ) * inv_alpha_d2s

                    slot = w * n_slots + _slot_idx_general(p_ref, n_ref, slot_center, slot_axis, n_slots)
                    score_m = detect_dist_m - signed_dist_m
                    score_q = wp.clamp(
                        wp.int64(score_m * score_scale) + wp.int64(1),
                        wp.int64(1),
                        wp.int64(0x7FFFFFFE),
                    )
                    packed = (
                        (score_q << wp.int64(32))
                        | (wp.int64(is_inside) << wp.int64(31))
                        | dir_bit_i64
                        | wp.int64(pid + 1)
                    )
                    if packed > slot_packed_i64[slot]:
                        wp.atomic_max(slot_packed_i64, slot, packed)

            idx += grid_stride

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_witness_ambig_dir_kernel(
        ambig_count: wp.array(dtype=wp.int32),
        ambig_cap: wp.int32,
        grid_stride: wp.int32,
        ambig_idx: wp.array(dtype=wp.int32),
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
        cand_t_ub: wp.array(dtype=wp.float32),
        cand_face: wp.array(dtype=wp.int32),
        pts_src_f64: wp.array(dtype=wp.vec3d),
        mesh_dst_id: wp.uint64,
        tri_n_dst: wp.array(dtype=wp.vec3f),
        verts_dst_f64: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        wt_dst: wp.int32,
        scale_dst_to_m: wp.float64,
        inv_alpha_d2s: wp.float64,
        aabb_eps_dst_u: wp.float32,
        ray_near_dst_u: wp.float32,
        max_ray_dst_u: wp.float32,
        max_query_dst_u: wp.float32,
        ray_dir0_f: wp.vec3f,
        ray_dir1_f: wp.vec3f,
        ray_dir2_f: wp.vec3f,
        x_s2d_off: wp.int32,
        x_d2s_off: wp.int32,
        dst_is_ref: wp.int32,
        dir_bit_i64: wp.int64,
        xforms_d: wp.array(dtype=wp.vec3d),
        max_query_m: wp.float64,
        min_depth_m: wp.float64,
        detect_dist_m: wp.float64,
        score_scale: wp.float64,
        slot_center: wp.vec3d,
        slot_axis: wp.int32,
        n_slots: wp.int32,
        slot_packed_i64: wp.array(dtype=wp.int64),
        winding_fallback_count: wp.array(dtype=wp.int32),
    ) -> None:
        """Pass 1B-Ambig: exits in 2 us when ambig_count==0; runs antipodal rays + winding ONLY on rare <0.1% ambig verts."""
        n_amb = wp.min(ambig_count[0], ambig_cap)
        k = wp.tid()
        if k >= n_amb:
            return
        has_margin = detect_dist_m > wp.float64(0.0)

        while k < n_amb:
            idx = ambig_idx[k]
            w = cand_w[idx]
            fl = cand_pid_flags[idx]
            in_votes = (fl >> wp.int32(28)) & wp.int32(3)
            pid = fl & wp.int32(0x0FFFFFFF)
            pf = cand_pf[idx]
            t_ub = cand_t_ub[idx]
            face_id = cand_face[idx]

            ok = True
            is_inside = wp.int32(1)
            decided = False

            if wt_dst != wp.int32(0):
                ca, ta = _ray_check_watertight_nt_f32(
                    mesh_dst_id, tri_n_dst, pf, -ray_dir0_f, ray_near_dst_u, max_ray_dst_u
                )
                t_ub = wp.min(t_ub, ta)
                if ca == wp.int32(1):
                    is_inside = wp.int32(0)
                    decided = True
                elif ca == wp.int32(-1):
                    in_votes += wp.int32(1)
                if (not decided) and in_votes < wp.int32(2):
                    ca, ta = _ray_check_watertight_nt_f32(
                        mesh_dst_id, tri_n_dst, pf, -ray_dir1_f, ray_near_dst_u, max_ray_dst_u
                    )
                    t_ub = wp.min(t_ub, ta)
                    if ca == wp.int32(1):
                        is_inside = wp.int32(0)
                        decided = True
                    elif ca == wp.int32(-1):
                        in_votes += wp.int32(1)
                if (not decided) and in_votes < wp.int32(2):
                    ca, ta = _ray_check_watertight_nt_f32(
                        mesh_dst_id, tri_n_dst, pf, -ray_dir2_f, ray_near_dst_u, max_ray_dst_u
                    )
                    t_ub = wp.min(t_ub, ta)
                    if ca == wp.int32(1):
                        is_inside = wp.int32(0)
                        decided = True
                    elif ca == wp.int32(-1):
                        in_votes += wp.int32(1)
                if (not decided) and in_votes >= wp.int32(2):
                    is_inside = wp.int32(1)
                    decided = True

            if decided and is_inside == wp.int32(0) and (not has_margin):
                ok = False

            if ok:
                if face_id < wp.int32(0):
                    q_rad = wp.min(
                        max_query_dst_u, t_ub * wp.float32(1.01) + aabb_eps_dst_u + wp.float32(1.0e-4)
                    )
                    pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, q_rad)
                    if (not pq.result) and q_rad < max_query_dst_u:
                        pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, max_query_dst_u)
                    if not pq.result:
                        ok = False
                    else:
                        face_id = pq.face
                if ok and (not decided):
                    wp.atomic_add(winding_fallback_count, 0, wp.int32(1))
                    wq = wp.mesh_query_point_sign_winding_number(
                        mesh_dst_id, pf, max_query_dst_u, wp.float32(2.0), wp.float32(0.5)
                    )
                    if wq.result and (wq.sign < wp.float32(0.0)):
                        is_inside = wp.int32(1)
                    else:
                        is_inside = wp.int32(0)
                        if not has_margin:
                            ok = False

            if ok:
                xb = w * wp.int32(16)
                p_src = pts_src_f64[pid]
                p_dst = _xform_d(
                    xforms_d[xb + x_s2d_off],
                    xforms_d[xb + x_s2d_off + 1],
                    xforms_d[xb + x_s2d_off + 2],
                    xforms_d[xb + x_s2d_off + 3],
                    p_src,
                )
                tb = tris_dst[face_id]
                v0, v1, v2 = verts_dst_f64[tb[0]], verts_dst_f64[tb[1]], verts_dst_f64[tb[2]]
                q_dst = _closest_pt_tri_f64(p_dst, v0, v1, v2)
                diff = q_dst - p_dst
                d_u = wp.sqrt(wp.max(wp.float64(0.0), wp.dot(diff, diff)))
                d_m = d_u * scale_dst_to_m

                valid = False
                signed_dist_m = d_m
                if is_inside != wp.int32(0):
                    signed_dist_m = -d_m
                    if d_m < max_query_m and (has_margin or d_m > min_depth_m):
                        valid = True
                else:
                    if d_m < detect_dist_m:
                        valid = True

                if valid:
                    if d_m > wp.float64(1.0e-10):
                        n_dst = (-diff / d_u) if is_inside != wp.int32(0) else (diff / d_u)
                    else:
                        fn = wp.cross(v1 - v0, v2 - v0)
                        n_dst = -fn / wp.sqrt(wp.max(wp.float64(1.0e-30), wp.dot(fn, fn)))

                    if dst_is_ref != wp.int32(0):
                        p_ref = p_dst
                        n_ref = n_dst
                    else:
                        p_ref = p_src
                        n_ref = _rot_d(
                            xforms_d[xb + x_d2s_off],
                            xforms_d[xb + x_d2s_off + 1],
                            xforms_d[xb + x_d2s_off + 2],
                            n_dst,
                        ) * inv_alpha_d2s

                    slot = w * n_slots + _slot_idx_general(p_ref, n_ref, slot_center, slot_axis, n_slots)
                    score_m = detect_dist_m - signed_dist_m
                    score_q = wp.clamp(
                        wp.int64(score_m * score_scale) + wp.int64(1),
                        wp.int64(1),
                        wp.int64(0x7FFFFFFE),
                    )
                    packed = (
                        (score_q << wp.int64(32))
                        | (wp.int64(is_inside) << wp.int64(31))
                        | dir_bit_i64
                        | wp.int64(pid + 1)
                    )
                    if packed > slot_packed_i64[slot]:
                        wp.atomic_max(slot_packed_i64, slot, packed)

            k += grid_stride

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_witness_kernel(
        cand_count: wp.array(dtype=wp.int32),
        cand_cap: wp.int32,
        grid_stride: wp.int32,
        cand_w: wp.array(dtype=wp.int32),
        cand_pid_flags: wp.array(dtype=wp.int32),
        cand_pf: wp.array(dtype=wp.vec3f),
        cand_t_ub: wp.array(dtype=wp.float32),
        cand_face: wp.array(dtype=wp.int32),
        pts_a_f64: wp.array(dtype=wp.vec3d),
        mesh_a_id: wp.uint64,
        tri_n_a: wp.array(dtype=wp.vec3f),
        verts_a_f64: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        wt_a: wp.int32,
        scale_a_to_m: wp.float64,
        aabb_eps_a_u: wp.float32,
        ray_near_a_u: wp.float32,
        max_ray_a_u: wp.float32,
        max_query_a_u: wp.float32,
        pts_b_f64: wp.array(dtype=wp.vec3d),
        mesh_b_id: wp.uint64,
        tri_n_b: wp.array(dtype=wp.vec3f),
        verts_b_f64: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        wt_b: wp.int32,
        scale_b_to_m: wp.float64,
        aabb_eps_b_u: wp.float32,
        ray_near_b_u: wp.float32,
        max_ray_b_u: wp.float32,
        max_query_b_u: wp.float32,
        ray_dir0_f: wp.vec3f,
        ray_dir1_f: wp.vec3f,
        ray_dir2_f: wp.vec3f,
        xforms_d: wp.array(dtype=wp.vec3d),
        max_query_m: wp.float64,
        min_depth_m: wp.float64,
        detect_dist_m: wp.float64,
        score_scale: wp.float64,
        ref_is_b: wp.int32,
        slot_center: wp.vec3d,
        slot_axis: wp.int32,
        n_slots: wp.int32,
        slot_packed_i64: wp.array(dtype=wp.int64),
        winding_fallback_count: wp.array(dtype=wp.int32),
    ) -> None:
        """Pass 1B (compacted exact FP64): face-hint BVH bypass -> precomputed-normal antipodal -> slot atomic_max."""
        n_cands = wp.min(cand_count[0], cand_cap)
        idx = wp.tid()
        has_margin = detect_dist_m > wp.float64(0.0)
        inv_alpha_ba = scale_a_to_m / scale_b_to_m
        inv_alpha_ab = scale_b_to_m / scale_a_to_m

        while idx < n_cands:
            w = cand_w[idx]
            fl = cand_pid_flags[idx]
            is_a_to_b = (fl >> wp.int32(30)) & wp.int32(1)
            in_votes = (fl >> wp.int32(28)) & wp.int32(3)
            pid = fl & wp.int32(0x0FFFFFFF)
            pf = cand_pf[idx]
            t_ub = cand_t_ub[idx]
            face_hint = cand_face[idx]
            xb = w * wp.int32(16)

            if is_a_to_b != wp.int32(0):
                # Vertex of A tested against mesh B
                ok = True
                is_inside = wp.int32(1)
                decided = False

                if in_votes == wp.int32(3):
                    is_inside = wp.int32(0)
                    decided = True
                elif in_votes == wp.int32(2):
                    is_inside = wp.int32(1)
                    decided = True
                elif wt_b != wp.int32(0):
                    ca, ta = _ray_check_watertight_nt_f32(
                        mesh_b_id, tri_n_b, pf, -ray_dir0_f, ray_near_b_u, max_ray_b_u
                    )
                    t_ub = wp.min(t_ub, ta)
                    if ca == wp.int32(1):
                        is_inside = wp.int32(0)
                        decided = True
                    elif ca == wp.int32(-1):
                        in_votes += wp.int32(1)
                    if (not decided) and in_votes < wp.int32(2):
                        ca, ta = _ray_check_watertight_nt_f32(
                            mesh_b_id, tri_n_b, pf, -ray_dir1_f, ray_near_b_u, max_ray_b_u
                        )
                        t_ub = wp.min(t_ub, ta)
                        if ca == wp.int32(1):
                            is_inside = wp.int32(0)
                            decided = True
                        elif ca == wp.int32(-1):
                            in_votes += wp.int32(1)
                    if (not decided) and in_votes < wp.int32(2):
                        ca, ta = _ray_check_watertight_nt_f32(
                            mesh_b_id, tri_n_b, pf, -ray_dir2_f, ray_near_b_u, max_ray_b_u
                        )
                        t_ub = wp.min(t_ub, ta)
                        if ca == wp.int32(1):
                            is_inside = wp.int32(0)
                            decided = True
                        elif ca == wp.int32(-1):
                            in_votes += wp.int32(1)
                    if (not decided) and in_votes >= wp.int32(2):
                        is_inside = wp.int32(1)
                        decided = True

                if decided and is_inside == wp.int32(0) and (not has_margin):
                    ok = False

                face_id = face_hint
                if ok:
                    if face_id < wp.int32(0):
                        q_rad = wp.min(max_query_b_u, t_ub * wp.float32(1.01) + aabb_eps_b_u + wp.float32(1.0e-4))
                        pq = wp.mesh_query_point_no_sign(mesh_b_id, pf, q_rad)
                        if (not pq.result) and q_rad < max_query_b_u:
                            pq = wp.mesh_query_point_no_sign(mesh_b_id, pf, max_query_b_u)
                        if not pq.result:
                            ok = False
                        else:
                            face_id = pq.face
                    if ok and (not decided):
                        wp.atomic_add(winding_fallback_count, 0, wp.int32(1))
                        wq = wp.mesh_query_point_sign_winding_number(
                            mesh_b_id, pf, max_query_b_u, wp.float32(2.0), wp.float32(0.5)
                        )
                        if wq.result and (wq.sign < wp.float32(0.0)):
                            is_inside = wp.int32(1)
                        else:
                            is_inside = wp.int32(0)
                            if not has_margin:
                                ok = False

                if ok:
                    p_src = pts_a_f64[pid]
                    p_dst = _xform_d(
                        xforms_d[xb + 0], xforms_d[xb + 1], xforms_d[xb + 2], xforms_d[xb + 3], p_src
                    )
                    tb = tris_b[face_id]
                    v0, v1, v2 = verts_b_f64[tb[0]], verts_b_f64[tb[1]], verts_b_f64[tb[2]]
                    q_dst = _closest_pt_tri_f64(p_dst, v0, v1, v2)
                    diff = q_dst - p_dst
                    d_u = wp.sqrt(wp.max(wp.float64(0.0), wp.dot(diff, diff)))
                    d_m = d_u * scale_b_to_m

                    valid = False
                    signed_dist_m = d_m
                    if is_inside != wp.int32(0):
                        signed_dist_m = -d_m
                        if d_m < max_query_m and (has_margin or d_m > min_depth_m):
                            valid = True
                    else:
                        if d_m < detect_dist_m:
                            valid = True

                    if valid:
                        if d_m > wp.float64(1.0e-10):
                            n_b = (-diff / d_u) if is_inside != wp.int32(0) else (diff / d_u)
                        else:
                            fn = wp.cross(v1 - v0, v2 - v0)
                            n_b = -fn / wp.sqrt(wp.max(wp.float64(1.0e-30), wp.dot(fn, fn)))

                        if ref_is_b != wp.int32(0):
                            p_ref = p_dst
                            n_ref = n_b
                        else:
                            p_ref = p_src
                            n_ref = _rot_d(xforms_d[xb + 4], xforms_d[xb + 5], xforms_d[xb + 6], n_b) * inv_alpha_ba

                        slot = w * n_slots + _slot_idx_general(p_ref, n_ref, slot_center, slot_axis, n_slots)
                        score_m = detect_dist_m - signed_dist_m
                        score_q = wp.clamp(
                            wp.int64(score_m * score_scale) + wp.int64(1),
                            wp.int64(1),
                            wp.int64(0x7FFFFFFE),
                        )
                        packed = (
                            (score_q << wp.int64(32))
                            | (wp.int64(is_inside) << wp.int64(31))
                            | wp.int64(pid + 1)
                        )
                        if packed > slot_packed_i64[slot]:
                            wp.atomic_max(slot_packed_i64, slot, packed)
            else:
                # Vertex of B tested against mesh A
                ok2 = True
                is_inside2 = wp.int32(1)
                decided2 = False

                if in_votes == wp.int32(3):
                    is_inside2 = wp.int32(0)
                    decided2 = True
                elif in_votes == wp.int32(2):
                    is_inside2 = wp.int32(1)
                    decided2 = True
                elif wt_a != wp.int32(0):
                    cb, tb_t = _ray_check_watertight_nt_f32(
                        mesh_a_id, tri_n_a, pf, -ray_dir0_f, ray_near_a_u, max_ray_a_u
                    )
                    t_ub = wp.min(t_ub, tb_t)
                    if cb == wp.int32(1):
                        is_inside2 = wp.int32(0)
                        decided2 = True
                    elif cb == wp.int32(-1):
                        in_votes += wp.int32(1)
                    if (not decided2) and in_votes < wp.int32(2):
                        cb, tb_t = _ray_check_watertight_nt_f32(
                            mesh_a_id, tri_n_a, pf, -ray_dir1_f, ray_near_a_u, max_ray_a_u
                        )
                        t_ub = wp.min(t_ub, tb_t)
                        if cb == wp.int32(1):
                            is_inside2 = wp.int32(0)
                            decided2 = True
                        elif cb == wp.int32(-1):
                            in_votes += wp.int32(1)
                    if (not decided2) and in_votes < wp.int32(2):
                        cb, tb_t = _ray_check_watertight_nt_f32(
                            mesh_a_id, tri_n_a, pf, -ray_dir2_f, ray_near_a_u, max_ray_a_u
                        )
                        t_ub = wp.min(t_ub, tb_t)
                        if cb == wp.int32(1):
                            is_inside2 = wp.int32(0)
                            decided2 = True
                        elif cb == wp.int32(-1):
                            in_votes += wp.int32(1)
                    if (not decided2) and in_votes >= wp.int32(2):
                        is_inside2 = wp.int32(1)
                        decided2 = True

                if decided2 and is_inside2 == wp.int32(0) and (not has_margin):
                    ok2 = False

                face_id2 = face_hint
                if ok2:
                    if face_id2 < wp.int32(0):
                        q_rad2 = wp.min(max_query_a_u, t_ub * wp.float32(1.01) + aabb_eps_a_u + wp.float32(1.0e-4))
                        pq2 = wp.mesh_query_point_no_sign(mesh_a_id, pf, q_rad2)
                        if (not pq2.result) and q_rad2 < max_query_a_u:
                            pq2 = wp.mesh_query_point_no_sign(mesh_a_id, pf, max_query_a_u)
                        if not pq2.result:
                            ok2 = False
                        else:
                            face_id2 = pq2.face
                    if ok2 and (not decided2):
                        wp.atomic_add(winding_fallback_count, 0, wp.int32(1))
                        wq2 = wp.mesh_query_point_sign_winding_number(
                            mesh_a_id, pf, max_query_a_u, wp.float32(2.0), wp.float32(0.5)
                        )
                        if wq2.result and (wq2.sign < wp.float32(0.0)):
                            is_inside2 = wp.int32(1)
                        else:
                            is_inside2 = wp.int32(0)
                            if not has_margin:
                                ok2 = False

                if ok2:
                    p_src2 = pts_b_f64[pid]
                    p_dst2 = _xform_d(
                        xforms_d[xb + 4], xforms_d[xb + 5], xforms_d[xb + 6], xforms_d[xb + 7], p_src2
                    )
                    tb2 = tris_a[face_id2]
                    u0, u1, u2 = verts_a_f64[tb2[0]], verts_a_f64[tb2[1]], verts_a_f64[tb2[2]]
                    q_dst2 = _closest_pt_tri_f64(p_dst2, u0, u1, u2)
                    diff2 = q_dst2 - p_dst2
                    d_u2 = wp.sqrt(wp.max(wp.float64(0.0), wp.dot(diff2, diff2)))
                    d_m2 = d_u2 * scale_a_to_m

                    valid2 = False
                    signed_dist_m2 = d_m2
                    if is_inside2 != wp.int32(0):
                        signed_dist_m2 = -d_m2
                        if d_m2 < max_query_m and (has_margin or d_m2 > min_depth_m):
                            valid2 = True
                    else:
                        if d_m2 < detect_dist_m:
                            valid2 = True

                    if valid2:
                        if d_m2 > wp.float64(1.0e-10):
                            n_a = (diff2 / d_u2) if is_inside2 != wp.int32(0) else (-diff2 / d_u2)
                        else:
                            fn2 = wp.cross(u1 - u0, u2 - u0)
                            n_a = fn2 / wp.sqrt(wp.max(wp.float64(1.0e-30), wp.dot(fn2, fn2)))

                        if ref_is_b != wp.int32(0):
                            p_ref2 = p_src2
                            n_ref2 = _rot_d(xforms_d[xb + 0], xforms_d[xb + 1], xforms_d[xb + 2], n_a) * inv_alpha_ab
                        else:
                            p_ref2 = p_dst2
                            n_ref2 = n_a

                        slot2 = w * n_slots + _slot_idx_general(
                            p_ref2, n_ref2, slot_center, slot_axis, n_slots
                        )
                        score_m2 = detect_dist_m - signed_dist_m2
                        score_q2 = wp.clamp(
                            wp.int64(score_m2 * score_scale) + wp.int64(1),
                            wp.int64(1),
                            wp.int64(0x7FFFFFFE),
                        )
                        packed2 = (
                            (score_q2 << wp.int64(32))
                            | (wp.int64(is_inside2) << wp.int64(31))
                            | (wp.int64(1) << wp.int64(30))
                            | wp.int64(pid + 1)
                        )
                        if packed2 > slot_packed_i64[slot2]:
                            wp.atomic_max(slot_packed_i64, slot2, packed2)

            idx += grid_stride

    @wp.kernel
    @_in_legacy_warp_module
    def _batched_emit_slots_kernel(
        slot_packed_i64: wp.array(dtype=wp.int64),
        n_slots: wp.int32,
        pts_a_f64: wp.array(dtype=wp.vec3d),
        mesh_a_id: wp.uint64,
        verts_a_f64: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        origin_a_f64: wp.vec3d,
        scale_a_to_m: wp.float64,
        max_query_a_u: wp.float32,
        pts_b_f64: wp.array(dtype=wp.vec3d),
        mesh_b_id: wp.uint64,
        verts_b_f64: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        origin_b_f64: wp.vec3d,
        scale_b_to_m: wp.float64,
        max_query_b_u: wp.float32,
        xforms_d: wp.array(dtype=wp.vec3d),
        # MuJoCo Warp contact material & destination buffers
        geoms_in: wp.vec2i,
        naconmax_in: wp.int32,
        margin_in: wp.float32,
        gap_in: wp.float32,
        condim_in: wp.int32,
        friction_in: _vec5,
        solref_in: wp.vec2f,
        solreffriction_in: wp.vec2f,
        solimp_in: _vec5,
        adhesion_in: wp.float32,
        contact_dist_out: wp.array(dtype=wp.float32),
        contact_pos_out: wp.array(dtype=wp.vec3f),
        contact_frame_out: wp.array(dtype=wp.mat33f),
        contact_includemargin_out: wp.array(dtype=wp.float32),
        contact_friction_out: wp.array(dtype=_vec5),
        contact_solref_out: wp.array(dtype=wp.vec2f),
        contact_solreffriction_out: wp.array(dtype=wp.vec2f),
        contact_solimp_out: wp.array(dtype=_vec5),
        contact_dim_out: wp.array(dtype=wp.int32),
        contact_geom_out: wp.array(dtype=wp.vec2i),
        contact_efc_address_out: wp.array2d(dtype=wp.int32),
        contact_worldid_out: wp.array(dtype=wp.int32),
        contact_type_out: wp.array(dtype=wp.int32),
        contact_geomcollisionid_out: wp.array(dtype=wp.int32),
        contact_adhesion_out: wp.array(dtype=wp.float32),
        nacon_out: wp.array(dtype=wp.int32),
    ) -> None:
        """Pass 2 (nworld * n_slots threads): emit winning exact CAD contacts straight into d.contact."""
        gid = wp.tid()
        w = gid // n_slots
        slot_local = gid - w * n_slots
        packed = slot_packed_i64[gid]
        if packed <= wp.int64(0):
            return

        is_inside = wp.int32((packed >> wp.int64(31)) & wp.int64(1))
        is_b_to_a = wp.int32((packed >> wp.int64(30)) & wp.int64(1))
        pid = wp.int32(packed & wp.int64(0x3FFFFFFF)) - wp.int32(1)
        xb = w * wp.int32(16)

        d_m = wp.float64(0.0)
        pos_w_m = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        norm_w = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))

        if is_b_to_a == wp.int32(0):
            p_src = pts_a_f64[pid]
            p_dst = _xform_d(
                xforms_d[xb + 0], xforms_d[xb + 1], xforms_d[xb + 2], xforms_d[xb + 3], p_src
            )
            rel = p_dst - origin_b_f64
            pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
            pq = wp.mesh_query_point_no_sign(mesh_b_id, pf, max_query_b_u)
            if not pq.result:
                return
            tb = tris_b[pq.face]
            v0, v1, v2 = verts_b_f64[tb[0]], verts_b_f64[tb[1]], verts_b_f64[tb[2]]
            q_dst = _closest_pt_tri_f64(p_dst, v0, v1, v2)
            diff = q_dst - p_dst
            d_u = wp.sqrt(wp.max(wp.float64(0.0), wp.dot(diff, diff)))
            d_m = d_u * scale_b_to_m
            if d_m > wp.float64(1.0e-10):
                n_b = (-diff / d_u) if is_inside != wp.int32(0) else (diff / d_u)
            else:
                fn = wp.cross(v1 - v0, v2 - v0)
                n_b = -fn / wp.sqrt(wp.max(wp.float64(1.0e-30), wp.dot(fn, fn)))
            mid_dst_m = wp.float64(0.5) * (p_dst + q_dst) * scale_b_to_m
            pos_w_m = _xform_d(
                xforms_d[xb + 12], xforms_d[xb + 13], xforms_d[xb + 14], xforms_d[xb + 15], mid_dst_m
            )
            norm_w = _rot_d(xforms_d[xb + 12], xforms_d[xb + 13], xforms_d[xb + 14], n_b)
        else:
            p_src2 = pts_b_f64[pid]
            p_dst2 = _xform_d(
                xforms_d[xb + 4], xforms_d[xb + 5], xforms_d[xb + 6], xforms_d[xb + 7], p_src2
            )
            rel2 = p_dst2 - origin_a_f64
            pf2 = wp.vec3f(wp.float32(rel2[0]), wp.float32(rel2[1]), wp.float32(rel2[2]))
            pq2 = wp.mesh_query_point_no_sign(mesh_a_id, pf2, max_query_a_u)
            if not pq2.result:
                return
            tb2 = tris_a[pq2.face]
            u0, u1, u2 = verts_a_f64[tb2[0]], verts_a_f64[tb2[1]], verts_a_f64[tb2[2]]
            q_dst2 = _closest_pt_tri_f64(p_dst2, u0, u1, u2)
            diff2 = q_dst2 - p_dst2
            d_u2 = wp.sqrt(wp.max(wp.float64(0.0), wp.dot(diff2, diff2)))
            d_m = d_u2 * scale_a_to_m
            if d_m > wp.float64(1.0e-10):
                n_a = (diff2 / d_u2) if is_inside != wp.int32(0) else (-diff2 / d_u2)
            else:
                fn2 = wp.cross(u1 - u0, u2 - u0)
                n_a = fn2 / wp.sqrt(wp.max(wp.float64(1.0e-30), wp.dot(fn2, fn2)))
            mid_dst_m2 = wp.float64(0.5) * (p_dst2 + q_dst2) * scale_a_to_m
            pos_w_m = _xform_d(
                xforms_d[xb + 8], xforms_d[xb + 9], xforms_d[xb + 10], xforms_d[xb + 11], mid_dst_m2
            )
            norm_w = _rot_d(xforms_d[xb + 8], xforms_d[xb + 9], xforms_d[xb + 10], n_a)

        nlen = wp.sqrt(wp.max(wp.float64(1.0e-30), wp.dot(norm_w, norm_w)))
        nw_f = wp.vec3f(
            wp.float32(norm_w[0] / nlen),
            wp.float32(norm_w[1] / nlen),
            wp.float32(norm_w[2] / nlen),
        )
        pos_m = wp.vec3f(wp.float32(pos_w_m[0]), wp.float32(pos_w_m[1]), wp.float32(pos_w_m[2]))
        dist_m = wp.float32(-d_m) if is_inside != wp.int32(0) else wp.float32(d_m)

        _write_contact_mjw(
            naconmax_in,
            slot_local,
            dist_m,
            pos_m,
            _make_contact_frame(nw_f),
            margin_in,
            gap_in,
            condim_in,
            friction_in,
            solref_in,
            solreffriction_in,
            solimp_in,
            adhesion_in,
            geoms_in,
            w,
            contact_dist_out,
            contact_pos_out,
            contact_frame_out,
            contact_includemargin_out,
            contact_friction_out,
            contact_solref_out,
            contact_solreffriction_out,
            contact_solimp_out,
            contact_dim_out,
            contact_geom_out,
            contact_efc_address_out,
            contact_worldid_out,
            contact_type_out,
            contact_geomcollisionid_out,
            contact_adhesion_out,
            nacon_out,
        )


def _resolve_geom_id(geom_ref: str | int, mj_model: Any | None, mjw_model: Any | None) -> int:
    if isinstance(geom_ref, bool):
        raise ValueError(f"Invalid geom identifier {geom_ref!r}")
    if isinstance(geom_ref, (int, np.integer)):
        gid = int(geom_ref)
        if gid < 0:
            raise ValueError(f"Geom ID must be >= 0, got {gid}")
        ngeom = getattr(mj_model, "ngeom", None)
        if ngeom is None and mjw_model is not None:
            ngeom = getattr(mjw_model, "ngeom", None)
        if ngeom is not None and gid >= int(ngeom):
            raise ValueError(f"Geom ID {gid} out of range for model with ngeom={int(ngeom)}")
        return gid
    if isinstance(geom_ref, str):
        if mj_model is None:
            raise ValueError(
                f"Cannot resolve geom name {geom_ref!r} without mj_model; pass mj_model or integer geom IDs"
            )
        # Support lightweight test/mock models exposing a mapping or .geom(name)
        name_map = getattr(mj_model, "geom_name_to_id", None)
        if isinstance(name_map, Mapping):
            if geom_ref not in name_map:
                raise ValueError(f"Geom name {geom_ref!r} not found in model")
            return int(name_map[geom_ref])
        if mujoco_available():
            mj = _require_mujoco()
            gid = int(mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_GEOM, geom_ref))
            if gid < 0:
                raise ValueError(f"Geom name {geom_ref!r} not found in mj_model")
            return gid
        if hasattr(mj_model, "geom"):
            return int(mj_model.geom(geom_ref).id)
        raise ImportError(
            f"Resolving geom name {geom_ref!r} requires `mujoco>=4.0.0`. "
            'Install with: pip install "runout[mujoco]"'
        )
    raise TypeError(f"Geom identifier must be str or int, got {type(geom_ref).__name__}")


def _resolve_geom_body_id(gid: int, mj_model: Any | None, mjw_model: Any | None) -> int:
    if mj_model is not None and hasattr(mj_model, "geom_bodyid"):
        return int(_to_numpy(mj_model.geom_bodyid)[gid])
    if mjw_model is not None and hasattr(mjw_model, "geom_bodyid"):
        return int(_to_numpy(mjw_model.geom_bodyid)[gid])
    return -1


def _extract_mesh_inverse_for_geom(gid: int, mj_model: Any | None) -> tuple[np.ndarray, np.ndarray]:
    """Return exact FP64 ``(R_mesh^T, -R_mesh^T @ mesh_pos)`` for a mesh/SDF geom, else identity."""
    ident = (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
    if mj_model is None:
        return ident
    if not (
        hasattr(mj_model, "geom_type")
        and hasattr(mj_model, "geom_dataid")
        and hasattr(mj_model, "mesh_pos")
        and hasattr(mj_model, "mesh_quat")
    ):
        return ident
    gtype = int(_to_numpy(mj_model.geom_type)[gid])
    mesh_type = _MJGEOM_MESH_FALLBACK
    sdf_type = _MJGEOM_SDF_FALLBACK
    if mujoco_available():
        try:
            mj = importlib.import_module("mujoco")
            mesh_type = int(mj.mjtGeom.mjGEOM_MESH)
            sdf_type = int(mj.mjtGeom.mjGEOM_SDF)
        except Exception:
            pass
    if gtype not in (mesh_type, sdf_type):
        return ident
    dataid_arr = _to_numpy(mj_model.geom_dataid)
    mid = int(dataid_arr[0, gid] if dataid_arr.ndim == 2 else dataid_arr[gid])
    if mid < 0:
        return ident
    mesh_pos = _to_numpy(mj_model.mesh_pos)[mid]
    mesh_quat = _to_numpy(mj_model.mesh_quat)[mid]
    return _mesh_frame_inverse_f64(mesh_pos, mesh_quat)


# =============================================================================
# Bridge Implementation
# =============================================================================


class RunoutMjWarpBridge:
    """Zero-copy GPU/Warp exact-CAD narrowphase callback bridge for stock ``mujoco_warp``."""

    def __init__(
        self,
        pairs: Sequence[ContactPairSpec | tuple[Any, ...]],
        *,
        nworld: int,
        part_unit: str | float = "mm",
        max_contacts_per_pair: int = DEFAULT_MAX_CONTACTS_PER_PAIR,
        max_query_mm: float = 4.0,
        cand_cap_per_world: int = DEFAULT_CAND_CAP_PER_WORLD,
        use_geom_frame: bool = True,
        prefer_sah_bvh: bool = True,
        mj_model: Any | None = None,
        mjw_model: Any | None = None,
        suppress_native_pairs: bool = True,
        parts: Mapping[str | int, GpuBvhPart] | None = None,
    ) -> None:
        self._init_bridge(
            pairs=pairs,
            nworld=nworld,
            part_unit=part_unit,
            max_contacts_per_pair=max_contacts_per_pair,
            max_query_mm=max_query_mm,
            cand_cap_per_world=cand_cap_per_world,
            use_geom_frame=use_geom_frame,
            prefer_sah_bvh=prefer_sah_bvh,
            mj_model=mj_model,
            mjw_model=mjw_model,
            suppress_native_pairs=suppress_native_pairs,
            parts=parts,
            body_overrides=None,
        )

    def _init_bridge(
        self,
        *,
        pairs: Sequence[ContactPairSpec | tuple[Any, ...]],
        nworld: int,
        part_unit: str | float,
        max_contacts_per_pair: int,
        max_query_mm: float,
        cand_cap_per_world: int,
        use_geom_frame: bool,
        prefer_sah_bvh: bool,
        mj_model: Any | None,
        mjw_model: Any | None,
        suppress_native_pairs: bool,
        parts: Mapping[str | int, GpuBvhPart] | None,
        body_overrides: Mapping[tuple[int, int], tuple[int | None, int | None]] | None,
    ) -> None:
        if wp is None or not warp_available():
            raise RuntimeError("RunoutMjWarpBridge requires NVIDIA Warp (`warp-lang`) to be installed and enabled")
        if not pairs:
            raise ValueError("pairs must be a non-empty sequence of ContactPairSpec or (geom_a, geom_b) tuples")
        if isinstance(nworld, bool) or int(nworld) < 1:
            raise ValueError(f"nworld must be >= 1, got {nworld!r}")
        if isinstance(max_contacts_per_pair, bool) or int(max_contacts_per_pair) < 1:
            raise ValueError(f"max_contacts_per_pair must be >= 1, got {max_contacts_per_pair!r}")
        if not math.isfinite(float(max_query_mm)) or float(max_query_mm) <= 0.0:
            raise ValueError(f"max_query_mm must be finite and > 0, got {max_query_mm!r}")
        if isinstance(cand_cap_per_world, bool) or int(cand_cap_per_world) < 1:
            raise ValueError(f"cand_cap_per_world must be >= 1, got {cand_cap_per_world!r}")

        default_scale_to_m = resolve_unit_scale_to_m(part_unit)
        self.nworld: int = int(nworld)
        self.part_unit: str | float = part_unit
        self.default_scale_to_m: float = default_scale_to_m
        self.max_contacts_per_pair: int = int(max_contacts_per_pair)
        self.max_query_mm: float = float(max_query_mm)
        self.cand_cap_per_world: int = int(cand_cap_per_world)
        self.use_geom_frame: bool = bool(use_geom_frame)
        self.prefer_sah_bvh: bool = bool(prefer_sah_bvh)
        self.suppress_native_pairs: bool = bool(suppress_native_pairs)
        self._mj_model: Any | None = mj_model
        self._mjw_model: Any | None = mjw_model
        self._attached_states: dict[int, dict[str, Any]] = {}

        # Normalize specs and resolve parts/geoms
        part_cache: dict[int, _PreparedPart] = {}
        prepared_pairs: list[_PreparedPair] = []
        seen_geom_pairs: set[tuple[int, int]] = set()
        active_device: str | None = None

        for raw_entry in pairs:
            if isinstance(raw_entry, ContactPairSpec):
                spec = raw_entry
                pair_max_contacts = (
                    int(spec.max_contacts)
                    if spec.max_contacts is not None
                    else self.max_contacts_per_pair
                )
            elif isinstance(raw_entry, tuple):
                if len(raw_entry) == 2:
                    spec = ContactPairSpec(
                        geom_a=raw_entry[0],
                        geom_b=raw_entry[1],
                        max_contacts=self.max_contacts_per_pair,
                    )
                elif len(raw_entry) == 4:
                    spec = ContactPairSpec(
                        geom_a=raw_entry[0],
                        geom_b=raw_entry[1],
                        part_a=raw_entry[2],
                        part_b=raw_entry[3],
                        max_contacts=self.max_contacts_per_pair,
                    )
                else:
                    raise ValueError(
                        f"Pair tuple must have 2 (geom_a, geom_b) or 4 (geom_a, geom_b, part_a, part_b) elements, got {len(raw_entry)}"
                    )
                pair_max_contacts = int(spec.max_contacts)
            else:
                raise TypeError(f"Expected ContactPairSpec or tuple, got {type(raw_entry).__name__}")

            gid_a = _resolve_geom_id(spec.geom_a, mj_model, mjw_model)
            gid_b = _resolve_geom_id(spec.geom_b, mj_model, mjw_model)
            if gid_a == gid_b:
                raise ValueError(f"Pair ({spec.geom_a!r}, {spec.geom_b!r}) resolved to the same geom ID {gid_a}")
            unordered = (min(gid_a, gid_b), max(gid_a, gid_b))
            if unordered in seen_geom_pairs:
                raise ValueError(f"Duplicate contact pair for geoms ({gid_a}, {gid_b})")
            seen_geom_pairs.add(unordered)

            part_a_obj = self._lookup_part(spec.part_a, spec.geom_a, gid_a, parts, mj_model)
            part_b_obj = self._lookup_part(spec.part_b, spec.geom_b, gid_b, parts, mj_model)

            for p_obj in (part_a_obj, part_b_obj):
                if p_obj.device == "numpy":
                    raise ValueError(
                        f"GpuBvhPart {p_obj.name!r} resides on device='numpy'; "
                        "RunoutMjWarpBridge requires a Warp device ('cuda:0' or 'cpu')."
                    )
                if active_device is None:
                    active_device = str(p_obj.device)
                elif str(p_obj.device) != active_device:
                    raise ValueError(
                        f"All managed GpuBvhPart instances must share one Warp device; "
                        f"got {active_device!r} and {p_obj.device!r}"
                    )

            prep_a = self._prepare_part(part_a_obj, part_cache)
            prep_b = self._prepare_part(part_b_obj, part_cache)

            scale_a = (
                resolve_unit_scale_to_m(spec.part_unit_a)
                if spec.part_unit_a is not None
                else default_scale_to_m
            )
            scale_b = (
                resolve_unit_scale_to_m(spec.part_unit_b)
                if spec.part_unit_b is not None
                else default_scale_to_m
            )

            # Resolve body IDs
            ov_a, ov_b = (None, None)
            if body_overrides is not None and (gid_a, gid_b) in body_overrides:
                ov_a, ov_b = body_overrides[(gid_a, gid_b)]
            bid_a = int(ov_a) if ov_a is not None else _resolve_geom_body_id(gid_a, mj_model, mjw_model)
            bid_b = int(ov_b) if ov_b is not None else _resolve_geom_body_id(gid_b, mj_model, mjw_model)
            if not self.use_geom_frame and (bid_a < 0 or bid_b < 0):
                raise ValueError(
                    "use_geom_frame=False requires body_a and body_b (either explicitly via from_ids "
                    "or resolvable from mj_model / mjw_model)"
                )

            # Safeguard #1: FP64 mesh_pos/mesh_quat inverse compensation when in geom frame
            if self.use_geom_frame:
                inv_ra, inv_ta = _extract_mesh_inverse_for_geom(gid_a, mj_model)
                inv_rb, inv_tb = _extract_mesh_inverse_for_geom(gid_b, mj_model)
            else:
                inv_ra, inv_ta = np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
                inv_rb, inv_tb = np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

            # Material & margin/gap resolution
            (
                margin_m,
                gap_m,
                condim,
                friction_5,
                solref,
                solreffriction,
                solimp,
                adhesion,
            ) = _resolve_pair_material(spec, gid_a, gid_b, mj_model, mjw_model)
            detect_dist_m = max(0.0, margin_m + gap_m)

            # Safeguard #4: Unit-invariant physical tolerances in meters
            diag_m_a = float(part_a_obj.diag_mm) * scale_a
            diag_m_b = float(part_b_obj.diag_mm) * scale_b
            eps_m_a = max(1.0e-7, 2.0e-6 * diag_m_a)
            eps_m_b = max(1.0e-7, 2.0e-6 * diag_m_b)

            if spec.max_query_m is not None:
                pair_max_query_m = float(spec.max_query_m)
            elif spec.max_query_mm is not None:
                pair_max_query_m = float(spec.max_query_mm) * 1.0e-3
            else:
                pair_max_query_m = self.max_query_mm * 1.0e-3
            if detect_dist_m > 0.0:
                pair_max_query_m = max(
                    pair_max_query_m, detect_dist_m + max(1.0e-4, 0.25 * detect_dist_m)
                )

            if spec.min_depth_mm is not None:
                min_depth_m = float(spec.min_depth_mm) * 1.0e-3
            else:
                min_depth_m = max(2.0 * max(eps_m_a, eps_m_b), 1.0e-7)

            aabb_eps_a_u = float(1.0e-7 / scale_a)
            aabb_eps_b_u = float(1.0e-7 / scale_b)
            pad_a_u = float((detect_dist_m + 1.0e-6) / scale_a)
            pad_b_u = float((detect_dist_m + 1.0e-6) / scale_b)
            detect_pad_a_u = float((detect_dist_m + 1.0e-5) / scale_a)
            detect_pad_b_u = float((detect_dist_m + 1.0e-5) / scale_b)
            ray_near_a_u = float((4.0 * eps_m_a + 1.0e-7) / scale_a)
            ray_near_b_u = float((4.0 * eps_m_b + 1.0e-7) / scale_b)
            max_ray_a_u = float((diag_m_a + 2.0e-3) / scale_a)
            max_ray_b_u = float((diag_m_b + 2.0e-3) / scale_b)
            max_query_a_u = float(pair_max_query_m / scale_a)
            max_query_b_u = float(pair_max_query_m / scale_b)

            # Quantization scale for 31-bit high score field (1 nm resolution for typical CAD, never overflows)
            score_range_m = max(1.0e-3, pair_max_query_m + detect_dist_m)
            score_scale = min(1.0e9, 2.0e9 / score_range_m)

            # Safeguard #3: Smaller-part-centered slot reference (symmetric under A <-> B swap!)
            vol_m3_a = float(part_a_obj.volume_mm3) * (scale_a ** 3)
            vol_m3_b = float(part_b_obj.volume_mm3) * (scale_b ** 3)
            if abs(diag_m_a - diag_m_b) > 1.0e-9 * max(diag_m_a, diag_m_b, 1.0):
                ref_is_b = 0 if diag_m_a < diag_m_b else 1
            elif abs(vol_m3_a - vol_m3_b) > 1.0e-12 * max(vol_m3_a, vol_m3_b, 1.0):
                ref_is_b = 0 if vol_m3_a < vol_m3_b else 1
            else:
                ref_is_b = 0 if gid_a < gid_b else 1

            ref_part = prep_b if ref_is_b == 1 else prep_a
            assert active_device is not None

            prepared_pairs.append(
                _PreparedPair(
                    spec=spec,
                    pair_key=(spec.geom_a, spec.geom_b),
                    geom_a=gid_a,
                    geom_b=gid_b,
                    body_a=bid_a,
                    body_b=bid_b,
                    part_a=prep_a,
                    part_b=prep_b,
                    scale_a_to_m=scale_a,
                    scale_b_to_m=scale_b,
                    mesh_inv_a_r0=wp.vec3d(*[float(x) for x in inv_ra[0]]),
                    mesh_inv_a_r1=wp.vec3d(*[float(x) for x in inv_ra[1]]),
                    mesh_inv_a_r2=wp.vec3d(*[float(x) for x in inv_ra[2]]),
                    mesh_inv_a_t=wp.vec3d(*[float(x) for x in inv_ta]),
                    mesh_inv_b_r0=wp.vec3d(*[float(x) for x in inv_rb[0]]),
                    mesh_inv_b_r1=wp.vec3d(*[float(x) for x in inv_rb[1]]),
                    mesh_inv_b_r2=wp.vec3d(*[float(x) for x in inv_rb[2]]),
                    mesh_inv_b_t=wp.vec3d(*[float(x) for x in inv_tb]),
                    max_contacts=pair_max_contacts,
                    margin_m=margin_m,
                    gap_m=gap_m,
                    detect_dist_m=detect_dist_m,
                    condim=condim,
                    friction_v5=_vec5(*friction_5),
                    solref_v2=wp.vec2f(*solref),
                    solreffriction_v2=wp.vec2f(*solreffriction),
                    solimp_v5=_vec5(*solimp),
                    adhesion=adhesion,
                    max_query_m=pair_max_query_m,
                    max_query_a_u=max_query_a_u,
                    max_query_b_u=max_query_b_u,
                    min_depth_m=min_depth_m,
                    aabb_eps_a_u=aabb_eps_a_u,
                    aabb_eps_b_u=aabb_eps_b_u,
                    pad_a_u=pad_a_u,
                    pad_b_u=pad_b_u,
                    detect_pad_a_u=detect_pad_a_u,
                    detect_pad_b_u=detect_pad_b_u,
                    ray_near_a_u=ray_near_a_u,
                    ray_near_b_u=ray_near_b_u,
                    max_ray_a_u=max_ray_a_u,
                    max_ray_b_u=max_ray_b_u,
                    score_scale=score_scale,
                    ref_is_b=ref_is_b,
                    slot_center=ref_part.aabb_center_d,
                    slot_axis=ref_part.principal_axis,
                    geoms_pair=wp.vec2i(gid_a, gid_b),
                    cand_overflow=wp.zeros(1, dtype=wp.int32, device=active_device),
                    winding_fallback=wp.zeros(1, dtype=wp.int32, device=active_device),
                )
            )

        assert active_device is not None
        self.device: str = active_device
        self._parts_cache: dict[int, _PreparedPart] = part_cache
        self._pairs: list[_PreparedPair] = prepared_pairs
        self._max_slots: int = max(p.max_contacts for p in prepared_pairs)

        # Skewed near-orthonormal octahedral ray triad (+d0,+d1,+d2 in Pass 1A; antipodes in Pass 1B)
        self._ray_dir0 = wp.vec3f(0.37139068, 0.55708601, 0.74278135)
        self._ray_dir1 = wp.vec3f(0.87287156, -0.43643578, -0.21821789)
        self._ray_dir2 = wp.vec3f(-0.19611614, -0.78446454, 0.58834841)

        # Safeguard #6: O(1) persistent shared scratch buffers across ALL managed pairs (CUDA-Graph safe)
        self.xforms_d = wp.zeros(self.nworld * 16, dtype=wp.vec3d, device=self.device)
        self.xforms_f = wp.zeros(self.nworld * 8, dtype=wp.vec3f, device=self.device)
        self.world_overlap = wp.zeros(self.nworld, dtype=wp.int32, device=self.device)
        self.slot_packed = wp.zeros(self.nworld * self._max_slots, dtype=wp.int64, device=self.device)

        self.cand_cap: int = int(max(65536, self.nworld * self.cand_cap_per_world))
        self.witness_grid: int = int(min(self.cand_cap, 262144))
        self.cand_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.cand_w = wp.zeros(self.cand_cap, dtype=wp.int32, device=self.device)
        self.cand_pid_flags = wp.zeros(self.cand_cap, dtype=wp.int32, device=self.device)
        self.cand_pf = wp.zeros(self.cand_cap, dtype=wp.vec3f, device=self.device)
        self.cand_t_ub = wp.zeros(self.cand_cap, dtype=wp.float32, device=self.device)
        self.cand_face = wp.zeros(self.cand_cap, dtype=wp.int32, device=self.device)

        # Compacted O(1) shared shell-resolve scratch across all pairs (zero-sync CUDA-Graph safe)
        self.shell_cap: int = int(self.cand_cap + self.cand_cap // 2)
        self.shell_grid: int = int(min(self.shell_cap, 262144))
        self.shell_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.shell_w = wp.zeros(self.shell_cap, dtype=wp.int32, device=self.device)
        self.shell_pid = wp.zeros(self.shell_cap, dtype=wp.int32, device=self.device)
        self.shell_r = wp.zeros(self.shell_cap, dtype=wp.float32, device=self.device)

    @staticmethod
    def _lookup_part(
        explicit: GpuBvhPart | None,
        geom_key: str | int,
        gid: int,
        parts: Mapping[str | int, GpuBvhPart] | None,
        mj_model: Any | None = None,
    ) -> GpuBvhPart:
        if explicit is not None:
            return explicit
        if parts is not None:
            if geom_key in parts:
                return parts[geom_key]
            if gid in parts:
                return parts[gid]
            if mj_model is not None and mujoco_available():
                try:
                    mj = importlib.import_module("mujoco")
                    gname = mj.mj_id2name(mj_model, mj.mjtObj.mjOBJ_GEOM, gid)
                    if gname is not None and gname in parts:
                        return parts[gname]
                except Exception:
                    pass
        raise KeyError(
            f"No GpuBvhPart provided for geom {geom_key!r} (id={gid}); "
            "pass it in `parts={...}` or on `ContactPairSpec(part_a=..., part_b=...)`."
        )

    def _prepare_part(
        self, part: GpuBvhPart, cache: dict[int, _PreparedPart]
    ) -> _PreparedPart:
        pid = id(part)
        if pid in cache:
            return cache[pid]

        if part._wp_points_f32 is None or part._wp_indices is None or part._wp_verts_f64 is None or part._wp_tris_i32 is None:
            raise ValueError(f"GpuBvhPart {part.name!r} does not have Warp GPU/CPU BVH buffers initialized")

        # Safeguard #5: Guarantee SAH + support_winding_number=True wp.Mesh sharing existing vertex/index buffers
        existing = part._wp_mesh
        need_new = (
            existing is None
            or not bool(getattr(existing, "support_winding_number", False))
            or (
                self.prefer_sah_bvh
                and str(part.device).startswith("cuda")
                and getattr(part, "bvh_constructor", "") != "sah"
            )
        )
        if not need_new:
            wp_mesh = existing
            owns_extra = False
        else:
            ctor = "sah" if self.prefer_sah_bvh else str(getattr(part, "bvh_constructor", "sah"))
            if ctor == "cubql" or str(part.device) == "cpu":
                ctor = "sah"
            try:
                wp_mesh = wp.Mesh(
                    points=part._wp_points_f32,
                    indices=part._wp_indices,
                    support_winding_number=True,
                    bvh_constructor=ctor,
                )
            except TypeError:
                wp_mesh = wp.Mesh(
                    points=part._wp_points_f32,
                    indices=part._wp_indices,
                    support_winding_number=True,
                )
            owns_extra = True

        # Precomputed FP32 unit face normals + manifold edge adjacency for _bvh_tris
        bv = np.asarray(part._bvh_verts_mm, dtype=np.float64)
        bt = np.asarray(part._bvh_tris, dtype=np.int32)
        n_bt = int(bt.shape[0])
        if n_bt > 0:
            e1 = bv[bt[:, 1]] - bv[bt[:, 0]]
            e2 = bv[bt[:, 2]] - bv[bt[:, 0]]
            cn = np.cross(e1, e2)
            clen = np.linalg.norm(cn, axis=1)
            ok_n = clen > 1.0e-12
            tri_n_np = np.zeros_like(cn, dtype=np.float32)
            tri_n_np[ok_n] = (cn[ok_n] / clen[ok_n, None]).astype(np.float32)

            # Build exact manifold opposite-orientation edge adjacency (slot 0: v0-v1, 1: v1-v2, 2: v2-v0)
            tri_adj_np = np.full((n_bt, 3), -1, dtype=np.int32)
            ea = np.concatenate([bt[:, 0], bt[:, 1], bt[:, 2]]).astype(np.int64)
            eb = np.concatenate([bt[:, 1], bt[:, 2], bt[:, 0]]).astype(np.int64)
            f_id = np.tile(np.arange(n_bt, dtype=np.int32), 3)
            s_id = np.repeat(np.arange(3, dtype=np.int32), n_bt)
            eu = np.minimum(ea, eb)
            ev = np.maximum(ea, eb)
            efwd = ea < eb
            n_bv = max(1, int(bv.shape[0]))
            ekey = eu * np.int64(n_bv) + ev
            eord = np.argsort(ekey, kind="quicksort")
            ekey_s = ekey[eord]
            starts = np.empty(1 + int(np.count_nonzero(ekey_s[1:] != ekey_s[:-1])), dtype=np.int64)
            starts[0] = 0
            if starts.size > 1:
                starts[1:] = np.flatnonzero(ekey_s[1:] != ekey_s[:-1]) + 1
            ends = np.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = ekey_s.size
            m2 = (ends - starts) == 2
            if bool(m2.any()):
                s2 = starts[m2]
                i0 = eord[s2]
                i1 = eord[s2 + 1]
                ok_m = (efwd[i0] != efwd[i1]) & (f_id[i0] != f_id[i1])
                if bool(ok_m.any()):
                    i0m = i0[ok_m]
                    i1m = i1[ok_m]
                    tri_adj_np[f_id[i0m], s_id[i0m]] = f_id[i1m]
                    tri_adj_np[f_id[i1m], s_id[i1m]] = f_id[i0m]
        else:
            tri_n_np = np.zeros((0, 3), dtype=np.float32)
            tri_adj_np = np.zeros((0, 3), dtype=np.int32)
        tri_n_f32 = wp.array(np.ascontiguousarray(tri_n_np, dtype=np.float32), dtype=wp.vec3f, device=part.device)
        tri_adj_i32 = wp.array(np.ascontiguousarray(tri_adj_np, dtype=np.int32), dtype=wp.vec3i, device=part.device)

        # Morton Z-ordered query vertices (exact FP64 + centered FP32)
        v64 = np.ascontiguousarray(part.verts_mm, dtype=np.float64)
        orig = np.asarray(part.origin_mm, dtype=np.float64).reshape(3)
        v_centered = v64 - orig
        perm = _morton_order_3d(v_centered)

        pts_f64 = wp.array(
            np.ascontiguousarray(v64[perm], dtype=np.float64),
            dtype=wp.vec3d,
            device=part.device,
        )
        pts_f32 = wp.array(
            np.ascontiguousarray(v_centered[perm], dtype=np.float32),
            dtype=wp.vec3f,
            device=part.device,
        )

        lo_rel = np.asarray(part.aabb_min_mm, dtype=np.float64) - orig
        hi_rel = np.asarray(part.aabb_max_mm, dtype=np.float64) - orig
        ext = np.asarray(part.aabb_max_mm, dtype=np.float64) - np.asarray(part.aabb_min_mm, dtype=np.float64)
        aabb_mid = 0.5 * (np.asarray(part.aabb_min_mm, dtype=np.float64) + np.asarray(part.aabb_max_mm, dtype=np.float64))

        wt_flag = 1 if bool(part.watertight) else 0
        outward_wt = 1 if (wt_flag == 1 and float(part.signed_volume_mm3) > 0.0) else 0
        orig_d_wp = wp.vec3d(*[float(x) for x in orig])
        lo_rel_wp = wp.vec3f(*[float(x) for x in lo_rel])
        hi_rel_wp = wp.vec3f(*[float(x) for x in hi_rel])

        # Precompute exact conservative L2-resident 2-level 128^3 SDF oracle ONCE on CUDA for closed outward parts
        sdf_res = 0
        sdf_safety_pad = float(4.0 * part.bvh_eps_mm + 1.0e-3)
        sdf_dx_wp = wp.vec3f(1.0, 1.0, 1.0)
        sdf_inv_dx_wp = wp.vec3f(1.0, 1.0, 1.0)
        if str(part.device).startswith("cuda") and outward_wt == 1 and int(bt.shape[0]) >= 128:
            max_r_sdf = float(max(float(part.diag_mm) * 2.0 + 2.0, 10.0))
            if int(bt.shape[0]) >= 2000:
                coarse_res = 32
                cdx_np = np.maximum((hi_rel - lo_rel) / float(coarse_res - 1), 1.0e-6)
                cdx_wp = wp.vec3f(float(cdx_np[0]), float(cdx_np[1]), float(cdx_np[2]))
                cinv_wp = wp.vec3f(float(1.0 / cdx_np[0]), float(1.0 / cdx_np[1]), float(1.0 / cdx_np[2]))
                sdf_coarse = wp.empty(coarse_res * coarse_res * coarse_res, dtype=wp.float32, device=part.device)
                sdf_coarse_face = wp.empty(coarse_res * coarse_res * coarse_res, dtype=wp.int32, device=part.device)
                wp.launch(
                    _build_part_sdf_grid_kernel,
                    dim=coarse_res * coarse_res * coarse_res,
                    inputs=[
                        wp_mesh.id,
                        part._wp_points_f32,
                        part._wp_verts_f64,
                        part._wp_tris_i32,
                        tri_n_f32,
                        tri_adj_i32,
                        orig_d_wp,
                        lo_rel_wp,
                        cdx_wp,
                        wp.int32(coarse_res),
                        wp.float32(max_r_sdf),
                        wp.float32(sdf_safety_pad),
                        sdf_coarse,
                        sdf_coarse_face,
                    ],
                    device=part.device,
                )
                sdf_res = 128
                dx_np = np.maximum((hi_rel - lo_rel) / float(sdf_res - 1), 1.0e-6)
                sdf_dx_wp = wp.vec3f(float(dx_np[0]), float(dx_np[1]), float(dx_np[2]))
                sdf_inv_dx_wp = wp.vec3f(float(1.0 / dx_np[0]), float(1.0 / dx_np[1]), float(1.0 / dx_np[2]))
                r_f_diag = float(0.5 * np.linalg.norm(dx_np))
                sdf_f32 = wp.empty(sdf_res * sdf_res * sdf_res, dtype=wp.float32, device=part.device)
                sdf_face_i32 = wp.empty(sdf_res * sdf_res * sdf_res, dtype=wp.int32, device=part.device)
                wp.launch(
                    _build_part_sdf_fine_kernel,
                    dim=sdf_res * sdf_res * sdf_res,
                    inputs=[
                        wp_mesh.id,
                        part._wp_points_f32,
                        part._wp_verts_f64,
                        part._wp_tris_i32,
                        tri_n_f32,
                        tri_adj_i32,
                        sdf_coarse,
                        sdf_coarse_face,
                        wp.int32(coarse_res),
                        cdx_wp,
                        cinv_wp,
                        orig_d_wp,
                        lo_rel_wp,
                        sdf_dx_wp,
                        wp.int32(sdf_res),
                        wp.float32(r_f_diag),
                        wp.float32(max_r_sdf),
                        wp.float32(sdf_safety_pad),
                        sdf_f32,
                        sdf_face_i32,
                    ],
                    device=part.device,
                )
            else:
                sdf_res = 64
                dx_np = np.maximum((hi_rel - lo_rel) / float(sdf_res - 1), 1.0e-6)
                sdf_dx_wp = wp.vec3f(float(dx_np[0]), float(dx_np[1]), float(dx_np[2]))
                sdf_inv_dx_wp = wp.vec3f(float(1.0 / dx_np[0]), float(1.0 / dx_np[1]), float(1.0 / dx_np[2]))
                sdf_f32 = wp.empty(sdf_res * sdf_res * sdf_res, dtype=wp.float32, device=part.device)
                sdf_face_i32 = wp.empty(sdf_res * sdf_res * sdf_res, dtype=wp.int32, device=part.device)
                wp.launch(
                    _build_part_sdf_grid_kernel,
                    dim=sdf_res * sdf_res * sdf_res,
                    inputs=[
                        wp_mesh.id,
                        part._wp_points_f32,
                        part._wp_verts_f64,
                        part._wp_tris_i32,
                        tri_n_f32,
                        tri_adj_i32,
                        orig_d_wp,
                        lo_rel_wp,
                        sdf_dx_wp,
                        wp.int32(sdf_res),
                        wp.float32(max_r_sdf),
                        wp.float32(sdf_safety_pad),
                        sdf_f32,
                        sdf_face_i32,
                    ],
                    device=part.device,
                )
        else:
            sdf_f32 = wp.zeros(1, dtype=wp.float32, device=part.device)
            sdf_face_i32 = wp.full(1, -1, dtype=wp.int32, device=part.device)

        # Principal AABB axis (tie-break to Z for symmetric parts)
        if ext[2] >= ext[0] and ext[2] >= ext[1]:
            p_axis = 2
        elif ext[1] >= ext[0]:
            p_axis = 1
        else:
            p_axis = 0

        prep = _PreparedPart(
            part=part,
            wp_mesh=wp_mesh,
            owns_extra_bvh=owns_extra,
            pts_f64=pts_f64,
            pts_f32=pts_f32,
            n_pts=int(v64.shape[0]),
            tri_n_f32=tri_n_f32,
            tri_adj_i32=tri_adj_i32,
            sdf_f32=sdf_f32,
            sdf_face_i32=sdf_face_i32,
            sdf_res=sdf_res,
            sdf_dx=sdf_dx_wp,
            sdf_inv_dx=sdf_inv_dx_wp,
            sdf_safety_pad=sdf_safety_pad,
            watertight=wt_flag,
            outward_wt=outward_wt,
            orig_d=orig_d_wp,
            lo_rel_f=lo_rel_wp,
            hi_rel_f=hi_rel_wp,
            c_rel_f=wp.vec3f(*[float(x) for x in (0.5 * (lo_rel + hi_rel))]),
            h_rel_f=wp.vec3f(*[float(x) for x in (0.5 * (hi_rel - lo_rel))]),
            aabb_center_d=wp.vec3d(*[float(x) for x in aabb_mid]),
            principal_axis=p_axis,
        )
        cache[pid] = prep
        return prep

    @classmethod
    def from_model(
        cls,
        mj_model: Any,
        mjw_model: Any,
        parts: Mapping[str | int, GpuBvhPart],
        pairs: Sequence[ContactPairSpec | tuple[str | int, str | int]],
        *,
        nworld: int,
        part_unit: str | float = "mm",
        max_contacts_per_pair: int = DEFAULT_MAX_CONTACTS_PER_PAIR,
        max_query_mm: float = 4.0,
        cand_cap_per_world: int = DEFAULT_CAND_CAP_PER_WORLD,
        prefer_sah_bvh: bool = True,
        suppress_native_pairs: bool = True,
        bind: bool = False,
    ) -> RunoutMjWarpBridge:
        """Construct a bridge from a MuJoCo ``MjModel`` + ``mujoco_warp.Model`` pair."""
        _require_mujoco()
        _require_mujoco_warp()
        bridge = cls(
            pairs=pairs,
            nworld=nworld,
            part_unit=part_unit,
            max_contacts_per_pair=max_contacts_per_pair,
            max_query_mm=max_query_mm,
            cand_cap_per_world=cand_cap_per_world,
            use_geom_frame=True,
            prefer_sah_bvh=prefer_sah_bvh,
            mj_model=mj_model,
            mjw_model=mjw_model,
            suppress_native_pairs=suppress_native_pairs,
            parts=parts,
        )
        if bind:
            bridge.attach(mjw_model)
        return bridge

    @classmethod
    def from_ids(
        cls,
        part_a: GpuBvhPart,
        part_b: GpuBvhPart,
        geom_a: int,
        geom_b: int,
        *,
        nworld: int,
        body_a: int | None = None,
        body_b: int | None = None,
        part_unit: str | float = "mm",
        max_contacts: int = DEFAULT_MAX_CONTACTS_PER_PAIR,
        margin_m: float | None = None,
        margin_mm: float | None = None,
        gap_m: float | None = None,
        gap_mm: float | None = None,
        condim: int | None = None,
        friction: tuple[float, ...] | None = None,
        solref: tuple[float, float] | None = None,
        solimp: tuple[float, float, float, float, float] | None = None,
        max_query_mm: float = 4.0,
        cand_cap_per_world: int = DEFAULT_CAND_CAP_PER_WORLD,
        use_geom_frame: bool | None = None,
        prefer_sah_bvh: bool = True,
        mj_model: Any | None = None,
        mjw_model: Any | None = None,
        suppress_native_pairs: bool = True,
    ) -> RunoutMjWarpBridge:
        """Construct a single-pair bridge directly from integer MuJoCo geom/body IDs.

        Notes
        -----
        When ``use_geom_frame=True`` and ``mj_model is None``, MuJoCo's compile-time mesh
        recentering (``mesh_pos``/``mesh_quat``) cannot be extracted and identity mesh frames
        are assumed (a ``UserWarning`` is emitted). Pass ``mj_model`` for compiled mesh/SDF
        geoms, or pass ``body_a`` and ``body_b`` with ``use_geom_frame=False``.
        """
        if use_geom_frame is None:
            resolved_geom_frame = not (body_a is not None and body_b is not None and mj_model is None)
        else:
            resolved_geom_frame = bool(use_geom_frame)

        if resolved_geom_frame and mj_model is None:
            warnings.warn(
                "RunoutMjWarpBridge.from_ids() initialized with use_geom_frame=True and "
                "mj_model=None: MuJoCo's compile-time mesh recentering (mesh_pos/mesh_quat) "
                "cannot be undone without mj_model, so identity mesh frames are assumed. "
                "Pass mj_model=... for mesh/SDF geoms, or pass body_a/body_b with "
                "use_geom_frame=False.",
                UserWarning,
                stacklevel=2,
            )

        ga = int(geom_a)
        gb = int(geom_b)
        spec = ContactPairSpec(
            geom_a=ga,
            geom_b=gb,
            part_a=part_a,
            part_b=part_b,
            max_contacts=int(max_contacts),
            margin_m=margin_m,
            margin_mm=margin_mm,
            gap_m=gap_m,
            gap_mm=gap_mm,
            condim=condim,
            friction=friction,
            solref=solref,
            solimp=solimp,
            max_query_mm=max_query_mm,
        )
        obj = cls.__new__(cls)
        obj._init_bridge(
            pairs=[spec],
            nworld=nworld,
            part_unit=part_unit,
            max_contacts_per_pair=int(max_contacts),
            max_query_mm=max_query_mm,
            cand_cap_per_world=cand_cap_per_world,
            use_geom_frame=resolved_geom_frame,
            prefer_sah_bvh=prefer_sah_bvh,
            mj_model=mj_model,
            mjw_model=mjw_model,
            suppress_native_pairs=suppress_native_pairs,
            parts=None,
            body_overrides={(ga, gb): (body_a, body_b)},
        )
        return obj

    def attach(self, mjw_model: Any, *, chain_existing: bool = False) -> RunoutMjWarpBridge:
        """Attach ``contactfilter`` to ``mjw_model`` and selectively suppress managed native pairs."""
        mid = id(mjw_model)
        if mid in self._attached_states:
            self.detach(mjw_model)

        saved: dict[str, Any] = {}
        if hasattr(mjw_model, "callback"):
            prev_cb = getattr(mjw_model.callback, "contactfilter", None)
            saved["callback_contactfilter"] = prev_cb
            if chain_existing and prev_cb is not None and prev_cb is not self.contactfilter:
                def _chained(m: Any, d: Any, _prev: Any = prev_cb, _self: Any = self.contactfilter) -> None:
                    _prev(m, d)
                    _self(m, d)

                mjw_model.callback.contactfilter = _chained
            else:
                mjw_model.callback.contactfilter = self.contactfilter

        managed_unordered = {(min(p.geom_a, p.geom_b), max(p.geom_a, p.geom_b)) for p in self._pairs}

        # Safeguard #2: Selective native broadphase pair suppression
        if self.suppress_native_pairs and hasattr(mjw_model, "nxn_geom_pair") and hasattr(mjw_model, "nxn_pairid"):
            orig_nxn_pairid = mjw_model.nxn_pairid
            orig_geom_pair_filt = getattr(mjw_model, "nxn_geom_pair_filtered", None)
            orig_pairid_filt = getattr(mjw_model, "nxn_pairid_filtered", None)
            orig_type_count = getattr(mjw_model, "geom_pair_type_count", None)
            saved["nxn_pairid"] = orig_nxn_pairid
            saved["nxn_geom_pair_filtered"] = orig_geom_pair_filt
            saved["nxn_pairid_filtered"] = orig_pairid_filt
            saved["geom_pair_type_count"] = orig_type_count

            nxn_dev = getattr(orig_nxn_pairid, "device", self.device)
            is_wp_nxn = hasattr(orig_nxn_pairid, "numpy")

            nxn_gp = _to_numpy(mjw_model.nxn_geom_pair).astype(np.int32, copy=False).reshape(-1, 2)
            nxn_pid = _to_numpy(orig_nxn_pairid).astype(np.int32, copy=True).reshape(-1, 2)

            for i in range(nxn_gp.shape[0]):
                g0, g1 = int(nxn_gp[i, 0]), int(nxn_gp[i, 1])
                if (min(g0, g1), max(g0, g1)) in managed_unordered:
                    nxn_pid[i, 0] = -2

            mjw_model.nxn_pairid = (
                wp.array(np.ascontiguousarray(nxn_pid), dtype=wp.vec2i, device=nxn_dev)
                if is_wp_nxn
                else nxn_pid
            )

            if orig_geom_pair_filt is not None and orig_pairid_filt is not None:
                filt_dev = getattr(orig_geom_pair_filt, "device", nxn_dev)
                is_wp_filt = hasattr(orig_geom_pair_filt, "numpy")
                gp_f = _to_numpy(orig_geom_pair_filt).astype(np.int32, copy=False).reshape(-1, 2)
                pid_f = _to_numpy(orig_pairid_filt).astype(np.int32, copy=True).reshape(-1, 2)

                keep = np.ones(gp_f.shape[0], dtype=bool)
                for k in range(gp_f.shape[0]):
                    g0, g1 = int(gp_f[k, 0]), int(gp_f[k, 1])
                    if (min(g0, g1), max(g0, g1)) in managed_unordered:
                        pid_f[k, 0] = -2
                        if pid_f[k, 1] < 0:
                            keep[k] = False

                gp_kept = np.ascontiguousarray(gp_f[keep], dtype=np.int32)
                pid_kept = np.ascontiguousarray(pid_f[keep], dtype=np.int32)

                if is_wp_filt:
                    mjw_model.nxn_geom_pair_filtered = (
                        wp.array(gp_kept, dtype=wp.vec2i, device=filt_dev)
                        if gp_kept.shape[0] > 0
                        else wp.empty(0, dtype=wp.vec2i, device=filt_dev)
                    )
                    mjw_model.nxn_pairid_filtered = (
                        wp.array(pid_kept, dtype=wp.vec2i, device=filt_dev)
                        if pid_kept.shape[0] > 0
                        else wp.empty(0, dtype=wp.vec2i, device=filt_dev)
                    )
                else:
                    mjw_model.nxn_geom_pair_filtered = gp_kept
                    mjw_model.nxn_pairid_filtered = pid_kept

                # Recompute geom_pair_type_count over surviving native pairs
                if orig_type_count is not None and hasattr(mjw_model, "geom_type"):
                    gtypes = _to_numpy(mjw_model.geom_type).astype(np.int32, copy=False).reshape(-1)
                    n_bins = len(orig_type_count)
                    n_gtypes = int(round((math.sqrt(1.0 + 8.0 * float(n_bins)) - 1.0) * 0.5))
                    counts = np.zeros(n_bins, dtype=np.int64)
                    for k in range(gp_kept.shape[0]):
                        t0 = int(gtypes[int(gp_kept[k, 0])])
                        t1 = int(gtypes[int(gp_kept[k, 1])])
                        bidx = _geom_trid_index(n_gtypes, t0, t1)
                        if 0 <= bidx < n_bins:
                            counts[bidx] += 1
                    mjw_model.geom_pair_type_count = tuple(int(c) for c in counts)

        # Ensure m.max_efc_J_rownnz covers all managed pairs (crucial when native collisions were disabled!)
        if hasattr(mjw_model, "max_efc_J_rownnz"):
            saved["max_efc_J_rownnz"] = int(mjw_model.max_efc_J_rownnz)
            req_nnz = self._compute_required_efc_rownnz(mjw_model)
            nv = int(getattr(mjw_model, "nv", req_nnz))
            if nv > 0:
                req_nnz = min(req_nnz, nv)
            if req_nnz > int(mjw_model.max_efc_J_rownnz):
                mjw_model.max_efc_J_rownnz = int(req_nnz)

        self._attached_states[mid] = saved
        return self

    def _compute_required_efc_rownnz(self, mjw_model: Any) -> int:
        nv = int(getattr(mjw_model, "nv", 0) or 0)
        if nv <= 0:
            return 1
        has_anc = hasattr(mjw_model, "body_isdofancestor")
        has_gbid = hasattr(mjw_model, "geom_bodyid")
        if not (has_anc and has_gbid):
            return nv

        anc = _to_numpy(mjw_model.body_isdofancestor)
        gbid = _to_numpy(mjw_model.geom_bodyid).reshape(-1)
        weld = (
            _to_numpy(mjw_model.body_weldid).reshape(-1)
            if hasattr(mjw_model, "body_weldid")
            else None
        )
        max_nnz = 1
        for p in self._pairs:
            b1 = int(gbid[p.geom_a])
            b2 = int(gbid[p.geom_b])
            if weld is not None:
                b1 = int(weld[b1])
                b2 = int(weld[b2])
            row1 = anc[b1, :nv] != 0
            row2 = anc[b2, :nv] != 0
            nnz = int(np.count_nonzero(row1 | row2))
            if nnz > max_nnz:
                max_nnz = nnz
        return min(max_nnz, nv)

    def detach(self, mjw_model: Any) -> None:
        """Restore ``mjw_model.callback.contactfilter`` and original native broadphase tables."""
        mid = id(mjw_model)
        saved = self._attached_states.pop(mid, None)
        if saved is None:
            return
        if "callback_contactfilter" in saved and hasattr(mjw_model, "callback"):
            mjw_model.callback.contactfilter = saved["callback_contactfilter"]
        for attr in (
            "nxn_pairid",
            "nxn_geom_pair_filtered",
            "nxn_pairid_filtered",
            "geom_pair_type_count",
            "max_efc_J_rownnz",
        ):
            if attr in saved and saved[attr] is not None:
                setattr(mjw_model, attr, saved[attr])

    def reset_diagnostics(self) -> None:
        """Zero cumulative device-side candidate overflow and winding-fallback counters."""
        for p in self._pairs:
            p.cand_overflow.zero_()
            p.winding_fallback.zero_()

    def vram_breakdown_mb(self) -> dict[str, float]:
        """Return memory breakdown in MiB: static shared BVHs/vertices vs O(1) batch scratch."""
        part_bytes = 0
        bridge_static_bytes = 0
        for prep in self._parts_cache.values():
            part = prep.part
            for arr in (part._wp_points_f32, part._wp_verts_f64, part._wp_tris_i32):
                if arr is not None:
                    part_bytes += int(arr.capacity)
            # Conservative BVH internal node estimate (~96 B/tri)
            n_bvh_tris = int(getattr(part, "n_bvh_tris", part.tris.shape[0]))
            part_bytes += n_bvh_tris * 96
            if prep.owns_extra_bvh:
                part_bytes += n_bvh_tris * 96
            bridge_static_bytes += (
                int(prep.pts_f64.capacity)
                + int(prep.pts_f32.capacity)
                + int(prep.tri_n_f32.capacity)
                + int(prep.tri_adj_i32.capacity)
                + int(prep.sdf_f32.capacity)
                + int(prep.sdf_face_i32.capacity)
            )

        scratch_arrays = [
            self.xforms_d,
            self.xforms_f,
            self.world_overlap,
            self.slot_packed,
            self.cand_count,
            self.cand_w,
            self.cand_pid_flags,
            self.cand_pf,
            self.cand_t_ub,
            self.cand_face,
            self.shell_count,
            self.shell_w,
            self.shell_pid,
            self.shell_r,
        ]
        for p in self._pairs:
            scratch_arrays.append(p.cand_overflow)
            scratch_arrays.append(p.winding_fallback)
        scratch_bytes = sum(int(a.capacity) for a in scratch_arrays)

        mib = 1024.0 * 1024.0
        static_mb = (part_bytes + bridge_static_bytes) / mib
        scratch_mb = scratch_bytes / mib
        return {
            "static_bvh_and_verts_mb": round(static_mb, 2),
            "batch_scratch_mb": round(scratch_mb, 2),
            "total_plugin_mb": round(static_mb + scratch_mb, 2),
        }

    def contactfilter(self, m: Any, d: Any) -> None:
        """Zero-copy Warp ``contactfilter`` callback invoked inside ``mjw.step(m, d)``."""
        nw = int(d.nworld)
        naconmax = int(d.naconmax)
        if nw <= 0 or naconmax <= 0:
            return
        if nw > self.nworld:
            raise ValueError(
                f"Data.nworld ({nw}) exceeds RunoutMjWarpBridge capacity (nworld={self.nworld})"
            )

        if self.use_geom_frame:
            xpos_arr = d.geom_xpos
            xquat_arr = getattr(d, "geom_xquat", None)
            xmat_arr = None if xquat_arr is not None else getattr(d, "geom_xmat", None)
            if xquat_arr is None and xmat_arr is None:
                raise AttributeError(
                    "mujoco_warp Data object must provide either `geom_xquat` (>=4.1.0) "
                    "or `geom_xmat` (4.0.x) when use_geom_frame=True"
                )
        else:
            xpos_arr = d.xpos
            xquat_arr = getattr(d, "xquat", None)
            xmat_arr = None if xquat_arr is not None else getattr(d, "xmat", None)
            if xquat_arr is None and xmat_arr is None:
                raise AttributeError(
                    "mujoco_warp Data object must provide either `xquat` or `xmat` "
                    "when use_geom_frame=False"
                )

        sleep_enabled = _model_sleep_enabled(m)
        sleep_grid = min(naconmax, 65536)
        c = d.contact

        for p in self._pairs:
            id_a = p.geom_a if self.use_geom_frame else p.body_a
            id_b = p.geom_b if self.use_geom_frame else p.body_b
            pa = p.part_a
            pb = p.part_b

            # 1. Pose recovery + OBB-vs-AABB broadphase + scratch/slot reset
            prep_kernel = _prep_rel_xforms_kernel if xquat_arr is not None else _prep_rel_xforms_xmat_kernel
            orient_arr = xquat_arr if xquat_arr is not None else xmat_arr
            wp.launch(
                prep_kernel,
                dim=nw,
                inputs=[
                    xpos_arr,
                    orient_arr,
                    wp.int32(id_a),
                    wp.int32(id_b),
                    p.mesh_inv_a_r0,
                    p.mesh_inv_a_r1,
                    p.mesh_inv_a_r2,
                    p.mesh_inv_a_t,
                    p.mesh_inv_b_r0,
                    p.mesh_inv_b_r1,
                    p.mesh_inv_b_r2,
                    p.mesh_inv_b_t,
                    wp.float64(p.scale_a_to_m),
                    wp.float64(p.scale_b_to_m),
                    pa.orig_d,
                    pb.orig_d,
                    pa.c_rel_f,
                    pa.h_rel_f,
                    pa.lo_rel_f,
                    pa.hi_rel_f,
                    pb.c_rel_f,
                    pb.h_rel_f,
                    pb.lo_rel_f,
                    pb.hi_rel_f,
                    wp.float32(p.pad_a_u),
                    wp.float32(p.pad_b_u),
                    wp.int32(p.max_contacts),
                    self.xforms_d,
                    self.xforms_f,
                    self.world_overlap,
                    self.slot_packed,
                    self.cand_count,
                ],
                device=self.device,
            )

            # 1B. Sleep pass-2 guard: avoid duplicating runout contacts already emitted on pass 1 (GPU-only, graph-safe)
            if sleep_enabled:
                wp.launch(
                    _suppress_duplicate_sleep_worlds_kernel,
                    dim=sleep_grid,
                    inputs=[
                        d.nacon,
                        wp.int32(naconmax),
                        wp.int32(sleep_grid),
                        c.geom,
                        c.worldid,
                        c.type,
                        c.geomcollisionid,
                        wp.int32(p.geom_a),
                        wp.int32(p.geom_b),
                        wp.int32(nw),
                        self.world_overlap,
                    ],
                    device=self.device,
                )

            # 2A. Pass 1A: Two-pass split L2 SDF filter (zero BVH!) -> full-warp shell resolve + face/edge sign
            def _launch_screen_dir(
                src: _PreparedPart,
                dst: _PreparedPart,
                is_a_to_b: int,
                aabb_eps_u: float,
                detect_pad_u: float,
                ray_near_u: float,
                max_ray_u: float,
                max_query_u: float,
            ) -> None:
                if p.detect_dist_m <= 0.0:
                    if dst.sdf_res > 0:
                        self.shell_count.zero_()
                        wp.launch(
                            _batched_screen_sdf_filter_kernel,
                            dim=(nw, src.n_pts),
                            inputs=[
                                src.pts_f32,
                                dst.sdf_f32,
                                wp.int32(dst.sdf_res),
                                dst.sdf_dx,
                                dst.sdf_inv_dx,
                                wp.float32(dst.sdf_safety_pad),
                                dst.lo_rel_f,
                                dst.hi_rel_f,
                                wp.float32(aabb_eps_u),
                                wp.float32(max_ray_u),
                                wp.float32(max_query_u),
                                self.xforms_f,
                                self.world_overlap,
                                wp.int32(is_a_to_b),
                                wp.int32(self.shell_cap),
                                self.shell_count,
                                self.shell_w,
                                self.shell_pid,
                                self.shell_r,
                                wp.int32(self.cand_cap),
                                self.cand_count,
                                p.cand_overflow,
                                self.cand_w,
                                self.cand_pid_flags,
                                self.cand_pf,
                                self.cand_t_ub,
                                self.cand_face,
                            ],
                            device=self.device,
                        )
                        wp.launch(
                            _batched_screen_shell_resolve_kernel,
                            dim=self.shell_grid,
                            inputs=[
                                self.shell_count,
                                wp.int32(self.shell_cap),
                                wp.int32(self.shell_grid),
                                self.shell_w,
                                self.shell_pid,
                                self.shell_r,
                                src.pts_f32,
                                dst.wp_mesh.id,
                                dst.part._wp_points_f32,
                                dst.part._wp_tris_i32,
                                dst.tri_n_f32,
                                dst.tri_adj_i32,
                                dst.sdf_face_i32,
                                wp.int32(dst.sdf_res),
                                dst.sdf_inv_dx,
                                dst.lo_rel_f,
                                wp.float32(aabb_eps_u),
                                self._ray_dir0,
                                self._ray_dir1,
                                self._ray_dir2,
                                wp.float32(ray_near_u),
                                wp.float32(max_ray_u),
                                wp.float32(max_query_u),
                                self.xforms_f,
                                wp.int32(is_a_to_b),
                                wp.int32(self.cand_cap),
                                self.cand_count,
                                p.cand_overflow,
                                self.cand_w,
                                self.cand_pid_flags,
                                self.cand_pf,
                                self.cand_t_ub,
                                self.cand_face,
                            ],
                            device=self.device,
                        )
                    else:
                        wp.launch(
                            _batched_screen_sdf_kernel,
                            dim=(nw, src.n_pts),
                            inputs=[
                                src.pts_f32,
                                dst.wp_mesh.id,
                                dst.part._wp_points_f32,
                                dst.part._wp_tris_i32,
                                dst.tri_n_f32,
                                dst.tri_adj_i32,
                                dst.sdf_f32,
                                wp.int32(dst.sdf_res),
                                dst.sdf_dx,
                                dst.sdf_inv_dx,
                                wp.float32(dst.sdf_safety_pad),
                                dst.lo_rel_f,
                                dst.hi_rel_f,
                                wp.float32(aabb_eps_u),
                                self._ray_dir0,
                                self._ray_dir1,
                                self._ray_dir2,
                                wp.float32(ray_near_u),
                                wp.float32(max_ray_u),
                                wp.float32(max_query_u),
                                self.xforms_f,
                                self.world_overlap,
                                wp.int32(is_a_to_b),
                                wp.int32(dst.watertight),
                                wp.int32(dst.outward_wt),
                                wp.int32(self.cand_cap),
                                self.cand_count,
                                p.cand_overflow,
                                self.cand_w,
                                self.cand_pid_flags,
                                self.cand_pf,
                                self.cand_t_ub,
                                self.cand_face,
                            ],
                            device=self.device,
                        )
                else:
                    if dst.sdf_res > 0:
                        self.shell_count.zero_()
                        wp.launch(
                            _batched_screen_sdf_margin_filter_kernel,
                            dim=(nw, src.n_pts),
                            inputs=[
                                src.pts_f32,
                                dst.sdf_f32,
                                wp.int32(dst.sdf_res),
                                dst.sdf_dx,
                                dst.sdf_inv_dx,
                                wp.float32(dst.sdf_safety_pad),
                                dst.lo_rel_f,
                                dst.hi_rel_f,
                                wp.float32(aabb_eps_u),
                                wp.float32(detect_pad_u),
                                wp.float32(max_ray_u),
                                wp.float32(max_query_u),
                                self.xforms_f,
                                self.world_overlap,
                                wp.int32(is_a_to_b),
                                wp.int32(self.shell_cap),
                                self.shell_count,
                                self.shell_w,
                                self.shell_pid,
                                self.shell_r,
                                wp.int32(self.cand_cap),
                                self.cand_count,
                                p.cand_overflow,
                                self.cand_w,
                                self.cand_pid_flags,
                                self.cand_pf,
                                self.cand_t_ub,
                                self.cand_face,
                            ],
                            device=self.device,
                        )
                        wp.launch(
                            _batched_screen_shell_resolve_margin_kernel,
                            dim=self.shell_grid,
                            inputs=[
                                self.shell_count,
                                wp.int32(self.shell_cap),
                                wp.int32(self.shell_grid),
                                self.shell_w,
                                self.shell_pid,
                                self.shell_r,
                                src.pts_f32,
                                dst.wp_mesh.id,
                                dst.part._wp_points_f32,
                                dst.part._wp_tris_i32,
                                dst.tri_n_f32,
                                dst.tri_adj_i32,
                                dst.sdf_face_i32,
                                wp.int32(dst.sdf_res),
                                dst.sdf_inv_dx,
                                dst.lo_rel_f,
                                wp.float32(aabb_eps_u),
                                wp.float32(detect_pad_u),
                                self._ray_dir0,
                                self._ray_dir1,
                                self._ray_dir2,
                                wp.float32(ray_near_u),
                                wp.float32(max_ray_u),
                                wp.float32(max_query_u),
                                self.xforms_f,
                                wp.int32(is_a_to_b),
                                wp.int32(self.cand_cap),
                                self.cand_count,
                                p.cand_overflow,
                                self.cand_w,
                                self.cand_pid_flags,
                                self.cand_pf,
                                self.cand_t_ub,
                                self.cand_face,
                            ],
                            device=self.device,
                        )
                    else:
                        wp.launch(
                            _batched_screen_sdf_margin_kernel,
                            dim=(nw, src.n_pts),
                            inputs=[
                                src.pts_f32,
                                dst.wp_mesh.id,
                                dst.part._wp_points_f32,
                                dst.part._wp_tris_i32,
                                dst.tri_n_f32,
                                dst.tri_adj_i32,
                                dst.sdf_f32,
                                wp.int32(dst.sdf_res),
                                dst.sdf_dx,
                                dst.sdf_inv_dx,
                                wp.float32(dst.sdf_safety_pad),
                                dst.lo_rel_f,
                                dst.hi_rel_f,
                                wp.float32(aabb_eps_u),
                                wp.float32(detect_pad_u),
                                self._ray_dir0,
                                self._ray_dir1,
                                self._ray_dir2,
                                wp.float32(ray_near_u),
                                wp.float32(max_ray_u),
                                wp.float32(max_query_u),
                                self.xforms_f,
                                self.world_overlap,
                                wp.int32(is_a_to_b),
                                wp.int32(dst.watertight),
                                wp.int32(dst.outward_wt),
                                wp.int32(self.cand_cap),
                                self.cand_count,
                                p.cand_overflow,
                                self.cand_w,
                                self.cand_pid_flags,
                                self.cand_pf,
                                self.cand_t_ub,
                                self.cand_face,
                            ],
                            device=self.device,
                        )

            def _launch_witness_dir(
                src: _PreparedPart,
                dst: _PreparedPart,
                is_a_to_b: int,
                scale_dst_to_m: float,
                inv_alpha_d2s: float,
                aabb_eps_u: float,
                ray_near_u: float,
                max_ray_u: float,
                max_query_u: float,
            ) -> None:
                x_s2d_off = 0 if is_a_to_b else 4
                x_d2s_off = 4 if is_a_to_b else 0
                dst_is_ref = p.ref_is_b if is_a_to_b else (1 - p.ref_is_b)
                dir_bit_i64 = 0 if is_a_to_b else (1 << 30)
                self.shell_count.zero_()
                wp.launch(
                    _batched_witness_fast_dir_kernel,
                    dim=self.witness_grid,
                    inputs=[
                        self.cand_count,
                        wp.int32(self.cand_cap),
                        wp.int32(self.witness_grid),
                        self.cand_w,
                        self.cand_pid_flags,
                        self.cand_pf,
                        self.cand_t_ub,
                        self.cand_face,
                        src.pts_f64,
                        dst.wp_mesh.id,
                        dst.part._wp_points_f32,
                        dst.part._wp_verts_f64,
                        dst.part._wp_tris_i32,
                        dst.sdf_face_i32,
                        wp.int32(dst.sdf_res),
                        dst.sdf_inv_dx,
                        dst.lo_rel_f,
                        wp.float64(scale_dst_to_m),
                        wp.float64(inv_alpha_d2s),
                        wp.float32(aabb_eps_u),
                        wp.float32(max_query_u),
                        wp.int32(x_s2d_off),
                        wp.int32(x_d2s_off),
                        wp.int32(dst_is_ref),
                        wp.int64(dir_bit_i64),
                        self.xforms_d,
                        wp.float64(p.max_query_m),
                        wp.float64(p.min_depth_m),
                        wp.float64(p.detect_dist_m),
                        wp.float64(p.score_scale),
                        p.slot_center,
                        wp.int32(p.slot_axis),
                        wp.int32(p.max_contacts),
                        self.slot_packed,
                        wp.int32(self.shell_cap),
                        self.shell_count,
                        self.shell_w,
                    ],
                    device=self.device,
                )
                wp.launch(
                    _batched_witness_ambig_dir_kernel,
                    dim=self.witness_grid,
                    inputs=[
                        self.shell_count,
                        wp.int32(self.shell_cap),
                        wp.int32(self.witness_grid),
                        self.shell_w,
                        self.cand_w,
                        self.cand_pid_flags,
                        self.cand_pf,
                        self.cand_t_ub,
                        self.cand_face,
                        src.pts_f64,
                        dst.wp_mesh.id,
                        dst.tri_n_f32,
                        dst.part._wp_verts_f64,
                        dst.part._wp_tris_i32,
                        wp.int32(dst.watertight),
                        wp.float64(scale_dst_to_m),
                        wp.float64(inv_alpha_d2s),
                        wp.float32(aabb_eps_u),
                        wp.float32(ray_near_u),
                        wp.float32(max_ray_u),
                        wp.float32(max_query_u),
                        self._ray_dir0,
                        self._ray_dir1,
                        self._ray_dir2,
                        wp.int32(x_s2d_off),
                        wp.int32(x_d2s_off),
                        wp.int32(dst_is_ref),
                        wp.int64(dir_bit_i64),
                        self.xforms_d,
                        wp.float64(p.max_query_m),
                        wp.float64(p.min_depth_m),
                        wp.float64(p.detect_dist_m),
                        wp.float64(p.score_scale),
                        p.slot_center,
                        wp.int32(p.slot_axis),
                        wp.int32(p.max_contacts),
                        self.slot_packed,
                        p.winding_fallback,
                    ],
                    device=self.device,
                )

            # Direction 1: A -> B (cand_count zeroed by _prep_rel_xforms_kernel)
            _launch_screen_dir(
                pa, pb, 1, p.aabb_eps_b_u, p.detect_pad_b_u, p.ray_near_b_u, p.max_ray_b_u, p.max_query_b_u
            )
            _launch_witness_dir(
                pa, pb, 1, p.scale_b_to_m, p.scale_a_to_m / p.scale_b_to_m,
                p.aabb_eps_b_u, p.ray_near_b_u, p.max_ray_b_u, p.max_query_b_u,
            )

            # Direction 2: B -> A
            self.cand_count.zero_()
            _launch_screen_dir(
                pb, pa, 0, p.aabb_eps_a_u, p.detect_pad_a_u, p.ray_near_a_u, p.max_ray_a_u, p.max_query_a_u
            )
            _launch_witness_dir(
                pb, pa, 0, p.scale_a_to_m, p.scale_b_to_m / p.scale_a_to_m,
                p.aabb_eps_a_u, p.ray_near_a_u, p.max_ray_a_u, p.max_query_a_u,
            )

            # 3. Pass 2: Emit winning exact CAD contacts straight into d.contact & d.nacon
            wp.launch(
                _batched_emit_slots_kernel,
                dim=nw * p.max_contacts,
                inputs=[
                    self.slot_packed,
                    wp.int32(p.max_contacts),
                    pa.pts_f64,
                    pa.wp_mesh.id,
                    pa.part._wp_verts_f64,
                    pa.part._wp_tris_i32,
                    pa.orig_d,
                    wp.float64(p.scale_a_to_m),
                    wp.float32(p.max_query_a_u),
                    pb.pts_f64,
                    pb.wp_mesh.id,
                    pb.part._wp_verts_f64,
                    pb.part._wp_tris_i32,
                    pb.orig_d,
                    wp.float64(p.scale_b_to_m),
                    wp.float32(p.max_query_b_u),
                    self.xforms_d,
                    p.geoms_pair,
                    wp.int32(naconmax),
                    wp.float32(p.margin_m),
                    wp.float32(p.gap_m),
                    wp.int32(p.condim),
                    p.friction_v5,
                    p.solref_v2,
                    p.solreffriction_v2,
                    p.solimp_v5,
                    wp.float32(p.adhesion),
                    c.dist,
                    c.pos,
                    c.frame,
                    c.includemargin,
                    c.friction,
                    c.solref,
                    c.solreffriction,
                    c.solimp,
                    c.dim,
                    c.geom,
                    c.efc_address,
                    c.worldid,
                    c.type,
                    c.geomcollisionid,
                    c.adhesion,
                    d.nacon,
                ],
                device=self.device,
            )

    def inspect_contacts(self, d: Any, *, managed_only: bool = True) -> ContactFilterStats:
        """Read and summarize contacts from ``mujoco_warp.Data`` (syncs device contact prefix)."""
        from .inspect import inspect_contacts

        return inspect_contacts(d, self, managed_only=managed_only)


# =============================================================================
# Top-Level Convenience API
# =============================================================================


def attach_mujoco_warp(
    mj_model: Any,
    mjw_model: Any,
    parts: Mapping[str | int, GpuBvhPart],
    pairs: Sequence[ContactPairSpec | tuple[str | int, str | int]],
    *,
    nworld: int,
    part_unit: str | float = "mm",
    max_contacts_per_pair: int = DEFAULT_MAX_CONTACTS_PER_PAIR,
    max_query_mm: float = 4.0,
    cand_cap_per_world: int = DEFAULT_CAND_CAP_PER_WORLD,
    prefer_sah_bvh: bool = True,
    suppress_native_pairs: bool = True,
    chain_existing: bool = False,
) -> RunoutMjWarpBridge:
    """Create a :class:`RunoutMjWarpBridge` and attach it to ``mjw_model`` in one call."""
    bridge = RunoutMjWarpBridge.from_model(
        mj_model,
        mjw_model,
        parts,
        pairs,
        nworld=nworld,
        part_unit=part_unit,
        max_contacts_per_pair=max_contacts_per_pair,
        max_query_mm=max_query_mm,
        cand_cap_per_world=cand_cap_per_world,
        prefer_sah_bvh=prefer_sah_bvh,
        suppress_native_pairs=suppress_native_pairs,
        bind=False,
    )
    return bridge.attach(mjw_model, chain_existing=chain_existing)
