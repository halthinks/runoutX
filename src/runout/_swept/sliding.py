"""Sliding and seating analysis, and completion of a step after free travel."""
from __future__ import annotations

import heapq
import math
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..distance import _is_chord_tangent_exempt, _pair_distance_gpu_impl, _part_pen_mode, overlap_volume_mm3
from ..kernels import _get_warp_kernels
from ..mesh_utils import _manifold3d_available
from ..part import GpuBvhPart
from ..runtime import _cpu_worker_count, _ensure_warp_module_loaded, _get_cpu_pool, warp_available
from ..types import SequenceStepResult
from .geometry import _project_part_basis, wp
from .search import _advance_free_part_gpu


def _batched_sliding_screen(
    moving_parts: list[GpuBvhPart],
    guide_part: GpuBvhPart,
    outward: np.ndarray,
    t_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Screen all `K` sliding positions in ONE GPU launch.

    Returns `(max_pen_mm [K], has_tri_crossing [K] bool)`.
    """
    n_k = int(t_vals.shape[0])
    max_pen = np.zeros(n_k, dtype=np.float64)
    has_cross = np.zeros(n_k, dtype=bool)
    if n_k == 0:
        return max_pen, has_cross

    use_gpu = (
        guide_part.device != "numpy"
        and all(m.device == guide_part.device for m in moving_parts)
        and warp_available()
        and wp is not None
    )
    if not use_gpu:
        for m in moving_parts:
            _, bm = m._get_cpu_bvh()
            bm.get_kdtree()
            _ = m.watertight
            _ = m._rep_verts_mm
            _ = m._pen_pts_mm
        _, bg = guide_part._get_cpu_bvh()
        bg.get_kdtree()
        _ = guide_part.watertight
        _ = guide_part._rep_verts_mm
        _ = guide_part._pen_pts_mm

        def _eval_slide_i(i: int) -> tuple[int, float, bool]:
            off = outward * float(t_vals[i])
            mp_i = 0.0
            hc_i = False
            for m in moving_parts:
                res = _pair_distance_gpu_impl(
                    m,
                    guide_part,
                    offset_a=off,
                    check_penetration=True,
                    max_dist_mm=1.0e-3,
                    exact=True,
                )
                if res.max_penetration_mm > mp_i:
                    mp_i = res.max_penetration_mm
                if res.has_strict_crossing:
                    hc_i = True
            return i, mp_i, hc_i

        n_w_sl = min(_cpu_worker_count(max_workers=2), n_k // 4) if n_k >= 8 else 1
        slide_pool = _get_cpu_pool(n_w_sl, max_workers=2) if n_w_sl > 1 else None
        if slide_pool is not None:
            sl_buckets: list[list[int]] = [[] for _ in range(n_w_sl)]
            for idx_s in range(n_k):
                sl_buckets[idx_s % n_w_sl].append(idx_s)

            def _eval_slide_bucket(idxs: list[int]) -> list[tuple[int, float, bool]]:
                return [_eval_slide_i(i) for i in idxs]

            for ch in slide_pool.map(_eval_slide_bucket, [b for b in sl_buckets if b]):
                for i, mp_i, hc_i in ch:
                    max_pen[i] = mp_i
                    has_cross[i] = hc_i
        else:
            for i in range(n_k):
                _, mp_i, hc_i = _eval_slide_i(i)
                max_pen[i] = mp_i
                has_cross[i] = hc_i
        return max_pen, has_cross

    dev = guide_part.device
    wt_g = bool(guide_part.watertight)
    pm_g = _part_pen_mode(guide_part, wt_g)
    if pm_g == 3 and not bool(getattr(guide_part._wp_mesh, "support_winding_number", False)):
        guide_part._upgrade_bvh_winding_number()
    wt_m_list = [bool(m.watertight) for m in moving_parts]
    k = _get_warp_kernels()
    _ensure_warp_module_loaded(k["batched_sliding_screen"], dev)
    t_wp = wp.array(np.ascontiguousarray(t_vals, dtype=np.float64), dtype=wp.float64, device=dev)
    pen_wp = wp.zeros(n_k, dtype=wp.float64, device=dev)
    cross_wp = wp.zeros(n_k, dtype=wp.int32, device=dev)
    out_vec = wp.vec3d(float(outward[0]), float(outward[1]), float(outward[2]))
    orig_g = wp.vec3d(float(guide_part.origin_mm[0]), float(guide_part.origin_mm[1]), float(guide_part.origin_mm[2]))
    g_lo = wp.vec3d(float(guide_part.aabb_min_mm[0]), float(guide_part.aabb_min_mm[1]), float(guide_part.aabb_min_mm[2]))
    g_hi = wp.vec3d(float(guide_part.aabb_max_mm[0]), float(guide_part.aabb_max_mm[1]), float(guide_part.aabb_max_mm[2]))

    for m, wt_m in zip(moving_parts, wt_m_list):
        pm_m = _part_pen_mode(m, wt_m)
        if pm_m == 3 and not bool(getattr(m._wp_mesh, "support_winding_number", False)):
            m._upgrade_bvh_winding_number()
        max_r = float(max(m.diag_mm, guide_part.diag_mm) + 1.0)
        safe_g = 4.0 * guide_part.bvh_eps_mm + 1.0e-4
        safe_m = 4.0 * m.bvh_eps_mm + 1.0e-4
        orig_m = wp.vec3d(float(m.origin_mm[0]), float(m.origin_mm[1]), float(m.origin_mm[2]))
        m_lo = wp.vec3d(float(m.aabb_min_mm[0]), float(m.aabb_min_mm[1]), float(m.aabb_min_mm[2]))
        m_hi = wp.vec3d(float(m.aabb_max_mm[0]), float(m.aabb_max_mm[1]), float(m.aabb_max_mm[2]))
        wp.launch(
            k["batched_sliding_screen"],
            dim=n_k * m.n_bvh_tris,
            inputs=[
                m._wp_verts_f64,
                m._wp_tris_i32,
                wp.int32(m.n_bvh_tris),
                out_vec,
                t_wp,
                wp.float64(1.0),
                guide_part._wp_mesh.id,
                guide_part._wp_verts_f64,
                guide_part._wp_tris_i32,
                orig_g,
                g_lo,
                g_hi,
                wp.float64(safe_g),
                wp.float32(max_r),
                wp.int32(1),
                wp.int32(pm_g),
                pen_wp,
                cross_wp,
            ],
            device=dev,
        )
        if pm_m != 0:
            wp.launch(
                k["batched_sliding_screen"],
                dim=n_k * guide_part.n_bvh_tris,
                inputs=[
                    guide_part._wp_verts_f64,
                    guide_part._wp_tris_i32,
                    wp.int32(guide_part.n_bvh_tris),
                    out_vec,
                    t_wp,
                    wp.float64(-1.0),
                    m._wp_mesh.id,
                    m._wp_verts_f64,
                    m._wp_tris_i32,
                    orig_m,
                    m_lo,
                    m_hi,
                    wp.float64(safe_m),
                    wp.float32(max_r),
                    wp.int32(0),
                    wp.int32(pm_m),
                    pen_wp,
                    cross_wp,
                ],
                device=dev,
            )

    return np.asarray(pen_wp.numpy(), dtype=np.float64), (np.asarray(cross_wp.numpy()) > 0)


def _clip_poly_2d_halfplane(
    poly: list[tuple[float, float]],
    ax: float,
    ay: float,
    c: float,
) -> list[tuple[float, float]]:
    """Clip 2D convex polygon to half-plane `ax * x + ay * y + c >= 0` (Sutherland-Hodgman)."""
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    px, py = poly[-1]
    pd = ax * px + ay * py + c
    eps = 1.0e-13
    for cx, cy in poly:
        cd = ax * cx + ay * cy + c
        if cd >= -eps:
            if pd < -eps:
                denom = pd - cd
                if abs(denom) > 1.0e-30:
                    s = pd / denom
                    out.append((px + s * (cx - px), py + s * (cy - py)))
            out.append((cx, cy))
        elif pd >= -eps:
            denom = pd - cd
            if abs(denom) > 1.0e-30:
                s = pd / denom
                out.append((px + s * (cx - px), py + s * (cy - py)))
        px, py, pd = cx, cy, cd
    return out


def _poly_area_and_centroid_2d(
    poly: list[tuple[float, float]],
) -> tuple[float, float, float]:
    """Return `(area, cx, cy)` of a 2D convex polygon (exact fan triangulation)."""
    n = len(poly)
    if n < 3:
        return 0.0, 0.0, 0.0
    a2 = 0.0
    cx = 0.0
    cy = 0.0
    x0, y0 = poly[0]
    for i in range(1, n - 1):
        x1, y1 = poly[i]
        x2, y2 = poly[i + 1]
        cr = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        a2 += cr
        cx += (x0 + x1 + x2) * cr
        cy += (y0 + y1 + y2) * cr
    area = 0.5 * abs(a2)
    if area <= 1.0e-16 or abs(a2) <= 1.0e-30:
        return 0.0, 0.0, 0.0
    inv = 1.0 / (3.0 * a2)
    return area, cx * inv, cy * inv


def _prep_sliding_tris_2d(
    part: GpuBvhPart,
    u: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
) -> dict[str, Any]:
    """Project `part` triangles into `(e1, e2, u)` and precompute axial plane equations `z(x, y)`."""
    verts = part.verts_mm
    tris = part.tris
    n_t = int(tris.shape[0])
    wt = bool(part.watertight)
    if n_t == 0:
        z0 = np.zeros(0, dtype=np.float64)
        return {"wt": wt, "n": 0, "nz": z0}
    vol_sign = -1.0 if (wt and float(part.signed_volume_mm3) < 0.0) else 1.0
    out_n = part.tri_normals * vol_sign
    nx = out_n @ e1
    ny = out_n @ e2
    nz = out_n @ u

    px = verts @ e1
    py = verts @ e2
    pz = verts @ u

    i0 = tris[:, 0]
    i1 = tris[:, 1]
    i2 = tris[:, 2]
    v0x, v1x, v2x = px[i0], px[i1], px[i2]
    v0y, v1y, v2y = py[i0], py[i1], py[i2]
    v0z, v1z, v2z = pz[i0], pz[i1], pz[i2]

    x_lo = np.minimum(v0x, np.minimum(v1x, v2x))
    x_hi = np.maximum(v0x, np.maximum(v1x, v2x))
    y_lo = np.minimum(v0y, np.minimum(v1y, v2y))
    y_hi = np.maximum(v0y, np.maximum(v1y, v2y))
    z_lo = np.minimum(v0z, np.minimum(v1z, v2z))
    z_hi = np.maximum(v0z, np.maximum(v1z, v2z))

    safe_nz = np.where(np.abs(nz) > 1.0e-12, nz, 1.0)
    gx = -nx / safe_nz
    gy = -ny / safe_nz
    gz = (nx * v0x + ny * v0y + nz * v0z) / safe_nz
    area2 = (v1x - v0x) * (v2y - v0y) - (v1y - v0y) * (v2x - v0x)

    return {
        "wt": wt,
        "n": n_t,
        "nz": nz,
        "v0x": v0x, "v0y": v0y, "v1x": v1x, "v1y": v1y, "v2x": v2x, "v2y": v2y,
        "x_lo": x_lo, "x_hi": x_hi, "y_lo": y_lo, "y_hi": y_hi, "z_lo": z_lo, "z_hi": z_hi,
        "gx": gx, "gy": gy, "gz": gz, "area2": area2,
    }


def _eval_axial_neighbor_z(
    px: float,
    py: float,
    z_ref: float,
    want_below: bool,
    data: dict[str, Any],
    sel_idx: np.ndarray,
) -> float:
    """Find nearest axial surface hit strictly below (`want_below=True`) or above `z_ref` at `(px, py)`."""
    if sel_idx.size == 0:
        return z_ref
    x_lo = data["x_lo"][sel_idx]
    x_hi = data["x_hi"][sel_idx]
    y_lo = data["y_lo"][sel_idx]
    y_hi = data["y_hi"][sel_idx]
    m = (px >= x_lo - 1.0e-11) & (px <= x_hi + 1.0e-11) & (py >= y_lo - 1.0e-11) & (py <= y_hi + 1.0e-11)
    if not np.any(m):
        return z_ref
    cand = sel_idx[m]
    v0x = data["v0x"][cand]
    v0y = data["v0y"][cand]
    v1x = data["v1x"][cand]
    v1y = data["v1y"][cand]
    v2x = data["v2x"][cand]
    v2y = data["v2y"][cand]
    a2 = data["area2"][cand]
    s0 = (v1x - v0x) * (py - v0y) - (v1y - v0y) * (px - v0x)
    s1 = (v2x - v1x) * (py - v1y) - (v2y - v1y) * (px - v1x)
    s2 = (v0x - v2x) * (py - v2y) - (v0y - v2y) * (px - v2x)
    sgn = np.where(a2 >= 0.0, 1.0, -1.0)
    tol = -1.0e-10 * np.abs(a2)
    inside = (s0 * sgn >= tol) & (s1 * sgn >= tol) & (s2 * sgn >= tol)
    if not np.any(inside):
        return z_ref
    hit = cand[inside]
    z_vals = data["gx"][hit] * px + data["gy"][hit] * py + data["gz"][hit]
    if want_below:
        below = z_vals[z_vals < z_ref - 1.0e-11]
        return float(np.max(below)) if below.size > 0 else z_ref
    above = z_vals[z_vals > z_ref + 1.0e-11]
    return float(np.min(above)) if above.size > 0 else z_ref


def _find_2d_overlapping_tri_pairs(
    a_ids: np.ndarray,
    b_ids: np.ndarray,
    m_data: dict[str, Any],
    g_data: dict[str, Any],
    ov_x0: float,
    ov_x1: float,
    ov_y0: float,
    ov_y1: float,
    reach: float,
    *,
    filter_bz0_le_az1_reach: bool = True,
) -> tuple[list[int], list[int]]:
    """Return local index lists `(pair_a, pair_b)` of strictly 2D-overlapping triangle pairs."""
    na = int(a_ids.size)
    nb = int(b_ids.size)
    if na == 0 or nb == 0:
        return [], []
    ax0, ax1 = m_data["x_lo"][a_ids], m_data["x_hi"][a_ids]
    ay0, ay1 = m_data["y_lo"][a_ids], m_data["y_hi"][a_ids]
    az0, az1 = m_data["z_lo"][a_ids], m_data["z_hi"][a_ids]
    bx0, bx1 = g_data["x_lo"][b_ids], g_data["x_hi"][b_ids]
    by0, by1 = g_data["y_lo"][b_ids], g_data["y_hi"][b_ids]
    bz0, bz1 = g_data["z_lo"][b_ids], g_data["z_hi"][b_ids]

    if na * nb <= 8192:
        ov2d = (
            (ax0[:, None] < bx1[None, :])
            & (bx0[None, :] < ax1[:, None])
            & (ay0[:, None] < by1[None, :])
            & (by0[None, :] < ay1[:, None])
        )
        if filter_bz0_le_az1_reach:
            ov2d &= bz0[None, :] <= az1[:, None] + reach + 1.0e-9
        else:
            ov2d &= bz1[None, :] >= az0[:, None] - 1.0e-9
        pa_i, pb_i = np.nonzero(ov2d)
        return pa_i.tolist(), pb_i.tolist()

    g_dim = max(4, min(64, int(math.sqrt(max(na, nb)))))
    inv_dx = float(g_dim) / max(ov_x1 - ov_x0, 1.0e-12)
    inv_dy = float(g_dim) / max(ov_y1 - ov_y0, 1.0e-12)
    cells: dict[int, list[int]] = {}
    large_b: list[int] = []
    for j in range(nb):
        ix0 = max(0, min(g_dim - 1, int((float(bx0[j]) - ov_x0) * inv_dx)))
        ix1 = max(0, min(g_dim - 1, int((float(bx1[j]) - ov_x0) * inv_dx)))
        iy0 = max(0, min(g_dim - 1, int((float(by0[j]) - ov_y0) * inv_dy)))
        iy1 = max(0, min(g_dim - 1, int((float(by1[j]) - ov_y0) * inv_dy)))
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 64:
            large_b.append(j)
        else:
            for gx_c in range(ix0, ix1 + 1):
                base = gx_c * g_dim
                for gy_c in range(iy0, iy1 + 1):
                    cells.setdefault(base + gy_c, []).append(j)
    pair_a_list: list[int] = []
    pair_b_list: list[int] = []
    for i in range(na):
        ix0 = max(0, min(g_dim - 1, int((float(ax0[i]) - ov_x0) * inv_dx)))
        ix1 = max(0, min(g_dim - 1, int((float(ax1[i]) - ov_x0) * inv_dx)))
        iy0 = max(0, min(g_dim - 1, int((float(ay0[i]) - ov_y0) * inv_dy)))
        iy1 = max(0, min(g_dim - 1, int((float(ay1[i]) - ov_y0) * inv_dy)))
        seen_j: set[int] = set()
        ax0_i, ax1_i = float(ax0[i]), float(ax1[i])
        ay0_i, ay1_i = float(ay0[i]), float(ay1[i])
        az0_m = float(az0[i]) - 1.0e-9
        az1_reach = float(az1[i]) + reach + 1.0e-9
        for j in large_b:
            if (
                ax0_i < float(bx1[j])
                and float(bx0[j]) < ax1_i
                and ay0_i < float(by1[j])
                and float(by0[j]) < ay1_i
                and (float(bz0[j]) <= az1_reach if filter_bz0_le_az1_reach else float(bz1[j]) >= az0_m)
            ):
                pair_a_list.append(i)
                pair_b_list.append(j)
        for gx_c in range(ix0, ix1 + 1):
            base = gx_c * g_dim
            for gy_c in range(iy0, iy1 + 1):
                bucket = cells.get(base + gy_c)
                if not bucket:
                    continue
                for j in bucket:
                    if j in seen_j:
                        continue
                    seen_j.add(j)
                    if (
                        ax0_i < float(bx1[j])
                        and float(bx0[j]) < ax1_i
                        and ay0_i < float(by1[j])
                        and float(by0[j]) < ay1_i
                        and (float(bz0[j]) <= az1_reach if filter_bz0_le_az1_reach else float(bz1[j]) >= az0_m)
                    ):
                        pair_a_list.append(i)
                        pair_b_list.append(j)
    return pair_a_list, pair_b_list


def _clip_tri_pair_2d(
    ia: int, ib: int, m_data: dict[str, Any], g_data: dict[str, Any]
) -> list[tuple[float, float]]:
    poly: list[tuple[float, float]] = [
        (float(m_data["v0x"][ia]), float(m_data["v0y"][ia])),
        (float(m_data["v1x"][ia]), float(m_data["v1y"][ia])),
        (float(m_data["v2x"][ia]), float(m_data["v2y"][ia])),
    ]
    b0 = (float(g_data["v0x"][ib]), float(g_data["v0y"][ib]))
    b1 = (float(g_data["v1x"][ib]), float(g_data["v1y"][ib]))
    b2 = (float(g_data["v2x"][ib]), float(g_data["v2y"][ib]))
    if float(g_data["area2"][ib]) < 0.0:
        b1, b2 = b2, b1
    for ep0, ep1 in ((b0, b1), (b1, b2), (b2, b0)):
        hx = -(ep1[1] - ep0[1])
        hy = ep1[0] - ep0[0]
        hc = -(hx * ep0[0] + hy * ep0[1])
        poly = _clip_poly_2d_halfplane(poly, hx, hy, hc)
        if len(poly) < 3:
            return []
    return poly


def _tri_overlaps_poly_2d_conservative(
    poly: list[tuple[float, float]],
    v0x: float,
    v0y: float,
    v1x: float,
    v1y: float,
    v2x: float,
    v2y: float,
    area2: float,
    tol: float,
) -> bool:
    """Conservative 2D convex-polygon vs triangle SAT overlap check (zero false negatives)."""
    n_p = len(poly)
    if n_p < 3:
        return False
    # Ensure poly is CCW for outward edge normals (dy, -dx)
    p0x, p0y = poly[0]
    p_a2 = 0.0
    for i in range(1, n_p - 1):
        p_a2 += (poly[i][0] - p0x) * (poly[i + 1][1] - p0y) - (poly[i][1] - p0y) * (poly[i + 1][0] - p0x)
    if abs(p_a2) <= 1.0e-18:
        return True
    pts_p = poly if p_a2 > 0.0 else list(reversed(poly))

    # Test poly's outward edge normals against the 3 triangle vertices
    for i in range(n_p):
        ex0, ey0 = pts_p[i]
        ex1, ey1 = pts_p[(i + 1) % n_p]
        dx = ex1 - ex0
        dy = ey1 - ey0
        elen = math.hypot(dx, dy)
        if elen <= 1.0e-15:
            continue
        thr = tol * elen
        if (
            dy * (v0x - ex0) - dx * (v0y - ey0) > thr
            and dy * (v1x - ex0) - dx * (v1y - ey0) > thr
            and dy * (v2x - ex0) - dx * (v2y - ey0) > thr
        ):
            return False

    # Degenerate triangle: cannot certify separation using its normals
    if abs(area2) <= 1.0e-18:
        return True
    if area2 < 0.0:
        v1x, v1y, v2x, v2y = v2x, v2y, v1x, v1y
    for (ex0, ey0), (ex1, ey1) in (
        ((v0x, v0y), (v1x, v1y)),
        ((v1x, v1y), (v2x, v2y)),
        ((v2x, v2y), (v0x, v0y)),
    ):
        dx = ex1 - ex0
        dy = ey1 - ey0
        elen = math.hypot(dx, dy)
        if elen <= 1.0e-15:
            continue
        thr = tol * elen
        all_out = True
        for px, py in pts_p:
            if dy * (px - ex0) - dx * (py - ey0) <= thr:
                all_out = False
                break
        if all_out:
            return False
    return True


def _max_z_hi_over_poly_2d(
    poly: list[tuple[float, float]],
    px0: float,
    px1: float,
    py0: float,
    py1: float,
    z_floor: float,
    data: dict[str, Any],
    sorted_desc_ids: np.ndarray,
    x_lo_s: np.ndarray,
    x_hi_s: np.ndarray,
    y_lo_s: np.ndarray,
    y_hi_s: np.ndarray,
    z_hi_s: np.ndarray,
    fallback_z: float,
    tol_2d: float,
) -> float:
    """Exact conservative upper bound on `z` over all faces in `sorted_desc_ids` overlapping `poly` in 2D."""
    if sorted_desc_ids.size == 0:
        return fallback_z
    m = (
        (x_hi_s >= px0 - tol_2d)
        & (x_lo_s <= px1 + tol_2d)
        & (y_hi_s >= py0 - tol_2d)
        & (y_lo_s <= py1 + tol_2d)
        & (z_hi_s >= z_floor - 1.0e-11)
    )
    if not np.any(m):
        return fallback_z
    v0x, v0y = data["v0x"], data["v0y"]
    v1x, v1y = data["v1x"], data["v1y"]
    v2x, v2y = data["v2x"], data["v2y"]
    area2 = data["area2"]
    for loc_i in np.flatnonzero(m).tolist():
        tid = int(sorted_desc_ids[loc_i])
        if _tri_overlaps_poly_2d_conservative(
            poly,
            float(v0x[tid]),
            float(v0y[tid]),
            float(v1x[tid]),
            float(v1y[tid]),
            float(v2x[tid]),
            float(v2y[tid]),
            float(area2[tid]),
            tol_2d,
        ):
            return float(z_hi_s[loc_i])
    return fallback_z


def _min_z_lo_over_poly_2d(
    poly: list[tuple[float, float]],
    px0: float,
    px1: float,
    py0: float,
    py1: float,
    z_ceil: float,
    data: dict[str, Any],
    sorted_asc_ids: np.ndarray,
    x_lo_s: np.ndarray,
    x_hi_s: np.ndarray,
    y_lo_s: np.ndarray,
    y_hi_s: np.ndarray,
    z_lo_s: np.ndarray,
    fallback_z: float,
    tol_2d: float,
) -> float:
    """Exact conservative lower bound on `z` over all faces in `sorted_asc_ids` overlapping `poly` in 2D."""
    if sorted_asc_ids.size == 0:
        return fallback_z
    m = (
        (x_hi_s >= px0 - tol_2d)
        & (x_lo_s <= px1 + tol_2d)
        & (y_hi_s >= py0 - tol_2d)
        & (y_lo_s <= py1 + tol_2d)
        & (z_lo_s <= z_ceil + 1.0e-11)
    )
    if not np.any(m):
        return fallback_z
    v0x, v0y = data["v0x"], data["v0y"]
    v1x, v1y = data["v1x"], data["v1y"]
    v2x, v2y = data["v2x"], data["v2y"]
    area2 = data["area2"]
    for loc_i in np.flatnonzero(m).tolist():
        tid = int(sorted_asc_ids[loc_i])
        if _tri_overlaps_poly_2d_conservative(
            poly,
            float(v0x[tid]),
            float(v0y[tid]),
            float(v1x[tid]),
            float(v1y[tid]),
            float(v2x[tid]),
            float(v2y[tid]),
            float(area2[tid]),
            tol_2d,
        ):
            return float(z_lo_s[loc_i])
    return fallback_z


def _analyze_continuous_sliding_events_cpu(
    moving_parts: list[GpuBvhPart],
    guide_part: GpuBvhPart,
    u: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    reach: float,
) -> tuple[
    list[float],
    list[tuple[float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
]:
    """Continuous FP64 sliding-guide event finder + sound Reynolds-transport Lipschitz bounds.

    Returns ``(probes, active_intervals, up_terms, dn_terms)`` where:
    - ``probes`` contains exact critical vertex/face-coincidence and midpoint times in ``[0, reach]``.
    - ``active_intervals`` contains merged disjoint intervals in ``[0, reach]`` where volume overlap > 0
      is geometrically possible (derived conservatively over all 2D-overlapping face extents without
      truncating via sampled opposing-face estimates).
    - ``up_terms`` / ``dn_terms`` contain ``(t_lo, t_hi, area_2d)`` tuples bounding ``+V'(t)`` and ``-V'(t)``
      via Reynolds transport across every active ``(A_front, B_back)`` and ``(A_back, B_front)`` pair.
    """
    if reach <= 0.0 or guide_part.n_tris == 0:
        return [], [], [], []

    g_data = _prep_sliding_tris_2d(guide_part, u, e1, e2)
    wt_g = bool(g_data["wt"])
    g_nz = g_data["nz"]
    g_back_all = np.flatnonzero(g_nz < -1.0e-7) if wt_g else np.flatnonzero(np.abs(g_nz) > 1.0e-7)
    if g_back_all.size == 0:
        return [], [], [], []
    g_front_all = np.flatnonzero(g_nz > 1.0e-7) if wt_g else np.zeros(0, dtype=np.int32)
    g_z_global_min = float(g_data["z_lo"].min())
    g_z_global_max = float(g_data["z_hi"].max())

    # Pre-sort guide opposing faces by axial extent for O(1)-break conservative 2D overlap queries
    if g_front_all.size > 0:
        gf_desc = g_front_all[np.argsort(-g_data["z_hi"][g_front_all])]
        gf_desc_x0 = g_data["x_lo"][gf_desc]
        gf_desc_x1 = g_data["x_hi"][gf_desc]
        gf_desc_y0 = g_data["y_lo"][gf_desc]
        gf_desc_y1 = g_data["y_hi"][gf_desc]
        gf_desc_z1 = g_data["z_hi"][gf_desc]
    else:
        gf_desc = np.zeros(0, dtype=np.int32)
        gf_desc_x0 = gf_desc_x1 = gf_desc_y0 = gf_desc_y1 = gf_desc_z1 = np.zeros(0, dtype=np.float64)

    gb_asc = g_back_all[np.argsort(g_data["z_lo"][g_back_all])]
    gb_asc_x0 = g_data["x_lo"][gb_asc]
    gb_asc_x1 = g_data["x_hi"][gb_asc]
    gb_asc_y0 = g_data["y_lo"][gb_asc]
    gb_asc_y1 = g_data["y_hi"][gb_asc]
    gb_asc_z0 = g_data["z_lo"][gb_asc]

    raw_active: list[tuple[float, float]] = []
    up_terms: list[tuple[float, float, float]] = []
    dn_terms: list[tuple[float, float, float]] = []
    raw_probes: list[float] = []

    for m_part in moving_parts:
        if m_part.n_tris == 0:
            continue
        m_data = _prep_sliding_tris_2d(m_part, u, e1, e2)
        wt_m = bool(m_data["wt"])
        m_nz = m_data["nz"]
        m_front_all = np.flatnonzero(m_nz > 1.0e-7) if wt_m else np.flatnonzero(np.abs(m_nz) > 1.0e-7)
        if m_front_all.size == 0:
            continue
        m_back_all = np.flatnonzero(m_nz < -1.0e-7) if wt_m else np.zeros(0, dtype=np.int32)
        m_z_global_min = float(m_data["z_lo"].min())
        both_wt_pair = wt_m and wt_g
        tol_2d = 1.0e-10 * max(1.0, float(m_part.diag_mm), float(guide_part.diag_mm))

        if m_back_all.size > 0:
            mb_asc = m_back_all[np.argsort(m_data["z_lo"][m_back_all])]
            mb_asc_x0 = m_data["x_lo"][mb_asc]
            mb_asc_x1 = m_data["x_hi"][mb_asc]
            mb_asc_y0 = m_data["y_lo"][mb_asc]
            mb_asc_y1 = m_data["y_hi"][mb_asc]
            mb_asc_z0 = m_data["z_lo"][mb_asc]
        else:
            mb_asc = np.zeros(0, dtype=np.int32)
            mb_asc_x0 = mb_asc_x1 = mb_asc_y0 = mb_asc_y1 = mb_asc_z0 = np.zeros(0, dtype=np.float64)

        # 1) (m_front, g_back) pairs: entry events, conservative active intervals, and +V'(t) Lipschitz terms
        mx_lo, mx_hi = m_data["x_lo"][m_front_all], m_data["x_hi"][m_front_all]
        my_lo, my_hi = m_data["y_lo"][m_front_all], m_data["y_hi"][m_front_all]
        mz_hi = m_data["z_hi"][m_front_all]

        gx_lo, gx_hi = g_data["x_lo"][g_back_all], g_data["x_hi"][g_back_all]
        gy_lo, gy_hi = g_data["y_lo"][g_back_all], g_data["y_hi"][g_back_all]
        gz_lo = g_data["z_lo"][g_back_all]

        ov_x0 = max(float(mx_lo.min()), float(gx_lo.min()))
        ov_x1 = min(float(mx_hi.max()), float(gx_hi.max()))
        ov_y0 = max(float(my_lo.min()), float(gy_lo.min()))
        ov_y1 = min(float(my_hi.max()), float(gy_hi.max()))
        if ov_x1 <= ov_x0 or ov_y1 <= ov_y0:
            continue

        m_keep = (
            (mx_hi > ov_x0)
            & (mx_lo < ov_x1)
            & (my_hi > ov_y0)
            & (my_lo < ov_y1)
            & (mz_hi + reach >= float(gz_lo.min()) - 1.0e-9)
        )
        g_keep = (
            (gx_hi > ov_x0)
            & (gx_lo < ov_x1)
            & (gy_hi > ov_y0)
            & (gy_lo < ov_y1)
            & (gz_lo <= float(mz_hi.max()) + reach + 1.0e-9)
        )
        if not np.any(m_keep) or not np.any(g_keep):
            continue

        a_ids = m_front_all[m_keep]
        b_ids = g_back_all[g_keep]
        pair_a_list, pair_b_list = _find_2d_overlapping_tri_pairs(
            a_ids, b_ids, m_data, g_data, ov_x0, ov_x1, ov_y0, ov_y1, reach, filter_bz0_le_az1_reach=True
        )
        if not pair_a_list:
            continue

        mgx, mgy, mgz = m_data["gx"], m_data["gy"], m_data["gz"]
        ggx, ggy, ggz = g_data["gx"], g_data["gy"], g_data["gz"]

        for loc_a, loc_b in zip(pair_a_list, pair_b_list):
            ia = int(a_ids[loc_a])
            ib = int(b_ids[loc_b])
            poly = _clip_tri_pair_2d(ia, ib, m_data, g_data)
            if len(poly) < 3:
                continue

            dx_t = float(ggx[ib] - mgx[ia])
            dy_t = float(ggy[ib] - mgy[ia])
            dc_t = float(ggz[ib] - mgz[ia])
            poly_le = _clip_poly_2d_halfplane(poly, -dx_t, -dy_t, reach - dc_t)
            area_le, px_le, py_le = _poly_area_and_centroid_2d(poly_le)
            if area_le <= 1.0e-14:
                continue

            poly_pos = _clip_poly_2d_halfplane(poly_le, dx_t, dy_t, dc_t)
            area_pos, px_pos, py_pos = _poly_area_and_centroid_2d(poly_pos)
            px_c, py_c = (px_pos, py_pos) if area_pos > 1.0e-14 else (px_le, py_le)

            za_c = float(mgx[ia]) * px_c + float(mgy[ia]) * py_c + float(mgz[ia])
            zb_c = float(ggx[ib]) * px_c + float(ggy[ib]) * py_c + float(ggz[ib])

            # Exact affine extrema of z_a, z_b, and (z_b - z_a) over all vertices of poly_le
            px0_p = float("inf")
            px1_p = -float("inf")
            py0_p = float("inf")
            py1_p = -float("inf")
            za_min = float("inf")
            za_max = -float("inf")
            zb_min = float("inf")
            zb_max = -float("inf")
            t_fb_min = float("inf")
            t_fb_max = -float("inf")
            for vx, vy in poly_le:
                if vx < px0_p:
                    px0_p = vx
                if vx > px1_p:
                    px1_p = vx
                if vy < py0_p:
                    py0_p = vy
                if vy > py1_p:
                    py1_p = vy
                za_v = float(mgx[ia]) * vx + float(mgy[ia]) * vy + float(mgz[ia])
                zb_v = float(ggx[ib]) * vx + float(ggy[ib]) * vy + float(ggz[ib])
                if za_v < za_min:
                    za_min = za_v
                if za_v > za_max:
                    za_max = za_v
                if zb_v < zb_min:
                    zb_min = zb_v
                if zb_v > zb_max:
                    zb_max = zb_v
                t_fb_v = zb_v - za_v
                if t_fb_v < t_fb_min:
                    t_fb_min = t_fb_v
                if t_fb_v > t_fb_max:
                    t_fb_max = t_fb_v

            # Sound conservative opposing-face axial extents across the ENTIRE 2D footprint of poly_le
            # (never truncated by sampling vertices/centroid, so interior far-side bosses are never missed)
            if wt_g:
                b_front_hi = _max_z_hi_over_poly_2d(
                    poly_le,
                    px0_p,
                    px1_p,
                    py0_p,
                    py1_p,
                    zb_min,
                    g_data,
                    gf_desc,
                    gf_desc_x0,
                    gf_desc_x1,
                    gf_desc_y0,
                    gf_desc_y1,
                    gf_desc_z1,
                    g_z_global_max,
                    tol_2d,
                )
            else:
                b_front_hi = zb_max
            if wt_m:
                a_back_lo = _min_z_lo_over_poly_2d(
                    poly_le,
                    px0_p,
                    px1_p,
                    py0_p,
                    py1_p,
                    za_max,
                    m_data,
                    mb_asc,
                    mb_asc_x0,
                    mb_asc_x1,
                    mb_asc_y0,
                    mb_asc_y1,
                    mb_asc_z0,
                    m_z_global_min,
                    tol_2d,
                )
            else:
                a_back_lo = za_min

            act_lo = max(0.0, t_fb_min)
            act_hi = min(reach, b_front_hi - a_back_lo)
            if act_hi > act_lo + 1.0e-11:
                raw_active.append((act_lo, act_hi))
                up_lo = max(0.0, t_fb_min)
                up_hi = min(reach, b_front_hi - za_min)
                if up_hi > up_lo - 1.0e-12:
                    up_terms.append((up_lo, up_hi, float(area_le)))

                # Heuristic exact event probes (centroid/vertex crossings + opposing-extent coincidences);
                # continuous soundness is guaranteed independently by the conservative active_ivs + B&B certifier.
                a_back_c = _eval_axial_neighbor_z(px_c, py_c, za_c, True, m_data, m_back_all) if wt_m else za_c
                d_front_c = _eval_axial_neighbor_z(px_c, py_c, zb_c, False, g_data, g_front_all) if wt_g else zb_c
                t_bb_min = zb_c - a_back_c
                t_bb_max = zb_c - a_back_c
                for vx, vy in poly_le:
                    vx_in = vx + 1.0e-7 * (px_le - vx)
                    vy_in = vy + 1.0e-7 * (py_le - vy)
                    za_in = float(mgx[ia]) * vx_in + float(mgy[ia]) * vy_in + float(mgz[ia])
                    zb_v = float(ggx[ib]) * vx + float(ggy[ib]) * vy + float(ggz[ib])
                    ab_v = _eval_axial_neighbor_z(vx_in, vy_in, za_in, True, m_data, m_back_all) if wt_m else za_in
                    t_bb_v = zb_v - ab_v
                    if t_bb_v < t_bb_min:
                        t_bb_min = t_bb_v
                    if t_bb_v > t_bb_max:
                        t_bb_max = t_bb_v
                t_lo_c = max(0.0, zb_c - za_c)
                t_hi_c = min(reach, d_front_c - a_back_c)
                cands = [
                    0.5 * (t_lo_c + t_hi_c) if t_hi_c > t_lo_c else 0.5 * (act_lo + act_hi),
                    0.5 * (act_lo + act_hi),
                    zb_c - a_back_c,
                    d_front_c - za_c,
                    b_front_hi - za_c,
                    b_front_hi - za_min,
                    zb_c - a_back_lo,
                    t_bb_min,
                    t_bb_max,
                    t_fb_min,
                    t_fb_max,
                ]
                for tc in cands:
                    if 0.0 <= tc <= reach:
                        raw_probes.append(float(tc))
            elif (not both_wt_pair) and (0.0 <= zb_c - za_c <= reach):
                raw_probes.append(float(zb_c - za_c))

        # 2) (m_back, g_front) pairs: -V'(t) Lipschitz terms + union into active intervals
        if both_wt_pair and m_back_all.size > 0 and g_front_all.size > 0:
            mbx_lo, mbx_hi = m_data["x_lo"][m_back_all], m_data["x_hi"][m_back_all]
            mby_lo, mby_hi = m_data["y_lo"][m_back_all], m_data["y_hi"][m_back_all]
            mbz_lo, mbz_hi = m_data["z_lo"][m_back_all], m_data["z_hi"][m_back_all]

            gfx_lo, gfx_hi = g_data["x_lo"][g_front_all], g_data["x_hi"][g_front_all]
            gfy_lo, gfy_hi = g_data["y_lo"][g_front_all], g_data["y_hi"][g_front_all]
            gfz_hi = g_data["z_hi"][g_front_all]

            dx0 = max(float(mbx_lo.min()), float(gfx_lo.min()))
            dx1 = min(float(mbx_hi.max()), float(gfx_hi.max()))
            dy0 = max(float(mby_lo.min()), float(gfy_lo.min()))
            dy1 = min(float(mby_hi.max()), float(gfy_hi.max()))
            if dx1 > dx0 and dy1 > dy0:
                mb_keep = (
                    (mbx_hi > dx0)
                    & (mbx_lo < dx1)
                    & (mby_hi > dy0)
                    & (mby_lo < dy1)
                    & (mbz_lo <= float(gfz_hi.max()) + 1.0e-9)
                    & (mbz_hi + reach >= g_z_global_min - 1.0e-9)
                )
                gf_keep = (
                    (gfx_hi > dx0)
                    & (gfx_lo < dx1)
                    & (gfy_hi > dy0)
                    & (gfy_lo < dy1)
                    & (gfz_hi >= float(mbz_lo.min()) - 1.0e-9)
                )
                if np.any(mb_keep) and np.any(gf_keep):
                    ba_ids = m_back_all[mb_keep]
                    fb_ids = g_front_all[gf_keep]
                    pa_dn, pb_dn = _find_2d_overlapping_tri_pairs(
                        ba_ids, fb_ids, m_data, g_data, dx0, dx1, dy0, dy1, reach, filter_bz0_le_az1_reach=False
                    )
                    for loc_a, loc_b in zip(pa_dn, pb_dn):
                        ia = int(ba_ids[loc_a])
                        ib = int(fb_ids[loc_b])
                        poly_dn = _clip_tri_pair_2d(ia, ib, m_data, g_data)
                        if len(poly_dn) < 3:
                            continue
                        # Only points with z_g_front - z_m_back >= 0 can exit at t >= 0
                        dx_d = float(ggx[ib] - mgx[ia])
                        dy_d = float(ggy[ib] - mgy[ia])
                        dc_d = float(ggz[ib] - mgz[ia])
                        poly_dn = _clip_poly_2d_halfplane(poly_dn, dx_d, dy_d, dc_d)
                        area_dn, _, _ = _poly_area_and_centroid_2d(poly_dn)
                        if area_dn <= 1.0e-14:
                            continue
                        px0_d = float("inf")
                        px1_d = -float("inf")
                        py0_d = float("inf")
                        py1_d = -float("inf")
                        za_max_d = -float("inf")
                        zb_max_d = -float("inf")
                        t_dn_hi = -float("inf")
                        for vx, vy in poly_dn:
                            if vx < px0_d:
                                px0_d = vx
                            if vx > px1_d:
                                px1_d = vx
                            if vy < py0_d:
                                py0_d = vy
                            if vy > py1_d:
                                py1_d = vy
                            za_v = float(mgx[ia]) * vx + float(mgy[ia]) * vy + float(mgz[ia])
                            zb_v = float(ggx[ib]) * vx + float(ggy[ib]) * vy + float(ggz[ib])
                            if za_v > za_max_d:
                                za_max_d = za_v
                            if zb_v > zb_max_d:
                                zb_max_d = zb_v
                            hi_v = zb_v - za_v
                            if hi_v > t_dn_hi:
                                t_dn_hi = hi_v
                        b_back_lo = _min_z_lo_over_poly_2d(
                            poly_dn,
                            px0_d,
                            px1_d,
                            py0_d,
                            py1_d,
                            zb_max_d,
                            g_data,
                            gb_asc,
                            gb_asc_x0,
                            gb_asc_x1,
                            gb_asc_y0,
                            gb_asc_y1,
                            gb_asc_z0,
                            g_z_global_min,
                            tol_2d,
                        )
                        d_lo = max(0.0, b_back_lo - za_max_d)
                        d_hi = min(reach, t_dn_hi)
                        if d_hi > d_lo - 1.0e-12:
                            dn_terms.append((d_lo, d_hi, float(area_dn)))
                            if d_hi > d_lo + 1.0e-11:
                                raw_active.append((d_lo, d_hi))
                                for tc in (d_lo, 0.5 * (d_lo + d_hi), d_hi):
                                    if 0.0 <= tc <= reach:
                                        raw_probes.append(float(tc))

    # Merge overlapping active intervals into sorted disjoint maximal intervals
    active_intervals: list[tuple[float, float]] = []
    if raw_active:
        raw_active.sort()
        cur_lo, cur_hi = raw_active[0]
        for lo_i, hi_i in raw_active[1:]:
            if lo_i <= cur_hi + 1.0e-9:
                if hi_i > cur_hi:
                    cur_hi = hi_i
            else:
                active_intervals.append((cur_lo, cur_hi))
                cur_lo, cur_hi = lo_i, hi_i
        active_intervals.append((cur_lo, cur_hi))

    # Deduplicate exact critical event probes (keeping all distinct face/vertex events)
    probes: list[float] = []
    if raw_probes:
        raw_probes.sort()
        last_pt = -1.0
        for tp in raw_probes:
            if tp - last_pt > 1.0e-7:
                probes.append(tp)
                last_pt = tp
        if len(probes) > 512:
            # Preserve exact endpoints + evenly distributed critical events; branch-and-bound certifies gaps
            idx_keep = np.unique(np.linspace(0, len(probes) - 1, 512, dtype=np.int32))
            probes = [probes[int(k)] for k in idx_keep]
    return probes, active_intervals, up_terms, dn_terms


def _find_continuous_sliding_events_cpu(
    moving_parts: list[GpuBvhPart],
    guide_part: GpuBvhPart,
    u: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    reach: float,
) -> list[float]:
    """Exact FP64 continuous event finder for sliding-guide interference along `+t * u` on `[0, reach]`.

    Eliminates discrete-step tunneling through arbitrarily thin retaining lips or localized flanges
    while generating zero event probes for flush tangential sliding walls (`|n · u| == 0`).
    """
    probes, _, _, _ = _analyze_continuous_sliding_events_cpu(
        moving_parts, guide_part, u, e1, e2, reach
    )
    return probes


def _check_flush_seat_lift(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    u: np.ndarray,
    end_t: float,
    min_clearance_mm: float,
    max_evaluations: int,
) -> tuple[bool, float, int]:
    """Return `(is_valid_flush_seat, lift_gap_mm, extra_evals)` for a part seated flush at t=0.

    When `min_clearance_mm > 0` and a part starts in flush contact with its seat at `t = 0`
    (`d(0) <= 1e-5`), cleanly lifts off along `u` without physical collision across `(0, min_clearance_mm]`,
    and achieves `d(min_clearance_mm) >= min_clearance_mm`, treat the `[0, min_clearance_mm]`
    lift-off as a valid seating window (still subject to the `t = 0` exact overlap check).
    """
    req = float(min_clearance_mm)
    if req <= 0.0 or end_t > req + max(1.0e-5, 1.0e-4 * req):
        return False, 0.0, 0
    zero_off = np.zeros(3, dtype=np.float64)
    d0 = float("inf")
    for m in moving_parts:
        r0 = _pair_distance_gpu_impl(
            m,
            placed_part,
            offset_a=zero_off,
            check_penetration=False,
            max_dist_mm=1.0e-4,
            exact=True,
        )
        if r0.min_distance_mm < d0:
            d0 = r0.min_distance_mm
    if d0 > 1.0e-5:
        return False, 0.0, 1

    off_req = u * req
    d_req = float("inf")
    for m in moving_parts:
        r_req = _pair_distance_gpu_impl(
            m,
            placed_part,
            offset_a=off_req,
            check_penetration=False,
            max_dist_mm=d_req if math.isfinite(d_req) else None,
            exact=True,
        )
        if r_req.min_distance_mm < d_req:
            d_req = r_req.min_distance_mm
    if d_req < req - 1.0e-6:
        return False, d_req, 2

    col_state, _, col_gap, col_ev = _advance_free_part_gpu(
        moving_parts,
        placed_part,
        u,
        max(1.0e-5, req),
        1.0e-5,
        1.0e-6,
        min(max_evaluations, 2000),
        seating_window_mm=1.0e-6,
    )
    if col_state != "clear":
        return False, col_gap, 2 + col_ev
    return True, d_req, 2 + col_ev


def _exact_gap_at_t(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    u: np.ndarray,
    t_val: float,
    max_dist_mm: float | None = None,
) -> float:
    off_v = u * float(t_val)
    best = float("inf") if max_dist_mm is None else float(max_dist_mm)
    for m in moving_parts:
        r = _pair_distance_gpu_impl(
            m,
            placed_part,
            offset_a=off_v,
            check_penetration=False,
            max_dist_mm=best if math.isfinite(best) else None,
            exact=True,
        )
        if r.min_distance_mm < best:
            best = r.min_distance_mm
    return best


def _finish_step_post_free(
    *,
    t0: float,
    moving_t: tuple[str, ...],
    placed_t: tuple[str, ...],
    out_tuple: tuple[float, float, float],
    u: np.ndarray,
    e1_rh: np.ndarray,
    e2_rh: np.ndarray,
    moving_parts: list[GpuBvhPart],
    free_names: list[str],
    guides: list[str],
    parts_map: Mapping[str, GpuBvhPart],
    m_bounds: tuple[float, float, float, float, float, float],
    eff_travel: float,
    travel_mm: float,
    allowance: float,
    min_clearance_mm: float,
    sliding_step_mm: float | None,
    max_evaluations: int,
    overlap_tol_mm3: float,
    chord_penetration_guard: bool,
    active_dev: str,
    total_evals: int,
    gpu_evals: int,
    overall_min_gap: float,
    worst_fail: tuple[str, str, float, float] | None,
    need_t0_names: list[str],
) -> SequenceStepResult:
    """Shared post-swept finalization: failure formatting, t=0 overlap check, and sliding guides."""
    if worst_fail is not None:
        bname, state, fail_t, gap = worst_fail
        if state == "stopped":
            collided = gap <= 1.0e-5
            if (not collided) and min_clearance_mm > 0.0 and bname in parts_map:
                # Distinguish true physical collision (d <= 1e-5) on [1e-5, fail_t] from pure clearance violation
                col_state, col_t, col_gap, col_ev = _advance_free_part_gpu(
                    moving_parts,
                    parts_map[bname],
                    u,
                    max(1.0e-5, float(fail_t)),
                    1.0e-5,
                    1.0e-6,
                    min(max_evaluations, 2000),
                    seating_window_mm=1.0e-6,
                )
                total_evals += col_ev
                if active_dev != "numpy" and col_ev > 0:
                    gpu_evals += col_ev
                if col_state == "stopped" and col_gap <= 1.0e-5:
                    collided = True
                    fail_t = col_t
                    gap = col_gap
                else:
                    # Keep reported (gap, fail_t) strictly consistent: gap must equal the
                    # exact distance at fail_t across CPU, NumPy, and CUDA backends.
                    b_part = parts_map[bname]
                    t_hi_chk = max(0.0, float(fail_t))
                    t_col_chk = max(0.0, min(float(col_t), t_hi_chk))
                    d_hi_chk = _exact_gap_at_t(moving_parts, b_part, u, t_hi_chk)
                    best_t, best_d = t_hi_chk, d_hi_chk
                    for t_cand in (t_col_chk, 0.0):
                        if abs(t_cand - best_t) <= 1.0e-12:
                            continue
                        d_cand = _exact_gap_at_t(moving_parts, b_part, u, t_cand)
                        if d_cand < best_d - 1.0e-9:
                            best_t, best_d = t_cand, d_cand
                    if col_gap < best_d - 1.0e-5 and t_hi_chk > 1.0e-9:
                        # Minimum gap occurred strictly inside (0, t_hi_chk); refine deterministically
                        lo_s, hi_s = 0.0, t_hi_chk
                        for n_pts in (33, 17, 17):
                            ts_grid = np.linspace(lo_s, hi_s, n_pts, dtype=np.float64)
                            for tv in ts_grid.tolist():
                                dv = _exact_gap_at_t(moving_parts, b_part, u, tv, max_dist_mm=best_d + 1.0e-4)
                                if dv < best_d - 1.0e-9 or (abs(dv - best_d) <= 1.0e-9 and tv > best_t):
                                    best_t, best_d = tv, dv
                            step_g = (hi_s - lo_s) / float(max(1, n_pts - 1))
                            lo_s = max(0.0, best_t - step_g)
                            hi_s = min(t_hi_chk, best_t + step_g)
                            if (hi_s - lo_s) <= 1.0e-6:
                                break
                    fail_t = best_t
                    gap = best_d
            reason = "blocked" if collided else "clearance"
            note = (
                f"stopped by {bname} at {fail_t:.4f} mm from final position"
                if collided
                else f"gap to {bname} is {gap:.4f} mm at {fail_t:.4f} mm (< {min_clearance_mm:g} mm)"
            )
        else:
            reason = "unresolved"
            note = f"not certified within {max_evaluations} evaluations against {bname} (at {fail_t:.4f} mm)"
        return SequenceStepResult(
            passed=False,
            status="fail",
            reason=reason,
            moving=moving_t,
            placed=placed_t,
            outward=out_tuple,
            blocked_by=bname,
            min_gap_mm=gap,
            failure_t_mm=fail_t,
            certified_travel_mm=0.0,
            n_evals=total_evals,
            gpu_evals=gpu_evals,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            note=note,
        )

    has_m3d = _manifold3d_available()
    final_overlaps: dict[str, float] = dict.fromkeys(free_names, 0.0)
    if need_t0_names:
        zero_off = np.zeros(3, dtype=np.float64)
        for pname in need_t0_names:
            p_placed = parts_map[pname]
            vol = 0.0
            pen_fail_no_m3d = False
            pen_depth_no_m3d = 0.0
            for m in moving_parts:
                pd0 = _pair_distance_gpu_impl(
                    m,
                    p_placed,
                    offset_a=zero_off,
                    check_penetration=True,
                    max_dist_mm=1.0e-4,
                    exact=True,
                )
                both_wt_0 = bool(m.watertight) and bool(p_placed.watertight)
                min_ov_0 = float(
                    np.min(
                        np.minimum(m.aabb_max_mm, p_placed.aabb_max_mm)
                        - np.maximum(m.aabb_min_mm, p_placed.aabb_min_mm)
                    )
                )
                is_bvh_pen_0 = (pd0.max_penetration_mm > 0.0) or pd0.has_strict_crossing
                shallow_0 = (
                    both_wt_0
                    and (min_ov_0 > 0.0)
                    and (pd0.min_distance_mm <= 1.0e-9)
                )
                if not (is_bvh_pen_0 or shallow_0):
                    continue
                if has_m3d and both_wt_0:
                    ov0 = overlap_volume_mm3(m, p_placed)
                    if not math.isfinite(ov0):
                        pen_fail_no_m3d = True
                        pen_depth_no_m3d = max(pen_depth_no_m3d, float(pd0.max_penetration_mm))
                    elif (
                        chord_penetration_guard
                        and ov0 > overlap_tol_mm3
                        and _is_chord_tangent_exempt(
                            m,
                            p_placed,
                            max_penetration_mm=pd0.max_penetration_mm,
                            chord_penetration_guard=chord_penetration_guard,
                            overlap_mm3=ov0,
                            overlap_tol_mm3=overlap_tol_mm3,
                            use_boolean_thickness=True,
                        )
                    ):
                        continue
                    else:
                        vol += ov0
                elif is_bvh_pen_0:
                    if _is_chord_tangent_exempt(
                        m,
                        p_placed,
                        max_penetration_mm=pd0.max_penetration_mm,
                        chord_penetration_guard=chord_penetration_guard,
                        overlap_mm3=None,
                        overlap_tol_mm3=overlap_tol_mm3,
                        use_boolean_thickness=False,
                    ):
                        continue
                    pen_fail_no_m3d = True
                    pen_depth_no_m3d = max(pen_depth_no_m3d, float(pd0.max_penetration_mm))
            final_overlaps[pname] = vol
            if vol > overlap_tol_mm3 or pen_fail_no_m3d:
                note_ov = (
                    f"final position penetrates {pname} (penetration={pen_depth_no_m3d:.4g} mm)"
                    if pen_fail_no_m3d
                    else f"final position overlaps {pname} by {vol:.4g} mm3"
                )
                return SequenceStepResult(
                    passed=False,
                    status="fail",
                    reason="overlap",
                    moving=moving_t,
                    placed=placed_t,
                    outward=out_tuple,
                    blocked_by=pname,
                    min_gap_mm=0.0,
                    failure_t_mm=0.0,
                    final_overlap_mm3=final_overlaps,
                    certified_travel_mm=0.0,
                    n_evals=total_evals,
                    gpu_evals=gpu_evals,
                    wall_ms=(time.perf_counter() - t0) * 1.0e3,
                    note=note_ov,
                )

    step_s: float | None = None
    if guides:
        mx0, mx1, my0, my1, ms0, ms1 = m_bounds
        length = max(ms1 - ms0, 1.0e-3)
        step_s = float(sliding_step_mm) if sliding_step_mm is not None else (length / 8.0)
        if not (math.isfinite(step_s) and step_s > 0.0):
            raise ValueError(f"sliding_step_mm must be finite and > 0, got {step_s}")
        reach = float(travel_mm)
        for gname in guides:
            gp = _project_part_basis(parts_map[gname], e1_rh, e2_rh, u)
            reach = max(reach, gp[5] - ms0 + 1.0)
        n_steps = int(math.ceil(reach / step_s))
        base_t_samples = np.array(
            [min(k * step_s, reach) for k in range(n_steps, -1, -1)],
            dtype=np.float64,
        )
        if base_t_samples.size > 1:
            keep_m = np.empty(base_t_samples.size, dtype=bool)
            keep_m[0] = True
            keep_m[1:] = np.abs(np.diff(base_t_samples)) > 1.0e-12
            base_t_samples = base_t_samples[keep_m]

        for g_idx, gname in enumerate(guides):
            gpart = parts_map[gname]
            gp = _project_part_basis(gpart, e1_rh, e2_rh, u)
            # Note: use canonical e1_rh/e2_rh bounds for moving group too
            mp_g = [_project_part_basis(m, e1_rh, e2_rh, u) for m in moving_parts]
            gmx0 = min(p[0] for p in mp_g)
            gmx1 = max(p[1] for p in mp_g)
            gmy0 = min(p[2] for p in mp_g)
            gmy1 = max(p[3] for p in mp_g)
            ov_x = min(gmx1, gp[1]) - max(gmx0, gp[0])
            ov_y = min(gmy1, gp[3]) - max(gmy0, gp[2])
            span_z = min(
                max(p[5] for p in mp_g) - min(p[4] for p in mp_g),
                gp[5] - gp[4],
            )
            if (
                ov_x <= 0.0
                or ov_y <= 0.0
                or (ov_x * ov_y * max(0.0, span_z) < 0.5 * float(overlap_tol_mm3))
            ):
                if overall_min_gap == float("inf"):
                    overall_min_gap = 0.0
                continue

            # Continuous event-driven probe augmentation + sound Reynolds-transport volume bounds
            event_t_vals, active_ivs, up_terms, dn_terms = _analyze_continuous_sliding_events_cpu(
                moving_parts, gpart, u, e1_rh, e2_rh, reach
            )
            if event_t_vals:
                raw_pairs = [(float(tv), False) for tv in base_t_samples.tolist()] + [
                    (float(tv), True) for tv in event_t_vals
                ]
                raw_pairs.sort(key=lambda item: item[0], reverse=True)
                merged_t: list[float] = []
                merged_ev: list[bool] = []
                for tv, is_ev_p in raw_pairs:
                    if merged_t and abs(merged_t[-1] - tv) <= 1.0e-12:
                        if is_ev_p:
                            merged_ev[-1] = True
                    else:
                        merged_t.append(tv)
                        merged_ev.append(is_ev_p)
                t_samples = np.asarray(merged_t, dtype=np.float64)
                is_event_arr = np.asarray(merged_ev, dtype=bool)
            else:
                t_samples = base_t_samples
                is_event_arr = np.zeros(t_samples.size, dtype=bool)

            pen_arr, cross_arr = _batched_sliding_screen(moving_parts, gpart, u, t_samples)
            total_evals += int(t_samples.size)
            if active_dev != "numpy" and t_samples.size > 0:
                gpu_evals += 1
            chord_tol = (
                max((0.5 * (m.chord_deflection_mm + gpart.chord_deflection_mm) for m in moving_parts), default=0.0)
                if chord_penetration_guard
                else 0.0
            )
            evaluated_vols: dict[float, float] = {}
            cand_idx = np.flatnonzero((pen_arr > 1.0e-5) | cross_arr | is_event_arr)
            for idx in cand_idx.tolist():
                at = float(t_samples[idx])
                pen_at = float(pen_arr[idx])
                is_cr = bool(cross_arr[idx])
                is_ev = bool(is_event_arr[idx])
                off_vec = u * at
                vol = 0.0
                open_or_err_fail = False
                fail_pen_depth = pen_at
                for m in moving_parts:
                    both_wt_g = bool(m.watertight) and bool(gpart.watertight)
                    if has_m3d and both_wt_g:
                        ov_m = overlap_volume_mm3(m, gpart, offset_a_mm=off_vec)
                        if not math.isfinite(ov_m):
                            open_or_err_fail = True
                        elif (
                            chord_penetration_guard
                            and ov_m > overlap_tol_mm3
                            and _is_chord_tangent_exempt(
                                m,
                                gpart,
                                max_penetration_mm=pen_at,
                                chord_penetration_guard=chord_penetration_guard,
                                offset_a_mm=off_vec,
                                overlap_mm3=ov_m,
                                overlap_tol_mm3=overlap_tol_mm3,
                                use_boolean_thickness=True,
                            )
                        ):
                            continue
                        else:
                            vol += ov_m
                    else:
                        if pen_at > 1.0e-5 or is_cr or is_ev:
                            r_ev = _pair_distance_gpu_impl(
                                m,
                                gpart,
                                offset_a=off_vec,
                                check_penetration=True,
                                max_dist_mm=1.0e-4,
                                exact=True,
                            )
                            if r_ev.is_penetrating:
                                if not _is_chord_tangent_exempt(
                                    m,
                                    gpart,
                                    max_penetration_mm=r_ev.max_penetration_mm,
                                    chord_penetration_guard=chord_penetration_guard,
                                    offset_a_mm=off_vec,
                                    overlap_mm3=None,
                                    overlap_tol_mm3=overlap_tol_mm3,
                                    use_boolean_thickness=False,
                                ):
                                    open_or_err_fail = True
                                    fail_pen_depth = max(fail_pen_depth, float(r_ev.max_penetration_mm))
                if not open_or_err_fail:
                    evaluated_vols[at] = vol
                failed_slide = open_or_err_fail or (vol > overlap_tol_mm3)
                if failed_slide:
                    note_sl = (
                        f"penetrates sliding guide {gname} at {at:.4f} mm "
                        f"(penetration={fail_pen_depth:.4g} mm, step {step_s:g} mm)"
                        if open_or_err_fail
                        else f"overlaps sliding guide {gname} by {vol:.4g} mm3 at {at:.4f} mm "
                        f"(step {step_s:g} mm)"
                    )
                    return SequenceStepResult(
                        passed=False,
                        status="fail",
                        reason="blocked",
                        moving=moving_t,
                        placed=placed_t,
                        outward=out_tuple,
                        blocked_by=gname,
                        min_gap_mm=0.0,
                        failure_t_mm=at,
                        final_overlap_mm3=final_overlaps,
                        sliding=tuple(guides),
                        sliding_step_mm=step_s,
                        certified_travel_mm=0.0,
                        n_evals=total_evals,
                        gpu_evals=gpu_evals,
                        wall_ms=(time.perf_counter() - t0) * 1.0e3,
                        note=note_sl,
                    )

            # Sound continuous branch-and-bound overlap-volume certificate over every active interval:
            # guarantees max_{t in [0, reach]} V(t) <= overlap_tol_mm3 before returning a continuous pass.
            all_wt_guide = has_m3d and bool(gpart.watertight) and all(bool(m.watertight) for m in moving_parts)
            if all_wt_guide and active_ivs:
                def _eval_slide_vol(t_val: float) -> tuple[float, bool]:
                    nonlocal total_evals
                    cached_v = evaluated_vols.get(t_val)
                    if cached_v is not None:
                        return cached_v, False
                    total_evals += 1
                    ov_vec = u * t_val
                    v_sum = 0.0
                    for m_p in moving_parts:
                        ov_p = overlap_volume_mm3(m_p, gpart, offset_a_mm=ov_vec)
                        if not math.isfinite(ov_p):
                            return float("nan"), True
                        v_sum += ov_p
                    if v_sum > overlap_tol_mm3 and chord_tol > 0.0:
                        chord_exempt = True
                        for m_p in moving_parts:
                            r_cg = _pair_distance_gpu_impl(
                                m_p,
                                gpart,
                                offset_a=ov_vec,
                                check_penetration=True,
                                max_dist_mm=1.0e-4,
                                exact=True,
                            )
                            if r_cg.has_strict_crossing or r_cg.max_penetration_mm > chord_tol:
                                chord_exempt = False
                                break
                        if chord_exempt:
                            v_sum = 0.0
                    evaluated_vols[t_val] = v_sum
                    return v_sum, False

                def _lip_bound(a_t: float, b_t: float, va_t: float, vb_t: float) -> tuple[float, float]:
                    dt_iv = b_t - a_t
                    if dt_iv <= 0.0:
                        return max(va_t, vb_t), a_t
                    l_up = 0.0
                    for lo_u, hi_u, ar_u in up_terms:
                        if hi_u >= a_t - 1.0e-12 and lo_u <= b_t + 1.0e-12:
                            l_up += ar_u
                    l_dn = 0.0
                    for lo_d, hi_d, ar_d in dn_terms:
                        if hi_d >= a_t - 1.0e-12 and lo_d <= b_t + 1.0e-12:
                            l_dn += ar_d
                    if l_up <= 0.0 and l_dn <= 0.0:
                        return max(va_t, vb_t), 0.5 * (a_t + b_t)
                    if l_up <= 0.0:
                        return va_t, a_t
                    if l_dn <= 0.0:
                        return vb_t, b_t
                    t_star = (vb_t - va_t + l_up * a_t + l_dn * b_t) / (l_up + l_dn)
                    if t_star <= a_t:
                        return va_t, a_t
                    if t_star >= b_t:
                        return vb_t, b_t
                    return va_t + l_up * (t_star - a_t), t_star

                bnb_heap: list[tuple[float, float, float, float, float, float]] = []
                for iv_lo, iv_hi in active_ivs:
                    pts_in = sorted(
                        {iv_lo, iv_hi}
                        | {t_e for t_e in evaluated_vols if iv_lo <= t_e <= iv_hi}
                    )
                    vals_in: list[float] = []
                    for tp in pts_in:
                        vp, is_err = _eval_slide_vol(tp)
                        if is_err or vp > overlap_tol_mm3:
                            note_sl = (
                                f"penetrates sliding guide {gname} at {tp:.4f} mm (manifold fail-closed)"
                                if is_err
                                else f"overlaps sliding guide {gname} by {vp:.4g} mm3 at {tp:.4f} mm "
                                f"(step {step_s:g} mm)"
                            )
                            return SequenceStepResult(
                                passed=False,
                                status="fail",
                                reason="blocked",
                                moving=moving_t,
                                placed=placed_t,
                                outward=out_tuple,
                                blocked_by=gname,
                                min_gap_mm=0.0,
                                failure_t_mm=tp,
                                final_overlap_mm3=final_overlaps,
                                sliding=tuple(guides),
                                sliding_step_mm=step_s,
                                certified_travel_mm=0.0,
                                n_evals=total_evals,
                                gpu_evals=gpu_evals,
                                wall_ms=(time.perf_counter() - t0) * 1.0e3,
                                note=note_sl,
                            )
                        vals_in.append(vp)
                    for k_seg in range(len(pts_in) - 1):
                        a_t, b_t = pts_in[k_seg], pts_in[k_seg + 1]
                        va_t, vb_t = vals_in[k_seg], vals_in[k_seg + 1]
                        v_ub, t_st = _lip_bound(a_t, b_t, va_t, vb_t)
                        if v_ub > overlap_tol_mm3:
                            heapq.heappush(bnb_heap, (-v_ub, a_t, b_t, va_t, vb_t, t_st))

                max_bnb_evals = min(max(256, int(max_evaluations) // 10), 512)
                bnb_done = 0
                while bnb_heap and bnb_done < max_bnb_evals:
                    neg_ub, a_t, b_t, va_t, vb_t, t_st = heapq.heappop(bnb_heap)
                    if -neg_ub <= overlap_tol_mm3:
                        bnb_heap.clear()
                        break
                    span_ab = b_t - a_t
                    if span_ab <= 1.0e-12:
                        continue
                    t_mid = min(max(t_st, a_t + 0.15 * span_ab), b_t - 0.15 * span_ab)
                    v_mid, is_err = _eval_slide_vol(t_mid)
                    bnb_done += 1
                    if is_err or v_mid > overlap_tol_mm3:
                        note_sl = (
                            f"penetrates sliding guide {gname} at {t_mid:.4f} mm (manifold fail-closed)"
                            if is_err
                            else f"overlaps sliding guide {gname} by {v_mid:.4g} mm3 at {t_mid:.4f} mm "
                            f"(step {step_s:g} mm)"
                        )
                        return SequenceStepResult(
                            passed=False,
                            status="fail",
                            reason="blocked",
                            moving=moving_t,
                            placed=placed_t,
                            outward=out_tuple,
                            blocked_by=gname,
                            min_gap_mm=0.0,
                            failure_t_mm=t_mid,
                            final_overlap_mm3=final_overlaps,
                            sliding=tuple(guides),
                            sliding_step_mm=step_s,
                            certified_travel_mm=0.0,
                            n_evals=total_evals,
                            gpu_evals=gpu_evals,
                            wall_ms=(time.perf_counter() - t0) * 1.0e3,
                            note=note_sl,
                        )
                    ub_l, ts_l = _lip_bound(a_t, t_mid, va_t, v_mid)
                    if ub_l > overlap_tol_mm3:
                        heapq.heappush(bnb_heap, (-ub_l, a_t, t_mid, va_t, v_mid, ts_l))
                    ub_r, ts_r = _lip_bound(t_mid, b_t, v_mid, vb_t)
                    if ub_r > overlap_tol_mm3:
                        heapq.heappush(bnb_heap, (-ub_r, t_mid, b_t, v_mid, vb_t, ts_r))

                if bnb_heap and -bnb_heap[0][0] > overlap_tol_mm3:
                    worst_ub = -bnb_heap[0][0]
                    worst_t = bnb_heap[0][5]
                    return SequenceStepResult(
                        passed=False,
                        status="fail",
                        reason="unresolved",
                        moving=moving_t,
                        placed=placed_t,
                        outward=out_tuple,
                        blocked_by=gname,
                        min_gap_mm=0.0,
                        failure_t_mm=worst_t,
                        final_overlap_mm3=final_overlaps,
                        sliding=tuple(guides),
                        sliding_step_mm=step_s,
                        certified_travel_mm=0.0,
                        n_evals=total_evals,
                        gpu_evals=gpu_evals,
                        wall_ms=(time.perf_counter() - t0) * 1.0e3,
                        note=(
                            f"sliding guide {gname} continuous overlap volume bound "
                            f"({worst_ub:.4g} mm3) not certified <= {overlap_tol_mm3:g} mm3 "
                            f"near t={worst_t:.4f} mm"
                        ),
                    )
            if overall_min_gap == float("inf"):
                overall_min_gap = 0.0

    return SequenceStepResult(
        passed=True,
        status="pass",
        reason="",
        moving=moving_t,
        placed=placed_t,
        outward=out_tuple,
        blocked_by=None,
        min_gap_mm=overall_min_gap if math.isfinite(overall_min_gap) else None,
        failure_t_mm=None,
        final_overlap_mm3=final_overlaps,
        sliding=tuple(guides),
        sliding_step_mm=step_s,
        certified_travel_mm=eff_travel - allowance,
        n_evals=total_evals,
        gpu_evals=gpu_evals,
        wall_ms=(time.perf_counter() - t0) * 1.0e3,
    )
