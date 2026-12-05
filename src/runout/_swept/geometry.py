"""Swept state, weld normalization, and axis-space bounds and broadphase."""
from __future__ import annotations

import math
import threading
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..kernels_swept import _SweptGpuState, _get_swept_gpu_state, _get_swept_kernels
from ..mesh_utils import _orthonormal_basis_from_z
from ..part import GpuBvhPart
from ..runtime import _ensure_warp_module_loaded, warp_available

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]


_CPU_SWEPT_STATE_LOCAL = threading.local()


def _get_swept_state(dev: str) -> Any:
    """Return shared GPU state on CUDA or per-thread isolated state on Warp CPU."""
    if str(dev).startswith("cuda"):
        return _get_swept_gpu_state(dev)
    st = getattr(_CPU_SWEPT_STATE_LOCAL, "state", None)
    if st is None or st.device != dev:
        st = _SweptGpuState(dev)
        _CPU_SWEPT_STATE_LOCAL.state = st
    return st


# Weak caches keyed by GpuBvhPart -> {(geom_version, canonical_axis_key): ...}
# Avoids mutating GpuBvhPart while automatically invalidating on transform/geometry updates.
_PART_AXIS_CACHE_LOCK = threading.Lock()
_PART_AXIS_AABB_CACHE: weakref.WeakKeyDictionary[
    GpuBvhPart, dict[tuple[int, tuple[float, float, float]], tuple[float, float, float, float, float, float]]
] = weakref.WeakKeyDictionary()
_PART_AXIS_RADIAL_CACHE: weakref.WeakKeyDictionary[
    GpuBvhPart, dict[tuple[int, tuple[float, float, float]], tuple[float, float, float, float]]
] = weakref.WeakKeyDictionary()


def _names_tuple(val: Any) -> tuple[str, ...]:
    if isinstance(val, str):
        return (val,)
    return tuple(str(x) for x in val)


def _validate_welds(
    welds: Sequence[Sequence[str]] | None, parts: Mapping[str, GpuBvhPart]
) -> list[tuple[str, str]]:
    if welds is None:
        return []
    out: list[tuple[str, str]] = []
    for w in welds:
        if not isinstance(w, (list, tuple)) or len(w) != 2:
            raise ValueError("welds must be a sequence of (part_a, part_b) pairs")
        a, b = str(w[0]), str(w[1])
        if a == b or a not in parts or b not in parts:
            raise ValueError(f"Invalid weld pair ({a!r}, {b!r})")
        out.append((a, b))
    return out


def _split_weld(
    moving: tuple[str, ...], welds: list[tuple[str, str]]
) -> tuple[str, str] | None:
    mset = set(moving)
    for a, b in welds:
        if (a in mset) != (b in mset):
            return (a, b) if a in mset else (b, a)
    return None


def _swept_f32_margin(qa: GpuBvhPart, qb: GpuBvhPart, scene_scale: float) -> float:
    """Conservative FP32 screening margin consistent with exact distance kernels."""
    return max(1.0e-3, 2.0 * (qa.bvh_eps_mm + qb.bvh_eps_mm) + 5.0e-6 * scene_scale)


def _swept_pass_margin(thresh: float) -> float:
    """Exact inclusive clearance threshold (`min_gap_mm >= min_clearance_mm`)."""
    return float(thresh)


def _canonical_axis_basis(
    u: np.ndarray,
) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Canonicalize undirected axis ±u so +u and -u share 2D transverse projections & radial bounds.

    Returns ``(canon_key, u_canon, e1_c, e2_c, sign, e1_rh, e2_rh)`` where ``(e1_rh, e2_rh, u)``
    is a right-handed orthonormal basis and ``(e1_c, e2_c)`` is the canonical transverse plane.
    """
    sign = 1.0
    for c in (float(u[0]), float(u[1]), float(u[2])):
        if abs(c) > 1.0e-12:
            sign = 1.0 if c > 0.0 else -1.0
            break
    u_canon = u if sign > 0.0 else -u
    canon_key = (
        round(float(u_canon[0]), 12) + 0.0,
        round(float(u_canon[1]), 12) + 0.0,
        round(float(u_canon[2]), 12) + 0.0,
    )
    e1_c, e2_c, _ = _orthonormal_basis_from_z(u_canon)
    e1_rh = e1_c
    e2_rh = e2_c if sign > 0.0 else -e2_c
    return canon_key, u_canon, e1_c, e2_c, sign, e1_rh, e2_rh


def _cardinal_axis_proj(axis: np.ndarray) -> tuple[int, float] | None:
    """If unit `axis` is cardinal (±X/±Y/±Z), return `(index, sign)`, else `None`."""
    ax0 = abs(float(axis[0]))
    ax1 = abs(float(axis[1]))
    ax2 = abs(float(axis[2]))
    if ax0 >= ax1 and ax0 >= ax2:
        idx, val, other_max = 0, float(axis[0]), max(ax1, ax2)
    elif ax1 >= ax2:
        idx, val, other_max = 1, float(axis[1]), max(ax0, ax2)
    else:
        idx, val, other_max = 2, float(axis[2]), max(ax0, ax1)
    if other_max <= 1.0e-14 and abs(abs(val) - 1.0) <= 1.0e-14:
        return idx, (1.0 if val > 0.0 else -1.0)
    return None


def _project_part_basis(
    part: GpuBvhPart, e1: np.ndarray, e2: np.ndarray, u: np.ndarray
) -> tuple[float, float, float, float, float, float]:
    """Return `(x_min, x_max, y_min, y_max, s_min, s_max)` of `part.verts_mm` in `(e1, e2, u)`."""
    c1 = _cardinal_axis_proj(e1)
    c2 = _cardinal_axis_proj(e2)
    cu = _cardinal_axis_proj(u)
    if c1 is not None and c2 is not None and cu is not None:
        lo = part.aabb_min_mm
        hi = part.aabb_max_mm
        i1, s1 = c1
        i2, s2 = c2
        iu, su = cu
        x0, x1 = (float(lo[i1]), float(hi[i1])) if s1 > 0.0 else (float(-hi[i1]), float(-lo[i1]))
        y0, y1 = (float(lo[i2]), float(hi[i2])) if s2 > 0.0 else (float(-hi[i2]), float(-lo[i2]))
        u0, u1 = (float(lo[iu]), float(hi[iu])) if su > 0.0 else (float(-hi[iu]), float(-lo[iu]))
        return x0, x1, y0, y1, u0, u1
    v = part.verts_mm
    px = v @ e1
    py = v @ e2
    ps = v @ u
    return (
        float(px.min()),
        float(px.max()),
        float(py.min()),
        float(py.max()),
        float(ps.min()),
        float(ps.max()),
    )


def _get_parts_axis_aabb(
    parts_list: Sequence[GpuBvhPart],
    canon_key: tuple[float, float, float],
    e1_c: np.ndarray,
    e2_c: np.ndarray,
    u_canon: np.ndarray,
) -> np.ndarray:
    """Return `(N, 6)` FP64 array `[x0, x1, y0, y1, s0_c, s1_c]` in canonical basis (cached)."""
    n_p = len(parts_list)
    out = np.empty((n_p, 6), dtype=np.float64)
    c1 = _cardinal_axis_proj(e1_c)
    c2 = _cardinal_axis_proj(e2_c)
    cu = _cardinal_axis_proj(u_canon)
    if c1 is not None and c2 is not None and cu is not None:
        i1, s1 = c1
        i2, s2 = c2
        iu, su = cu
        if n_p == 0:
            return out
        lo_all = np.array([p.aabb_min_mm for p in parts_list], dtype=np.float64)
        hi_all = np.array([p.aabb_max_mm for p in parts_list], dtype=np.float64)
        if s1 > 0.0:
            out[:, 0] = lo_all[:, i1]
            out[:, 1] = hi_all[:, i1]
        else:
            out[:, 0] = -hi_all[:, i1]
            out[:, 1] = -lo_all[:, i1]
        if s2 > 0.0:
            out[:, 2] = lo_all[:, i2]
            out[:, 3] = hi_all[:, i2]
        else:
            out[:, 2] = -hi_all[:, i2]
            out[:, 3] = -lo_all[:, i2]
        if su > 0.0:
            out[:, 4] = lo_all[:, iu]
            out[:, 5] = hi_all[:, iu]
        else:
            out[:, 4] = -hi_all[:, iu]
            out[:, 5] = -lo_all[:, iu]
        return out

    for idx, p in enumerate(parts_list):
        ckey = (p._geom_version, canon_key)
        with _PART_AXIS_CACHE_LOCK:
            pmap = _PART_AXIS_AABB_CACHE.get(p)
            val = None if pmap is None else pmap.get(ckey)
        if val is None:
            val = _project_part_basis(p, e1_c, e2_c, u_canon)
            with _PART_AXIS_CACHE_LOCK:
                pmap = _PART_AXIS_AABB_CACHE.get(p)
                if pmap is None:
                    pmap = {}
                    _PART_AXIS_AABB_CACHE[p] = pmap
                pmap[ckey] = val
        out[idx, :] = val
    return out


def _min_r_tris_2d_cpu(pts2: np.ndarray, tris: np.ndarray, cx: float, cy: float) -> float:
    """Exact FP64 minimum 2D distance from `(cx, cy)` to any triangle in `(pts2, tris)`."""
    ctr = np.array([cx, cy], dtype=np.float64)
    a = pts2[tris[:, 0]] - ctr
    b = pts2[tris[:, 1]] - ctr
    d = pts2[tris[:, 2]] - ctr
    area2 = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
    c0 = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    c1 = b[:, 0] * d[:, 1] - b[:, 1] * d[:, 0]
    c2 = d[:, 0] * a[:, 1] - d[:, 1] * a[:, 0]
    inside = (np.abs(area2) > 1.0e-18) & (
        ((c0 >= 0.0) & (c1 >= 0.0) & (c2 >= 0.0)) | ((c0 <= 0.0) & (c1 <= 0.0) & (c2 <= 0.0))
    )
    if np.any(inside):
        return 0.0

    def _seg_d2(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        e = p1 - p0
        ee = e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1]
        t = np.where(
            ee > 1.0e-30,
            np.clip(-(p0[:, 0] * e[:, 0] + p0[:, 1] * e[:, 1]) / np.maximum(ee, 1.0e-30), 0.0, 1.0),
            0.0,
        )
        qx = p0[:, 0] + t * e[:, 0]
        qy = p0[:, 1] + t * e[:, 1]
        return qx * qx + qy * qy

    d2 = np.minimum(_seg_d2(a, b), np.minimum(_seg_d2(b, d), _seg_d2(d, a)))
    return max(0.0, math.sqrt(max(0.0, float(d2.min()))) - 1.0e-12)


def _ensure_parts_radial_bounds(
    parts_list: Sequence[GpuBvhPart],
    canon_key: tuple[float, float, float],
    e1_c: np.ndarray,
    e2_c: np.ndarray,
    u_canon: np.ndarray,
) -> dict[GpuBvhPart, tuple[float, float, float, float]]:
    """Compute/cache exact FP64 `(cx, cy, r_min, r_max)` around each part's projected center.

    100% mathematically sound: `r_max` is exact max distance from `(cx, cy)` to any vertex (+1e-12);
    `r_min` is exact min 2D distance from `(cx, cy)` to any triangle surface (-1e-12, clamped >= 0).
    """
    out: dict[GpuBvhPart, tuple[float, float, float, float]] = {}
    misses_gpu: dict[str, list[tuple[GpuBvhPart, float, float]]] = {}
    misses_cpu: list[tuple[GpuBvhPart, float, float]] = []
    wp_ready = (
        any(p.device != "numpy" for p in parts_list)
        and wp is not None
        and warp_available()
    )

    for p in parts_list:
        if p in out:
            continue
        ckey = (p._geom_version, canon_key)
        with _PART_AXIS_CACHE_LOCK:
            pmap = _PART_AXIS_RADIAL_CACHE.get(p)
            val = None if pmap is None else pmap.get(ckey)
        if val is not None:
            out[p] = val
            continue
        cx = float(p.origin_mm[0] * e1_c[0] + p.origin_mm[1] * e1_c[1] + p.origin_mm[2] * e1_c[2])
        cy = float(p.origin_mm[0] * e2_c[0] + p.origin_mm[1] * e2_c[1] + p.origin_mm[2] * e2_c[2])
        if wp_ready and p.device != "numpy" and p._wp_orig_verts_f64 is not None and p._wp_orig_tris_i32 is not None:
            misses_gpu.setdefault(p.device, []).append((p, cx, cy))
        else:
            misses_cpu.append((p, cx, cy))

    if misses_gpu:
        ks = _get_swept_kernels()
        e1_d = wp.vec3d(float(e1_c[0]), float(e1_c[1]), float(e1_c[2]))
        e2_d = wp.vec3d(float(e2_c[0]), float(e2_c[1]), float(e2_c[2]))
        u_d = wp.vec3d(float(u_canon[0]), float(u_canon[1]), float(u_canon[2]))
        for dev, dev_misses in misses_gpu.items():
            n_m = len(dev_misses)
            _ensure_warp_module_loaded(ks["init_radial_f64"], dev)
            st = _get_swept_state(dev)
            with st.lock:
                st.ensure_radial(n_m)
                n_streams = st.ensure_streams(min(16, n_m))
                use_ms = n_streams > 1
                main_stream = wp.get_stream(dev) if use_ms else None
                wp.launch(
                    ks["init_radial_f64"],
                    dim=n_m,
                    inputs=[st.batch_radial_f64],
                    device=dev,
                    stream=main_stream,
                )
                if use_ms:
                    main_stream.record_event(st.init_event)
                    for s in range(n_streams):
                        st.streams[s].wait_event(st.init_event)
                for idx, (p, cx, cy) in enumerate(dev_misses):
                    cur_stream = st.streams[idx % n_streams] if use_ms else None
                    wp.launch(
                        ks["part_radial_bounds_f64"],
                        dim=int(p.tris.shape[0]),
                        inputs=[
                            p._wp_orig_verts_f64,
                            p._wp_orig_tris_i32,
                            e1_d,
                            e2_d,
                            u_d,
                            wp.float64(cx),
                            wp.float64(cy),
                            wp.int32(0),
                            st.batch_radial_f64,
                            wp.int32(idx * 8),
                        ],
                        device=dev,
                        stream=cur_stream,
                    )
                if use_ms:
                    for s in range(n_streams):
                        st.streams[s].record_event(st.done_events[s])
                        main_stream.wait_event(st.done_events[s])
                raw = np.array(st.batch_radial_f64.numpy()[: n_m * 8], dtype=np.float64, copy=True).reshape(n_m, 8)
            for idx, (p, cx, cy) in enumerate(dev_misses):
                rmax = math.sqrt(max(0.0, float(raw[idx, 6]))) + 1.0e-12
                rmin = max(0.0, math.sqrt(max(0.0, float(raw[idx, 7]))) - 1.0e-12)
                rec = (cx, cy, rmin, rmax)
                out[p] = rec
                with _PART_AXIS_CACHE_LOCK:
                    pmap = _PART_AXIS_RADIAL_CACHE.get(p)
                    if pmap is None:
                        pmap = {}
                        _PART_AXIS_RADIAL_CACHE[p] = pmap
                    pmap[(p._geom_version, canon_key)] = rec

    for p, cx, cy in misses_cpu:
        v = p.verts_mm
        px = v @ e1_c
        py = v @ e2_c
        rmax = float(np.hypot(px - cx, py - cy).max()) + 1.0e-12
        pts2 = np.column_stack([px, py])
        rmin = _min_r_tris_2d_cpu(pts2, p.tris, cx, cy)
        rec = (cx, cy, rmin, rmax)
        out[p] = rec
        with _PART_AXIS_CACHE_LOCK:
            pmap = _PART_AXIS_RADIAL_CACHE.get(p)
            if pmap is None:
                pmap = {}
                _PART_AXIS_RADIAL_CACHE[p] = pmap
            pmap[(p._geom_version, canon_key)] = rec

    return out


def _aabb_proj_bounds_centered(
    part: GpuBvhPart, axis: np.ndarray
) -> tuple[float, float]:
    """Conservative O(1) projection bounds of `part` AABB in `part.origin_mm`-centered frame."""
    lo = part.aabb_min_mm - part.origin_mm
    hi = part.aabb_max_mm - part.origin_mm
    c = 0.5 * (lo + hi)
    h = 0.5 * (hi - lo)
    center_p = float(c[0] * axis[0] + c[1] * axis[1] + c[2] * axis[2])
    half_p = float(abs(axis[0]) * h[0] + abs(axis[1]) * h[1] + abs(axis[2]) * h[2])
    return center_p - half_p, center_p + half_p


def _broadphase_free_step(
    moving_parts: list[GpuBvhPart],
    free_names: list[str],
    parts_map: Mapping[str, GpuBvhPart],
    u: np.ndarray,
    travel_mm: float,
    min_clearance_mm: float,
    *,
    all_aabb_arr: np.ndarray | None = None,
    part_to_idx: Mapping[str, int] | None = None,
    moving_t: tuple[str, ...] | None = None,
    radial_arr: np.ndarray | None = None,
    radial_by_part: Mapping[GpuBvhPart, tuple[float, float, float, float]] | None = None,
    is_cad_arr: np.ndarray | None = None,
    canon_info: tuple[tuple[float, float, float], np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray] | None = None,
) -> tuple[
    float,  # eff_travel
    float,  # culled_min_gap
    list[str],  # need_t0_names (culled pairs with gap <= allowance + 1e-7)
    list[tuple[float, str, float]],  # active_free: (d_perp_sort, pname, t_enter)
    tuple[float, float, float, float, float, float],  # (mx0, mx1, my0, my1, ms0, ms1)
    np.ndarray,  # e1_rh
    np.ndarray,  # e2_rh
]:
    """Vectorized 3D-sound broadphase (AABB + optional exact FP64 2D disk/annulus) for one step.

    Guarantees exact 3D lower-bound distance `hypot(d_perp_tight, max(0, ms0 - ps1))` for all
    culled pairs so axially disjoint parts never underreport `min_gap_mm`.
    """
    if canon_info is None:
        canon_info = _canonical_axis_basis(u)
    canon_key, u_canon, e1_c, e2_c, sign, e1_rh, e2_rh = canon_info

    req_clr = max(float(min_clearance_mm), 0.0)
    seating_stop = 0.0 if req_clr > 0.0 else 1.0e-5
    clear_thresh = req_clr + 1.0e-6

    if all_aabb_arr is not None and part_to_idx is not None and moving_t is not None:
        m_idx_list = [part_to_idx[n] for n in moving_t]
        m_rows = all_aabb_arr[m_idx_list]
    else:
        m_idx_list = None
        m_rows = _get_parts_axis_aabb(moving_parts, canon_key, e1_c, e2_c, u_canon)

    mx0 = float(m_rows[:, 0].min())
    mx1 = float(m_rows[:, 1].max())
    my0 = float(m_rows[:, 2].min())
    my1 = float(m_rows[:, 3].max())
    if sign > 0.0:
        ms0 = float(m_rows[:, 4].min())
        ms1 = float(m_rows[:, 5].max())
    else:
        ms0 = float(-m_rows[:, 5].max())
        ms1 = float(-m_rows[:, 4].min())

    if not free_names:
        return float(travel_mm), float("inf"), [], [], (mx0, mx1, my0, my1, ms0, ms1), e1_rh, e2_rh

    if all_aabb_arr is not None and part_to_idx is not None:
        f_idx = np.fromiter((part_to_idx[n] for n in free_names), dtype=np.intp, count=len(free_names))
        p_rows = all_aabb_arr[f_idx]
        free_parts = None
    else:
        f_idx = None
        free_parts = [parts_map[n] for n in free_names]
        p_rows = _get_parts_axis_aabb(free_parts, canon_key, e1_c, e2_c, u_canon)

    px0 = p_rows[:, 0]
    px1 = p_rows[:, 1]
    py0 = p_rows[:, 2]
    py1 = p_rows[:, 3]
    if sign > 0.0:
        ps1 = p_rows[:, 5]
    else:
        ps1 = -p_rows[:, 4]

    eff_travel = max(float(travel_mm), float(np.max(ps1)) - ms0 + 1.0)

    dx = np.maximum(0.0, np.maximum(mx0 - px1, px0 - mx1))
    dy = np.maximum(0.0, np.maximum(my0 - py1, py0 - my1))
    d_perp = np.hypot(dx, dy)
    d_ax = np.maximum(0.0, ms0 - ps1)
    ax_disjoint = ms0 >= (ps1 - 1.0e-9)
    perp_disjoint = d_perp > clear_thresh

    # Level-1 exact FP64 2D disk & radial-annulus cull on surviving CAD pairs (> 256 tris)
    rad_mask = (~perp_disjoint) & ((~ax_disjoint) | (d_ax <= clear_thresh + 1.0e-3))
    if len(moving_parts) == 1 and moving_parts[0].n_bvh_tris > 256 and np.any(rad_mask):
        if f_idx is not None and radial_arr is not None and is_cad_arr is not None and m_idx_list is not None:
            cad_local = np.flatnonzero(rad_mask & is_cad_arr[f_idx])
            if cad_local.size > 0:
                m_row_rad = radial_arr[m_idx_list[0]]
                mcx, mcy, mrmin, mrmax = float(m_row_rad[0]), float(m_row_rad[1]), float(m_row_rad[2]), float(m_row_rad[3])
                p_rad = radial_arr[f_idx[cad_local]]
                pcx = p_rad[:, 0]
                pcy = p_rad[:, 1]
                prmin = p_rad[:, 2]
                prmax = p_rad[:, 3]
                idx_np = cad_local
            else:
                idx_np = None
        else:
            if free_parts is None:
                free_parts = [parts_map[n] for n in free_names]
            cand_idx = np.flatnonzero(rad_mask)
            cad_idx = [int(k) for k in cand_idx.tolist() if free_parts[int(k)].n_bvh_tris > 256]
            if cad_idx:
                m0 = moving_parts[0]
                if radial_by_part is None:
                    need_parts = [m0] + [free_parts[k] for k in cad_idx]
                    rad_map = _ensure_parts_radial_bounds(need_parts, canon_key, e1_c, e2_c, u_canon)
                else:
                    rad_map = radial_by_part
                mcx, mcy, mrmin, mrmax = rad_map[m0]
                idx_np = np.array(cad_idx, dtype=np.intp)
                pcx = np.empty(idx_np.size, dtype=np.float64)
                pcy = np.empty(idx_np.size, dtype=np.float64)
                prmin = np.empty(idx_np.size, dtype=np.float64)
                prmax = np.empty(idx_np.size, dtype=np.float64)
                for j, k in enumerate(cad_idx):
                    c_x, c_y, r_mn, r_mx = rad_map[free_parts[k]]
                    pcx[j] = c_x
                    pcy[j] = c_y
                    prmin[j] = r_mn
                    prmax[j] = r_mx
            else:
                idx_np = None

        if idx_np is not None:
            dc = np.hypot(mcx - pcx, mcy - pcy)
            d_disk = np.maximum(0.0, dc - mrmax - prmax)
            rm_from_cp = np.minimum(
                mrmax + dc,
                np.hypot(
                    np.maximum(np.abs(mx0 - pcx), np.abs(mx1 - pcx)),
                    np.maximum(np.abs(my0 - pcy), np.abs(my1 - pcy)),
                ),
            )
            rp_from_cm = np.minimum(
                prmax + dc,
                np.hypot(
                    np.maximum(np.abs(px0[idx_np] - mcx), np.abs(px1[idx_np] - mcx)),
                    np.maximum(np.abs(py0[idx_np] - mcy), np.abs(py1[idx_np] - mcy)),
                ),
            )
            d_hole_p = np.maximum(0.0, prmin - rm_from_cp)
            d_hole_m = np.maximum(0.0, mrmin - rp_from_cm)
            d_m_aabb_to_cp = np.hypot(
                np.maximum(0.0, np.maximum(mx0 - pcx, pcx - mx1)),
                np.maximum(0.0, np.maximum(my0 - pcy, pcy - my1)),
            )
            d_p_aabb_to_cm = np.hypot(
                np.maximum(0.0, np.maximum(px0[idx_np] - mcx, mcx - px1[idx_np])),
                np.maximum(0.0, np.maximum(py0[idx_np] - mcy, mcy - py1[idx_np])),
            )
            d_ext_p = np.maximum(0.0, d_m_aabb_to_cp - prmax)
            d_ext_m = np.maximum(0.0, d_p_aabb_to_cm - mrmax)

            d_perp_rad = np.maximum(
                np.maximum(d_disk, np.maximum(d_hole_p, d_hole_m)),
                np.maximum(d_ext_p, d_ext_m),
            )
            d_perp[idx_np] = np.maximum(d_perp[idx_np], d_perp_rad)
            perp_disjoint = d_perp > clear_thresh

    d_3d_lb = np.hypot(d_perp, d_ax)
    behind_clear = (ax_disjoint & (d_3d_lb > clear_thresh)) if req_clr > 0.0 else ax_disjoint
    culled_mask = behind_clear | perp_disjoint
    culled_min_gap = float(d_3d_lb[culled_mask].min()) if np.any(culled_mask) else float("inf")

    # Only non-axial-disjoint culled pairs with d_3d_lb <= seating_stop + 1e-7 need t=0 overlap check
    need_t0_idx = np.flatnonzero(perp_disjoint & (~ax_disjoint) & (d_3d_lb <= seating_stop + 1.0e-7))
    need_t0_names = [free_names[int(k)] for k in need_t0_idx.tolist()]

    active_free: list[tuple[float, str, float]] = []
    rem_idx = np.flatnonzero(~culled_mask)
    if rem_idx.size > 0:
        pad_enter = max(0.5, req_clr + 0.5)
        ps1_rem = ps1[rem_idx]
        t_enter_rem = np.minimum(eff_travel, np.maximum(seating_stop, ps1_rem - ms0 + pad_enter))
        stop_cull = (t_enter_rem <= seating_stop) & ((ms0 + seating_stop - ps1_rem) > clear_thresh)
        if np.any(stop_cull):
            sc_i = rem_idx[stop_cull]
            g3_stop = np.hypot(d_perp[sc_i], np.maximum(0.0, ms0 + seating_stop - ps1[sc_i]))
            g3_smin = float(g3_stop.min())
            if g3_smin < culled_min_gap:
                culled_min_gap = g3_smin
            for k in sc_i.tolist():
                need_t0_names.append(free_names[int(k)])
        keep_mask = ~stop_cull
        if np.any(keep_mask):
            keep_i = rem_idx[keep_mask]
            keep_t = t_enter_rem[keep_mask]
            keep_dp = d_perp[keep_i]
            for k, dp_v, te_v in zip(keep_i.tolist(), keep_dp.tolist(), keep_t.tolist()):
                active_free.append((float(dp_v), free_names[int(k)], float(te_v)))
            active_free.sort(key=lambda x: (x[0], x[1]))

    return eff_travel, culled_min_gap, need_t0_names, active_free, (mx0, mx1, my0, my1, ms0, ms1), e1_rh, e2_rh
