"""Sweep-interval queries, k-ary and conservative searches, and batched pair execution."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..cpu_bvh import _cpu_swept_interval_min_dist
from ..distance import _pair_distance_gpu_impl
from ..kernels import _get_warp_kernels
from ..kernels_swept import _SweptGpuState, _get_swept_kernels
from ..mesh_utils import _orthonormal_basis_from_z
from ..part import GpuBvhPart
from ..runtime import _cpu_worker_count, _ensure_warp_module_loaded, _get_cpu_pool, warp_available
from .geometry import _aabb_proj_bounds_centered, _get_swept_state, _swept_f32_margin, _swept_pass_margin, wp


def _batched_positions_min_dist_gpu(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    t_vals: np.ndarray,
    cull_rad_mm: float,
) -> np.ndarray:
    """Evaluate exact FP64 min distance (capped at `cull_rad_mm`) for `K` poses (CPU fallback)."""
    n_k = int(t_vals.shape[0])
    out = np.full(n_k, cull_rad_mm, dtype=np.float64)
    for i in range(n_k):
        off = outward * float(t_vals[i])
        d_best = cull_rad_mm
        for m in moving_parts:
            res = _pair_distance_gpu_impl(
                m,
                placed_part,
                offset_a=off,
                check_penetration=False,
                max_dist_mm=d_best,
                exact=True,
            )
            if res.min_distance_mm < d_best:
                d_best = res.min_distance_mm
        out[i] = d_best
    return out


def _swept_interval_min_dist_gpu(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    t_lo: float,
    t_hi: float,
    cull_rad_mm: float,
    early_stop_d_mm: float = 0.0,
    require_exact_gap: bool = False,
) -> float:
    """Exact FP64 continuous minimum distance `min_{t in [t_lo, t_hi]} dist(M + t*u, placed)`.

    Uses coplanar-safe 6-plane-SAT pure-FP32 broad-screen + compact flat FP64 pair-refine.
    """
    dev = placed_part.device
    ks = _get_swept_kernels()
    _ensure_warp_module_loaded(ks["init_buffers"], dev)
    st = _get_swept_state(dev)
    with st.lock:
        return _swept_interval_min_dist_gpu_locked(
            moving_parts,
            placed_part,
            outward,
            e1,
            e2,
            t_lo,
            t_hi,
            cull_rad_mm,
            st=st,
            ks=ks,
            early_stop_d_mm=early_stop_d_mm,
            require_exact_gap=require_exact_gap,
        )


def _swept_interval_min_dist_gpu_locked(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    t_lo: float,
    t_hi: float,
    cull_rad_mm: float,
    *,
    st: _SweptGpuState,
    ks: dict[str, Any],
    early_stop_d_mm: float = 0.0,
    require_exact_gap: bool = False,
) -> float:
    dev = placed_part.device

    span = max(0.0, float(t_hi) - float(t_lo))
    axis_align = float(np.max(np.abs(outward)))
    if span <= 6.0:
        n_chunks = 1
    elif axis_align >= 0.995:
        n_chunks = min(16, max(1, int(math.ceil(span / 8.0))))
    else:
        n_chunks = min(16, max(1, int(math.ceil(span / 15.0))))
    t_step = span / float(n_chunks)

    st.ensure_slots(n_chunks)
    st.ensure_pairs(262_144)

    u_pos = wp.vec3d(float(outward[0]), float(outward[1]), float(outward[2]))
    u_neg = wp.vec3d(float(-outward[0]), float(-outward[1]), float(-outward[2]))
    e1_wp = wp.vec3d(float(e1[0]), float(e1[1]), float(e1[2]))
    e2_wp = wp.vec3d(float(e2[0]), float(e2[1]), float(e2[2]))
    u_pos_f = wp.vec3f(float(outward[0]), float(outward[1]), float(outward[2]))
    u_neg_f = wp.vec3f(float(-outward[0]), float(-outward[1]), float(-outward[2]))
    e1_f = wp.vec3f(float(e1[0]), float(e1[1]), float(e1[2]))
    e2_f = wp.vec3f(float(e2[0]), float(e2[1]), float(e2[2]))

    floor_rad = float(early_stop_d_mm) + 1.0e-4 if early_stop_d_mm > 0.0 else min(float(cull_rad_mm), 1.0e-3)
    mode = 0 if (not require_exact_gap and cull_rad_mm <= floor_rad + 2.0e-3) else 1

    wp.launch(
        ks["init_buffers"],
        dim=n_chunks,
        inputs=[
            st.slot_lb_f32,
            st.slot_d_f64,
            st.global_ub_f32,
            st.pair_cnt,
            st.cand_cnt,
            st.pair_best_k,
            wp.float32(cull_rad_mm),
            wp.float64(cull_rad_mm),
            wp.float32(cull_rad_mm),
            wp.int32(0),
        ],
        device=dev,
    )

    need_f64 = False
    skipped_min_lb = float("inf")
    for m_idx, m in enumerate(moving_parts):
        if m_idx > 0:
            wp.launch(
                ks["init_buffers"],
                dim=1,
                inputs=[
                    st.slot_lb_f32,
                    st.slot_d_f64,
                    st.global_ub_f32,
                    st.pair_cnt,
                    st.cand_cnt,
                    st.pair_best_k,
                    wp.float32(cull_rad_mm),
                    wp.float64(cull_rad_mm),
                    wp.float32(cull_rad_mm),
                    wp.int32(1),
                ],
                device=dev,
            )

        if m.n_bvh_tris <= placed_part.n_bvh_tris:
            qa, qb, u_wp, u_f, u_np = m, placed_part, u_pos, u_pos_f, outward
        else:
            qa, qb, u_wp, u_f, u_np = placed_part, m, u_neg, u_neg_f, -outward

        qb_mesh = qb._wp_mesh
        shift_ab = qa.origin_mm - qb.origin_mm
        shift_ab_f = wp.vec3f(float(shift_ab[0]), float(shift_ab[1]), float(shift_ab[2]))
        b_lof = qb.aabb_min_mm - qb.origin_mm
        b_hif = qb.aabb_max_mm - qb.origin_mm
        b_lof_wp = wp.vec3f(float(b_lof[0]), float(b_lof[1]), float(b_lof[2]))
        b_hif_wp = wp.vec3f(float(b_hif[0]), float(b_hif[1]), float(b_hif[2]))
        scene_scale = max(qa.diag_mm, qb.diag_mm, float(np.linalg.norm(shift_ab)) + abs(float(t_hi)))
        f32_margin = _swept_f32_margin(qa, qb, scene_scale)

        b1_lo, b1_hi = _aabb_proj_bounds_centered(qb, e1)
        b2_lo, b2_hi = _aabb_proj_bounds_centered(qb, e2)
        bu_lo, bu_hi = _aabb_proj_bounds_centered(qb, u_np)
        if qa.n_bvh_tris > 512:
            st.ensure_active(qa.n_bvh_tris)
            st.active_cnt.zero_()
            wp.launch(
                ks["filter_active_tris"],
                dim=qa.n_bvh_tris,
                inputs=[
                    qa._wp_points_f32,
                    qa._wp_tris_i32,
                    shift_ab_f,
                    u_f,
                    e1_f,
                    e2_f,
                    wp.float32(t_lo),
                    wp.float32(t_hi),
                    wp.float32(b1_lo),
                    wp.float32(b1_hi),
                    wp.float32(b2_lo),
                    wp.float32(b2_hi),
                    wp.float32(bu_lo),
                    wp.float32(bu_hi),
                    wp.float32(cull_rad_mm + f32_margin + 1.0e-3),
                    st.active_a,
                    st.active_cnt,
                ],
                device=dev,
            )
            n_active = int(st.active_cnt.numpy()[0])
            if n_active == 0:
                skipped_min_lb = min(skipped_min_lb, float(cull_rad_mm))
                continue
            use_active = 1
        else:
            st.ensure_active(1)
            n_active = qa.n_bvh_tris
            use_active = 0

        st.ensure_cands(n_chunks * n_active)
        emit_all_close = 1 if (require_exact_gap and qa.n_bvh_tris <= 256) else 0
        floor_use = float(cull_rad_mm) if mode == 0 else floor_rad

        wp.launch(
            ks["kary_f32_screen_batch"],
            dim=n_chunks * n_active,
            inputs=[
                qa._wp_points_f32,
                qa._wp_tris_i32,
                st.active_a,
                wp.int32(n_active if use_active else 0),
                wp.int32(n_chunks),
                shift_ab_f,
                u_f,
                e1_f,
                e2_f,
                wp.float32(t_lo),
                wp.float32(t_step),
                wp.float32(t_hi),
                qb_mesh.id,
                qb._wp_points_f32,
                qb._wp_tris_i32,
                b_lof_wp,
                b_hif_wp,
                wp.float32(b1_lo),
                wp.float32(b1_hi),
                wp.float32(b2_lo),
                wp.float32(b2_hi),
                wp.float32(bu_lo),
                wp.float32(bu_hi),
                wp.float32(f32_margin),
                wp.float32(floor_use),
                wp.int32(mode),
                wp.int32(emit_all_close),
                wp.int32(0),
                wp.int32(0),
                wp.int32(0),
                wp.int32(st.pair_cap),
                wp.int32(0),
                wp.int32(st.cand_cap),
                st.slot_lb_f32,
                st.global_ub_f32,
                st.pair_cnt,
                st.pair_queue,
                st.cand_cnt,
                st.cand_out,
            ],
            device=dev,
        )

        n_pairs = int(st.pair_cnt.numpy()[0])
        lb_f32_min = float(np.min(st.slot_lb_f32.numpy()[:n_chunks]))

        if n_pairs == 0:
            skipped_min_lb = min(skipped_min_lb, lb_f32_min)
            continue

        need_f64 = True
        if n_pairs > st.pair_cap:
            if n_pairs <= 4_000_000:
                st.ensure_pairs(n_pairs)
                st.pair_cnt.zero_()
                st.cand_cnt.zero_()
                wp.launch(
                    ks["kary_f32_screen_batch"],
                    dim=n_chunks * n_active,
                    inputs=[
                        qa._wp_points_f32,
                        qa._wp_tris_i32,
                        st.active_a,
                        wp.int32(n_active if use_active else 0),
                        wp.int32(n_chunks),
                        shift_ab_f,
                        u_f,
                        e1_f,
                        e2_f,
                        wp.float32(t_lo),
                        wp.float32(t_step),
                        wp.float32(t_hi),
                        qb_mesh.id,
                        qb._wp_points_f32,
                        qb._wp_tris_i32,
                        b_lof_wp,
                        b_hif_wp,
                        wp.float32(b1_lo),
                        wp.float32(b1_hi),
                        wp.float32(b2_lo),
                        wp.float32(b2_hi),
                        wp.float32(bu_lo),
                        wp.float32(bu_hi),
                        wp.float32(f32_margin),
                        wp.float32(floor_use),
                        wp.int32(mode),
                        wp.int32(emit_all_close),
                        wp.int32(0),
                        wp.int32(0),
                        wp.int32(0),
                        wp.int32(st.pair_cap),
                        wp.int32(0),
                        wp.int32(st.cand_cap),
                        st.slot_lb_f32,
                        st.global_ub_f32,
                        st.pair_cnt,
                        st.pair_queue,
                        st.cand_cnt,
                        st.cand_out,
                    ],
                    device=dev,
                )
                n_pairs = min(int(st.pair_cnt.numpy()[0]), st.pair_cap)
            else:
                if span > 1.0e-6:
                    mid_t = 0.5 * (float(t_lo) + float(t_hi))
                    d_hi_sub = _swept_interval_min_dist_gpu(
                        [m], placed_part, outward, e1, e2, mid_t, t_hi, cull_rad_mm,
                        early_stop_d_mm=early_stop_d_mm, require_exact_gap=require_exact_gap,
                    )
                    if d_hi_sub <= early_stop_d_mm:
                        return d_hi_sub
                    d_lo_sub = _swept_interval_min_dist_gpu(
                        [m], placed_part, outward, e1, e2, t_lo, mid_t, min(cull_rad_mm, d_hi_sub),
                        early_stop_d_mm=early_stop_d_mm, require_exact_gap=require_exact_gap,
                    )
                    skipped_min_lb = min(skipped_min_lb, d_hi_sub, d_lo_sub)
                    n_pairs = 0
                else:
                    n_pairs = st.pair_cap

        if n_pairs > 0:
            wp.launch(
                ks["kary_f64_pair_refine_batch"],
                dim=n_pairs,
                inputs=[
                    qa._wp_verts_f64,
                    qa._wp_tris_i32,
                    qb._wp_verts_f64,
                    qb._wp_tris_i32,
                    wp.int32(n_chunks),
                    u_wp,
                    e1_wp,
                    e2_wp,
                    wp.float64(t_lo),
                    wp.float64(t_step),
                    wp.float64(t_hi),
                    wp.float64(early_stop_d_mm),
                    wp.int32(0),
                    wp.int32(0),
                    wp.int32(0),
                    wp.int32(0),
                    st.pair_queue,
                    st.slot_d_f64,
                    st.pair_best_k,
                ],
                device=dev,
            )
            skipped_min_lb = min(skipped_min_lb, lb_f32_min)

    if not need_f64:
        return float(skipped_min_lb)
    return min(float(np.min(st.slot_d_f64.numpy()[:n_chunks])), float(skipped_min_lb))


def _swept_kary_search_gpu(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    t_enter_mm: float,
    stop_mm: float,
    resolution_mm: float,
    max_evaluations: int,
    step_ub_cap_mm: float | None = None,
    seating_window_mm: float | None = None,
) -> tuple[str, float, float, int]:
    """Direct K-ary continuous GPU swept solver with UB seeding & active-triangle compaction."""
    dev = placed_part.device
    ks = _get_swept_kernels()
    _ensure_warp_module_loaded(ks["init_buffers"], dev)
    st = _get_swept_state(dev)
    with st.lock:
        return _swept_kary_search_gpu_locked(
            moving_parts,
            placed_part,
            outward,
            t_enter_mm,
            stop_mm,
            resolution_mm,
            max_evaluations,
            st=st,
            ks=ks,
            step_ub_cap_mm=step_ub_cap_mm,
            seating_window_mm=seating_window_mm,
        )


def _swept_kary_search_gpu_locked(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    t_enter_mm: float,
    stop_mm: float,
    resolution_mm: float,
    max_evaluations: int,
    *,
    st: _SweptGpuState,
    ks: dict[str, Any],
    step_ub_cap_mm: float | None = None,
    seating_window_mm: float | None = None,
) -> tuple[str, float, float, int]:
    dev = placed_part.device

    thresh = resolution_mm / 0.9
    pass_margin = _swept_pass_margin(thresh)
    seat_win = float(resolution_mm) if seating_window_mm is None else float(seating_window_mm)
    e1, e2, _ = _orthonormal_basis_from_z(outward)

    u_pos = wp.vec3d(float(outward[0]), float(outward[1]), float(outward[2]))
    u_neg = wp.vec3d(float(-outward[0]), float(-outward[1]), float(-outward[2]))
    e1_wp = wp.vec3d(float(e1[0]), float(e1[1]), float(e1[2]))
    e2_wp = wp.vec3d(float(e2[0]), float(e2[1]), float(e2[2]))
    u_pos_f = wp.vec3f(float(outward[0]), float(outward[1]), float(outward[2]))
    u_neg_f = wp.vec3f(float(-outward[0]), float(-outward[1]), float(-outward[2]))
    e1_f = wp.vec3f(float(e1[0]), float(e1[1]), float(e1[2]))
    e2_f = wp.vec3f(float(e2[0]), float(e2[1]), float(e2[2]))

    span_total = max(0.0, float(t_enter_mm) - float(stop_mm))
    evals = 0

    part_meta: list[dict[str, Any]] = []
    max_qa_tris = 0
    max_f32_margin = 0.0
    for m in moving_parts:
        if m.n_bvh_tris <= placed_part.n_bvh_tris:
            qa, qb, u_wp, u_f, u_np = m, placed_part, u_pos, u_pos_f, outward
            u_rev_wp = u_neg
        else:
            qa, qb, u_wp, u_f, u_np = placed_part, m, u_neg, u_neg_f, -outward
            u_rev_wp = u_pos
        shift_ab = qa.origin_mm - qb.origin_mm
        b_lof = qb.aabb_min_mm - qb.origin_mm
        b_hif = qb.aabb_max_mm - qb.origin_mm
        scene_scale = max(qa.diag_mm, qb.diag_mm, float(np.linalg.norm(shift_ab)) + abs(float(t_enter_mm)))
        f32_margin = _swept_f32_margin(qa, qb, scene_scale)
        max_q = scene_scale + 2.0
        max_qa_tris = max(max_qa_tris, qa.n_bvh_tris)
        max_f32_margin = max(max_f32_margin, f32_margin)
        part_meta.append({
            "m": m,
            "qa": qa,
            "qb": qb,
            "u_wp": u_wp,
            "u_rev_wp": u_rev_wp,
            "u_f": u_f,
            "u_np": u_np,
            "shift_ab_f": wp.vec3f(float(shift_ab[0]), float(shift_ab[1]), float(shift_ab[2])),
            "b_lof_wp": wp.vec3f(float(b_lof[0]), float(b_lof[1]), float(b_lof[2])),
            "b_hif_wp": wp.vec3f(float(b_hif[0]), float(b_hif[1]), float(b_hif[2])),
            "b_lo_d": wp.vec3d(float(qb.aabb_min_mm[0]), float(qb.aabb_min_mm[1]), float(qb.aabb_min_mm[2])),
            "b_hi_d": wp.vec3d(float(qb.aabb_max_mm[0]), float(qb.aabb_max_mm[1]), float(qb.aabb_max_mm[2])),
            "a_lo_d": wp.vec3d(float(qa.aabb_min_mm[0]), float(qa.aabb_min_mm[1]), float(qa.aabb_min_mm[2])),
            "a_hi_d": wp.vec3d(float(qa.aabb_max_mm[0]), float(qa.aabb_max_mm[1]), float(qa.aabb_max_mm[2])),
            "orig_b_d": wp.vec3d(float(qb.origin_mm[0]), float(qb.origin_mm[1]), float(qb.origin_mm[2])),
            "orig_a_d": wp.vec3d(float(qa.origin_mm[0]), float(qa.origin_mm[1]), float(qa.origin_mm[2])),
            "f32_margin": f32_margin,
            "max_q": max_q,
            "b1_bounds": _aabb_proj_bounds_centered(qb, e1),
            "b2_bounds": _aabb_proj_bounds_centered(qb, e2),
            "bu_bounds": _aabb_proj_bounds_centered(qb, u_np),
        })

    # Exact axial-overlap lower bound t_start: for t <= qb_u_lo - qa_u_hi, d(t) is strictly
    # non-increasing toward t_start (perpendicular distance is invariant while axial gap shrinks),
    # so both min_t d(t) and max{t : d(t) < pass_margin} lie strictly inside [t_start, t_enter_mm].
    t_ax_lo_min = float("inf")
    for pm in part_meta:
        qa_p = pm["qa"]
        qb_p = pm["qb"]
        u_v = pm["u_np"]
        qa_u_hi = float(np.dot(u_v, np.where(u_v >= 0.0, qa_p.aabb_max_mm, qa_p.aabb_min_mm)))
        qb_u_lo = float(np.dot(u_v, np.where(u_v >= 0.0, qb_p.aabb_min_mm, qb_p.aabb_max_mm)))
        t_ax_lo_min = min(t_ax_lo_min, qb_u_lo - qa_u_hi)
    t_start = min(float(t_enter_mm), max(float(stop_mm), t_ax_lo_min - max(1.0e-6, pass_margin)))
    span_total = max(0.0, float(t_enter_mm) - t_start)

    # Stage 0: Fused dual-direction + dense t=t_start FP64 upper-bound seed
    n_seed = 16 if span_total > 2.0 else (4 if span_total > 0.1 else 2)
    seed_dt = span_total / float(max(1, n_seed - 1))
    st.ensure_seed(n_seed)
    seed_init_cap = max(2.5, thresh + 1.0) if max_qa_tris > 256 else 1.0e30
    st.seed_ub_f64[:n_seed].fill_(seed_init_cap)
    for pm in part_meta:
        qa = pm["qa"]
        qb = pm["qb"]
        n_va = int(qa._bvh_verts_mm.shape[0])
        n_vb = int(qb._bvh_verts_mm.shape[0])
        n_da = min(n_va, 384)
        n_db = min(n_vb, 128)
        n_sa = min(n_va, 128)
        n_sb = min(n_vb, 64)
        dim_s = n_da + n_db + max(0, n_seed - 1) * (n_sa + n_sb)
        if dim_s > 0:
            wp.launch(
                ks["ub_seed_dual_batch"],
                dim=dim_s,
                inputs=[
                    qa._wp_verts_f64,
                    qa._wp_tris_i32,
                    qa._wp_mesh.id,
                    wp.int32(n_va),
                    pm["orig_a_d"],
                    pm["a_lo_d"],
                    pm["a_hi_d"],
                    qb._wp_verts_f64,
                    qb._wp_tris_i32,
                    qb._wp_mesh.id,
                    wp.int32(n_vb),
                    pm["orig_b_d"],
                    pm["b_lo_d"],
                    pm["b_hi_d"],
                    pm["u_wp"],
                    wp.float64(t_start),
                    wp.float64(seed_dt),
                    wp.float64(t_enter_mm),
                    wp.int32(n_seed),
                    wp.int32(n_da),
                    wp.int32(n_db),
                    wp.int32(n_sa),
                    wp.int32(n_sb),
                    wp.float32(pm["max_q"]),
                    wp.int32(0),
                    st.seed_ub_f64,
                ],
                device=dev,
            )

    seed_ub = st.seed_ub_f64.numpy()[:n_seed]
    ub_min = float(np.min(seed_ub))

    s_hit: int | None = None
    for s in range(n_seed - 1, -1, -1):
        t_s = t_enter_mm if (s + 1 >= n_seed) else (t_start + float(s) * seed_dt)
        if (seat_win <= 0.0 or t_s >= stop_mm + seat_win - 1.0e-12) and float(seed_ub[s]) < pass_margin:
            s_hit = s
            break

    floor_rad = max(1.0e-3, thresh + 1.0e-4) if thresh > 0.0 else 1.0e-3
    final_window = max(2.0e-6, min(1.0e-4, 0.05 * thresh)) if thresh > 1.0e-4 else 2.0e-6

    if s_hit is not None:
        t_hit = t_enter_mm if (s_hit + 1 >= n_seed) else (t_start + float(s_hit) * seed_dt)
        lo = min(t_enter_mm, t_hit)
        hi = float(t_enter_mm)
        known_blocked = True
        last_bad_d = float(seed_ub[s_hit])
    else:
        lo = float(t_start)
        hi = float(t_enter_mm)
        known_blocked = False
        last_bad_d = float("inf")

    single_part = len(part_meta) == 1
    st.ensure_pairs(262_144)

    cap_rad = max(2.0, thresh + 1.0)
    eff_ub = ub_min if step_ub_cap_mm is None else min(ub_min, float(step_ub_cap_mm))
    target_rad = min(eff_ub, cap_rad)
    rad_own = ub_min - max_f32_margin - 3.0e-4
    force_emit_all = False
    if known_blocked:
        init_rad = floor_rad
    elif max_qa_tris <= 256:
        init_rad = max(floor_rad, min(ub_min + 1.0e-3, 1.0e6))
        force_emit_all = True
    elif target_rad <= floor_rad:
        init_rad = floor_rad
    elif rad_own >= target_rad:
        init_rad = target_rad
    elif (
        (step_ub_cap_mm is not None and ub_min > float(step_ub_cap_mm) + 1.0e-9)
        or (rad_own < 0.5 * target_rad)
        or (max_f32_margin > 0.10 * target_rad and max_f32_margin > 5.0e-3)
    ):
        init_rad = max(floor_rad, min(eff_ub + 1.0e-3, cap_rad))
        force_emit_all = True
    else:
        # Sound tight screening cutoff: thresh_f = init_rad + f32_margin = ub_min - 0.3 um < ub_min,
        # rejecting uniform clearance walls at >= ub_min in SAT while preserving 100% soundness.
        init_rad = max(floor_rad, rad_own)

    active_bufs: list[Any] = []
    active_counts: list[int] = []
    use_active_flags: list[int] = []
    for pm in part_meta:
        qa = pm["qa"]
        if qa.n_bvh_tris > 512:
            if single_part:
                st.ensure_active(qa.n_bvh_tris)
                abuf = st.active_a
            else:
                abuf = wp.empty(qa.n_bvh_tris, dtype=wp.int32, device=dev)
            st.active_cnt.zero_()
            b1_lo, b1_hi = pm["b1_bounds"]
            b2_lo, b2_hi = pm["b2_bounds"]
            bu_lo, bu_hi = pm["bu_bounds"]
            wp.launch(
                ks["filter_active_tris"],
                dim=qa.n_bvh_tris,
                inputs=[
                    qa._wp_points_f32,
                    qa._wp_tris_i32,
                    pm["shift_ab_f"],
                    pm["u_f"],
                    e1_f,
                    e2_f,
                    wp.float32(lo),
                    wp.float32(hi),
                    wp.float32(b1_lo),
                    wp.float32(b1_hi),
                    wp.float32(b2_lo),
                    wp.float32(b2_hi),
                    wp.float32(bu_lo),
                    wp.float32(bu_hi),
                    wp.float32(init_rad + pm["f32_margin"] + 1.0e-3),
                    abuf,
                    st.active_cnt,
                ],
                device=dev,
            )
            n_act = int(st.active_cnt.numpy()[0])
            active_bufs.append(abuf)
            active_counts.append(n_act)
            use_active_flags.append(1)
        else:
            st.ensure_active(max(1, qa.n_bvh_tris))
            active_bufs.append(st.active_a)
            active_counts.append(qa.n_bvh_tris)
            use_active_flags.append(0)

    if sum(active_counts) == 0 and not known_blocked:
        return "clear", stop_mm, init_rad, max(1, evals)

    scratch_buf = st.active_b if single_part else None

    def _run_kary_level(
        lo_cur: float,
        hi_cur: float,
        n_slots: int,
        mode_cur: int,
        rad_cur: float,
        emit_all_cur: int,
        early_stop_cur: float,
    ) -> tuple[np.ndarray, np.ndarray, int, int, bool]:
        st.ensure_slots(n_slots)
        span_cur = max(0.0, hi_cur - lo_cur)
        t_step_cur = span_cur / float(n_slots)

        wp.launch(
            ks["init_buffers"],
            dim=n_slots,
            inputs=[
                st.slot_lb_f32,
                st.slot_d_f64,
                st.global_ub_f32,
                st.pair_cnt,
                st.cand_cnt,
                st.pair_best_k,
                wp.float32(rad_cur),
                wp.float64(rad_cur),
                wp.float32(rad_cur),
                wp.int32(0),
            ],
            device=dev,
        )

        last_cands = 0
        last_pairs = 0
        floor_use = rad_cur if mode_cur == 0 else floor_rad
        for idx_pm, pm in enumerate(part_meta):
            n_act = active_counts[idx_pm]
            if n_act <= 0:
                continue
            if idx_pm > 0:
                wp.launch(
                    ks["init_buffers"],
                    dim=1,
                    inputs=[
                        st.slot_lb_f32,
                        st.slot_d_f64,
                        st.global_ub_f32,
                        st.pair_cnt,
                        st.cand_cnt,
                        st.pair_best_k,
                        wp.float32(rad_cur),
                        wp.float64(rad_cur),
                        wp.float32(rad_cur),
                        wp.int32(1),
                    ],
                    device=dev,
                )
            qa = pm["qa"]
            qb = pm["qb"]
            abuf = active_bufs[idx_pm]
            u_act = use_active_flags[idx_pm]
            b1_lo, b1_hi = pm["b1_bounds"]
            b2_lo, b2_hi = pm["b2_bounds"]
            bu_lo, bu_hi = pm["bu_bounds"]
            st.ensure_cands(n_slots * n_act)

            wp.launch(
                ks["kary_f32_screen_batch"],
                dim=n_slots * n_act,
                inputs=[
                    qa._wp_points_f32,
                    qa._wp_tris_i32,
                    abuf,
                    wp.int32(n_act if u_act else 0),
                    wp.int32(n_slots),
                    pm["shift_ab_f"],
                    pm["u_f"],
                    e1_f,
                    e2_f,
                    wp.float32(lo_cur),
                    wp.float32(t_step_cur),
                    wp.float32(hi_cur),
                    qb._wp_mesh.id,
                    qb._wp_points_f32,
                    qb._wp_tris_i32,
                    pm["b_lof_wp"],
                    pm["b_hif_wp"],
                    wp.float32(b1_lo),
                    wp.float32(b1_hi),
                    wp.float32(b2_lo),
                    wp.float32(b2_hi),
                    wp.float32(bu_lo),
                    wp.float32(bu_hi),
                    wp.float32(pm["f32_margin"]),
                    wp.float32(floor_use),
                    wp.int32(mode_cur),
                    wp.int32(emit_all_cur),
                    wp.int32(0),
                    wp.int32(0),
                    wp.int32(0),
                    wp.int32(st.pair_cap),
                    wp.int32(0),
                    wp.int32(st.cand_cap),
                    st.slot_lb_f32,
                    st.global_ub_f32,
                    st.pair_cnt,
                    st.pair_queue,
                    st.cand_cnt,
                    st.cand_out,
                ],
                device=dev,
            )

            n_pairs = int(st.pair_cnt.numpy()[0])
            if n_pairs > st.pair_cap:
                if n_pairs <= 4_000_000:
                    st.ensure_pairs(n_pairs)
                    st.pair_cnt.zero_()
                    st.cand_cnt.zero_()
                    wp.launch(
                        ks["kary_f32_screen_batch"],
                        dim=n_slots * n_act,
                        inputs=[
                            qa._wp_points_f32,
                            qa._wp_tris_i32,
                            abuf,
                            wp.int32(n_act if u_act else 0),
                            wp.int32(n_slots),
                            pm["shift_ab_f"],
                            pm["u_f"],
                            e1_f,
                            e2_f,
                            wp.float32(lo_cur),
                            wp.float32(t_step_cur),
                            wp.float32(hi_cur),
                            qb._wp_mesh.id,
                            qb._wp_points_f32,
                            qb._wp_tris_i32,
                            pm["b_lof_wp"],
                            pm["b_hif_wp"],
                            wp.float32(b1_lo),
                            wp.float32(b1_hi),
                            wp.float32(b2_lo),
                            wp.float32(b2_hi),
                            wp.float32(bu_lo),
                            wp.float32(bu_hi),
                            wp.float32(pm["f32_margin"]),
                            wp.float32(floor_use),
                            wp.int32(mode_cur),
                            wp.int32(emit_all_cur),
                            wp.int32(0),
                            wp.int32(0),
                            wp.int32(0),
                            wp.int32(st.pair_cap),
                            wp.int32(0),
                            wp.int32(st.cand_cap),
                            st.slot_lb_f32,
                            st.global_ub_f32,
                            st.pair_cnt,
                            st.pair_queue,
                            st.cand_cnt,
                            st.cand_out,
                        ],
                        device=dev,
                    )
                    n_pairs = min(int(st.pair_cnt.numpy()[0]), st.pair_cap)
                else:
                    return (
                        st.slot_lb_f32.numpy()[:n_slots],
                        st.slot_d_f64.numpy()[:n_slots],
                        0,
                        0,
                        True,
                    )

            if single_part:
                last_cands = int(st.cand_cnt.numpy()[0])
                last_pairs = n_pairs

            if n_pairs > 0:
                wp.launch(
                    ks["kary_f64_pair_refine_batch"],
                    dim=n_pairs,
                    inputs=[
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        wp.int32(n_slots),
                        pm["u_wp"],
                        e1_wp,
                        e2_wp,
                        wp.float64(lo_cur),
                        wp.float64(t_step_cur),
                        wp.float64(hi_cur),
                        wp.float64(early_stop_cur),
                        wp.int32(0),
                        wp.int32(0),
                        wp.int32(0),
                        wp.int32(1),
                        st.pair_queue,
                        st.slot_d_f64,
                        st.pair_best_k,
                    ],
                    device=dev,
                )

        return (
            st.slot_lb_f32.numpy()[:n_slots],
            st.slot_d_f64.numpy()[:n_slots],
            last_cands,
            last_pairs,
            False,
        )

    # Stage 1: Level 0
    span0 = max(0.0, hi - lo)
    if span0 <= final_window and known_blocked:
        pass
    else:
        if known_blocked:
            k0 = 16 if span0 > 0.5 else (8 if span0 > 0.02 else 4)
            mode0 = 0
            emit_all0 = 0
            early_stop0 = pass_margin
        else:
            k0 = 8 if span0 > 8.0 else (4 if span0 > 1.0 else 1)
            mode0 = 1
            emit_all0 = 1 if force_emit_all else 0
            early_stop0 = 0.0 if emit_all0 else pass_margin

        lb0, d0, cands0, pairs0, ov0 = _run_kary_level(lo, hi, k0, mode0, init_rad, emit_all0, early_stop0)
        evals += 1
        if ov0:
            d_chk = _swept_interval_min_dist_gpu(
                moving_parts, placed_part, outward, e1, e2, lo, hi, init_rad,
                early_stop_d_mm=pass_margin, require_exact_gap=(not known_blocked),
            )
            if not known_blocked and d_chk >= pass_margin:
                return "clear", stop_mm, d_chk, evals
            known_blocked = True
            last_bad_d = d_chk
        else:
            bad0 = [k for k in range(k0) if float(d0[k]) < pass_margin]
            if not bad0:
                if not known_blocked:
                    d_clear = float(min(min(float(lb0[k]), float(d0[k])) for k in range(k0)))
                    return "clear", stop_mm, d_clear, evals
            else:
                k_star = bad0[-1]
                t_step0 = span0 / float(k0)
                new_lo = lo + float(k_star) * t_step0
                new_hi = hi if (k_star + 1 >= k0) else (new_lo + t_step0)
                last_bad_d = float(d0[k_star])
                known_blocked = True
                if single_part and pairs0 > 0 and (new_hi - new_lo) > final_window:
                    pm0 = part_meta[0]
                    qa0 = pm0["qa"]
                    qb0 = pm0["qb"]
                    wp.launch(
                        ks["init_max_t"],
                        dim=1,
                        inputs=[st.max_t_f64, wp.float64(new_lo), wp.float64(pass_margin)],
                        device=dev,
                    )
                    wp.launch(
                        ks["solve_pairs_max_t_batch"],
                        dim=pairs0,
                        inputs=[
                            qa0._wp_verts_f64,
                            qa0._wp_tris_i32,
                            qb0._wp_verts_f64,
                            qb0._wp_tris_i32,
                            pm0["u_wp"],
                            wp.int32(k_star),
                            wp.float64(new_lo),
                            wp.float64(new_hi),
                            wp.float64(pass_margin),
                            wp.float64(final_window),
                            wp.int32(0),
                            st.pair_queue,
                            st.max_t_f64,
                        ],
                        device=dev,
                    )
                    wp.launch(
                        ks["eval_pairs_at_t_batch"],
                        dim=pairs0,
                        inputs=[
                            qa0._wp_verts_f64,
                            qa0._wp_tris_i32,
                            qb0._wp_verts_f64,
                            qb0._wp_tris_i32,
                            pm0["u_wp"],
                            wp.int32(k_star),
                            wp.int32(0),
                            st.pair_queue,
                            st.max_t_f64,
                        ],
                        device=dev,
                    )
                    evals += 1
                    mt = st.max_t_f64.numpy()
                    t_star = float(mt[0])
                    gap_star = float(mt[1])
                    lo = t_star
                    hi = min(new_hi, t_star + final_window)
                    if gap_star < pass_margin:
                        last_bad_d = gap_star
                else:
                    if single_part and cands0 > 0 and cands0 <= st.cand_cap and scratch_buf is not None:
                        st.ensure_active(max(active_counts[0], cands0))
                        scratch_buf = st.active_b if active_bufs[0] is st.active_a else st.active_a
                        st.active_cnt.zero_()
                        wp.launch(
                            ks["compact_slot_tris"],
                            dim=cands0,
                            inputs=[st.cand_out, wp.int32(k_star), scratch_buf, st.active_cnt],
                            device=dev,
                        )
                        n_next = int(st.active_cnt.numpy()[0])
                        if n_next > 0:
                            active_bufs[0] = scratch_buf
                            active_counts[0] = n_next
                            use_active_flags[0] = 1
                    lo, hi = new_lo, new_hi

    # Stage 2: Levels 1..N
    k_ref = 32
    while (hi - lo) > final_window and evals < max_evaluations:
        span_cur = hi - lo
        lb_r, d_r, cands_r, pairs_r, ov_r = _run_kary_level(
            lo, hi, k_ref, 0, floor_rad, 0, pass_margin
        )
        evals += 1
        if ov_r:
            mid = 0.5 * (lo + hi)
            d_hi_b = _swept_interval_min_dist_gpu(
                moving_parts, placed_part, outward, e1, e2, mid, hi, floor_rad,
                early_stop_d_mm=pass_margin,
            )
            if d_hi_b < pass_margin:
                lo = mid
                last_bad_d = d_hi_b
            else:
                hi = mid
            continue
        bad_r = [k for k in range(k_ref) if float(d_r[k]) < pass_margin]
        if not bad_r:
            break
        k_star = bad_r[-1]
        t_step_r = span_cur / float(k_ref)
        new_lo = lo + float(k_star) * t_step_r
        new_hi = hi if (k_star + 1 >= k_ref) else (new_lo + t_step_r)
        last_bad_d = float(d_r[k_star])
        if single_part and cands_r > 0 and cands_r <= st.cand_cap:
            next_buf = st.active_b if active_bufs[0] is st.active_a else st.active_a
            st.active_cnt.zero_()
            wp.launch(
                ks["compact_slot_tris"],
                dim=cands_r,
                inputs=[st.cand_out, wp.int32(k_star), next_buf, st.active_cnt],
                device=dev,
            )
            n_next = int(st.active_cnt.numpy()[0])
            if n_next > 0:
                active_bufs[0] = next_buf
                active_counts[0] = n_next
                use_active_flags[0] = 1
        lo, hi = new_lo, new_hi

    if (hi - lo) > final_window and evals >= max_evaluations:
        return "unresolved", hi, last_bad_d, evals

    # Stage 3: Seating-approach rule (disabled when min_clearance_mm > 0, i.e., seat_win == 0)
    if seat_win > 0.0 and hi <= stop_mm + seat_win + 1.0e-9:
        off_hi = outward * hi
        d_hi_exact = float("inf")
        for m in moving_parts:
            r_ex = _pair_distance_gpu_impl(
                m, placed_part, offset_a=off_hi, check_penetration=False,
                max_dist_mm=d_hi_exact if math.isfinite(d_hi_exact) else None, exact=True,
            )
            if r_ex.min_distance_mm < d_hi_exact:
                d_hi_exact = r_ex.min_distance_mm
        evals += 1
        if 0.9 * d_hi_exact >= (hi - stop_mm) - 1.0e-12:
            return "clear", stop_mm, min(d_hi_exact, ub_min), evals

    return "stopped", lo, last_bad_d, evals


@dataclass
class _SweptPairTask:
    step_idx: int
    order_rank: int
    moving_part: GpuBvhPart
    placed_part: GpuBvhPart
    placed_name: str
    outward: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    t_enter_mm: float
    stop_mm: float
    resolution_mm: float
    max_evaluations: int
    seating_window_mm: float | None = None


def _run_batched_swept_pairs_gpu(
    tasks: list[_SweptPairTask],
    dev: str,
) -> list[tuple[str, float, float, int]]:
    """Batch N independent single-part swept pairs across CUDA streams with consolidated D2H.

    Executes:
    - Wave 1: Batched dual-direction + dense t=stop_mm FP64 UB seeding (1 bulk D2H).
    - Exact per-step upper-bound tightening across active pairs belonging to the same step.
    - Wave 2: Batched pure-FP32 K-ary screen with fused AABB pre-filter & per-pair queue slices
      scheduled in LPT order across up to 16 CUDA streams (1 bulk D2H).
    - Wave 3: Selective flat FP64 refinement ONLY on pairs that emitted candidates (0-6 pairs on clear runs),
      plus direct `solve_pairs_max_t_batch` on any blocked pair without re-screening.
    """
    n_tasks = len(tasks)
    if n_tasks == 0:
        return []
    if n_tasks == 1:
        t0 = tasks[0]
        return [
            _swept_kary_search_gpu(
                [t0.moving_part],
                t0.placed_part,
                t0.outward,
                t0.t_enter_mm,
                t0.stop_mm,
                t0.resolution_mm,
                t0.max_evaluations,
                seating_window_mm=t0.seating_window_mm,
            )
        ]

    # On Warp CPU, parallelize independent swept pairs across CPU cores using per-thread state
    if not str(dev).startswith("cuda"):
        n_w = min(_cpu_worker_count(), n_tasks)
        cpu_pool = _get_cpu_pool(n_w) if n_w > 1 else None
        if cpu_pool is not None:
            _ks_cpu = _get_swept_kernels()
            _wk_cpu = _get_warp_kernels()
            _ensure_warp_module_loaded(next(iter(_ks_cpu.values())), dev)
            _ensure_warp_module_loaded(next(iter(_wk_cpu.values())), dev)

            def _run_cpu_swept_task(tk: _SweptPairTask) -> tuple[str, float, float, int]:
                return _swept_kary_search_gpu(
                    [tk.moving_part],
                    tk.placed_part,
                    tk.outward,
                    tk.t_enter_mm,
                    tk.stop_mm,
                    tk.resolution_mm,
                    tk.max_evaluations,
                    seating_window_mm=tk.seating_window_mm,
                )

            return list(cpu_pool.map(_run_cpu_swept_task, tasks))

    ks = _get_swept_kernels()
    _ensure_warp_module_loaded(ks["init_batch_seed"], dev)
    st = _get_swept_state(dev)
    with st.lock:
        return _run_batched_swept_pairs_gpu_locked(tasks, dev, st=st, ks=ks)


def _run_batched_swept_pairs_gpu_locked(
    tasks: list[_SweptPairTask],
    dev: str,
    *,
    st: _SweptGpuState,
    ks: dict[str, Any],
    _allow_outer_pilots: bool = True,
    _step_already_blocked: bool = False,
) -> list[tuple[str, float, float, int]]:
    n_tasks = len(tasks)

    # Outermost-first full pilot waves (Wave 1 + Wave 2 + Wave 3) on single-step multi-obstacle calls:
    # certifying the top-2, then top-4, then top-8 outermost obstacles FIRST prunes 80-95% of
    # behind-blocker siblings BEFORE they ever launch Wave 1 UB seeding, Wave 2 FP32, or Wave 3 FP64.
    if _allow_outer_pilots and n_tasks >= 6 and all(tk.step_idx == tasks[0].step_idx for tk in tasks):
        order_p = sorted(range(n_tasks), key=lambda idx: (-float(tasks[idx].t_enter_mm), tasks[idx].order_rank))
        out_p: list[tuple[str, float, float, int] | None] = [None] * n_tasks
        best_t = -1.0
        pos_p = 0
        for p_cap in (2, 4, 8, n_tasks):
            if pos_p >= n_tasks:
                break
            chunk_orig_ids: list[int] = []
            chunk_tasks: list[_SweptPairTask] = []
            while pos_p < n_tasks and len(chunk_tasks) < p_cap:
                orig_i = order_p[pos_p]
                pos_p += 1
                tk_i = tasks[orig_i]
                th_i = tk_i.resolution_mm / 0.9
                flr_i = max(1.0e-3, th_i + 1.0e-4) if th_i > 0.0 else 1.0e-3
                if best_t >= 0.0 and float(tk_i.t_enter_mm) < best_t - 1.0e-7:
                    out_p[orig_i] = ("clear", best_t, flr_i, 0)
                    continue
                if best_t >= 0.0 and float(tk_i.stop_mm) < best_t - 1.0e-7:
                    tk_use = _SweptPairTask(
                        step_idx=tk_i.step_idx,
                        order_rank=tk_i.order_rank,
                        moving_part=tk_i.moving_part,
                        placed_part=tk_i.placed_part,
                        placed_name=tk_i.placed_name,
                        outward=tk_i.outward,
                        e1=tk_i.e1,
                        e2=tk_i.e2,
                        t_enter_mm=tk_i.t_enter_mm,
                        stop_mm=best_t - 1.0e-7,
                        resolution_mm=tk_i.resolution_mm,
                        max_evaluations=tk_i.max_evaluations,
                        seating_window_mm=0.0,
                    )
                else:
                    tk_use = tk_i
                chunk_orig_ids.append(orig_i)
                chunk_tasks.append(tk_use)
            if not chunk_tasks:
                continue
            chunk_res = _run_batched_swept_pairs_gpu_locked(
                chunk_tasks,
                dev,
                st=st,
                ks=ks,
                _allow_outer_pilots=False,
                _step_already_blocked=(best_t >= 0.0),
            )
            for orig_i, res_i in zip(chunk_orig_ids, chunk_res):
                out_p[orig_i] = res_i
                tk_i = tasks[orig_i]
                sw_d = float(tk_i.resolution_mm) if tk_i.seating_window_mm is None else float(tk_i.seating_window_mm)
                th_d = tk_i.resolution_mm / 0.9
                def_flr = max(float(tk_i.stop_mm) + sw_d, th_d if th_d > 2.0e-5 else 0.0) + 1.0e-5
                if res_i[0] == "stopped" and float(res_i[1]) > def_flr and float(res_i[1]) > best_t:
                    best_t = float(res_i[1])
        return [r for r in out_p if r is not None]

    # Pre-cache per-part Warp vectors once per unique part
    part_vecs: dict[GpuBvhPart, tuple[Any, Any, Any, Any, Any]] = {}
    for tk in tasks:
        for p in (tk.moving_part, tk.placed_part):
            if p not in part_vecs:
                o = p.origin_mm
                lo = p.aabb_min_mm
                hi = p.aabb_max_mm
                lof = lo - o
                hif = hi - o
                part_vecs[p] = (
                    wp.vec3d(float(o[0]), float(o[1]), float(o[2])),
                    wp.vec3d(float(lo[0]), float(lo[1]), float(lo[2])),
                    wp.vec3d(float(hi[0]), float(hi[1]), float(hi[2])),
                    wp.vec3f(float(lof[0]), float(lof[1]), float(lof[2])),
                    wp.vec3f(float(hif[0]), float(hif[1]), float(hif[2])),
                )

    # Precompute orientation metadata per task
    qa_list: list[GpuBvhPart] = []
    qb_list: list[GpuBvhPart] = []
    u_np_list: list[np.ndarray] = []
    u_wp_list: list[Any] = []
    u_f_list: list[Any] = []
    e1_wp_list: list[Any] = []
    e2_wp_list: list[Any] = []
    e1_f_list: list[Any] = []
    e2_f_list: list[Any] = []
    shift_f_list: list[Any] = []
    f32_margins = np.empty(n_tasks, dtype=np.float64)
    max_qs = np.empty(n_tasks, dtype=np.float64)
    t_start_arr = np.empty(n_tasks, dtype=np.float64)
    n_seeds = np.empty(n_tasks, dtype=np.int32)
    seed_dts = np.empty(n_tasks, dtype=np.float64)
    thresh_arr = np.empty(n_tasks, dtype=np.float64)
    pass_margin_arr = np.empty(n_tasks, dtype=np.float64)
    floor_rad_arr = np.empty(n_tasks, dtype=np.float64)
    final_win_arr = np.empty(n_tasks, dtype=np.float64)
    seed_caps = np.empty(n_tasks, dtype=np.float64)

    # Cache wp.vec3d/f for repeated basis vectors
    vec3_cache: dict[tuple[float, float, float], tuple[Any, Any]] = {}

    def _get_v3(arr: np.ndarray) -> tuple[Any, Any]:
        key = (float(arr[0]), float(arr[1]), float(arr[2]))
        v = vec3_cache.get(key)
        if v is None:
            v = (wp.vec3d(key[0], key[1], key[2]), wp.vec3f(key[0], key[1], key[2]))
            vec3_cache[key] = v
        return v

    for i, tk in enumerate(tasks):
        m = tk.moving_part
        p = tk.placed_part
        if m.n_bvh_tris <= p.n_bvh_tris:
            qa, qb, u_np = m, p, tk.outward
        else:
            qa, qb, u_np = p, m, -tk.outward
        qa_list.append(qa)
        qb_list.append(qb)
        u_np_list.append(u_np)
        u_d, u_f = _get_v3(u_np)
        e1_d, e1_f = _get_v3(tk.e1)
        e2_d, e2_f = _get_v3(tk.e2)
        u_wp_list.append(u_d)
        u_f_list.append(u_f)
        e1_wp_list.append(e1_d)
        e2_wp_list.append(e2_d)
        e1_f_list.append(e1_f)
        e2_f_list.append(e2_f)

        shift = qa.origin_mm - qb.origin_mm
        shift_f_list.append(wp.vec3f(float(shift[0]), float(shift[1]), float(shift[2])))
        snorm = math.sqrt(float(shift[0] * shift[0] + shift[1] * shift[1] + shift[2] * shift[2]))
        scene_scale = max(qa.diag_mm, qb.diag_mm, snorm + abs(float(tk.t_enter_mm)))
        f32_margins[i] = _swept_f32_margin(qa, qb, scene_scale)
        max_qs[i] = scene_scale + 2.0

        th = tk.resolution_mm / 0.9
        thresh_arr[i] = th
        pm_i = _swept_pass_margin(th)
        pass_margin_arr[i] = pm_i
        floor_rad_arr[i] = max(1.0e-3, th + 1.0e-4) if th > 0.0 else 1.0e-3
        final_win_arr[i] = max(2.0e-6, min(1.0e-4, 0.05 * th)) if th > 1.0e-4 else 2.0e-6
        seed_caps[i] = max(2.5, th + 1.0) if qa.n_bvh_tris > 256 else 1.0e30

        # Exact axial-overlap lower bound: d(t) is non-increasing on (-inf, qb_u_lo - qa_u_hi]
        qa_u_hi = float(np.dot(u_np, np.where(u_np >= 0.0, qa.aabb_max_mm, qa.aabb_min_mm)))
        qb_u_lo = float(np.dot(u_np, np.where(u_np >= 0.0, qb.aabb_min_mm, qb.aabb_max_mm)))
        t_st_i = min(float(tk.t_enter_mm), max(float(tk.stop_mm), qb_u_lo - qa_u_hi - max(1.0e-6, pm_i)))
        t_start_arr[i] = t_st_i
        span_tot = max(0.0, float(tk.t_enter_mm) - t_st_i)
        ns = 16 if span_tot > 2.0 else (4 if span_tot > 0.1 else 2)
        n_seeds[i] = ns
        seed_dts[i] = span_tot / float(max(1, ns - 1))

    # --- Wave 1: Batched Stage 0 dual-direction + dense t=stop_mm FP64 UB seeding ---
    seed_stride = 16
    st.ensure_batch_seed(n_tasks, seed_stride)
    n_streams = st.ensure_streams(min(16, n_tasks))
    use_ms = n_streams > 1
    main_stream = wp.get_stream(dev) if use_ms else None

    wp.copy(st.batch_seed_caps_f64, wp.array(seed_caps, dtype=wp.float64, device="cpu"), count=n_tasks, stream=main_stream)
    wp.launch(
        ks["init_batch_seed"],
        dim=n_tasks * seed_stride,
        inputs=[st.batch_seed_ub_f64, st.batch_seed_caps_f64, wp.int32(seed_stride)],
        device=dev,
        stream=main_stream,
    )
    if use_ms:
        main_stream.record_event(st.init_event)
        for s in range(n_streams):
            st.streams[s].wait_event(st.init_event)

    for i in range(n_tasks):
        qa = qa_list[i]
        qb = qb_list[i]
        tk = tasks[i]
        n_va = int(qa._bvh_verts_mm.shape[0])
        n_vb = int(qb._bvh_verts_mm.shape[0])
        n_da = min(n_va, 384)
        n_db = min(n_vb, 128)
        n_sa = min(n_va, 64)
        n_sb = min(n_vb, 32)
        ns = int(n_seeds[i])
        dim_s = n_da + n_db + max(0, ns - 1) * (n_sa + n_sb)
        if dim_s <= 0:
            continue
        oa_d, alo_d, ahi_d, _, _ = part_vecs[qa]
        ob_d, blo_d, bhi_d, _, _ = part_vecs[qb]
        cur_stream = st.streams[i % n_streams] if use_ms else None
        wp.launch(
            ks["ub_seed_dual_batch"],
            dim=dim_s,
            inputs=[
                qa._wp_verts_f64,
                qa._wp_tris_i32,
                qa._wp_mesh.id,
                wp.int32(n_va),
                oa_d,
                alo_d,
                ahi_d,
                qb._wp_verts_f64,
                qb._wp_tris_i32,
                qb._wp_mesh.id,
                wp.int32(n_vb),
                ob_d,
                blo_d,
                bhi_d,
                u_wp_list[i],
                wp.float64(t_start_arr[i]),
                wp.float64(seed_dts[i]),
                wp.float64(tk.t_enter_mm),
                wp.int32(ns),
                wp.int32(n_da),
                wp.int32(n_db),
                wp.int32(n_sa),
                wp.int32(n_sb),
                wp.float32(max_qs[i]),
                wp.int32(i * seed_stride),
                st.batch_seed_ub_f64,
            ],
            device=dev,
            stream=cur_stream,
        )

    if use_ms:
        for s in range(n_streams):
            st.streams[s].record_event(st.done_events[s])
            main_stream.wait_event(st.done_events[s])

    if st.is_cuda:
        wp.copy(st.h_batch_seed_ub_f64, st.batch_seed_ub_f64, count=n_tasks * seed_stride, stream=main_stream)
        wp.synchronize_device(dev)
        seed_ub_all = st.h_batch_seed_ub_np[: n_tasks * seed_stride].reshape(n_tasks, seed_stride)
    else:
        seed_ub_all = st.batch_seed_ub_f64.numpy()[: n_tasks * seed_stride].reshape(n_tasks, seed_stride)

    # Analyze Wave 1 seeds & compute exact per-step upper-bound tightening
    ub_mins = np.empty(n_tasks, dtype=np.float64)
    lo_arr = np.empty(n_tasks, dtype=np.float64)
    hi_arr = np.empty(n_tasks, dtype=np.float64)
    known_blocked = np.zeros(n_tasks, dtype=bool)
    last_bad_d = np.full(n_tasks, float("inf"), dtype=np.float64)

    step_to_tasks: dict[int, list[int]] = {}
    for i, tk in enumerate(tasks):
        step_to_tasks.setdefault(tk.step_idx, []).append(i)
        ns = int(n_seeds[i])
        su = seed_ub_all[i, :ns]
        ub_mins[i] = float(su.min())
        pm = float(pass_margin_arr[i])
        stop_v = float(tk.stop_mm)
        t_st_v = float(t_start_arr[i])
        t_ent = float(tk.t_enter_mm)
        dt_s = float(seed_dts[i])
        res_v = float(tk.resolution_mm)
        sw_v = res_v if tk.seating_window_mm is None else float(tk.seating_window_mm)
        s_hit: int | None = None
        for s in range(ns - 1, -1, -1):
            t_s = t_ent if (s + 1 >= ns) else (t_st_v + float(s) * dt_s)
            if (sw_v <= 0.0 or t_s >= stop_v + sw_v - 1.0e-12) and float(su[s]) < pm:
                s_hit = s
                break
        if s_hit is not None:
            t_hit = t_ent if (s_hit + 1 >= ns) else (t_st_v + float(s_hit) * dt_s)
            lo_arr[i] = min(t_ent, t_hit)
            hi_arr[i] = t_ent
            known_blocked[i] = True
            last_bad_d[i] = float(su[s_hit])
        else:
            lo_arr[i] = t_st_v
            hi_arr[i] = t_ent

    results: list[tuple[str, float, float, int] | None] = [None] * n_tasks
    wave2_ids: list[int] = []
    init_rad_map: dict[int, float] = {}
    mode_map: dict[int, int] = {}
    emit_all_map: dict[int, int] = {}
    k0_map: dict[int, int] = {}

    def _definite_blocker_floor(idx_t: int) -> float:
        tk_d = tasks[idx_t]
        sw_d = float(tk_d.resolution_mm) if tk_d.seating_window_mm is None else float(tk_d.seating_window_mm)
        th_d = float(thresh_arr[idx_t])
        return max(float(tk_d.stop_mm) + sw_d, th_d if th_d > 2.0e-5 else 0.0) + 1.0e-5

    for step_idx, t_ids in step_to_tasks.items():
        # Only pairs strictly outside both the Stage 3 seating window AND the flush-seat
        # lift-off window (t <= min_clearance_mm) are certified definite blockers for pruning siblings.
        confirmed_blocked_ids = [
            i
            for i in t_ids
            if bool(known_blocked[i]) and float(lo_arr[i]) > _definite_blocker_floor(i)
        ]
        step_has_blocked = bool(confirmed_blocked_ids)
        step_block_lo = max((float(lo_arr[i]) for i in confirmed_blocked_ids), default=0.0)
        # Exact upper bound across active pairs of this step (strictly from exact FP64 seed_ub!)
        step_ub = min(float(ub_mins[i]) for i in t_ids)
        step_tight_lb = min(
            (
                float(ub_mins[i])
                if qa_list[i].n_bvh_tris <= 256
                else max(float(floor_rad_arr[i]), float(ub_mins[i]) - float(f32_margins[i]) - 3.0e-4)
            )
            for i in t_ids
            if float(ub_mins[i]) <= step_ub + 1.0e-9
        )

        for i in t_ids:
            tk = tasks[i]
            qa = qa_list[i]
            flr = float(floor_rad_arr[i])
            fwin = float(final_win_arr[i])
            th = float(thresh_arr[i])
            if step_has_blocked:
                if float(hi_arr[i]) < step_block_lo - 1.0e-7:
                    # Strictly behind an already-certified definite blocker on this step
                    results[i] = ("clear", step_block_lo, max(flr, float(ub_mins[i])), 0)
                    continue
                if float(lo_arr[i]) < step_block_lo - 1.0e-7:
                    lo_arr[i] = step_block_lo
                    known_blocked[i] = False

            span0 = max(0.0, float(hi_arr[i]) - float(lo_arr[i]))
            if known_blocked[i] and span0 <= fwin:
                # Already localized within final_window by seed; check seating rule cleanly
                hi_v = float(hi_arr[i])
                lo_v = float(lo_arr[i])
                sw_i = float(tk.resolution_mm) if tk.seating_window_mm is None else float(tk.seating_window_mm)
                if sw_i > 0.0 and hi_v <= tk.stop_mm + sw_i + 1.0e-9:
                    r_ex = _pair_distance_gpu_impl(
                        tk.moving_part,
                        tk.placed_part,
                        offset_a=tk.outward * hi_v,
                        check_penetration=False,
                        max_dist_mm=None,
                        exact=True,
                    )
                    if 0.9 * r_ex.min_distance_mm >= (hi_v - tk.stop_mm) - 1.0e-12:
                        results[i] = ("clear", tk.stop_mm, min(r_ex.min_distance_mm, float(ub_mins[i])), 1)
                        continue
                results[i] = ("stopped", lo_v, float(last_bad_d[i]), 1)
                continue

            if known_blocked[i] or step_has_blocked or _step_already_blocked:
                if qa.n_bvh_tris >= 8192:
                    k0 = 8 if span0 > 2.0 else (4 if span0 > 0.05 else 2)
                else:
                    k0 = 16 if span0 > 1.0 else (8 if span0 > 0.05 else 4)
                mode_cur = 0
                emit_all_cur = 0
                rad_cur = flr
            elif qa.n_bvh_tris <= 256:
                k0 = 8 if span0 > 8.0 else (4 if span0 > 1.0 else 1)
                mode_cur = 1
                emit_all_cur = 1
                rad_cur = max(flr, min(float(ub_mins[i]) + 1.0e-3, 1.0e6))
            else:
                k0 = 8 if span0 > 8.0 else (4 if span0 > 1.0 else 1)
                mode_cur = 1
                ub_i = float(ub_mins[i])
                f32_m = float(f32_margins[i])
                cap_i = max(2.0, th + 1.0)
                eff_ub = min(ub_i, step_ub)
                target_rad = min(eff_ub, cap_i)
                rad_own = ub_i - f32_m - 3.0e-4
                if target_rad <= flr:
                    emit_all_cur = 0
                    rad_cur = flr
                elif rad_own >= target_rad:
                    emit_all_cur = 0
                    rad_cur = target_rad
                elif (
                    (ub_i > step_ub + 1.0e-9 and rad_own < step_tight_lb - 1.0e-9)
                    or (rad_own < 0.5 * target_rad)
                    or (f32_m > 0.10 * target_rad and f32_m > 5.0e-3)
                ):
                    emit_all_cur = 1
                    rad_cur = max(flr, min(eff_ub + 1.0e-3, cap_i))
                else:
                    emit_all_cur = 0
                    rad_cur = max(flr, rad_own)

            wave2_ids.append(i)
            init_rad_map[i] = rad_cur
            mode_map[i] = mode_cur
            emit_all_map[i] = emit_all_cur
            k0_map[i] = k0

    if not wave2_ids:
        return [r for r in results if r is not None]

    # Seed step_best_t from any definite blocker already localized in Wave 1.
    step_best_t: dict[int, float] = {}
    for idx_r, res_r in enumerate(results):
        if res_r is not None and res_r[0] == "stopped" and float(res_r[1]) > _definite_blocker_floor(idx_r):
            s_id = tasks[idx_r].step_idx
            if float(res_r[1]) > step_best_t.get(s_id, -1.0):
                step_best_t[s_id] = float(res_r[1])

    # Cache _aabb_proj_bounds_centered per (part, axis_key) across pilot waves
    proj_b_cache: dict[tuple[GpuBvhPart, tuple[float, float, float]], tuple[float, float]] = {}

    def _get_pb(part: GpuBvhPart, axis: np.ndarray) -> tuple[float, float]:
        ak = (part, (float(axis[0]), float(axis[1]), float(axis[2])))
        v = proj_b_cache.get(ak)
        if v is None:
            v = _aabb_proj_bounds_centered(part, axis)
            proj_b_cache[ak] = v
        return v

    # Inner pilot loop only needed if outer pilot wrapper did not run
    pending_w2 = list(wave2_ids)
    pilot_sizes = (1_000_000_000,)
    use_pilot_waves = False

    for p_cap in pilot_sizes:
        if not pending_w2:
            break
        if use_pilot_waves and step_best_t:
            s_only = tasks[pending_w2[0]].step_idx
            bt_live = step_best_t.get(s_only, -1.0)
            if bt_live >= 0.0:
                kept_w2: list[int] = []
                for i_chk in pending_w2:
                    if float(hi_arr[i_chk]) < bt_live - 1.0e-7:
                        results[i_chk] = ("clear", bt_live, max(float(floor_rad_arr[i_chk]), float(ub_mins[i_chk])), 0)
                        continue
                    if float(lo_arr[i_chk]) < bt_live - 1.0e-7:
                        lo_arr[i_chk] = bt_live - 1.0e-7
                        known_blocked[i_chk] = False
                        mode_map[i_chk] = 0
                        emit_all_map[i_chk] = 0
                        init_rad_map[i_chk] = float(floor_rad_arr[i_chk])
                        sp_n = max(0.0, float(hi_arr[i_chk]) - float(lo_arr[i_chk]))
                        if qa_list[i_chk].n_bvh_tris >= 8192:
                            k0_map[i_chk] = 8 if sp_n > 2.0 else (4 if sp_n > 0.05 else 2)
                        else:
                            k0_map[i_chk] = 16 if sp_n > 1.0 else (8 if sp_n > 0.05 else 4)
                    kept_w2.append(i_chk)
                pending_w2 = kept_w2
                if not pending_w2:
                    break

        cur_wave_ids = pending_w2[:p_cap]
        pending_w2 = pending_w2[p_cap:]
        n_w2 = len(cur_wave_ids)

        # LPT scheduling within the active wave so heavy pairs spread evenly across streams
        cur_wave_ids.sort(key=lambda idx: qa_list[idx].n_bvh_tris * k0_map[idx], reverse=True)

        # --- Wave 2: Batched Level-0 FP32 screen with fused AABB pre-filter & per-pair queue slices ---
        k_stride = max(k0_map[i] for i in cur_wave_ids)
        slice_cap = max(4096, min(65536, 4_194_304 // max(1, n_w2)))
        st.ensure_batch_slots(n_w2, k_stride)
        st.ensure_batch_pair_queue(n_w2 * slice_cap)
        st.ensure_batch_cand_out(16)

        n_streams2 = st.ensure_streams(min(16, n_w2))
        use_ms2 = n_streams2 > 1
        main_stream2 = wp.get_stream(dev) if use_ms2 else None

        init_rad_host = np.array([init_rad_map[i] for i in cur_wave_ids], dtype=np.float32)
        init_d_host = np.array([init_rad_map[i] for i in cur_wave_ids], dtype=np.float64)
        wp.copy(st.batch_init_rad_f32, wp.array(init_rad_host, dtype=wp.float32, device="cpu"), count=n_w2, stream=main_stream2)
        wp.copy(st.batch_init_d_f64, wp.array(init_d_host, dtype=wp.float64, device="cpu"), count=n_w2, stream=main_stream2)
        wp.launch(
            ks["init_batch_buffers"],
            dim=n_w2 * k_stride,
            inputs=[
                st.batch_slot_lb_f32,
                st.batch_slot_d_f64,
                st.batch_global_ub_f32,
                st.batch_pair_cnt,
                st.batch_cand_cnt,
                st.batch_pair_best_k,
                st.batch_init_rad_f32,
                st.batch_init_d_f64,
                wp.int32(k_stride),
            ],
            device=dev,
            stream=main_stream2,
        )
        if use_ms2:
            main_stream2.record_event(st.init_event)
            for s in range(n_streams2):
                st.streams[s].wait_event(st.init_event)

        for w_idx, i in enumerate(cur_wave_ids):
            qa = qa_list[i]
            qb = qb_list[i]
            tk = tasks[i]
            k0 = k0_map[i]
            lo_v = float(lo_arr[i])
            hi_v = float(hi_arr[i])
            t_step = max(0.0, hi_v - lo_v) / float(k0)
            mode_cur = mode_map[i]
            emit_all_cur = emit_all_map[i]
            floor_use = init_rad_map[i] if mode_cur == 0 else float(floor_rad_arr[i])
            _, _, _, b_lof_wp, b_hif_wp = part_vecs[qb]
            b1_lo, b1_hi = _get_pb(qb, tk.e1)
            b2_lo, b2_hi = _get_pb(qb, tk.e2)
            bu_lo, bu_hi = _get_pb(qb, u_np_list[i])
            mesh_b_q = qb._wp_mesh_cubql if (st.is_cuda and qb._wp_mesh_cubql is not None) else qb._wp_mesh
            cur_stream = st.streams[w_idx % n_streams2] if use_ms2 else None

            wp.launch(
                ks["kary_f32_screen_batch"],
                dim=k0 * qa.n_bvh_tris,
                inputs=[
                    qa._wp_points_f32,
                    qa._wp_tris_i32,
                    st.dummy_active,
                    wp.int32(0),
                    wp.int32(k0),
                    shift_f_list[i],
                    u_f_list[i],
                    e1_f_list[i],
                    e2_f_list[i],
                    wp.float32(lo_v),
                    wp.float32(t_step),
                    wp.float32(hi_v),
                    mesh_b_q.id,
                    qb._wp_points_f32,
                    qb._wp_tris_i32,
                    b_lof_wp,
                    b_hif_wp,
                    wp.float32(b1_lo),
                    wp.float32(b1_hi),
                    wp.float32(b2_lo),
                    wp.float32(b2_hi),
                    wp.float32(bu_lo),
                    wp.float32(bu_hi),
                    wp.float32(f32_margins[i]),
                    wp.float32(floor_use),
                    wp.int32(mode_cur),
                    wp.int32(emit_all_cur),
                    wp.int32(w_idx),
                    wp.int32(w_idx * k_stride),
                    wp.int32(w_idx * slice_cap),
                    wp.int32(slice_cap),
                    wp.int32(0),
                    wp.int32(0),
                    st.batch_slot_lb_f32,
                    st.batch_global_ub_f32,
                    st.batch_pair_cnt,
                    st.batch_pair_queue,
                    st.batch_cand_cnt,
                    st.batch_cand_out,
                ],
                device=dev,
                stream=cur_stream,
            )

        if use_ms2:
            for s in range(n_streams2):
                st.streams[s].record_event(st.done_events[s])
                main_stream2.wait_event(st.done_events[s])

        if st.is_cuda:
            wp.copy(st.h_batch_pair_cnt, st.batch_pair_cnt, count=n_w2, stream=main_stream2)
            wp.copy(st.h_batch_slot_lb_f32, st.batch_slot_lb_f32, count=n_w2 * k_stride, stream=main_stream2)
            wp.synchronize_device(dev)
            pair_cnt_host = st.h_batch_pair_cnt_np[:n_w2]
            slot_lb_host = st.h_batch_slot_lb_np[: n_w2 * k_stride].reshape(n_w2, k_stride)
        else:
            pair_cnt_host = st.batch_pair_cnt.numpy()[:n_w2]
            slot_lb_host = st.batch_slot_lb_f32.numpy()[: n_w2 * k_stride].reshape(n_w2, k_stride)

        # --- Wave 3: Selective flat FP64 pair refinement ONLY on pairs that emitted candidates ---
        refine_w_ids: list[int] = []
        overflow_w_ids: set[int] = set()
        for w_idx in range(n_w2):
            cnt = int(pair_cnt_host[w_idx])
            if cnt > slice_cap:
                overflow_w_ids.add(w_idx)
            elif cnt > 0:
                refine_w_ids.append(w_idx)

        slot_d_host: np.ndarray | None = None
        if refine_w_ids:
            n_ref = len(refine_w_ids)
            n_streams3 = st.ensure_streams(min(16, n_ref))
            use_ms3 = n_streams3 > 1
            main_stream3 = wp.get_stream(dev) if use_ms3 else None
            if use_ms3:
                main_stream3.record_event(st.init_event)
                for s in range(n_streams3):
                    st.streams[s].wait_event(st.init_event)
            for r_idx, w_idx in enumerate(refine_w_ids):
                i = cur_wave_ids[w_idx]
                qa = qa_list[i]
                qb = qb_list[i]
                k0 = k0_map[i]
                lo_v = float(lo_arr[i])
                hi_v = float(hi_arr[i])
                t_step = max(0.0, hi_v - lo_v) / float(k0)
                early_stop_cur = 0.0 if emit_all_map[i] else float(pass_margin_arr[i])
                cur_stream = st.streams[r_idx % n_streams3] if use_ms3 else None
                wp.launch(
                    ks["kary_f64_pair_refine_batch"],
                    dim=int(pair_cnt_host[w_idx]),
                    inputs=[
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        wp.int32(k0),
                        u_wp_list[i],
                        e1_wp_list[i],
                        e2_wp_list[i],
                        wp.float64(lo_v),
                        wp.float64(t_step),
                        wp.float64(hi_v),
                        wp.float64(early_stop_cur),
                        wp.int32(w_idx * slice_cap),
                        wp.int32(w_idx * k_stride),
                        wp.int32(w_idx),
                        wp.int32(1),
                        st.batch_pair_queue,
                        st.batch_slot_d_f64,
                        st.batch_pair_best_k,
                    ],
                    device=dev,
                    stream=cur_stream,
                )
            if use_ms3:
                for s in range(n_streams3):
                    st.streams[s].record_event(st.done_events[s])
                    main_stream3.wait_event(st.done_events[s])
            if st.is_cuda:
                wp.copy(st.h_batch_slot_d_f64, st.batch_slot_d_f64, count=n_w2 * k_stride, stream=main_stream3)
                wp.synchronize_device(dev)
                slot_d_host = st.h_batch_slot_d_np[: n_w2 * k_stride].reshape(n_w2, k_stride)
            else:
                slot_d_host = st.batch_slot_d_f64.numpy()[: n_w2 * k_stride].reshape(n_w2, k_stride)

        blocked_solve_list: list[tuple[int, int, int, float, float, float]] = []
        overflow_list: list[tuple[int, int]] = []

        for w_idx, i in enumerate(cur_wave_ids):
            tk = tasks[i]
            if w_idx in overflow_w_ids:
                overflow_list.append((w_idx, i))
                continue

            k0 = k0_map[i]
            cnt = int(pair_cnt_host[w_idx])
            lb0 = slot_lb_host[w_idx, :k0]
            d0 = slot_d_host[w_idx, :k0] if (slot_d_host is not None and cnt > 0) else None
            pm = float(pass_margin_arr[i])

            bad0 = [k for k in range(k0) if d0 is not None and float(d0[k]) < pm]
            if not bad0:
                if not known_blocked[i]:
                    if d0 is not None:
                        d_clear = float(min(min(float(lb0[k]), float(d0[k])) for k in range(k0)))
                    else:
                        d_clear = float(np.min(lb0))
                    results[i] = ("clear", tk.stop_mm, d_clear, 1)
                    continue
                lo_v = float(lo_arr[i])
                sw_i = float(tk.resolution_mm) if tk.seating_window_mm is None else float(tk.seating_window_mm)
                if sw_i > 0.0 and lo_v <= tk.stop_mm + sw_i + 1.0e-9:
                    r_ex = _pair_distance_gpu_impl(
                        tk.moving_part,
                        tk.placed_part,
                        offset_a=tk.outward * lo_v,
                        check_penetration=False,
                        max_dist_mm=None,
                        exact=True,
                    )
                    if 0.9 * r_ex.min_distance_mm >= (lo_v - tk.stop_mm) - 1.0e-12:
                        results[i] = ("clear", tk.stop_mm, min(r_ex.min_distance_mm, float(ub_mins[i])), 2)
                        continue
                results[i] = ("stopped", lo_v, float(last_bad_d[i]), 1)
                if lo_v > _definite_blocker_floor(i) and lo_v > step_best_t.get(tk.step_idx, -1.0):
                    step_best_t[tk.step_idx] = lo_v
                continue

            k_star = bad0[-1]
            lo_v = float(lo_arr[i])
            hi_v = float(hi_arr[i])
            t_step0 = max(0.0, hi_v - lo_v) / float(k0)
            new_lo = lo_v + float(k_star) * t_step0
            new_hi = hi_v if (k_star + 1 >= k0) else (new_lo + t_step0)
            bad_gap = float(d0[k_star])  # type: ignore[index]
            if new_lo > _definite_blocker_floor(i) and new_lo > step_best_t.get(tk.step_idx, -1.0):
                step_best_t[tk.step_idx] = new_lo
            blocked_solve_list.append((w_idx, i, k_star, new_lo, new_hi, bad_gap))

        # Process highest-t_hi blockers first within each step so sibling blockers strictly behind
        # the winning t* skip solve_pairs_max_t_batch completely (exact tie-breaking preserved).
        blocked_solve_list.sort(key=lambda item: (tasks[item[1]].step_idx, -item[4], tasks[item[1]].order_rank))
        for w_idx, i, k_star, new_lo, new_hi, bad_gap in blocked_solve_list:
            tk = tasks[i]
            pm = float(pass_margin_arr[i])
            fwin = float(final_win_arr[i])
            cnt = int(pair_cnt_host[w_idx])
            best_t = step_best_t.get(tk.step_idx, -1.0)
            if best_t >= 0.0 and new_hi < best_t - 1.0e-7:
                results[i] = ("stopped", new_lo, bad_gap, 1)
                continue

            evals_i = 1
            if cnt > 0 and (new_hi - new_lo) > fwin:
                qa = qa_list[i]
                qb = qb_list[i]
                t_init = max(new_lo, best_t - 1.0e-7) if best_t >= 0.0 else new_lo
                wp.launch(
                    ks["init_max_t"],
                    dim=1,
                    inputs=[st.max_t_f64, wp.float64(t_init), wp.float64(pm)],
                    device=dev,
                )
                wp.launch(
                    ks["solve_pairs_max_t_batch"],
                    dim=cnt,
                    inputs=[
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        u_wp_list[i],
                        wp.int32(k_star),
                        wp.float64(t_init),
                        wp.float64(new_hi),
                        wp.float64(pm),
                        wp.float64(fwin),
                        wp.int32(w_idx * slice_cap),
                        st.batch_pair_queue,
                        st.max_t_f64,
                    ],
                    device=dev,
                )
                wp.launch(
                    ks["eval_pairs_at_t_batch"],
                    dim=cnt,
                    inputs=[
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        u_wp_list[i],
                        wp.int32(k_star),
                        wp.int32(w_idx * slice_cap),
                        st.batch_pair_queue,
                        st.max_t_f64,
                    ],
                    device=dev,
                )
                evals_i += 1
                wp.copy(st.h_max_t_f64, st.max_t_f64, count=2)
                wp.synchronize_device(dev)
                t_star = float(st.h_max_t_np[0])
                gap_star = float(st.h_max_t_np[1])
                if t_init > new_lo + 1.0e-12 and t_star <= t_init + 1.0e-12 and gap_star >= pm:
                    fin_lo = new_lo
                    fin_hi = min(new_hi, t_init)
                else:
                    fin_lo = t_star
                    fin_hi = min(new_hi, t_star + fwin)
                    if gap_star < pm:
                        bad_gap = gap_star
            else:
                fin_lo = new_lo
                fin_hi = new_hi

            sw_i = float(tk.resolution_mm) if tk.seating_window_mm is None else float(tk.seating_window_mm)
            if sw_i > 0.0 and fin_hi <= tk.stop_mm + sw_i + 1.0e-9:
                r_ex = _pair_distance_gpu_impl(
                    tk.moving_part,
                    tk.placed_part,
                    offset_a=tk.outward * fin_hi,
                    check_penetration=False,
                    max_dist_mm=None,
                    exact=True,
                )
                evals_i += 1
                if 0.9 * r_ex.min_distance_mm >= (fin_hi - tk.stop_mm) - 1.0e-12:
                    results[i] = ("clear", tk.stop_mm, min(r_ex.min_distance_mm, float(ub_mins[i])), evals_i)
                    continue
            results[i] = ("stopped", fin_lo, bad_gap, evals_i)
            if fin_lo > _definite_blocker_floor(i) and fin_lo > step_best_t.get(tk.step_idx, -1.0):
                step_best_t[tk.step_idx] = fin_lo

        # Resolve any overflow pairs last, pruned/tightened by live step_best_t!
        overflow_list.sort(key=lambda item: (tasks[item[1]].step_idx, -float(hi_arr[item[1]]), tasks[item[1]].order_rank))
        for _, i in overflow_list:
            tk = tasks[i]
            best_t = step_best_t.get(tk.step_idx, -1.0)
            hi_v = float(hi_arr[i])
            if best_t >= 0.0 and hi_v < best_t - 1.0e-7:
                results[i] = ("clear", best_t, max(float(floor_rad_arr[i]), float(ub_mins[i])), 0)
                continue
            eff_stop = max(float(lo_arr[i]), best_t - 1.0e-7) if best_t >= 0.0 else float(lo_arr[i])
            res_ov = _swept_kary_search_gpu(
                [tk.moving_part],
                tk.placed_part,
                tk.outward,
                hi_v,
                eff_stop,
                tk.resolution_mm,
                tk.max_evaluations,
                seating_window_mm=tk.seating_window_mm,
            )
            results[i] = res_ov
            if res_ov[0] == "stopped" and float(res_ov[1]) > _definite_blocker_floor(i):
                if float(res_ov[1]) > step_best_t.get(tk.step_idx, -1.0):
                    step_best_t[tk.step_idx] = float(res_ov[1])

    return [r for r in results if r is not None]


def _advance_free_part_gpu(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    t_enter_mm: float,
    stop_mm: float,
    resolution_mm: float,
    max_evaluations: int,
    *,
    seating_window_mm: float | None = None,
) -> tuple[str, float, float, int]:
    """Conservative swept-interval + sphere-tracing of `moving_parts` past `placed_part`."""
    offset = max(stop_mm, t_enter_mm)
    evals = 0
    min_gap_seen = float("inf")
    small_step_streak = 0
    prev_gap = float("inf")
    last_gap = float("inf")

    thresh = resolution_mm / 0.9
    pass_margin = _swept_pass_margin(thresh)
    seat_win = float(resolution_mm) if seating_window_mm is None else float(seating_window_mm)
    final_window = max(2.0e-6, min(1.0e-4, 0.05 * thresh)) if thresh > 1.0e-4 else 2.0e-6

    use_gpu = (
        placed_part.device != "numpy"
        and all(m.device == placed_part.device for m in moving_parts)
        and warp_available()
        and wp is not None
    )
    if use_gpu and t_enter_mm > stop_mm:
        return _swept_kary_search_gpu(
            moving_parts,
            placed_part,
            outward,
            t_enter_mm,
            stop_mm,
            resolution_mm,
            max_evaluations,
            seating_window_mm=seat_win,
        )
    swept_tried = False

    def _exact_gap_at(t_val: float) -> float:
        off_v = outward * t_val
        ex_g = float("inf")
        for m in moving_parts:
            r_ex = _pair_distance_gpu_impl(
                m,
                placed_part,
                offset_a=off_v,
                check_penetration=False,
                max_dist_mm=ex_g if math.isfinite(ex_g) else None,
                exact=True,
            )
            if r_ex.min_distance_mm < ex_g:
                ex_g = r_ex.min_distance_mm
        return ex_g

    while True:
        off_vec = outward * offset
        gap = float("inf")
        for m in moving_parts:
            res = _pair_distance_gpu_impl(
                m,
                placed_part,
                offset_a=off_vec,
                check_penetration=False,
                max_dist_mm=gap if math.isfinite(gap) else None,
                exact=False,
                lb_shortcut_ratio=0.5,
            )
            if res.min_distance_mm < gap:
                gap = res.min_distance_mm
        evals += 1
        last_gap = gap
        if gap < min_gap_seen:
            min_gap_seen = gap

        remaining = offset - stop_mm
        if remaining <= 0.0:
            if gap < pass_margin:
                exact_gap = _exact_gap_at(offset)
                evals += 1
                gap = exact_gap
                if gap < min_gap_seen:
                    min_gap_seen = gap
                if gap < pass_margin and seat_win <= 0.0:
                    return "stopped", offset, gap, evals
            return "clear", offset, min_gap_seen, evals

        # 1-Lipschitz safe step preserving d(t) >= thresh across [offset - step, offset]
        safe_margin = gap if thresh <= 2.0e-6 else max(0.0, gap - thresh)
        step = min(0.9 * safe_margin, remaining)
        min_safe_step = resolution_mm if thresh <= 2.0e-6 else min(resolution_mm, max(1.0e-6, 0.05 * thresh))

        if gap < pass_margin or (step < min_safe_step and step < remaining):
            gap = _exact_gap_at(offset)
            evals += 1
            last_gap = gap
            if gap < min_gap_seen:
                min_gap_seen = gap
            if gap < pass_margin:
                if (
                    seat_win > 0.0
                    and offset <= stop_mm + seat_win + 1.0e-9
                    and 0.9 * gap >= (offset - stop_mm) - 1.0e-12
                ):
                    return "clear", stop_mm, min_gap_seen, evals
                return "stopped", offset, gap, evals
            safe_margin = gap if thresh <= 2.0e-6 else max(0.0, gap - thresh)
            step = min(0.9 * safe_margin, remaining)
            if thresh <= 2.0e-6 and step < resolution_mm and step < remaining:
                return "stopped", offset, gap, evals

        if evals >= max_evaluations:
            return "unresolved", offset, gap, evals

        if remaining > 6.0 * step and step < 4.0 and gap >= 0.65 * prev_gap:
            small_step_streak += 1
        else:
            small_step_streak = 0
        prev_gap = gap

        want_swept = (not swept_tried) and (
            (small_step_streak >= (1 if not use_gpu else 2) and remaining > (4.0 if not use_gpu else 6.0) * max(step, 1.0e-9))
            or (thresh > 2.0e-6 and remaining > 2.0 * max(step, 1.0e-9) and step < max(0.05, 0.1 * thresh))
            or (step <= 0.0 and remaining > 0.0)
        )
        if want_swept:
            if not use_gpu:
                swept_tried = True
                e1, e2, _ = _orthonormal_basis_from_z(outward)
                cull_full = max(pass_margin + 1.0e-4, min(max(2.0, thresh + 1.0), max(0.05, 1.25 * gap)))
                _, bvh_b = placed_part._get_cpu_bvh()

                def _cpu_swept_multi(t_a: float, t_b: float, c_rad: float, e_stop: float | None) -> float:
                    d_best_m = c_rad
                    for m_p in moving_parts:
                        _, bvh_m = m_p._get_cpu_bvh()
                        dm = _cpu_swept_interval_min_dist(
                            bvh_m,
                            bvh_b,
                            outward,
                            e1,
                            e2,
                            t_a,
                            t_b,
                            cull_rad_mm=d_best_m,
                            early_stop_d_mm=e_stop,
                        )
                        if dm < d_best_m:
                            d_best_m = dm
                        if e_stop is not None and d_best_m < e_stop:
                            break
                    return d_best_m

                d_swept = _cpu_swept_multi(stop_mm, offset, cull_full, pass_margin)
                evals += 1
                if d_swept >= pass_margin:
                    return "clear", stop_mm, min(min_gap_seen, d_swept), evals
                lo_b = stop_mm
                hi_b = offset
                last_bad_b = d_swept
                bisect_cull = max(1.0e-3, thresh + 1.0e-3)
                while (hi_b - lo_b) > final_window and evals < max_evaluations:
                    mid = 0.5 * (lo_b + hi_b)
                    d_hi = _cpu_swept_multi(mid, hi_b, bisect_cull, pass_margin)
                    evals += 1
                    if d_hi < pass_margin:
                        lo_b = mid
                        last_bad_b = d_hi
                    else:
                        hi_b = mid
                if (hi_b - lo_b) > final_window and evals >= max_evaluations:
                    return "unresolved", hi_b, last_bad_b, evals
                if seat_win > 0.0 and hi_b <= stop_mm + seat_win + 1.0e-9:
                    d_hi_ex = _exact_gap_at(hi_b)
                    evals += 1
                    if 0.9 * d_hi_ex >= (hi_b - stop_mm) - 1.0e-12:
                        return "clear", stop_mm, min(min_gap_seen, d_hi_ex), evals
                return "stopped", lo_b, last_bad_b, evals

            if use_gpu:
                swept_tried = True
                e1, e2, _ = _orthonormal_basis_from_z(outward)
                cull_full = max(pass_margin + 1.0e-4, min(max(2.0, thresh + 1.0), max(0.05, 1.25 * gap)))
                d_swept = _swept_interval_min_dist_gpu(
                    moving_parts,
                    placed_part,
                    outward,
                    e1,
                    e2,
                    stop_mm,
                    offset,
                    cull_rad_mm=cull_full,
                    early_stop_d_mm=pass_margin,
                    require_exact_gap=True,
                )
                evals += 1
                if d_swept >= pass_margin:
                    return "clear", stop_mm, min(min_gap_seen, d_swept), evals
                lo_b = stop_mm
                hi_b = offset
                last_bad_b = d_swept
                bisect_cull = max(1.0e-3, thresh + 1.0e-3)
                while (hi_b - lo_b) > final_window and evals < max_evaluations:
                    mid = 0.5 * (lo_b + hi_b)
                    d_hi = _swept_interval_min_dist_gpu(
                        moving_parts,
                        placed_part,
                        outward,
                        e1,
                        e2,
                        mid,
                        hi_b,
                        cull_rad_mm=bisect_cull,
                        early_stop_d_mm=pass_margin,
                    )
                    evals += 1
                    if d_hi < pass_margin:
                        lo_b = mid
                        last_bad_b = d_hi
                    else:
                        hi_b = mid
                if (hi_b - lo_b) > final_window and evals >= max_evaluations:
                    return "unresolved", hi_b, last_bad_b, evals
                if seat_win > 0.0 and hi_b <= stop_mm + seat_win + 1.0e-9:
                    d_hi_ex = _exact_gap_at(hi_b)
                    evals += 1
                    if 0.9 * d_hi_ex >= (hi_b - stop_mm) - 1.0e-12:
                        return "clear", stop_mm, min(min_gap_seen, d_hi_ex), evals
                return "stopped", lo_b, last_bad_b, evals

        if step <= 0.0:
            return "stopped", offset, gap, evals
        offset = max(stop_mm, offset - step)

    return "unresolved", offset, last_gap, evals  # pragma: no cover
