"""Orchestrate continuous removal and multi-step assembly checks."""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..mesh_utils import _unit_vec3
from ..part import GpuBvhPart, _normalize_parts_map
from ..runtime import _cpu_worker_count, _get_cpu_pool, resolve_device, warp_available
from ..types import AssemblySequenceResult, OVERLAP_TOL_MM3, SequenceStepResult, SequenceStepSpec
from .geometry import (
    _broadphase_free_step,
    _canonical_axis_basis,
    _ensure_parts_radial_bounds,
    _get_parts_axis_aabb,
    _names_tuple,
    _split_weld,
    _validate_welds,
    wp,
)
from .search import _SweptPairTask, _advance_free_part_gpu, _run_batched_swept_pairs_gpu
from .sliding import _check_flush_seat_lift, _finish_step_post_free


def check_removable_gpu(
    parts: Mapping[str, Any] | Sequence[Any],
    moving: str | Sequence[str],
    outward: Sequence[float] | np.ndarray,
    *,
    placed: Sequence[str] | None = None,
    travel_mm: float = 200.0,
    min_clearance_mm: float = 0.0,
    sliding: Sequence[str] = (),
    sliding_step_mm: float | None = None,
    max_evaluations: int = 10000,
    overlap_tol_mm3: float = OVERLAP_TOL_MM3,
    chord_penetration_guard: bool = True,
    welds: Sequence[Sequence[str]] | None = None,
    device: str | None = None,
) -> SequenceStepResult:
    """Test whether rigid group `moving` can be withdrawn along `outward` past `placed`.

    Continuous rigid-body disassembly verification semantics:
    - Auto-extends travel beyond every placed part's projection along `outward`.
    - Exact 3D broadphase lower bound `hypot(d_perp, max(0, ms0 - ps1))` + exact FP64 2D radial
      annulus broadphase culls provably disjoint pairs without underreporting `min_gap_mm`.
    - Batched multi-stream GPU continuous swept K-ary solver certifies the continuous interval
      across `[0, travel_mm]` (checking collision across the full withdrawal and permitting a
      flush-seated part at `t = 0` to lift cleanly off its seat across `(0, min_clearance_mm]`
      when it is collision-free on `(0, min_clearance_mm]` and achieves `>= min_clearance_mm`
      for all `t >= min_clearance_mm`).
    - Final position overlap check (`<= overlap_tol_mm3`) via `manifold3d`, skipped whenever
      the gap at seating approach exceeds the remaining travel.
    - Parts named in `sliding` are screened across all `K` sampled positions in ONE batched
      GPU launch, escalating only penetrating/crossing poses to `manifold3d`.
    """
    t0 = time.perf_counter()
    moving_t = _names_tuple(moving)
    sliding_t = _names_tuple(sliding)

    try:
        parts_map = _normalize_parts_map(parts, device=device)
        moving_set = set(moving_t)
        placed_t = (
            tuple(n for n in parts_map if n not in moving_set)
            if placed is None
            else _names_tuple(placed)
        )
        if not moving_t or len(moving_set) != len(moving_t):
            raise ValueError(f"Unknown, repeated, or overlapping part names: {moving_t}")
        if (
            not all(n in parts_map for n in moving_t)
            or (placed is not None and not all(n in parts_map for n in placed_t))
            or (sliding_t and not all(n in parts_map for n in sliding_t))
        ):
            unknown = [n for n in (*moving_t, *placed_t, *sliding_t) if n not in parts_map]
            raise ValueError(f"Unknown, repeated, or overlapping part names: {unknown}")
        if placed is not None and any(n in moving_set for n in placed_t):
            raise ValueError(f"Unknown, repeated, or overlapping part names: {moving_t}")
        if not (
            math.isfinite(float(travel_mm))
            and float(travel_mm) > 0.0
            and math.isfinite(float(min_clearance_mm))
            and float(min_clearance_mm) >= 0.0
            and math.isfinite(float(overlap_tol_mm3))
            and float(overlap_tol_mm3) >= 0.0
            and int(max_evaluations) > 0
        ):
            raise ValueError(
                "Finite travel_mm > 0, min_clearance_mm >= 0, overlap_tol_mm3 >= 0, "
                "and max_evaluations > 0 required"
            )
        if sliding_step_mm is not None and not (
            math.isfinite(float(sliding_step_mm)) and float(sliding_step_mm) > 0.0
        ):
            raise ValueError(f"sliding_step_mm must be finite and > 0, got {sliding_step_mm!r}")
        u = _unit_vec3(outward)
        weld_pairs = _validate_welds(welds, parts_map)
    except Exception as exc:
        return SequenceStepResult(
            passed=False,
            status="checker_error",
            reason="error",
            moving=moving_t,
            placed=(),
            outward=(0.0, 0.0, 0.0),
            blocked_by=None,
            min_gap_mm=None,
            failure_t_mm=None,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            note=f"{type(exc).__name__}: {exc}",
        )

    active_dev = parts_map[moving_t[0]].device if moving_t else resolve_device(device)
    out_tuple = (float(u[0]), float(u[1]), float(u[2]))
    torn = _split_weld(moving_t, weld_pairs)
    if torn is not None:
        return SequenceStepResult(
            passed=False,
            status="fail",
            reason="welded",
            moving=moving_t,
            placed=placed_t,
            outward=out_tuple,
            blocked_by=torn[1],
            min_gap_mm=None,
            failure_t_mm=0.0,
            certified_travel_mm=0.0,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            note=f"{torn[0]} is welded to {torn[1]}, which does not move with it",
        )

    if not placed_t:
        return SequenceStepResult(
            passed=True,
            status="pass",
            reason="",
            moving=moving_t,
            placed=placed_t,
            outward=out_tuple,
            blocked_by=None,
            min_gap_mm=float("inf"),
            failure_t_mm=None,
            certified_travel_mm=float(travel_mm),
            n_evals=0,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
        )

    moving_parts = [parts_map[n] for n in moving_t]
    if sliding_t:
        sliding_set = set(sliding_t)
        guides = [n for n in placed_t if n in sliding_set]
        free_names = [n for n in placed_t if n not in sliding_set]
    else:
        guides = []
        free_names = list(placed_t)

    seating_stop = 0.0 if float(min_clearance_mm) > 0.0 else 1.0e-5
    resolution = max(1.0e-6, 0.9 * float(min_clearance_mm))
    seating_window = 0.0 if float(min_clearance_mm) > 0.0 else resolution

    eff_travel, overall_min_gap, need_t0_names, active_free, m_bounds, e1_rh, e2_rh = _broadphase_free_step(
        moving_parts, free_names, parts_map, u, travel_mm, min_clearance_mm
    )

    total_evals = 0
    gpu_evals = 0
    worst_fail: tuple[str, str, float, float] | None = None

    use_gpu_batch = (
        len(moving_parts) == 1
        and len(active_free) >= 1
        and active_dev != "numpy"
        and all(parts_map[pn].device == active_dev for _, pn, _ in active_free)
        and warp_available()
        and wp is not None
    )

    if use_gpu_batch:
        m0 = moving_parts[0]
        tasks = [
            _SweptPairTask(
                step_idx=0,
                order_rank=r_i,
                moving_part=m0,
                placed_part=parts_map[pname],
                placed_name=pname,
                outward=u,
                e1=e1_rh,
                e2=e2_rh,
                t_enter_mm=t_enter,
                stop_mm=seating_stop,
                resolution_mm=resolution,
                max_evaluations=max_evaluations,
                seating_window_mm=seating_window,
            )
            for r_i, (_, pname, t_enter) in enumerate(active_free)
        ]
        pair_results = _run_batched_swept_pairs_gpu(tasks, active_dev)
        for (_, pname, _), (end_state, end_t, end_gap, n_ev) in zip(active_free, pair_results):
            total_evals += n_ev
            if n_ev > 0:
                gpu_evals += n_ev
            if end_state == "stopped" and min_clearance_mm > 0.0:
                is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                    moving_parts, parts_map[pname], u, end_t, min_clearance_mm, max_evaluations
                )
                total_evals += seat_ev
                if seat_ev > 0:
                    gpu_evals += seat_ev
                if is_seat:
                    end_state = "clear"
                    end_gap = seat_gap
                    need_t0_names.append(pname)
            if end_gap < overall_min_gap:
                overall_min_gap = end_gap
            if end_state != "clear":
                if worst_fail is None or end_t > worst_fail[2] + 1.0e-9:
                    worst_fail = (pname, end_state, end_t, end_gap)
            elif end_gap <= seating_stop + 1.0e-7 and pname not in need_t0_names:
                need_t0_names.append(pname)
    else:
        n_w_rem = min(_cpu_worker_count(max_workers=2), len(active_free)) if (active_dev == "numpy" and len(active_free) >= 2) else 1
        cpu_rem_pool = _get_cpu_pool(n_w_rem, max_workers=2) if n_w_rem > 1 else None
        if cpu_rem_pool is not None:
            for m in moving_parts:
                _, bm = m._get_cpu_bvh()
                bm.get_kdtree()
            for _, pname, _ in active_free:
                _, bp = parts_map[pname]._get_cpu_bvh()
                bp.get_kdtree()

            def _run_rem_bucket(items_b: list[tuple[float, str, float]]) -> list[tuple[str, str, float, float, int]]:
                out_r: list[tuple[str, str, float, float, int]] = []
                for _, pname_i, t_enter_i in items_b:
                    st_i, et_i, eg_i, nev_i = _advance_free_part_gpu(
                        moving_parts,
                        parts_map[pname_i],
                        u,
                        t_enter_i,
                        seating_stop,
                        resolution,
                        max_evaluations,
                        seating_window_mm=seating_window,
                    )
                    out_r.append((pname_i, st_i, et_i, eg_i, nev_i))
                return out_r

            r_buckets: list[list[tuple[float, str, float]]] = [[] for _ in range(n_w_rem)]
            for ri_b, item_r in enumerate(active_free):
                r_buckets[ri_b % n_w_rem].append(item_r)
            flat_rem = [x for ch in cpu_rem_pool.map(_run_rem_bucket, [b for b in r_buckets if b]) for x in ch]
            for pname, end_state, end_t, end_gap, n_ev in flat_rem:
                total_evals += n_ev
                if end_state == "stopped" and min_clearance_mm > 0.0:
                    is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                        moving_parts, parts_map[pname], u, end_t, min_clearance_mm, max_evaluations
                    )
                    total_evals += seat_ev
                    if is_seat:
                        end_state = "clear"
                        end_gap = seat_gap
                        need_t0_names.append(pname)
                if end_gap < overall_min_gap:
                    overall_min_gap = end_gap
                if end_state != "clear":
                    if worst_fail is None or end_t > worst_fail[2] + 1.0e-9:
                        worst_fail = (pname, end_state, end_t, end_gap)
                elif end_gap <= seating_stop + 1.0e-7 and pname not in need_t0_names:
                    need_t0_names.append(pname)
        else:
            for _, pname, t_enter in active_free:
                stop = seating_stop if worst_fail is None else worst_fail[2]
                if worst_fail is not None and t_enter <= stop:
                    continue
                end_state, end_t, end_gap, n_ev = _advance_free_part_gpu(
                    moving_parts,
                    parts_map[pname],
                    u,
                    t_enter,
                    stop,
                    resolution,
                    max_evaluations,
                    seating_window_mm=seating_window,
                )
                total_evals += n_ev
                if active_dev != "numpy" and n_ev > 0:
                    gpu_evals += n_ev
                if end_state == "stopped" and min_clearance_mm > 0.0:
                    is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                        moving_parts, parts_map[pname], u, end_t, min_clearance_mm, max_evaluations
                    )
                    total_evals += seat_ev
                    if active_dev != "numpy" and seat_ev > 0:
                        gpu_evals += seat_ev
                    if is_seat:
                        end_state = "clear"
                        end_gap = seat_gap
                        need_t0_names.append(pname)
                if end_gap < overall_min_gap:
                    overall_min_gap = end_gap
                if end_state != "clear":
                    worst_fail = (pname, end_state, end_t, end_gap)
                elif end_gap <= seating_stop + 1.0e-7 and pname not in need_t0_names:
                    need_t0_names.append(pname)

    return _finish_step_post_free(
        t0=t0,
        moving_t=moving_t,
        placed_t=placed_t,
        out_tuple=out_tuple,
        u=u,
        e1_rh=e1_rh,
        e2_rh=e2_rh,
        moving_parts=moving_parts,
        free_names=free_names,
        guides=guides,
        parts_map=parts_map,
        m_bounds=m_bounds,
        eff_travel=eff_travel,
        travel_mm=travel_mm,
        allowance=seating_stop,
        min_clearance_mm=min_clearance_mm,
        sliding_step_mm=sliding_step_mm,
        max_evaluations=max_evaluations,
        overlap_tol_mm3=overlap_tol_mm3,
        chord_penetration_guard=chord_penetration_guard,
        active_dev=active_dev,
        total_evals=total_evals,
        gpu_evals=gpu_evals,
        overall_min_gap=overall_min_gap,
        worst_fail=worst_fail,
        need_t0_names=need_t0_names,
    )


def check_assembly_sequence_gpu(
    parts: Mapping[str, Any] | Sequence[Any],
    steps: Sequence[SequenceStepSpec | Mapping[str, Any]],
    *,
    min_clearance_mm: float = 0.0,
    max_evaluations: int = 10000,
    overlap_tol_mm3: float = OVERLAP_TOL_MM3,
    chord_penetration_guard: bool = True,
    welds: Sequence[Sequence[str]] | None = None,
    stop_on_first_failure: bool = False,
    device: str | None = None,
) -> AssemblySequenceResult:
    """Verify a multi-step assembly insertion order using batched GPU BVH swept disassembly.

    Multi-step assembly sequence verification semantics:
    - Parts not named in any step form the stationary base placed from the start.
    - Each step specifies `direction` (insertion direction; `outward = -direction`)
      or explicit `outward` withdrawal direction.
    - Every step is tested against earlier steps + base; later steps are absent.
    - When `stop_on_first_failure=True`, evaluation halts as soon as the earliest failing step
      is identified; when `False` (default), all steps are evaluated and reported in `per_step`.
    """
    t0 = time.perf_counter()
    parts_map = _normalize_parts_map(parts, device=device)
    try:
        if not (
            math.isfinite(float(min_clearance_mm))
            and float(min_clearance_mm) >= 0.0
            and math.isfinite(float(overlap_tol_mm3))
            and float(overlap_tol_mm3) >= 0.0
            and int(max_evaluations) > 0
        ):
            raise ValueError(
                "Finite min_clearance_mm >= 0, overlap_tol_mm3 >= 0, and max_evaluations > 0 required"
            )
        weld_pairs = _validate_welds(welds, parts_map)
    except ValueError as exc:
        return AssemblySequenceResult(
            passed=False,
            status="checker_error",
            first_blocked_step=None,
            blocked_by=None,
            min_gap_mm=None,
            failure_t_mm=None,
            n_evals=0,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            per_step=[],
            problems=[str(exc)],
        )

    stepped: list[str] = []
    for st_spec in steps:
        pnames = (
            st_spec.parts
            if isinstance(st_spec, SequenceStepSpec)
            else _names_tuple(st_spec.get("parts") or st_spec.get("moving") or ())
        )
        stepped.extend(pnames)

    problems: list[str] = []
    has_dup = len(set(stepped)) != len(stepped)
    if has_dup:
        problems.append("a part is named by more than one step")

    stepped_set = set(stepped)
    placed_running: list[str] = [n for n in parts_map if n not in stepped_set]
    placed_running_set: set[str] = set(placed_running)
    n_steps_total = len(steps)

    # Parse all step specs upfront & snapshot each step's placed list
    parsed_steps: list[dict[str, Any]] = []
    for idx, st_spec in enumerate(steps):
        step_num = idx + 1
        placed_snap = tuple(placed_running)
        if isinstance(st_spec, SequenceStepSpec):
            moving_t = st_spec.parts
            outward_raw: tuple[float, float, float] | None = (
                -float(st_spec.direction[0]),
                -float(st_spec.direction[1]),
                -float(st_spec.direction[2]),
            )
            travel = float(st_spec.travel_mm)
            sliding = st_spec.sliding
            s_step = st_spec.sliding_step_mm
            step_id = st_spec.step_id or f"{step_num:03d}"
        else:
            moving_t = _names_tuple(st_spec.get("parts") or st_spec.get("moving") or ())
            step_id = str(st_spec.get("id", f"{step_num:03d}"))
            travel = float(st_spec.get("travel_mm", 200.0))
            sliding = _names_tuple(st_spec.get("sliding", ()))
            s_step = st_spec.get("sliding_step_mm")
            if "outward" in st_spec:
                ow = st_spec["outward"]
                outward_raw = (float(ow[0]), float(ow[1]), float(ow[2]))
            elif "direction" in st_spec:
                dr = st_spec["direction"]
                outward_raw = (-float(dr[0]), -float(dr[1]), -float(dr[2]))
            else:
                outward_raw = None

        overlap_placed = any(n in placed_running_set for n in moving_t)
        parsed_steps.append({
            "step_num": step_num,
            "step_id": step_id,
            "moving_t": moving_t,
            "placed_t": placed_snap,
            "overlap_placed": overlap_placed,
            "outward_raw": outward_raw,
            "travel": travel,
            "sliding": sliding,
            "s_step": s_step,
        })
        for n in moving_t:
            if n in parts_map and n not in placed_running_set:
                placed_running.append(n)
                placed_running_set.add(n)

    # Process steps in waves: 1 full wave when stop_on_first_failure=False, 32-step waves when True
    wave_size = 32 if stop_on_first_failure else max(1, n_steps_total)
    seating_stop = 0.0 if float(min_clearance_mm) > 0.0 else 1.0e-5
    resolution = max(1.0e-6, 0.9 * float(min_clearance_mm))
    seating_window = 0.0 if float(min_clearance_mm) > 0.0 else resolution

    # Shared axis caches across the entire sequence call
    all_part_names = list(parts_map.keys())
    all_parts_list = [parts_map[n] for n in all_part_names]
    part_to_idx = {n: i for i, n in enumerate(all_part_names)}
    n_all_parts = len(all_parts_list)
    is_cad_arr = np.array([p.n_bvh_tris > 256 for p in all_parts_list], dtype=bool)
    cad_indices = np.flatnonzero(is_cad_arr)
    cad_parts_list = [all_parts_list[int(i)] for i in cad_indices.tolist()]

    axis_aabb_arrs: dict[tuple[float, float, float], np.ndarray] = {}
    axis_radial_arrs: dict[tuple[float, float, float], np.ndarray | None] = {}
    wp_ready = (
        any(p.device != "numpy" for p in all_parts_list)
        and wp is not None
        and warp_available()
    )

    per_step: list[SequenceStepResult] = []
    total_evals = 0
    total_gpu_evals = 0
    min_gap_all = float("inf")

    for w_start in range(0, n_steps_total, wave_size):
        wave_specs = parsed_steps[w_start : w_start + wave_size]
        wave_len = len(wave_specs)
        wave_results: list[SequenceStepResult | None] = [None] * wave_len
        wave_ctx: list[dict[str, Any] | None] = [None] * wave_len
        gpu_tasks_by_dev: dict[str, list[_SweptPairTask]] = {}
        cpu_or_multi_steps: list[int] = []

        # 1. Validate each step in wave & collect unique canonical axes
        wave_axes: dict[
            tuple[float, float, float],
            tuple[tuple[float, float, float], np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray],
        ] = {}
        for loc_i, sp in enumerate(wave_specs):
            t_s0 = time.perf_counter()
            step_num = sp["step_num"]
            step_id = sp["step_id"]
            moving_t = sp["moving_t"]
            placed_t = sp["placed_t"]
            outward_raw = sp["outward_raw"]
            travel = sp["travel"]
            sliding = sp["sliding"]

            if outward_raw is None:
                res = SequenceStepResult(
                    passed=False,
                    status="checker_error",
                    reason="error",
                    moving=moving_t,
                    placed=placed_t,
                    outward=(0.0, 0.0, 0.0),
                    blocked_by=None,
                    min_gap_mm=None,
                    failure_t_mm=None,
                    step=step_num,
                    step_id=step_id,
                    wall_ms=(time.perf_counter() - t_s0) * 1.0e3,
                    note="Step requires 'direction' or 'outward'",
                )
                wave_results[loc_i] = res
                if stop_on_first_failure:
                    break
                continue

            try:
                unknown = [n for n in (*moving_t, *sliding) if n not in parts_map]
                if unknown or not moving_t or sp["overlap_placed"] or (len(moving_t) > 1 and len(set(moving_t)) != len(moving_t)):
                    raise ValueError(f"Unknown, repeated, or overlapping part names: {unknown or moving_t}")
                if not (
                    math.isfinite(float(travel))
                    and float(travel) > 0.0
                    and math.isfinite(float(min_clearance_mm))
                    and float(min_clearance_mm) >= 0.0
                    and int(max_evaluations) > 0
                ):
                    raise ValueError("Finite travel_mm > 0, min_clearance_mm >= 0, max_evaluations > 0 required")
                if sp["s_step"] is not None and not (
                    math.isfinite(float(sp["s_step"])) and float(sp["s_step"]) > 0.0
                ):
                    raise ValueError(f"sliding_step_mm must be finite and > 0, got {sp['s_step']!r}")
                u = _unit_vec3(outward_raw)
            except Exception as exc:
                res = SequenceStepResult(
                    passed=False,
                    status="checker_error",
                    reason="error",
                    moving=moving_t,
                    placed=(),
                    outward=(0.0, 0.0, 0.0),
                    blocked_by=None,
                    min_gap_mm=None,
                    failure_t_mm=None,
                    step=step_num,
                    step_id=step_id,
                    wall_ms=(time.perf_counter() - t_s0) * 1.0e3,
                    note=f"{type(exc).__name__}: {exc}",
                )
                wave_results[loc_i] = res
                if stop_on_first_failure:
                    break
                continue

            out_tuple = (float(u[0]), float(u[1]), float(u[2]))
            torn = _split_weld(moving_t, weld_pairs) if weld_pairs else None
            if torn is not None:
                res = SequenceStepResult(
                    passed=False,
                    status="fail",
                    reason="welded",
                    moving=moving_t,
                    placed=placed_t,
                    outward=out_tuple,
                    blocked_by=torn[1],
                    min_gap_mm=None,
                    failure_t_mm=0.0,
                    certified_travel_mm=0.0,
                    step=step_num,
                    step_id=step_id,
                    wall_ms=(time.perf_counter() - t_s0) * 1.0e3,
                    note=f"{torn[0]} is welded to {torn[1]}, which does not move with it",
                )
                wave_results[loc_i] = res
                if stop_on_first_failure:
                    break
                continue

            if not placed_t:
                wave_results[loc_i] = SequenceStepResult(
                    passed=True,
                    status="pass",
                    reason="",
                    moving=moving_t,
                    placed=placed_t,
                    outward=out_tuple,
                    blocked_by=None,
                    min_gap_mm=float("inf"),
                    failure_t_mm=None,
                    certified_travel_mm=float(travel),
                    n_evals=0,
                    step=step_num,
                    step_id=step_id,
                    wall_ms=(time.perf_counter() - t_s0) * 1.0e3,
                )
                continue

            cinfo = _canonical_axis_basis(u)
            ckey = cinfo[0]
            if ckey not in axis_aabb_arrs:
                axis_aabb_arrs[ckey] = _get_parts_axis_aabb(all_parts_list, ckey, cinfo[2], cinfo[3], cinfo[1])
            wave_axes[ckey] = cinfo

            moving_parts = [parts_map[n] for n in moving_t]
            if sliding:
                sliding_set = set(sliding)
                guides = [n for n in placed_t if n in sliding_set]
                free_names: Any = [n for n in placed_t if n not in sliding_set]
            else:
                guides = []
                free_names = placed_t
            active_dev = moving_parts[0].device if moving_parts else resolve_device(device)
            wave_ctx[loc_i] = {
                "t0": t_s0,
                "sp": sp,
                "u": u,
                "out_tuple": out_tuple,
                "cinfo": cinfo,
                "moving_parts": moving_parts,
                "guides": guides,
                "free_names": free_names,
                "active_dev": active_dev,
            }

        # 2. Precompute exact FP64 2D radial bounds in ONE batched GPU launch per unique axis
        #    for CAD parts (> 256 tris), stored in a flat (N, 4) array for zero-dict broadphase!
        for ckey, cinfo in wave_axes.items():
            if ckey not in axis_radial_arrs:
                if cad_parts_list:
                    rad_map = _ensure_parts_radial_bounds(
                        cad_parts_list, ckey, cinfo[2], cinfo[3], cinfo[1]
                    )
                    rad_arr = np.zeros((n_all_parts, 4), dtype=np.float64)
                    for idx_i, p_cad in zip(cad_indices.tolist(), cad_parts_list):
                        rad_arr[idx_i] = rad_map[p_cad]
                    axis_radial_arrs[ckey] = rad_arr
                else:
                    axis_radial_arrs[ckey] = None

        # 3. Vectorized broadphase across every step in the wave -> collect all active GPU tasks
        for loc_i, ctx in enumerate(wave_ctx):
            if ctx is None:
                continue
            sp = ctx["sp"]
            cinfo = ctx["cinfo"]
            ckey = cinfo[0]
            eff_travel, overall_min_gap, need_t0_names, active_free, m_bounds, e1_rh, e2_rh = _broadphase_free_step(
                ctx["moving_parts"],
                ctx["free_names"],
                parts_map,
                ctx["u"],
                sp["travel"],
                min_clearance_mm,
                all_aabb_arr=axis_aabb_arrs[ckey],
                part_to_idx=part_to_idx,
                moving_t=sp["moving_t"],
                radial_arr=axis_radial_arrs[ckey],
                is_cad_arr=is_cad_arr,
                canon_info=cinfo,
            )
            ctx["eff_travel"] = eff_travel
            ctx["overall_min_gap"] = overall_min_gap
            ctx["need_t0_names"] = need_t0_names
            ctx["active_free"] = active_free
            ctx["m_bounds"] = m_bounds
            ctx["e1_rh"] = e1_rh
            ctx["e2_rh"] = e2_rh
            ctx["total_evals"] = 0
            ctx["gpu_evals"] = 0
            ctx["worst_fail"] = None

            if not active_free:
                continue

            moving_parts = ctx["moving_parts"]
            active_dev = ctx["active_dev"]
            can_batch_gpu = (
                len(moving_parts) == 1
                and active_dev != "numpy"
                and all(parts_map[pn].device == active_dev for _, pn, _ in active_free)
                and wp_ready
            )
            if can_batch_gpu:
                m0 = moving_parts[0]
                tlist = gpu_tasks_by_dev.setdefault(active_dev, [])
                for r_i, (_, pname, t_enter) in enumerate(active_free):
                    tlist.append(
                        _SweptPairTask(
                            step_idx=loc_i,
                            order_rank=r_i,
                            moving_part=m0,
                            placed_part=parts_map[pname],
                            placed_name=pname,
                            outward=ctx["u"],
                            e1=e1_rh,
                            e2=e2_rh,
                            t_enter_mm=t_enter,
                            stop_mm=seating_stop,
                            resolution_mm=resolution,
                            max_evaluations=max_evaluations,
                            seating_window_mm=seating_window,
                        )
                    )
            else:
                cpu_or_multi_steps.append(loc_i)

        # 4. Execute ALL active GPU pairs across ALL steps in the wave in ONE multi-stream batch!
        t_batch0 = time.perf_counter()
        for dev, dev_tasks in gpu_tasks_by_dev.items():
            pair_outs = _run_batched_swept_pairs_gpu(dev_tasks, dev)
            for tk, (end_state, end_t, end_gap, n_ev) in zip(dev_tasks, pair_outs):
                ctx = wave_ctx[tk.step_idx]
                assert ctx is not None
                ctx["total_evals"] += n_ev
                if n_ev > 0:
                    ctx["gpu_evals"] += n_ev
                if end_state == "stopped" and min_clearance_mm > 0.0:
                    is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                        ctx["moving_parts"],
                        parts_map[tk.placed_name],
                        ctx["u"],
                        end_t,
                        min_clearance_mm,
                        max_evaluations,
                    )
                    ctx["total_evals"] += seat_ev
                    if seat_ev > 0:
                        ctx["gpu_evals"] += seat_ev
                    if is_seat:
                        end_state = "clear"
                        end_gap = seat_gap
                        ctx["need_t0_names"].append(tk.placed_name)
                if end_gap < ctx["overall_min_gap"]:
                    ctx["overall_min_gap"] = end_gap
                if end_state != "clear":
                    wf = ctx["worst_fail"]
                    if wf is None or end_t > wf[2] + 1.0e-9:
                        ctx["worst_fail"] = (tk.placed_name, end_state, end_t, end_gap)
                elif end_gap <= seating_stop + 1.0e-7 and tk.placed_name not in ctx["need_t0_names"]:
                    ctx["need_t0_names"].append(tk.placed_name)
        batch_wall_ms = (time.perf_counter() - t_batch0) * 1.0e3
        tot_batch_tasks = sum(len(v) for v in gpu_tasks_by_dev.values())

        # 5. Execute any CPU or multi-moving-part steps (parallelized across CPU cores for NumPy)
        cpu_seq_jobs: list[tuple[int, str, float]] = []
        serial_steps: list[int] = []
        for loc_i in cpu_or_multi_steps:
            ctx = wave_ctx[loc_i]
            assert ctx is not None
            if ctx["active_dev"] == "numpy":
                for _, pname, t_enter in ctx["active_free"]:
                    cpu_seq_jobs.append((loc_i, pname, t_enter))
            else:
                serial_steps.append(loc_i)

        if cpu_seq_jobs:
            # Pre-warm CPU BVHs + kdtree on all unique parts in these jobs
            warm_p: dict[int, GpuBvhPart] = {}
            for loc_i, pname, _ in cpu_seq_jobs:
                ctx = wave_ctx[loc_i]
                assert ctx is not None
                for m_p in ctx["moving_parts"]:
                    warm_p[id(m_p)] = m_p
                pp = parts_map[pname]
                warm_p[id(pp)] = pp
            for p_w in warm_p.values():
                _, bv_w = p_w._get_cpu_bvh()
                bv_w.get_kdtree()

            def _run_seq_cpu_job(job: tuple[int, str, float]) -> tuple[int, str, str, float, float, int]:
                loc_j, pname_j, t_enter_j = job
                ctx_j = wave_ctx[loc_j]
                assert ctx_j is not None
                st_j, et_j, eg_j, nev_j = _advance_free_part_gpu(
                    ctx_j["moving_parts"],
                    parts_map[pname_j],
                    ctx_j["u"],
                    t_enter_j,
                    seating_stop,
                    resolution,
                    max_evaluations,
                    seating_window_mm=seating_window,
                )
                return loc_j, pname_j, st_j, et_j, eg_j, nev_j

            n_w_seq = min(_cpu_worker_count(max_workers=2), len(cpu_seq_jobs)) if len(cpu_seq_jobs) >= 2 else 1
            seq_cpu_pool = _get_cpu_pool(n_w_seq, max_workers=2) if n_w_seq > 1 else None
            if seq_cpu_pool is not None:
                s_buckets: list[list[tuple[int, str, float]]] = [[] for _ in range(n_w_seq)]
                for si_b, j_s in enumerate(cpu_seq_jobs):
                    s_buckets[si_b % n_w_seq].append(j_s)

                def _run_seq_cpu_bucket(jobs_b: list[tuple[int, str, float]]) -> list[tuple[int, str, str, float, float, int]]:
                    return [_run_seq_cpu_job(j) for j in jobs_b]

                seq_cpu_outs = [x for ch in seq_cpu_pool.map(_run_seq_cpu_bucket, [b for b in s_buckets if b]) for x in ch]
            else:
                seq_cpu_outs = [_run_seq_cpu_job(j) for j in cpu_seq_jobs]
            for loc_j, pname_j, end_state, end_t, end_gap, n_ev in seq_cpu_outs:
                ctx = wave_ctx[loc_j]
                assert ctx is not None
                ctx["total_evals"] += n_ev
                if end_state == "stopped" and min_clearance_mm > 0.0:
                    is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                        ctx["moving_parts"],
                        parts_map[pname_j],
                        ctx["u"],
                        end_t,
                        min_clearance_mm,
                        max_evaluations,
                    )
                    ctx["total_evals"] += seat_ev
                    if is_seat:
                        end_state = "clear"
                        end_gap = seat_gap
                        ctx["need_t0_names"].append(pname_j)
                if end_gap < ctx["overall_min_gap"]:
                    ctx["overall_min_gap"] = end_gap
                if end_state != "clear":
                    wf = ctx["worst_fail"]
                    if wf is None or end_t > wf[2] + 1.0e-9:
                        ctx["worst_fail"] = (pname_j, end_state, end_t, end_gap)
                elif end_gap <= seating_stop + 1.0e-7 and pname_j not in ctx["need_t0_names"]:
                    ctx["need_t0_names"].append(pname_j)

        for loc_i in serial_steps:
            ctx = wave_ctx[loc_i]
            assert ctx is not None
            active_dev = ctx["active_dev"]
            moving_parts = ctx["moving_parts"]
            u = ctx["u"]
            for _, pname, t_enter in ctx["active_free"]:
                wf = ctx["worst_fail"]
                stop = seating_stop if wf is None else wf[2]
                if wf is not None and t_enter <= stop:
                    continue
                end_state, end_t, end_gap, n_ev = _advance_free_part_gpu(
                    moving_parts,
                    parts_map[pname],
                    u,
                    t_enter,
                    stop,
                    resolution,
                    max_evaluations,
                    seating_window_mm=seating_window,
                )
                ctx["total_evals"] += n_ev
                if active_dev != "numpy" and n_ev > 0:
                    ctx["gpu_evals"] += n_ev
                if end_state == "stopped" and min_clearance_mm > 0.0:
                    is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                        moving_parts,
                        parts_map[pname],
                        u,
                        end_t,
                        min_clearance_mm,
                        max_evaluations,
                    )
                    ctx["total_evals"] += seat_ev
                    if active_dev != "numpy" and seat_ev > 0:
                        ctx["gpu_evals"] += seat_ev
                    if is_seat:
                        end_state = "clear"
                        end_gap = seat_gap
                        ctx["need_t0_names"].append(pname)
                if end_gap < ctx["overall_min_gap"]:
                    ctx["overall_min_gap"] = end_gap
                if end_state != "clear":
                    ctx["worst_fail"] = (pname, end_state, end_t, end_gap)
                elif end_gap <= seating_stop + 1.0e-7 and pname not in ctx["need_t0_names"]:
                    ctx["need_t0_names"].append(pname)

        # 6. Finalize each step in strict sequential order (t=0 overlap, sliding, stop_on_first_failure)
        stopped_early = False
        for loc_i in range(wave_len):
            res = wave_results[loc_i]
            if res is None:
                ctx = wave_ctx[loc_i]
                if ctx is None:
                    # Wave terminated earlier on checker_error/weld under stop_on_first_failure
                    break
                sp = ctx["sp"]
                t_fin0 = time.perf_counter()
                res = _finish_step_post_free(
                    t0=t_fin0,
                    moving_t=sp["moving_t"],
                    placed_t=sp["placed_t"],
                    out_tuple=ctx["out_tuple"],
                    u=ctx["u"],
                    e1_rh=ctx["e1_rh"],
                    e2_rh=ctx["e2_rh"],
                    moving_parts=ctx["moving_parts"],
                    free_names=ctx["free_names"],
                    guides=ctx["guides"],
                    parts_map=parts_map,
                    m_bounds=ctx["m_bounds"],
                    eff_travel=ctx["eff_travel"],
                    travel_mm=sp["travel"],
                    allowance=seating_stop,
                    min_clearance_mm=min_clearance_mm,
                    sliding_step_mm=sp["s_step"],
                    max_evaluations=max_evaluations,
                    overlap_tol_mm3=overlap_tol_mm3,
                    chord_penetration_guard=chord_penetration_guard,
                    active_dev=ctx["active_dev"],
                    total_evals=ctx["total_evals"],
                    gpu_evals=ctx["gpu_evals"],
                    overall_min_gap=ctx["overall_min_gap"],
                    worst_fail=ctx["worst_fail"],
                    need_t0_names=ctx["need_t0_names"],
                )
                res.step = sp["step_num"]
                res.step_id = sp["step_id"]
                if tot_batch_tasks > 0 and ctx["gpu_evals"] > 0 and loc_i not in cpu_or_multi_steps:
                    res.wall_ms += batch_wall_ms * (len(ctx["active_free"]) / float(tot_batch_tasks))

            per_step.append(res)
            total_evals += res.n_evals
            total_gpu_evals += res.gpu_evals
            if res.min_gap_mm is not None and res.min_gap_mm < min_gap_all:
                min_gap_all = res.min_gap_mm
            if not res.passed:
                problems.append(f"step {res.step} ({', '.join(res.moving)}): {res.note}")
                if stop_on_first_failure:
                    stopped_early = True
                    break
        if stopped_early:
            break

    first_bad = next((r for r in per_step if not r.passed), None)
    has_err = any(r.status == "checker_error" for r in per_step) or has_dup
    status = "checker_error" if has_err else ("fail" if first_bad is not None else "pass")
    return AssemblySequenceResult(
        passed=(status == "pass"),
        status=status,
        first_blocked_step=None if first_bad is None else first_bad.step,
        blocked_by=None if first_bad is None else first_bad.blocked_by,
        min_gap_mm=min_gap_all if math.isfinite(min_gap_all) else None,
        failure_t_mm=None if first_bad is None else first_bad.failure_t_mm,
        n_evals=total_evals,
        gpu_evals=total_gpu_evals,
        wall_ms=(time.perf_counter() - t0) * 1.0e3,
        per_step=per_step,
        problems=problems,
    )
