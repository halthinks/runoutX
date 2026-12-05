"""Continuous swept-prism disassembly and multi-step assembly sequence verification on GPU."""
from __future__ import annotations

import heapq as heapq
import math as math
import threading as threading
import time as time
import weakref as weakref
from collections.abc import Mapping as Mapping, Sequence as Sequence
from dataclasses import dataclass as dataclass
from typing import Any as Any

import numpy as np  # noqa: F401 - legacy export

from ._legacy_facade import _forward_legacy_patches
from ._swept import api as _api, geometry as _geometry, search as _search, sliding as _sliding
from ._swept.api import (
    check_assembly_sequence_gpu as check_assembly_sequence_gpu,
    check_removable_gpu as check_removable_gpu,
)
from ._swept.geometry import (
    _CPU_SWEPT_STATE_LOCAL as _CPU_SWEPT_STATE_LOCAL,
    _PART_AXIS_AABB_CACHE as _PART_AXIS_AABB_CACHE,
    _PART_AXIS_CACHE_LOCK as _PART_AXIS_CACHE_LOCK,
    _PART_AXIS_RADIAL_CACHE as _PART_AXIS_RADIAL_CACHE,
    _aabb_proj_bounds_centered as _aabb_proj_bounds_centered,
    _broadphase_free_step as _broadphase_free_step,
    _canonical_axis_basis as _canonical_axis_basis,
    _cardinal_axis_proj as _cardinal_axis_proj,
    _ensure_parts_radial_bounds as _ensure_parts_radial_bounds,
    _get_parts_axis_aabb as _get_parts_axis_aabb,
    _get_swept_state as _get_swept_state,
    _min_r_tris_2d_cpu as _min_r_tris_2d_cpu,
    _names_tuple as _names_tuple,
    _project_part_basis as _project_part_basis,
    _split_weld as _split_weld,
    _swept_f32_margin as _swept_f32_margin,
    _swept_pass_margin as _swept_pass_margin,
    _validate_welds as _validate_welds,
    wp as wp,
)
from ._swept.search import (
    _SweptPairTask as _SweptPairTask,
    _advance_free_part_gpu as _advance_free_part_gpu,
    _batched_positions_min_dist_gpu as _batched_positions_min_dist_gpu,
    _run_batched_swept_pairs_gpu as _run_batched_swept_pairs_gpu,
    _run_batched_swept_pairs_gpu_locked as _run_batched_swept_pairs_gpu_locked,
    _swept_interval_min_dist_gpu as _swept_interval_min_dist_gpu,
    _swept_interval_min_dist_gpu_locked as _swept_interval_min_dist_gpu_locked,
    _swept_kary_search_gpu as _swept_kary_search_gpu,
    _swept_kary_search_gpu_locked as _swept_kary_search_gpu_locked,
)
from ._swept.sliding import (
    _analyze_continuous_sliding_events_cpu as _analyze_continuous_sliding_events_cpu,
    _batched_sliding_screen as _batched_sliding_screen,
    _check_flush_seat_lift as _check_flush_seat_lift,
    _clip_poly_2d_halfplane as _clip_poly_2d_halfplane,
    _clip_tri_pair_2d as _clip_tri_pair_2d,
    _eval_axial_neighbor_z as _eval_axial_neighbor_z,
    _exact_gap_at_t as _exact_gap_at_t,
    _find_2d_overlapping_tri_pairs as _find_2d_overlapping_tri_pairs,
    _find_continuous_sliding_events_cpu as _find_continuous_sliding_events_cpu,
    _finish_step_post_free as _finish_step_post_free,
    _max_z_hi_over_poly_2d as _max_z_hi_over_poly_2d,
    _min_z_lo_over_poly_2d as _min_z_lo_over_poly_2d,
    _poly_area_and_centroid_2d as _poly_area_and_centroid_2d,
    _prep_sliding_tris_2d as _prep_sliding_tris_2d,
    _tri_overlaps_poly_2d_conservative as _tri_overlaps_poly_2d_conservative,
)
from .cpu_bvh import _cpu_swept_interval_min_dist as _cpu_swept_interval_min_dist
from .distance import (
    _is_chord_tangent_exempt as _is_chord_tangent_exempt,
    _pair_distance_gpu_impl as _pair_distance_gpu_impl,
    _part_pen_mode as _part_pen_mode,
    overlap_volume_mm3 as overlap_volume_mm3,
)
from .kernels import _get_warp_kernels as _get_warp_kernels
from .kernels_swept import (
    _SweptGpuState as _SweptGpuState,
    _get_swept_gpu_state as _get_swept_gpu_state,
    _get_swept_kernels as _get_swept_kernels,
)
from .mesh_utils import (
    _manifold3d_available as _manifold3d_available,
    _orthonormal_basis_from_z as _orthonormal_basis_from_z,
    _unit_vec3 as _unit_vec3,
)
from .part import GpuBvhPart as GpuBvhPart, _normalize_parts_map as _normalize_parts_map
from .runtime import (
    _cpu_worker_count as _cpu_worker_count,
    _ensure_warp_module_loaded as _ensure_warp_module_loaded,
    _get_cpu_pool as _get_cpu_pool,
    resolve_device as resolve_device,
    warp_available as warp_available,
)
from .types import (
    OVERLAP_TOL_MM3 as OVERLAP_TOL_MM3,
    AssemblySequenceResult as AssemblySequenceResult,
    SequenceStepResult as SequenceStepResult,
    SequenceStepSpec as SequenceStepSpec,
)

_forward_legacy_patches(__name__, _api, _geometry, _search, _sliding)
