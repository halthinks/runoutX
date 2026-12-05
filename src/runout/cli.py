"""Compatibility facade for Runout's terminal and agent CLI.

Keep the historical imports (including private helpers) and patch points here.
Command implementations live in :mod:`runout._cli`.
"""
from __future__ import annotations

import argparse as argparse
import contextlib as contextlib
import importlib as importlib
import io as io
import json as json
import logging as logging
import math as math
import os as os
import sys as sys
import time as time
from collections.abc import Iterator as Iterator, Mapping as Mapping, Sequence as Sequence
from dataclasses import dataclass as dataclass
from pathlib import Path as Path
from typing import Any as Any, TextIO as TextIO

import numpy as np  # noqa: F401 - compatibility re-export
from scipy.spatial import cKDTree as cKDTree

from . import __version__ as __version__
from .assembly import check_assembly_geometry_gpu as check_assembly_geometry_gpu
from .cpu_bvh import (
    _CpuBvh as _CpuBvh, _build_cpu_bvh as _build_cpu_bvh,
    _cpu_point_in_mesh_parity as _cpu_point_in_mesh_parity, _cross3_np as _cross3_np,
)
from .distance import (
    _is_chord_tangent_exempt as _is_chord_tangent_exempt,
    pair_distance_batch_gpu as pair_distance_batch_gpu, pair_distance_gpu as pair_distance_gpu,
    pair_distance_poses_gpu as pair_distance_poses_gpu,
)
from .mesh_io import (
    SUPPORTED_MESH_SUFFIXES as SUPPORTED_MESH_SUFFIXES, load_part_from_file as load_part_from_file,
    overlap_mesh_fp64 as overlap_mesh_fp64, write_binary_stl as write_binary_stl,
)
from .mesh_utils import (
    _aabb_gap_batch_f64 as _aabb_gap_batch_f64, _aabb_gap_f64 as _aabb_gap_f64,
    _apply_transform_points as _apply_transform_points,
)
from .part import GpuBvhPart as GpuBvhPart
from .runtime import (
    fp64_precision_self_test as fp64_precision_self_test, resolve_device as resolve_device,
    warp_available as warp_available,
)
from .step_io import step_backend_available as step_backend_available
from .swept import (
    check_assembly_sequence_gpu as check_assembly_sequence_gpu,
    check_removable_gpu as check_removable_gpu,
)
from .types import (
    DEFAULT_WALL_OPENING_MAX_DEG as DEFAULT_WALL_OPENING_MAX_DEG,
    OVERLAP_TOL_MM3 as OVERLAP_TOL_MM3, PRECISION_PRESETS as PRECISION_PRESETS,
    PairGeometryResult as PairGeometryResult, PrecisionPreset as PrecisionPreset,
    resolve_precision_preset as resolve_precision_preset,
)
from .wall_thickness import check_wall_thickness_gpu as check_wall_thickness_gpu

# Re-export the original CLI helpers as well as the entry point.
from ._cli.common import (
    _CANONICAL_PRECISION_NAMES as _CANONICAL_PRECISION_NAMES, _MAX_CLI_STEPS as _MAX_CLI_STEPS,
    _MAX_CLI_WALL_SAMPLES as _MAX_CLI_WALL_SAMPLES, _NAMED_AXES as _NAMED_AXES,
    _VEC_OR_RANGE_FLAGS as _VEC_OR_RANGE_FLAGS,
    _build_rotation_sweep_transforms as _build_rotation_sweep_transforms,
    _build_translation_sweep_transforms as _build_translation_sweep_transforms,
    _compose_transform_and_offset as _compose_transform_and_offset, _emit_json as _emit_json,
    _emit_line as _emit_line, _enrich_import_error as _enrich_import_error,
    _expand_input_paths as _expand_input_paths, _fmt_float as _fmt_float, _fmt_vec3 as _fmt_vec3,
    _get_manifest_bool as _get_manifest_bool, _get_manifest_float as _get_manifest_float,
    _has_manifold3d as _has_manifold3d, _isolated_execution as _isolated_execution,
    _json_float as _json_float, _json_vec3 as _json_vec3,
    _load_array_from_file as _load_array_from_file,
    _load_parts_from_paths as _load_parts_from_paths, _load_single_part as _load_single_part,
    _looks_like_negative_vec_or_axis as _looks_like_negative_vec_or_axis,
    _module_available as _module_available, _normalize_device_arg as _normalize_device_arg,
    _parse_angles_spec as _parse_angles_spec, _parse_axis_vec3 as _parse_axis_vec3,
    _parse_dir_vec3 as _parse_dir_vec3, _parse_transform_4x4_arg as _parse_transform_4x4_arg,
    _parse_vec3 as _parse_vec3, _precision_choices as _precision_choices,
    _preprocess_argv as _preprocess_argv, _require_manifold3d as _require_manifold3d,
    _require_step_backend as _require_step_backend,
    _resolve_cli_precision as _resolve_cli_precision,
    _rotation_matrices_axis_angles as _rotation_matrices_axis_angles,
    _step_backend_available as _step_backend_available,
    _system_memory_bytes as _system_memory_bytes,
    _validate_bounded_count as _validate_bounded_count,
    _validate_finite_float as _validate_finite_float,
    _validate_manifest_pair_list as _validate_manifest_pair_list,
    _validate_rigid_4x4 as _validate_rigid_4x4, _validate_rigid_batch as _validate_rigid_batch,
)
from ._cli.parser import (
    _add_common_output_flags as _add_common_output_flags,
    _add_precision_flag as _add_precision_flag, _build_parser as _build_parser, main as main,
)
from ._cli.static_cmds import (
    _WitnessMeshCache as _WitnessMeshCache, _build_witness_cache as _build_witness_cache,
    _cmd_check as _cmd_check, _cmd_convert as _cmd_convert, _cmd_doctor as _cmd_doctor,
    _cmd_info as _cmd_info, _cmd_pair as _cmd_pair, _cmd_poses as _cmd_poses,
    _compute_witness_points_fp64 as _compute_witness_points_fp64,
    _cpu_points_to_mesh_closest_fp64 as _cpu_points_to_mesh_closest_fp64,
    _deepest_penetration_witness_fp64 as _deepest_penetration_witness_fp64,
    _dual_bvh_closest_points_fp64 as _dual_bvh_closest_points_fp64,
    _export_clash_stl_for_pairs as _export_clash_stl_for_pairs,
    _pt_tri_closest_points_batch_fp64 as _pt_tri_closest_points_batch_fp64,
    _run_poses_check as _run_poses_check, _run_static_check as _run_static_check,
    _seg_seg_closest_points_batch_fp64 as _seg_seg_closest_points_batch_fp64,
    _tri_tri_closest_points_batch_fp64 as _tri_tri_closest_points_batch_fp64,
)
from ._cli.swept_cmds import (
    _cmd_sequence as _cmd_sequence, _cmd_swept as _cmd_swept, _cmd_wall as _cmd_wall,
    _normalize_sequence_steps as _normalize_sequence_steps,
    _run_sequence_check as _run_sequence_check, _run_wall_check as _run_wall_check,
)
from ._cli.verify_cmd import (
    _cmd_verify as _cmd_verify, _get_manifest_int as _get_manifest_int,
    _get_manifest_str as _get_manifest_str, _load_manifest_parts as _load_manifest_parts,
    _resolve_manifest_path as _resolve_manifest_path,
)

__all__ = ["main"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
