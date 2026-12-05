"""Zero-copy GPU/Warp exact-CAD contact bridge for stock ``mujoco_warp``.

``mujoco`` and ``mujoco_warp`` are loaded lazily only when invoked.
"""
from __future__ import annotations

import importlib as importlib
import math as math
import sys as sys
import warnings as warnings
from collections.abc import Mapping as Mapping, Sequence as Sequence
from dataclasses import dataclass as dataclass
from typing import Any as Any

import numpy as np  # noqa: F401 - legacy export

from ._legacy_facade import _forward_legacy_patches
from ._mujoco import bridge as _bridge, compat as _compat, inspect as _inspect, specs as _specs
from ._mujoco.bridge import (
    RunoutMjWarpBridge as RunoutMjWarpBridge,
    _RUNOUT_GEOMCOLLISIONID_BASE as _RUNOUT_GEOMCOLLISIONID_BASE,
    _RUNOUT_GEOMCOLLISIONID_LIMIT as _RUNOUT_GEOMCOLLISIONID_LIMIT,
    _extract_mesh_inverse_for_geom as _extract_mesh_inverse_for_geom,
    _resolve_geom_body_id as _resolve_geom_body_id,
    _resolve_geom_id as _resolve_geom_id,
    attach_mujoco_warp as attach_mujoco_warp,
    wp as wp,
)
from ._mujoco.compat import (
    UNIT_TO_METERS as UNIT_TO_METERS,
    _MJENBL_SLEEP_FALLBACK as _MJENBL_SLEEP_FALLBACK,
    _MJGEOM_MESH_FALLBACK as _MJGEOM_MESH_FALLBACK,
    _MJGEOM_SDF_FALLBACK as _MJGEOM_SDF_FALLBACK,
    _MJ_MINVAL as _MJ_MINVAL,
    _geom_trid_index as _geom_trid_index,
    _mesh_frame_inverse_f64 as _mesh_frame_inverse_f64,
    _model_sleep_enabled as _model_sleep_enabled,
    _module_available as _module_available,
    _morton_order_3d as _morton_order_3d,
    _quat_wxyz_to_mat_f64 as _quat_wxyz_to_mat_f64,
    _require_mujoco as _require_mujoco,
    _require_mujoco_warp as _require_mujoco_warp,
    _sleep_enable_bit as _sleep_enable_bit,
    _to_numpy as _to_numpy,
    mujoco_available as mujoco_available,
    mujoco_warp_available as mujoco_warp_available,
    normalize_friction_5 as normalize_friction_5,
    resolve_unit_scale_to_m as resolve_unit_scale_to_m,
)
from ._mujoco.inspect import (
    _summarize_contact_subset as _summarize_contact_subset,
    inspect_contacts as inspect_contacts,
)
from ._mujoco.specs import (
    DEFAULT_CAND_CAP_PER_WORLD as DEFAULT_CAND_CAP_PER_WORLD,
    DEFAULT_MAX_CONTACTS_PER_PAIR as DEFAULT_MAX_CONTACTS_PER_PAIR,
    ContactFilterStats as ContactFilterStats,
    ContactPairSpec as ContactPairSpec,
    PairContactSummary as PairContactSummary,
    _DEFAULT_ADHESION as _DEFAULT_ADHESION,
    _DEFAULT_CONDIM as _DEFAULT_CONDIM,
    _DEFAULT_FRICTION_3 as _DEFAULT_FRICTION_3,
    _DEFAULT_SOLIMP as _DEFAULT_SOLIMP,
    _DEFAULT_SOLREF as _DEFAULT_SOLREF,
    _DEFAULT_SOLREFFRICTION as _DEFAULT_SOLREFFRICTION,
    _PreparedPair as _PreparedPair,
    _PreparedPart as _PreparedPart,
    _resolve_pair_material as _resolve_pair_material,
)
from .part import GpuBvhPart as GpuBvhPart
from .runtime import warp_available as warp_available

if wp is not None:
    from ._mujoco.bridge import (
        _batched_emit_slots_kernel as _batched_emit_slots_kernel,
        _batched_screen_kernel as _batched_screen_kernel,
        _batched_screen_margin_kernel as _batched_screen_margin_kernel,
        _batched_screen_sdf_filter_kernel as _batched_screen_sdf_filter_kernel,
        _batched_screen_sdf_kernel as _batched_screen_sdf_kernel,
        _batched_screen_sdf_margin_filter_kernel as _batched_screen_sdf_margin_filter_kernel,
        _batched_screen_sdf_margin_kernel as _batched_screen_sdf_margin_kernel,
        _batched_screen_shell_resolve_kernel as _batched_screen_shell_resolve_kernel,
        _batched_screen_shell_resolve_margin_kernel as _batched_screen_shell_resolve_margin_kernel,
        _batched_witness_ambig_dir_kernel as _batched_witness_ambig_dir_kernel,
        _batched_witness_fast_dir_kernel as _batched_witness_fast_dir_kernel,
        _batched_witness_kernel as _batched_witness_kernel,
        _build_part_sdf_fine_kernel as _build_part_sdf_fine_kernel,
        _build_part_sdf_grid_kernel as _build_part_sdf_grid_kernel,
        _closest_pt_sign_cert_f32 as _closest_pt_sign_cert_f32,
        _closest_pt_tri_f32 as _closest_pt_tri_f32,
        _closest_pt_tri_f64 as _closest_pt_tri_f64,
        _make_contact_frame as _make_contact_frame,
        _mat33f_to_rows_d as _mat33f_to_rows_d,
        _mj_quat_to_mat_rows_d as _mj_quat_to_mat_rows_d,
        _mul_mat3_rows_d as _mul_mat3_rows_d,
        _prep_rel_xforms_kernel as _prep_rel_xforms_kernel,
        _prep_rel_xforms_xmat_kernel as _prep_rel_xforms_xmat_kernel,
        _ray_check_watertight_f32 as _ray_check_watertight_f32,
        _ray_check_watertight_nt_f32 as _ray_check_watertight_nt_f32,
        _rot_d as _rot_d,
        _slot_idx_general as _slot_idx_general,
        _suppress_duplicate_sleep_worlds_kernel as _suppress_duplicate_sleep_worlds_kernel,
        _transpose_rows_d as _transpose_rows_d,
        _vec5 as _vec5,
        _write_contact_mjw as _write_contact_mjw,
        _xform_d as _xform_d,
    )

__all__ = [
    "UNIT_TO_METERS", "DEFAULT_MAX_CONTACTS_PER_PAIR", "DEFAULT_CAND_CAP_PER_WORLD",
    "mujoco_available", "mujoco_warp_available", "resolve_unit_scale_to_m", "normalize_friction_5",
    "ContactPairSpec", "PairContactSummary", "ContactFilterStats", "RunoutMjWarpBridge",
    "attach_mujoco_warp", "inspect_contacts",
]

_forward_legacy_patches(__name__, _bridge, _compat, _inspect, _specs)
