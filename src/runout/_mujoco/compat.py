"""Lazy optional imports, unit and friction conversions, and pose math."""
from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np


UNIT_TO_METERS: dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "cm": 1.0e-2,
    "centimeter": 1.0e-2,
    "centimeters": 1.0e-2,
    "centimetre": 1.0e-2,
    "centimetres": 1.0e-2,
    "mm": 1.0e-3,
    "millimeter": 1.0e-3,
    "millimeters": 1.0e-3,
    "millimetre": 1.0e-3,
    "millimetres": 1.0e-3,
    "um": 1.0e-6,
    "µm": 1.0e-6,
    "micrometer": 1.0e-6,
    "micrometers": 1.0e-6,
    "micron": 1.0e-6,
    "microns": 1.0e-6,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
}


_MJGEOM_MESH_FALLBACK: int = 7
_MJGEOM_SDF_FALLBACK: int = 8
_MJ_MINVAL: float = 1.0e-15
_MJENBL_SLEEP_FALLBACK: int = 1 << 4  # mujoco.mjtEnableBit.mjENBL_SLEEP in MuJoCo 4.x


def _sleep_enable_bit() -> int:
    if mujoco_available():
        try:
            mj = importlib.import_module("mujoco")
            if hasattr(mj, "mjtEnableBit") and hasattr(mj.mjtEnableBit, "mjENBL_SLEEP"):
                return int(mj.mjtEnableBit.mjENBL_SLEEP)
        except Exception:
            pass
    if mujoco_warp_available():
        try:
            mjw_types = importlib.import_module("mujoco_warp._src.types")
            if hasattr(mjw_types, "EnableBit") and hasattr(mjw_types.EnableBit, "SLEEP"):
                return int(mjw_types.EnableBit.SLEEP)
        except Exception:
            pass
    return _MJENBL_SLEEP_FALLBACK


def _model_sleep_enabled(m: Any | None) -> bool:
    if m is None:
        return False
    opt = getattr(m, "opt", None)
    if opt is None:
        return False
    enableflags = getattr(opt, "enableflags", 0)
    try:
        return bool(int(enableflags) & _sleep_enable_bit())
    except Exception:
        return False


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def mujoco_available() -> bool:
    """Return ``True`` if the optional ``mujoco`` package is importable."""
    return _module_available("mujoco")


def mujoco_warp_available() -> bool:
    """Return ``True`` if the optional ``mujoco_warp`` package is importable."""
    return _module_available("mujoco_warp")


def _require_mujoco() -> Any:
    if not mujoco_available():
        raise ImportError(
            "runout.mujoco requires optional dependency `mujoco>=4.0.0`. "
            'Install MuJoCo Warp support with: pip install "runout[mujoco]"'
        )
    try:
        return importlib.import_module("mujoco")
    except Exception as exc:
        raise ImportError(
            "Failed to import optional dependency `mujoco`. "
            'Install MuJoCo Warp support with: pip install "runout[mujoco]"'
        ) from exc


def _require_mujoco_warp() -> Any:
    if not mujoco_warp_available():
        raise ImportError(
            "runout.mujoco requires optional dependency `mujoco-warp>=4.0.0` "
            "(`import mujoco_warp`). "
            'Install MuJoCo Warp support with: pip install "runout[mujoco]"'
        )
    try:
        return importlib.import_module("mujoco_warp")
    except Exception as exc:
        raise ImportError(
            "Failed to import optional dependency `mujoco_warp`. "
            'Install MuJoCo Warp support with: pip install "runout[mujoco]"'
        ) from exc


def resolve_unit_scale_to_m(part_unit: str | float) -> float:
    """Convert a part unit name (e.g. ``'mm'``, ``'m'``, ``'in'``) or numeric scale to meters/unit."""
    if isinstance(part_unit, bool):
        raise ValueError(f"part_unit must be a unit string or positive float, got bool {part_unit!r}")
    if isinstance(part_unit, str):
        key = part_unit.strip().lower()
        if key not in UNIT_TO_METERS:
            raise ValueError(
                f"Unknown part_unit {part_unit!r}; expected a positive float scale or one of "
                f"{sorted(UNIT_TO_METERS)}"
            )
        return float(UNIT_TO_METERS[key])
    if isinstance(part_unit, (int, float, np.integer, np.floating)):
        val = float(part_unit)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Numeric part_unit scale must be finite and > 0, got {part_unit!r}")
        return val
    raise TypeError(f"part_unit must be a str or positive float, got {type(part_unit).__name__}")


def normalize_friction_5(
    friction: Sequence[float],
    *,
    min_mu: float = 1.0e-5,
) -> tuple[float, float, float, float, float]:
    """Normalize a 1-, 3-, or 5-element friction sequence into MuJoCo's 5-vector ``(t1, t2, spin, r1, r2)``.

    Values are validated to be finite and non-negative, then clamped below at ``min_mu``
    matching MuJoCo's ``MJ_MINMU`` floor.
    """
    min_mu_f = float(min_mu)
    if not math.isfinite(min_mu_f) or min_mu_f < 0.0:
        raise ValueError(f"min_mu must be finite and >= 0, got {min_mu!r}")

    vals = [float(x) for x in friction]
    for v in vals:
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"Friction entries must be finite and >= 0, got {vals!r}")

    n = len(vals)
    if n == 1:
        raw = (vals[0], vals[0], min_mu_f, min_mu_f, min_mu_f)
    elif n == 3:
        raw = (vals[0], vals[0], vals[1], vals[2], vals[2])
    elif n == 5:
        raw = (vals[0], vals[1], vals[2], vals[3], vals[4])
    else:
        raise ValueError(
            f"friction must have 1, 3 (slide, spin, roll), or 5 (t1, t2, spin, r1, r2) values; got {n}"
        )
    return (
        max(min_mu_f, raw[0]),
        max(min_mu_f, raw[1]),
        max(min_mu_f, raw[2]),
        max(min_mu_f, raw[3]),
        max(min_mu_f, raw[4]),
    )


def _quat_wxyz_to_mat_f64(q: np.ndarray | Sequence[float]) -> np.ndarray:
    """Convert a MuJoCo ``(w, x, y, z)`` quaternion to a 3x3 FP64 rotation matrix."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    nrm = float(np.linalg.norm(arr))
    if nrm <= 1.0e-15:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = arr / nrm
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ],
        dtype=np.float64,
    )


def _mesh_frame_inverse_f64(
    mesh_pos: np.ndarray | Sequence[float],
    mesh_quat: np.ndarray | Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact FP64 inverse ``(R_mesh^T, -R_mesh^T @ mesh_pos)`` of MuJoCo's mesh inertial frame.

    MuJoCo compiles raw mesh vertices as ``v_mj = R_mesh^T (v_raw - mesh_pos)`` and folds
    ``(mesh_pos, mesh_quat)`` into ``geom_pos``/``geom_quat``. Right-multiplying ``(R_g, p_g)``
    by ``(R_mesh^T, -R_mesh^T @ mesh_pos)`` recovers the exact world pose of the raw CAD frame.
    """
    R_mesh = _quat_wxyz_to_mat_f64(mesh_quat)
    R_inv = np.ascontiguousarray(R_mesh.T, dtype=np.float64)
    p_mesh = np.asarray(mesh_pos, dtype=np.float64).reshape(3)
    t_inv = np.ascontiguousarray(-(R_inv @ p_mesh), dtype=np.float64)
    return R_inv, t_inv


def _morton_order_3d(pts: np.ndarray) -> np.ndarray:
    """Geometry-agnostic 3D Morton (Z-order) permutation for GPU warp BVH/AABB coherence."""
    pts64 = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if pts64.shape[0] <= 1:
        return np.arange(pts64.shape[0], dtype=np.int64)
    lo = pts64.min(axis=0)
    hi = pts64.max(axis=0)
    span = np.maximum(hi - lo, 1.0e-12)
    u = np.clip((pts64 - lo) / span * 1023.0, 0.0, 1023.0).astype(np.uint32)

    def _part1by2(n: np.ndarray) -> np.ndarray:
        n = (n | (n << np.uint32(16))) & np.uint32(0x030000FF)
        n = (n | (n << np.uint32(8))) & np.uint32(0x0300F00F)
        n = (n | (n << np.uint32(4))) & np.uint32(0x030C30C3)
        n = (n | (n << np.uint32(2))) & np.uint32(0x09249249)
        return n

    code = (
        _part1by2(u[:, 0])
        | (_part1by2(u[:, 1]) << np.uint32(1))
        | (_part1by2(u[:, 2]) << np.uint32(2))
    )
    return np.argsort(code, kind="mergesort")


def _to_numpy(arr: Any) -> np.ndarray:
    if hasattr(arr, "numpy"):
        return np.asarray(arr.numpy())
    return np.asarray(arr)


def _geom_trid_index(n_types: int, i: int, j: int) -> int:
    if j < i:
        i, j = j, i
    return (i * (2 * n_types - i - 1)) // 2 + j
