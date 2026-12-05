"""Shared CLI runtime checks, argument validation, formatting, and mesh I/O."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import logging
import math
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from ..part import GpuBvhPart
from ..types import PrecisionPreset
from . import _compat as cli


_CANONICAL_PRECISION_NAMES: tuple[str, ...] = ("draft", "standard", "fine", "metrology")

_MAX_CLI_STEPS: int = 2_000_000
_MAX_CLI_WALL_SAMPLES: int = 50_000_000


def _precision_choices() -> tuple[str, ...]:
    ordered: list[str] = [k for k in cli._CANONICAL_PRECISION_NAMES if k in cli.PRECISION_PRESETS]
    for key in cli.PRECISION_PRESETS:
        if key not in ordered:
            ordered.append(key)
    return tuple(ordered)


_VEC_OR_RANGE_FLAGS: frozenset[str] = frozenset(
    {
        "--dir",
        "--offset-a",
        "--offset-b",
        "--angles",
        "--pivot",
        "--translate",
        "--axis",
        "--rotate-axis",
    }
)

_NAMED_AXES: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


# ---------------------------------------------------------------------------
# Runtime, optional dependency, and stdout-isolation helpers
# ---------------------------------------------------------------------------


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _has_manifold3d() -> bool:
    return cli._module_available("manifold3d")


def _step_backend_available() -> str | None:
    for pkg in ("nanocct", "OCP"):
        if pkg in sys.modules and sys.modules[pkg] is None:
            continue
        if cli._module_available(pkg):
            try:
                if importlib.util.find_spec(f"{pkg}.STEPControl") is not None:
                    return pkg
            except (ImportError, ValueError):
                continue
    # Fallback to step_io's detector if a backend was cached prior to inspection.
    if (
        sys.modules.get("nanocct", True) is not None
        and sys.modules.get("OCP", True) is not None
    ):
        try:
            return cli.step_backend_available()
        except Exception:
            return None
    return None


def _require_manifold3d(feature: str) -> None:
    if not cli._has_manifold3d():
        raise ImportError(
            f"{feature} requires optional dependency `manifold3d`. "
            'Install with: pip install "runout[boolean]"'
        )


def _require_step_backend(path: Path) -> None:
    if cli._step_backend_available() is None:
        raise ImportError(
            f"Loading STEP file {path.name!r} requires an OpenCASCADE backend (`nanocct` or `OCP`). "
            'Install with: pip install "runout[step]"'
        )


def _enrich_import_error(exc: ImportError) -> str:
    msg = str(exc)
    low = msg.lower()
    if "manifold3d" in low and "runout[boolean]" not in low:
        return f'{msg}. Install with: pip install "runout[boolean]"'
    if any(tok in low for tok in ("nanocct", "cadquery-ocp", "ocp", "step")) and "runout[step]" not in low:
        return f'{msg}. Install with: pip install "runout[step]"'
    if "mujoco" in low and "runout[mujoco]" not in low:
        return f'{msg}. Install with: pip install "runout[mujoco]"'
    return msg


@contextlib.contextmanager
def _isolated_execution() -> Iterator[TextIO]:
    """Silence Warp startup/JIT logging and isolate backend stdout from CLI output."""
    real_stdout = sys.stdout
    wp_cfg: Any = None
    has_quiet = False
    saved_quiet: Any = None
    has_log_level = False
    saved_log_level: Any = None

    if cli._module_available("warp"):
        try:
            import warp as wp

            wp_cfg = wp.config
            if hasattr(wp_cfg, "quiet"):
                has_quiet = True
                saved_quiet = wp_cfg.quiet
            wp_cfg.quiet = True
            if hasattr(wp_cfg, "log_level"):
                has_log_level = True
                saved_log_level = wp_cfg.log_level
                wp_cfg.log_level = logging.ERROR
        except Exception:
            wp_cfg = None

    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink):
            yield real_stdout
    finally:
        if wp_cfg is not None:
            try:
                if has_quiet:
                    wp_cfg.quiet = saved_quiet
                if has_log_level:
                    wp_cfg.log_level = saved_log_level
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Formatting, argument preprocessing, and validation
# ---------------------------------------------------------------------------


def _normalize_device_arg(device: str | None) -> str | None:
    if device is None:
        return None
    val = device.strip()
    if not val or val.lower() == "auto":
        return None
    return val


def _resolve_cli_precision(precision: str | PrecisionPreset | None) -> PrecisionPreset:
    if precision is None:
        return cli.resolve_precision_preset("standard")
    if isinstance(precision, cli.PrecisionPreset):
        return precision
    if not isinstance(precision, str):
        raise ValueError(
            f"precision must be a string, got {type(precision).__name__} ({precision!r})"
        )
    key = precision.strip().lower()
    if key in cli.PRECISION_PRESETS:
        return cli.resolve_precision_preset(key)
    raise ValueError(
        f"Unknown precision preset {precision!r}; expected one of {cli._precision_choices()}"
    )


def _json_float(val: float | None) -> float | None:
    if val is None:
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _json_vec3(vec: Sequence[float] | np.ndarray | None) -> list[float] | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        return None
    return [float(arr[0]), float(arr[1]), float(arr[2])]


def _fmt_float(val: float | None, precision: int = 4) -> str:
    if val is None:
        return "none"
    if not math.isfinite(val):
        return "inf" if val > 0 else "-inf"
    return f"{val:.{precision}f}"


def _fmt_vec3(vec: Sequence[float] | None, precision: int = 4) -> str:
    if vec is None or len(vec) != 3:
        return "none"
    return f"({vec[0]:.{precision}f}, {vec[1]:.{precision}f}, {vec[2]:.{precision}f})"


def _emit_json(payload: dict[str, Any], out: TextIO) -> None:
    print(json.dumps(payload, indent=2, allow_nan=False), file=out)


def _emit_line(text: str = "", out: TextIO | None = None) -> None:
    print(text, file=out if out is not None else sys.stdout)


def _looks_like_negative_vec_or_axis(flag: str, token: str) -> bool:
    if not token.startswith("-") or token.startswith("--") or len(token) < 2:
        return False
    if flag in ("--axis", "--rotate-axis") and token.lower() in cli._NAMED_AXES:
        return True
    ch = token[1]
    return ch.isdigit() or ch == "."


def _preprocess_argv(argv: Sequence[str]) -> list[str]:
    """Attach negative vector/range values with '=' so argparse accepts `--dir -1,0,0`."""
    raw = list(argv)
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        tok = raw[i]
        if tok == "--":
            out.extend(raw[i:])
            break
        if tok in cli._VEC_OR_RANGE_FLAGS and (i + 1) < n and cli._looks_like_negative_vec_or_axis(tok, raw[i + 1]):
            out.append(f"{tok}={raw[i + 1]}")
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


def _validate_finite_float(val: Any, name: str, *, min_val: float | None = None, strictly_greater: bool = False) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {val!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if strictly_greater and not (fval > min_val):
            raise ValueError(f"{name} must be > {min_val:g}, got {val!r}")
        if (not strictly_greater) and not (fval >= min_val):
            raise ValueError(f"{name} must be >= {min_val:g}, got {val!r}")
    return fval


def _system_memory_bytes() -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _validate_bounded_count(
    val: Any,
    name: str,
    *,
    max_count: int,
    bytes_per_item: int,
) -> int:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
    n = int(val)
    if n < 1:
        raise ValueError(f"{name} must be >= 1, got {val!r}")
    if n > max_count:
        raise ValueError(f"{name} exceeds maximum allowed count ({max_count:,}), got {n:,}")
    total_ram = cli._system_memory_bytes()
    if total_ram is not None and bytes_per_item > 0:
        max_by_ram = max(1, (total_ram // 4) // bytes_per_item)
        if n > max_by_ram:
            raise ValueError(
                f"{name}={n:,} exceeds safe host memory limit (~{max_by_ram:,} items for available RAM)"
            )
    return n


def _get_manifest_bool(
    mapping: Mapping[str, Any],
    key: str,
    default: bool,
    context: str,
) -> bool:
    if key not in mapping:
        return default
    val = mapping[key]
    if not isinstance(val, bool):
        raise ValueError(
            f"{context}.{key} must be a JSON boolean (true/false), got {type(val).__name__} ({val!r})"
        )
    return val


def _get_manifest_float(
    mapping: Mapping[str, Any],
    key: str,
    default: float | None,
    context: str,
    *,
    allow_none: bool = False,
    min_val: float | None = None,
    strictly_greater: bool = False,
) -> float | None:
    if key not in mapping:
        return default
    val = mapping[key]
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{context}.{key} must be a finite number, got null")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"{context}.{key} must be a finite number, got {type(val).__name__} ({val!r})"
        )
    return cli._validate_finite_float(
        val,
        f"{context}.{key}",
        min_val=min_val,
        strictly_greater=strictly_greater,
    )


def _validate_manifest_pair_list(
    raw: Any,
    field_name: str,
) -> list[tuple[str, str]]:
    if not isinstance(raw, list):
        raise ValueError(
            f"{field_name} must be a JSON list of [part_a, part_b] pairs, got {type(raw).__name__} ({raw!r})"
        )
    out: list[tuple[str, str]] = []
    for idx, item in enumerate(raw):
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
            or not item[0].strip()
            or not item[1].strip()
        ):
            raise ValueError(
                f"{field_name}[{idx}] must be a 2-element list of non-empty part name strings, got {item!r}"
            )
        out.append((item[0], item[1]))
    return out


def _parse_vec3(raw: str | Sequence[float] | np.ndarray, flag_name: str) -> tuple[float, float, float]:
    if raw is None or isinstance(raw, (bool, int, float, Mapping)):
        raise ValueError(f"{flag_name} must be a 3-element vector or 'x,y,z' string, got {raw!r}")
    if isinstance(raw, str):
        pieces = [tok.strip() for tok in raw.split(",")]
        if len(pieces) != 3:
            raise ValueError(f"{flag_name} must have 3 comma-separated numbers, got {raw!r}")
        try:
            x, y, z = (float(pieces[0]), float(pieces[1]), float(pieces[2]))
        except ValueError as exc:
            raise ValueError(f"{flag_name} contains non-numeric values: {raw!r}") from exc
    else:
        if isinstance(raw, Sequence):
            if any(isinstance(el, bool) or el is None for el in raw):
                raise ValueError(f"{flag_name} must contain 3 finite numbers, got {raw!r}")
        try:
            arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{flag_name} must contain exactly 3 numbers, got {raw!r}") from exc
        if arr.size != 3:
            raise ValueError(f"{flag_name} must contain exactly 3 numbers, got {raw!r}")
        x, y, z = float(arr[0]), float(arr[1]), float(arr[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"{flag_name} must contain finite values: {raw!r}")
    return (x, y, z)


def _parse_dir_vec3(raw: str | Sequence[float] | np.ndarray, flag_name: str = "--dir") -> tuple[float, float, float]:
    dx, dy, dz = cli._parse_vec3(raw, flag_name)
    if math.sqrt(dx * dx + dy * dy + dz * dz) <= 0.0:
        raise ValueError(f"{flag_name} must be a non-zero direction vector")
    return (dx, dy, dz)


def _parse_axis_vec3(raw: str | Sequence[float] | np.ndarray, flag_name: str = "--axis") -> np.ndarray:
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in cli._NAMED_AXES:
            return np.asarray(cli._NAMED_AXES[key], dtype=np.float64)
    dx, dy, dz = cli._parse_dir_vec3(raw, flag_name)
    v = np.array([dx, dy, dz], dtype=np.float64)
    return v / float(np.linalg.norm(v))


def _parse_angles_spec(raw: str | Sequence[float]) -> np.ndarray:
    if raw is None or isinstance(raw, (bool, int, float, Mapping)):
        raise ValueError(f"--angles must be 'start,end,count' or [start, end, count], got {raw!r}")
    if isinstance(raw, str):
        pieces = [tok.strip() for tok in raw.split(",")]
        if len(pieces) != 3:
            raise ValueError(f"--angles must be 'start,end,count' (e.g. 0,360,180), got {raw!r}")
        try:
            start = float(pieces[0])
            end = float(pieces[1])
            count_f = float(pieces[2])
        except ValueError as exc:
            raise ValueError(f"--angles contains non-numeric values: {raw!r}") from exc
    elif isinstance(raw, Sequence):
        seq = list(raw)
        if len(seq) != 3 or any(isinstance(el, bool) or el is None for el in seq):
            raise ValueError(f"angles must have 3 finite elements [start, end, count], got {raw!r}")
        try:
            start = float(seq[0])
            end = float(seq[1])
            count_f = float(seq[2])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"angles contains non-numeric values: {raw!r}") from exc
    else:
        raise ValueError(f"--angles must be 'start,end,count' or [start, end, count], got {raw!r}")

    if not (math.isfinite(start) and math.isfinite(end) and math.isfinite(count_f)):
        raise ValueError(f"--angles values must be finite, got {raw!r}")
    if count_f < 1.0 or count_f > float(cli._MAX_CLI_STEPS) or float(int(count_f)) != count_f:
        if count_f > float(cli._MAX_CLI_STEPS) and float(int(count_f)) == count_f:
            cli._validate_bounded_count(
                int(count_f), "--angles count", max_count=cli._MAX_CLI_STEPS, bytes_per_item=256
            )
        raise ValueError(f"--angles count must be an integer >= 1, got {raw!r}")
    count = cli._validate_bounded_count(
        int(count_f), "--angles count", max_count=cli._MAX_CLI_STEPS, bytes_per_item=256
    )
    if count == 1:
        return np.array([start], dtype=np.float64)
    full_circle = abs(abs(end - start) - 360.0) <= 1.0e-9
    return np.linspace(start, end, count, endpoint=not full_circle, dtype=np.float64)


def _validate_rigid_4x4(mat: Any, label: str = "transform") -> np.ndarray:
    try:
        arr = np.asarray(mat, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite (4, 4) matrix: {exc}") from exc
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must be a finite (4, 4) matrix, got shape {arr.shape}")
    if float(np.max(np.abs(arr[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1.0e-6:
        raise ValueError(f"{label} must have homogeneous bottom row [0, 0, 0, 1]")
    rot = arr[:3, :3]
    ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3, dtype=np.float64))))
    if ortho_err > 1.0e-4:
        raise ValueError(f"{label} rotation block must be orthonormal (max |R^T R - I|={ortho_err:.3e})")
    det = float(np.linalg.det(rot))
    if det <= 0.0:
        raise ValueError(f"{label} must be a proper rigid transform (det(R) > 0, got {det:.6g})")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _validate_rigid_batch(mats: Any, label: str = "transforms") -> np.ndarray:
    try:
        arr = np.asarray(mats, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must have shape (N, 4, 4): {exc}") from exc
    if arr.ndim == 2 and arr.shape == (4, 4):
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"{label} must have shape (N, 4, 4), got {arr.shape}")
    if arr.shape[0] < 1:
        raise ValueError(f"{label} must contain at least one 4x4 transform")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite entries")
    bot_ref = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if float(np.max(np.abs(arr[:, 3, :] - bot_ref[None, :]))) > 1.0e-6:
        raise ValueError(f"{label} matrices must have homogeneous bottom row [0, 0, 0, 1]")
    rot = arr[:, :3, :3]
    rtr = np.matmul(np.swapaxes(rot, -1, -2), rot)
    ortho_err = float(np.max(np.abs(rtr - np.eye(3, dtype=np.float64)[None, :, :])))
    if ortho_err > 1.0e-4:
        raise ValueError(f"{label} rotation blocks must be orthonormal (max |R^T R - I|={ortho_err:.3e})")
    dets = np.linalg.det(rot)
    if np.any(dets <= 0.0):
        raise ValueError(f"{label} must contain proper rigid transforms (det(R) > 0)")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _load_array_from_file(path: Path, preferred_keys: Sequence[str]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Transform file not found: {path}")
    suf = path.suffix.lower()
    if suf == ".npy":
        return np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if suf == ".npz":
        with np.load(path, allow_pickle=False) as data:
            keys = list(data.files)
            if not keys:
                raise ValueError(f"NPZ archive {path} contains no arrays")
            for k in preferred_keys:
                if k in data.files:
                    return np.asarray(data[k], dtype=np.float64)
            return np.asarray(data[keys[0]], dtype=np.float64)
    if suf == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in transform file {path}: {exc}") from exc
        if isinstance(obj, dict):
            for k in preferred_keys:
                if k in obj:
                    return np.asarray(obj[k], dtype=np.float64)
            raise ValueError(
                f"Transform JSON object {path} missing expected keys ({', '.join(preferred_keys)})"
            )
        return np.asarray(obj, dtype=np.float64)
    raise ValueError(f"Unsupported transform file extension {path.suffix!r} (expected .npy, .npz, or .json)")


def _parse_transform_4x4_arg(raw: str | None, label: str) -> np.ndarray | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    if text.startswith("[") or text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid inline JSON for {label}: {exc}") from exc
        if isinstance(parsed, dict):
            for k in ("transform", "matrix", "T"):
                if k in parsed:
                    parsed = parsed[k]
                    break
        return cli._validate_rigid_4x4(parsed, label)
    arr = cli._load_array_from_file(Path(text), ("transform", "matrix", "T", "transforms", "arr_0"))
    return cli._validate_rigid_4x4(arr, label)


def _compose_transform_and_offset(
    transform: np.ndarray | None,
    offset: tuple[float, float, float] | None,
) -> np.ndarray | None:
    if transform is None and offset is None:
        return None
    mat = np.eye(4, dtype=np.float64) if transform is None else transform.copy()
    if offset is not None:
        mat[:3, 3] = mat[:3, 3] + np.asarray(offset, dtype=np.float64)
    return np.ascontiguousarray(mat, dtype=np.float64)


def _rotation_matrices_axis_angles(axis_unit: np.ndarray, angles_rad: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues rotation matrices (N, 3, 3) in FP64."""
    u = np.asarray(axis_unit, dtype=np.float64).reshape(3)
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]],
        dtype=np.float64,
    )
    K2 = K @ K
    th = np.asarray(angles_rad, dtype=np.float64).reshape(-1)
    sin_t = np.sin(th)[:, None, None]
    one_m_cos = (1.0 - np.cos(th))[:, None, None]
    eye = np.eye(3, dtype=np.float64)[None, :, :]
    return np.ascontiguousarray(eye + sin_t * K[None, :, :] + one_m_cos * K2[None, :, :], dtype=np.float64)


def _build_rotation_sweep_transforms(
    axis_unit: np.ndarray,
    angles_deg: np.ndarray,
    pivot_mm: tuple[float, float, float],
) -> np.ndarray:
    n = int(angles_deg.shape[0])
    rots = cli._rotation_matrices_axis_angles(axis_unit, np.deg2rad(angles_deg))
    piv = np.asarray(pivot_mm, dtype=np.float64).reshape(3)
    mats = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    mats[:, :3, :3] = rots
    # T(p) @ R @ T(-p) has translation p - R @ p
    mats[:, :3, 3] = piv[None, :] - np.einsum("nij,j->ni", rots, piv)
    return np.ascontiguousarray(mats, dtype=np.float64)


def _build_translation_sweep_transforms(
    delta_mm: tuple[float, float, float],
    steps: int,
) -> np.ndarray:
    n_steps = cli._validate_bounded_count(steps, "--steps", max_count=cli._MAX_CLI_STEPS, bytes_per_item=256)
    delta = np.asarray(delta_mm, dtype=np.float64).reshape(3)
    alphas = np.array([1.0], dtype=np.float64) if n_steps == 1 else np.linspace(0.0, 1.0, n_steps, dtype=np.float64)
    mats = np.broadcast_to(np.eye(4, dtype=np.float64), (n_steps, 4, 4)).copy()
    mats[:, :3, 3] = alphas[:, None] * delta[None, :]
    return np.ascontiguousarray(mats, dtype=np.float64)


# ---------------------------------------------------------------------------
# Input loading helpers
# ---------------------------------------------------------------------------


def _expand_input_paths(raw_paths: Sequence[str | Path]) -> list[Path]:
    expanded: list[Path] = []
    for raw in raw_paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {p}")
        if p.is_dir():
            matches = sorted(
                (
                    child
                    for child in p.iterdir()
                    if child.is_file() and child.suffix.lower() in cli.SUPPORTED_MESH_SUFFIXES
                ),
                key=lambda x: x.name,
            )
            if not matches:
                raise ValueError(
                    f"No supported CAD/mesh files ({', '.join(cli.SUPPORTED_MESH_SUFFIXES)}) "
                    f"found in directory: {p}"
                )
            expanded.extend(matches)
        elif p.is_file():
            expanded.append(p)
        else:
            raise ValueError(f"Unsupported input path: {p}")
    if not expanded:
        raise ValueError("No input CAD/mesh files provided")
    return expanded


def _load_single_part(
    path: str | Path,
    *,
    name: str | None = None,
    preset: PrecisionPreset,
    device: str | None = None,
) -> GpuBvhPart:
    fp = Path(path)
    if not fp.is_file():
        raise FileNotFoundError(f"CAD/mesh file not found: {fp}")
    if fp.suffix.lower() in (".step", ".stp"):
        cli._require_step_backend(fp)
    return cli.load_part_from_file(
        fp,
        name=name,
        linear_deflection_mm=preset.linear_deflection_mm,
        angular_deflection_rad=preset.angular_deflection_rad,
        device=device,
    )


def _load_parts_from_paths(
    raw_paths: Sequence[str | Path],
    *,
    preset: PrecisionPreset,
    device: str | None = None,
) -> dict[str, GpuBvhPart]:
    file_paths = cli._expand_input_paths(raw_paths)
    reserved_stems = {fp.stem for fp in file_paths}
    parts_map: dict[str, GpuBvhPart] = {}

    for fp in file_paths:
        stem = fp.stem
        if stem not in parts_map:
            part_name = stem
        else:
            idx = 2
            while f"{stem}_{idx}" in parts_map or f"{stem}_{idx}" in reserved_stems:
                idx += 1
            part_name = f"{stem}_{idx}"
        parts_map[part_name] = cli._load_single_part(
            fp,
            name=part_name,
            preset=preset,
            device=device,
        )
    return parts_map
