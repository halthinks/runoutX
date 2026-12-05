"""FP64 triangle mesh I/O and exact 3D boolean clash STL export."""
from __future__ import annotations

import base64
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

import numpy as np

from .mesh_utils import (
    _aabb_gap_f64,
    _apply_transform_points,
    _lazy_manifold3d,
    _weld_points_tol_f32_exact,
    _weld_points_tol_fp64,
)

if TYPE_CHECKING:
    from .part import GpuBvhPart

__all__ = [
    "SUPPORTED_MESH_SUFFIXES",
    "load_stl",
    "load_obj",
    "load_3mf",
    "load_glb",
    "load_mesh",
    "write_binary_stl",
    "load_part_from_file",
    "overlap_mesh_fp64",
    "export_overlap_stl",
]

_TRIANGLE_MESH_SUFFIXES = (".stl", ".obj", ".3mf", ".glb", ".gltf")
SUPPORTED_MESH_SUFFIXES: tuple[str, ...] = (".step", ".stp", *_TRIANGLE_MESH_SUFFIXES)

_BINARY_STL_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("verts", "<f4", (3, 3)),
        ("attr", "<u2"),
    ]
)
_SOLID_HEADER_RE = re.compile(r"^solid(?:\b|$)", re.IGNORECASE)


def _read_raw_bytes(source: str | Path | bytes | bytearray | memoryview) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, (bytearray, memoryview)):
        return bytes(source)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file not found: {path}")
    return path.read_bytes()


def _clean_welded_mesh_fp64(
    verts: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop degenerate triangles and compact unused vertices in O(V + T) time."""
    if verts.shape[0] == 0 or tris.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    non_rep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    if bool(non_rep.all()):
        tris_nr = tris
    else:
        if not np.any(non_rep):
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
        tris_nr = np.ascontiguousarray(tris[non_rep], dtype=np.int32)

    v0 = verts[tris_nr[:, 0]]
    e1 = verts[tris_nr[:, 1]] - v0
    e2 = verts[tris_nr[:, 2]] - v0
    cx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    cy = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
    cz = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    area2_sq = cx * cx + cy * cy + cz * cz
    valid_area = area2_sq > 1.0e-48
    if bool(valid_area.all()):
        tris_out = np.ascontiguousarray(tris_nr, dtype=np.int32)
    else:
        tris_out = np.ascontiguousarray(tris_nr[valid_area], dtype=np.int32)
        if tris_out.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    # O(V + T) vertex compaction (skip allocation when all vertices are referenced)
    n_v = int(verts.shape[0])
    used_m = np.zeros(n_v, dtype=bool)
    used_m[tris_out.ravel()] = True
    if bool(used_m.all()):
        return np.ascontiguousarray(verts, dtype=np.float64), tris_out
    used_v = np.flatnonzero(used_m)
    remap = np.empty(n_v, dtype=np.int32)
    remap[used_v] = np.arange(used_v.size, dtype=np.int32)
    return (
        np.ascontiguousarray(verts[used_v], dtype=np.float64),
        np.ascontiguousarray(remap[tris_out], dtype=np.int32),
    )


def _weld_and_clean_mesh_fp64(
    raw_verts: np.ndarray,
    raw_tris: np.ndarray,
    *,
    weld_tol_mm: float = 1.0e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident vertices in FP64, drop degenerate triangles, and compact unused vertices."""
    if not (math.isfinite(weld_tol_mm) and weld_tol_mm >= 0.0):
        raise ValueError(f"weld_tol_mm must be finite and >= 0, got {weld_tol_mm!r}")

    verts = np.asarray(raw_verts, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(raw_tris, dtype=np.int32).reshape(-1, 3)
    if verts.shape[0] == 0 or tris.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    if not np.all(np.isfinite(verts)):
        raise ValueError("Mesh contains non-finite vertex coordinates")

    if weld_tol_mm > 0.0:
        verts, inv_i32 = _weld_points_tol_fp64(verts, float(weld_tol_mm))
        tris = np.ascontiguousarray(inv_i32[tris], dtype=np.int32)
    else:
        verts = np.ascontiguousarray(verts, dtype=np.float64)
        tris = np.ascontiguousarray(tris, dtype=np.int32)

    return _clean_welded_mesh_fp64(verts, tris)


def _parse_ascii_stl(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    text = data.decode("utf-8", errors="replace")

    if text.startswith("\ufeff"):
        text = text[1:]
    stripped = text.lstrip(" \t\r\n")
    if not _SOLID_HEADER_RE.match(stripped):
        raise ValueError(
            "Invalid STL data: byte length does not match binary STL and header does not start with 'solid'"
        )

    coords: list[float] = []
    tris_list: list[tuple[int, int, int]] = []
    in_solid = False
    saw_endsolid = False
    in_facet = False
    in_loop = False
    saw_loop = False
    loop_start = 0

    for raw_line in text.splitlines():
        parts = raw_line.split()
        if not parts:
            continue
        kw = parts[0].lower()
        if kw == "solid":
            if in_solid:
                raise ValueError("Malformed ASCII STL: nested 'solid' before 'endsolid'")
            in_solid = True
        elif kw == "endsolid":
            if in_loop:
                raise ValueError("Truncated ASCII STL: 'endsolid' encountered inside unclosed 'outer loop'")
            if in_facet:
                raise ValueError("Truncated ASCII STL: 'endsolid' encountered inside unclosed 'facet'")
            if not in_solid:
                raise ValueError("Malformed ASCII STL: 'endsolid' without matching 'solid'")
            in_solid = False
            saw_endsolid = True
        elif kw == "facet":
            if not in_solid:
                raise ValueError("Malformed ASCII STL: 'facet' outside 'solid'...'endsolid' block")
            if in_facet:
                raise ValueError("Malformed ASCII STL: nested 'facet' before 'endfacet'")
            if in_loop:
                raise ValueError("Malformed ASCII STL: 'facet' inside unclosed 'outer loop'")
            in_facet = True
        elif kw == "endfacet":
            if in_loop:
                raise ValueError("Truncated ASCII STL: 'endfacet' encountered inside unclosed 'outer loop'")
            if not in_facet:
                raise ValueError("Malformed ASCII STL: 'endfacet' without matching 'facet'")
            in_facet = False
        elif kw == "vertex":
            if not in_solid:
                raise ValueError("Malformed ASCII STL: 'vertex' outside 'solid'...'endsolid' block")
            if len(parts) < 4:
                raise ValueError(f"Malformed ASCII STL vertex line: {raw_line!r}")
            try:
                coords.append(float(parts[1]))
                coords.append(float(parts[2]))
                coords.append(float(parts[3]))
            except ValueError as exc:
                raise ValueError(f"Malformed ASCII STL vertex coordinates: {raw_line!r}") from exc
        elif kw == "outer" and len(parts) >= 2 and parts[1].lower() == "loop":
            if not in_solid:
                raise ValueError("Malformed ASCII STL: 'outer loop' outside 'solid'...'endsolid' block")
            if in_loop:
                raise ValueError("Malformed ASCII STL: nested 'outer loop' before 'endloop'")
            in_loop = True
            saw_loop = True
            loop_start = len(coords) // 3
        elif kw == "endloop":
            if not in_loop:
                raise ValueError("Malformed ASCII STL: 'endloop' without matching 'outer loop'")
            loop_end = len(coords) // 3
            n_loop = loop_end - loop_start
            if n_loop == 3:
                tris_list.append((loop_start, loop_start + 1, loop_start + 2))
            elif n_loop > 3:
                for k in range(1, n_loop - 1):
                    tris_list.append((loop_start, loop_start + k, loop_start + k + 1))
            elif n_loop != 0:
                raise ValueError(f"Malformed ASCII STL loop with {n_loop} vertices")
            in_loop = False

    if in_loop:
        raise ValueError("Truncated ASCII STL: unclosed 'outer loop'")
    if in_facet:
        raise ValueError("Truncated ASCII STL: unclosed 'facet' (missing 'endfacet')")
    if in_solid or not saw_endsolid:
        raise ValueError("Truncated ASCII STL: missing 'endsolid' terminator")

    if not coords:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    verts = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    if saw_loop:
        tris = (
            np.asarray(tris_list, dtype=np.int32).reshape(-1, 3)
            if tris_list
            else np.zeros((0, 3), dtype=np.int32)
        )
    else:
        n_v = verts.shape[0]
        if n_v % 3 != 0:
            raise ValueError(f"Malformed ASCII STL: vertex count {n_v} is not a multiple of 3")
        tris = np.arange(n_v, dtype=np.int32).reshape(-1, 3)
    return verts, tris


def _parse_binary_stl(
    data: bytes, n_tris: int, *, weld_tol_mm: float = 1.0e-7
) -> tuple[np.ndarray, np.ndarray]:
    if not (math.isfinite(weld_tol_mm) and weld_tol_mm >= 0.0):
        raise ValueError(f"weld_tol_mm must be finite and >= 0, got {weld_tol_mm!r}")
    if n_tris == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    records = np.frombuffer(data, dtype=_BINARY_STL_DTYPE, count=n_tris, offset=84)
    raw_f32 = np.ascontiguousarray(records["verts"], dtype=np.float32).reshape(-1, 3)
    if weld_tol_mm > 0.0:
        verts, inv_i32 = _weld_points_tol_f32_exact(raw_f32, float(weld_tol_mm), inplace_zero_norm=True)
        tris = np.ascontiguousarray(inv_i32.reshape(n_tris, 3), dtype=np.int32)
    else:
        if not np.all(np.isfinite(raw_f32)):
            raise ValueError("Mesh contains non-finite vertex coordinates")
        verts = np.ascontiguousarray(raw_f32, dtype=np.float64)
        tris = np.arange(3 * n_tris, dtype=np.int32).reshape(n_tris, 3)
    return _clean_welded_mesh_fp64(verts, tris)


def load_stl(
    source: str | Path | bytes | bytearray | memoryview,
    *,
    weld_tol_mm: float = 1.0e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a binary or ASCII STL file or buffer into a welded FP64 mesh ``(verts_mm, tris)``.

    Binary STL detection checks ``len(data) >= 84 + 50 * n_tris`` so binary files whose
    80-byte header begins with ``solid`` or that carry trailing padding bytes are parsed
    accurately while truncated binary files are still rejected.
    """
    data = _read_raw_bytes(source)
    n_bytes = len(data)
    if n_bytes == 0:
        raise ValueError("STL input is empty")

    # Binary STL exact length check takes precedence over 'solid' header prefix.
    if n_bytes >= 84:
        n_tris = int(struct.unpack_from("<I", data, 80)[0])
        expected_bytes = 84 + 50 * n_tris
        if expected_bytes == n_bytes:
            return _parse_binary_stl(data, n_tris, weld_tol_mm=weld_tol_mm)
        if n_bytes > expected_bytes:
            # Accept binary STL with trailing padding bytes; only prefer ASCII if there
            # are no NUL bytes and the buffer parses cleanly as a complete ASCII STL.
            if b"\x00" not in data:
                try:
                    raw_verts, raw_tris = _parse_ascii_stl(data)
                    return _weld_and_clean_mesh_fp64(raw_verts, raw_tris, weld_tol_mm=weld_tol_mm)
                except ValueError:
                    pass
            return _parse_binary_stl(data, n_tris, weld_tol_mm=weld_tol_mm)
        if b"\x00" in data:
            raise ValueError(
                f"Truncated or malformed binary STL: got {n_bytes} bytes, "
                f"header specifies {n_tris} triangles ({expected_bytes} bytes expected)"
            )
    elif b"\x00" in data:
        raise ValueError(f"Truncated binary STL: got only {n_bytes} bytes (minimum 84)")

    raw_verts, raw_tris = _parse_ascii_stl(data)
    return _weld_and_clean_mesh_fp64(raw_verts, raw_tris, weld_tol_mm=weld_tol_mm)


def _triangulate_polygon_3d(
    face_idx: list[int],
    verts_list: list[tuple[float, float, float]],
) -> list[tuple[int, int, int]]:
    """Triangulate an arbitrary (possibly concave) 3D polygon face via 2D ear-clipping."""
    ring: list[int] = []
    for idx in face_idx:
        if not ring or ring[-1] != idx:
            ring.append(idx)
    while len(ring) > 1 and ring[-1] == ring[0]:
        ring.pop()

    n = len(ring)
    if n < 3:
        return []
    if n == 3:
        return [(ring[0], ring[1], ring[2])]

    pts = np.array([verts_list[i] for i in ring], dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        return [(ring[0], ring[k], ring[k + 1]) for k in range(1, n - 1)]

    nxt = np.roll(pts, -1, axis=0)
    normal = np.sum(np.cross(pts - nxt, pts + nxt), axis=0)
    n_norm = float(np.linalg.norm(normal))
    if not (math.isfinite(n_norm) and n_norm > 1.0e-30):
        return [(ring[0], ring[k], ring[k + 1]) for k in range(1, n - 1)]
    n_hat = normal / n_norm

    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(n_hat[0])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    u_axis = np.cross(ref, n_hat)
    u_norm = float(np.linalg.norm(u_axis))
    if u_norm <= 1.0e-30:
        return [(ring[0], ring[k], ring[k + 1]) for k in range(1, n - 1)]
    u_axis /= u_norm
    v_axis = np.cross(n_hat, u_axis)

    pts_c = pts - pts.mean(axis=0)
    xy = np.column_stack([pts_c @ u_axis, pts_c @ v_axis])
    area2 = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1)))
    if area2 < 0.0:
        xy[:, 1] = -xy[:, 1]

    span = xy.max(axis=0) - xy.min(axis=0)
    scale2 = max(1.0e-24, float(span[0] * span[0] + span[1] * span[1]))
    eps = 1.0e-12 * scale2

    def _cross2(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    def _pt_in_tri(
        px: float,
        py: float,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        cx: float,
        cy: float,
    ) -> bool:
        if (
            ((px - ax) * (px - ax) + (py - ay) * (py - ay)) <= eps
            or ((px - bx) * (px - bx) + (py - by) * (py - by)) <= eps
            or ((px - cx) * (px - cx) + (py - cy) * (py - cy)) <= eps
        ):
            return False
        return (
            _cross2(ax, ay, bx, by, px, py) >= -eps
            and _cross2(bx, by, cx, cy, px, py) >= -eps
            and _cross2(cx, cy, ax, ay, px, py) >= -eps
        )

    out: list[tuple[int, int, int]] = []
    rem = list(range(n))
    while len(rem) > 3:
        m = len(rem)
        clipped = False
        for strict in (True, False):
            min_cross = eps if strict else -eps
            for k in range(m):
                i_prev = rem[(k - 1) % m]
                i_curr = rem[k]
                i_next = rem[(k + 1) % m]
                ax, ay = float(xy[i_prev, 0]), float(xy[i_prev, 1])
                bx, by = float(xy[i_curr, 0]), float(xy[i_curr, 1])
                cx, cy = float(xy[i_next, 0]), float(xy[i_next, 1])
                if _cross2(ax, ay, bx, by, cx, cy) <= min_cross:
                    continue
                blocked = False
                for j in range(m):
                    if j == k or j == (k - 1) % m or j == (k + 1) % m:
                        continue
                    ij = rem[j]
                    if _pt_in_tri(float(xy[ij, 0]), float(xy[ij, 1]), ax, ay, bx, by, cx, cy):
                        blocked = True
                        break
                if not blocked:
                    out.append((ring[i_prev], ring[i_curr], ring[i_next]))
                    rem.pop(k)
                    clipped = True
                    break
            if clipped:
                break
        if not clipped:
            i0 = ring[rem[0]]
            for k in range(1, len(rem) - 1):
                out.append((i0, ring[rem[k]], ring[rem[k + 1]]))
            return out

    if len(rem) == 3:
        out.append((ring[rem[0]], ring[rem[1]], ring[rem[2]]))
    return out


def load_obj(
    source: str | Path | bytes | bytearray | memoryview,
    *,
    weld_tol_mm: float = 1.0e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a Wavefront OBJ file or buffer into a clean FP64 triangle mesh ``(verts_mm, tris)``.

    Supports ``v`` (including optional homogeneous ``w`` weight), ``v/vt``, ``v//vn``, ``v/vt/vn``
    face references, negative 1-based indices, line continuations, vertex welding (``weld_tol_mm``),
    and triangles, quads, and arbitrary (including concave) n-gons via 2D ear-clipping.
    """
    data = _read_raw_bytes(source)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid OBJ data: expected UTF-8 text") from exc

    verts_list: list[tuple[float, float, float]] = []
    tris_list: list[tuple[int, int, int]] = []

    def _parse_obj_line(line: str) -> None:
        parts = line.split()
        if not parts:
            return
        kw = parts[0]
        if kw == "v":
            if len(parts) < 4:
                raise ValueError(f"Malformed OBJ vertex line: {line!r}")
            try:
                x = float(parts[1])
                y = float(parts[2])
                z = float(parts[3])
                if len(parts) == 5:
                    w = float(parts[4])
                    if not (math.isfinite(w) and w != 0.0):
                        raise ValueError(f"Malformed OBJ homogeneous weight w={parts[4]!r} in line: {line!r}")
                    x /= w
                    y /= w
                    z /= w
            except ValueError as exc:
                raise ValueError(f"Malformed OBJ vertex coordinates: {line!r}") from exc
            verts_list.append((x, y, z))
        elif kw == "f":
            if len(parts) < 4:
                return
            n_cur = len(verts_list)
            face_idx: list[int] = []
            for tok in parts[1:]:
                idx_str = tok.split("/", 1)[0]
                if not idx_str:
                    raise ValueError(f"Malformed OBJ face token {tok!r} in line: {line!r}")
                try:
                    raw_i = int(idx_str)
                except ValueError as exc:
                    raise ValueError(f"Malformed OBJ face index {tok!r} in line: {line!r}") from exc
                if raw_i > 0:
                    idx = raw_i - 1
                elif raw_i < 0:
                    idx = n_cur + raw_i
                else:
                    raise ValueError(f"Invalid 0-based OBJ face index in line: {line!r}")
                if idx < 0 or idx >= n_cur:
                    raise ValueError(
                        f"OBJ face vertex index {raw_i} out of range for {n_cur} parsed vertices"
                    )
                face_idx.append(idx)
            if len(face_idx) == 3:
                tris_list.append((face_idx[0], face_idx[1], face_idx[2]))
            else:
                tris_list.extend(_triangulate_polygon_3d(face_idx, verts_list))

    pending = ""
    for raw_line in text.splitlines():
        if raw_line.startswith("\ufeff"):
            raw_line = raw_line[1:]
        if "#" in raw_line:
            raw_line = raw_line.split("#", 1)[0]
        stripped = raw_line.rstrip()
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
            continue
        if pending:
            line = pending + stripped
            pending = ""
        else:
            line = stripped
        _parse_obj_line(line)

    if pending.strip():
        _parse_obj_line(pending)

    if not verts_list or not tris_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    raw_verts = np.asarray(verts_list, dtype=np.float64).reshape(-1, 3)
    raw_tris = np.asarray(tris_list, dtype=np.int32).reshape(-1, 3)
    return _weld_and_clean_mesh_fp64(raw_verts, raw_tris, weld_tol_mm=weld_tol_mm)


# Bound both container expansion and scene instancing before allocating output arrays.
_MAX_CONTAINER_BYTES = 128 * 1024**2
_MAX_3MF_MEMBER_BYTES = 64 * 1024**2
_MAX_3MF_MEMBERS = 4096
_MAX_MESH_ROWS = 6_000_000  # independently for vertices and triangles
_3MF_CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
_3MF_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"
_3MF_MODEL_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
_3MF_UNIT_MM = {
    "micrometer": 0.001, "millimeter": 1.0, "centimeter": 10.0,
    "inch": 25.4, "foot": 304.8, "meter": 1000.0,
}


def _mesh_file(path: str | Path) -> Path:
    file = Path(path)
    if not file.is_file():
        raise ValueError(f"Mesh file not found: {file}")
    if file.stat().st_size > _MAX_CONTAINER_BYTES:
        raise ValueError("Mesh file exceeds the 128 MiB input limit")
    return file


def _mesh_scale(scale: float) -> float:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    return float(scale)


class _MeshInstances:
    def __init__(self, scale: float) -> None:
        self.scale = _mesh_scale(scale)
        self.vertices: list[np.ndarray] = []
        self.triangles: list[np.ndarray] = []
        self.n_vertices = self.n_triangles = 0

    def append(self, verts: np.ndarray, tris: np.ndarray, transform: np.ndarray) -> None:
        next_vertices = self.n_vertices + len(verts)
        next_triangles = self.n_triangles + len(tris)
        if max(next_vertices, next_triangles) > _MAX_MESH_ROWS:
            raise ValueError("Mesh exceeds the vertex or triangle limit after instancing")
        with np.errstate(over="ignore", invalid="ignore"):
            coords = _apply_transform_points(transform, verts)
            if self.scale != 1.0:
                coords = coords * self.scale
        if not np.isfinite(coords).all():
            raise ValueError("Mesh contains non-finite transformed coordinates")
        # A mirrored instance needs opposite winding to preserve its outward faces.
        if np.linalg.slogdet(transform[:3, :3])[0] < 0:
            tris = tris[:, [0, 2, 1]]
        self.vertices.append(coords)
        self.triangles.append(tris.astype(np.int32, copy=False) + self.n_vertices)
        self.n_vertices, self.n_triangles = next_vertices, next_triangles

    def merge(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.triangles:
            raise ValueError("Mesh contains no triangle instances")
        return np.concatenate(self.vertices), np.concatenate(self.triangles)


class _NoDtdTreeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ValueError("3MF XML must not contain a DTD")


def _3mf_xml(archive: zipfile.ZipFile, name: str) -> ET.Element:
    if archive.getinfo(name).compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError("Unsupported 3MF ZIP compression method")
    with archive.open(name) as stream:
        data = stream.read(_MAX_3MF_MEMBER_BYTES + 1)
    if len(data) > _MAX_3MF_MEMBER_BYTES:
        raise ValueError("3MF model member exceeds the decompression limit")
    return ET.fromstring(data, parser=ET.XMLParser(target=_NoDtdTreeBuilder()))


def _3mf_root(archive: zipfile.ZipFile) -> ET.Element:
    members = archive.infolist()
    names = {member.filename for member in members}
    if len(members) > _MAX_3MF_MEMBERS or len(members) != len(names):
        raise ValueError("3MF archive has too many or duplicate members")
    if sum(member.file_size for member in members) > _MAX_CONTAINER_BYTES:
        raise ValueError("3MF archive exceeds the total decompression limit")
    for member in members:
        if (member.file_size > _MAX_3MF_MEMBER_BYTES
                or (member.file_size >= 1024**2 and member.file_size > 1000 * member.compress_size)):
            raise ValueError("3MF archive exceeds the member size or compression-ratio limit")

    model = "3D/3dmodel.model"
    if "_rels/.rels" in names:
        rels = _3mf_xml(archive, "_rels/.rels")
        targets = [rel for rel in rels.findall(_3MF_REL) if rel.get("Type") == _3MF_MODEL_REL]
        if len(targets) != 1 or targets[0].get("TargetMode", "Internal") != "Internal":
            raise ValueError("3MF package must identify one internal model relationship")
        model = unquote(targets[0].attrib["Target"]).removeprefix("/")
        if any(c in model for c in ("\\", ":", "?", "#")) or any(
            part in ("", ".", "..") for part in model.split("/")
        ):
            raise ValueError("Invalid 3MF model relationship target")
    return _3mf_xml(archive, model)


def _3mf_mesh(mesh: ET.Element, ns: str) -> tuple[np.ndarray, np.ndarray]:
    vertices = mesh.findall(f"{ns}vertices/{ns}vertex")
    faces = mesh.findall(f"{ns}triangles/{ns}triangle")
    if not vertices or not faces:
        raise ValueError("3MF mesh requires vertices and triangles")
    verts = np.array([[float(v.attrib[axis]) for axis in ("x", "y", "z")] for v in vertices], dtype=np.float64)
    indices = [[int(t.attrib[key]) for key in ("v1", "v2", "v3")] for t in faces]
    if any(not 0 <= i < len(verts) for tri in indices for i in tri):
        raise ValueError("3MF triangle index out of bounds")
    return verts, np.array(indices, dtype=np.int32)


def load_3mf(path: str | Path, *, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Read 3MF mesh build items as one FP64 mesh in millimeters, then apply ``scale``.

    Only local mesh objects and their affine build transforms are supported; a
    build referencing component objects or requiring an extension is rejected.
    ZIP members are never extracted. Invalid or missing files raise ``ValueError``.
    """
    try:
        with zipfile.ZipFile(_mesh_file(path)) as archive:
            root = _3mf_root(archive)
        if root.tag not in ("model", f"{_3MF_CORE}model"):
            raise ValueError("Expected a 3MF model element")
        if root.get("requiredextensions", "").strip():
            raise ValueError("Required 3MF extensions are not supported")
        ns = _3MF_CORE if root.tag.startswith("{") else ""
        units = _3MF_UNIT_MM[root.get("unit", "millimeter")]
        merged = _MeshInstances(units * _mesh_scale(scale))
        objects: dict[int, ET.Element] = {}
        for obj in root.findall(f"{ns}resources/{ns}object"):
            oid = int(obj.attrib["id"])
            if oid <= 0 or oid in objects:
                raise ValueError("Invalid or duplicate 3MF object ID")
            objects[oid] = obj
        meshes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for item in root.findall(f"{ns}build/{ns}item"):
            oid = int(item.attrib["objectid"])
            if oid not in meshes:
                mesh = objects[oid].find(f"{ns}mesh")
                if mesh is None:
                    raise ValueError(f"3MF build object {oid} is not a mesh")
                meshes[oid] = _3mf_mesh(mesh, ns)
            transform = np.eye(4)
            if (text := item.get("transform")) is not None:
                values = [float(v) for v in text.split()]
                if len(values) != 12 or not all(map(math.isfinite, values)):
                    raise ValueError("3MF transform must contain exactly 12 finite numbers")
                # 3MF stores four rows of three values (row-vector convention).
                transform[:3, :] = np.asarray(values).reshape(4, 3).T
            merged.append(*meshes[oid], transform)
        return merged.merge()
    except (ValueError, LookupError, OSError, EOFError, RuntimeError, zipfile.BadZipFile, ET.ParseError, zlib.error) as exc:
        raise ValueError(f"Invalid 3MF: {exc}") from exc


def _glb_chunks(data: bytes) -> tuple[memoryview, memoryview | None]:
    if len(data) < 20 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError("Invalid GLB magic, version or file length")
    chunks = memoryview(data)
    document = binary = None
    offset = 12
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError("Truncated GLB chunk header")
        size, kind = struct.unpack_from("<I4s", data, offset)
        start, end = offset + 8, offset + 8 + size
        if size % 4 or end > len(data):
            raise ValueError("Invalid GLB chunk length or alignment")
        if offset == 12 and kind == b"JSON":
            document = chunks[start:end]
        elif offset == 12 or kind == b"JSON":
            raise ValueError("GLB must start with exactly one JSON chunk")
        elif kind == b"BIN\x00":
            if document is None or start != 28 + len(document):
                raise ValueError("GLB BIN chunk must be second")
            binary = chunks[start:end]
        offset = end
    if document is None:
        raise ValueError("Missing GLB JSON chunk")
    return document, binary


def _gltf_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"glTF {label} must be an object")
    return value


def _gltf_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"glTF {label} must be an array")
    return value


def _gltf_int(value: Any, label: str, *, minimum: int = 0, maximum: int = 0xFFFFFFFF) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"glTF {label} must be an integer in [{minimum}, {maximum}]")
    return value


def _gltf_index(value: Any, items: Sequence[Any], label: str) -> int:
    return _gltf_int(value, label, maximum=len(items) - 1)


def _gltf_vector(value: Any, size: int, label: str) -> np.ndarray:
    if (not isinstance(value, list) or len(value) != size
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        raise ValueError(f"glTF {label} must contain {size} finite numbers")
    return np.asarray(value, dtype=np.float64)


def _gltf_buffers(doc: dict[str, Any], binary: memoryview | None) -> list[memoryview]:
    buffers = []
    for i, entry in enumerate(_gltf_list(doc.get("buffers"), "buffers")):
        buf = _gltf_object(entry, "buffer")
        size = _gltf_int(buf.get("byteLength"), "buffer byteLength", minimum=1)
        if "uri" not in buf:
            if i != 0 or binary is None or not size <= len(binary) <= size + 3:
                raise ValueError("Missing or mis-sized GLB BIN buffer")
            if any(binary[size:]):
                raise ValueError("GLB BIN padding must be zero")
            data = binary[:size]
        else:
            uri = buf["uri"]
            if not isinstance(uri, str) or not uri.startswith(
                ("data:application/octet-stream;base64,", "data:application/gltf-buffer;base64,")
            ):
                raise ValueError("glTF buffers must be embedded base64 data (external URIs are not read)")
            data = memoryview(base64.b64decode(uri.split(",", 1)[1], validate=True))
            if len(data) != size:
                raise ValueError("glTF embedded buffer size does not match its byteLength")
        buffers.append(data)
    return buffers


def _gltf_accessor(
    doc: dict[str, Any], buffers: list[memoryview], index: Any, *, position: bool,
) -> np.ndarray:
    accessors = _gltf_list(doc.get("accessors"), "accessors")
    acc = _gltf_object(accessors[_gltf_index(index, accessors, "accessor index")], "accessor")
    component = _gltf_int(acc.get("componentType"), "accessor componentType")
    formats = {5126: "<f4"} if position else {5121: "u1", 5123: "<u2", 5125: "<u4"}
    if ("sparse" in acc or acc.get("normalized", False) is not False
            or acc.get("type") != ("VEC3" if position else "SCALAR") or component not in formats):
        raise ValueError("Unsupported glTF POSITION or index accessor")
    dtype = np.dtype(formats[component])
    count = _gltf_int(acc.get("count"), "accessor count", minimum=1,
                      maximum=_MAX_MESH_ROWS if position else 3 * _MAX_MESH_ROWS)
    views = _gltf_list(doc.get("bufferViews"), "bufferViews")
    view_i = _gltf_index(acc.get("bufferView"), views, "bufferView index")
    view = _gltf_object(views[view_i], "bufferView")
    buffer = buffers[_gltf_index(view.get("buffer"), buffers, "buffer index")]
    view_start = _gltf_int(view.get("byteOffset", 0), "bufferView byteOffset")
    view_size = _gltf_int(view.get("byteLength"), "bufferView byteLength", minimum=1)
    acc_start = _gltf_int(acc.get("byteOffset", 0), "accessor byteOffset")
    width = 3 if position else 1
    packed = width * dtype.itemsize
    stride = _gltf_int(view.get("byteStride", packed), "bufferView byteStride", minimum=packed, maximum=252)
    start = view_start + acc_start
    if (view_start + view_size > len(buffer) or acc_start + (count - 1) * stride + packed > view_size
            or start % dtype.itemsize or acc_start % dtype.itemsize or stride % dtype.itemsize
            or (not position and "byteStride" in view)):
        raise ValueError("glTF accessor exceeds its buffer view or has invalid alignment/stride")
    return np.ndarray((count, width), dtype=dtype, buffer=buffer, offset=start, strides=(stride, dtype.itemsize))


def _gltf_transform(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        if any(k in node for k in ("translation", "rotation", "scale")):
            raise ValueError("glTF node cannot specify both matrix and TRS")
        mat = _gltf_vector(node["matrix"], 16, "node matrix").reshape(4, 4).T
        if not np.array_equal(mat[3], [0, 0, 0, 1]):
            raise ValueError("glTF node matrix must be affine")
        return mat
    mat = np.eye(4)
    mat[:3, 3] = _gltf_vector(node.get("translation", [0, 0, 0]), 3, "node translation")
    scale = _gltf_vector(node.get("scale", [1, 1, 1]), 3, "node scale")
    q = _gltf_vector(node.get("rotation", [0, 0, 0, 1]), 4, "node rotation")
    norm = math.hypot(*q)
    if not math.isclose(norm, 1.0, rel_tol=1e-3):
        raise ValueError("glTF node rotation must be a unit quaternion")
    x, y, z, w = q / norm
    mat[:3, :3] = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ]) * scale  # column scaling: T @ R @ S
    return mat


def _gltf_instances(doc: dict[str, Any], meshes: list[Any]) -> Iterator[tuple[int, np.ndarray]]:
    nodes = [_gltf_object(n, "node") for n in _gltf_list(doc.get("nodes", []), "nodes")]
    children = [
        [_gltf_index(i, nodes, "child node index") for i in _gltf_list(n.get("children", []), "children")]
        for n in nodes
    ]
    child_ids: set[int] = set()
    for row in children:
        for child in row:
            if child in child_ids:
                raise ValueError("glTF node has multiple parents or duplicate child references")
            child_ids.add(child)
    roots = [i for i in range(len(nodes)) if i not in child_ids]
    pending = roots.copy()
    visited = 0
    while pending:
        visited += 1
        pending.extend(children[pending.pop()])
    if visited != len(nodes):
        raise ValueError("glTF node hierarchy contains a cycle")

    if "scenes" in doc or "scene" in doc:
        scenes = _gltf_list(doc.get("scenes"), "scenes")
        scene = _gltf_object(scenes[_gltf_index(doc.get("scene", 0), scenes, "scene index")], "scene")
        roots = [_gltf_index(i, nodes, "scene root index") for i in _gltf_list(scene.get("nodes", []), "scene nodes")]
        if len(set(roots)) != len(roots) or child_ids.intersection(roots):
            raise ValueError("glTF scene entries must be distinct root nodes")
    elif not nodes:
        for i in range(len(meshes)):
            yield i, np.eye(4)
        return

    identity = np.eye(4)
    pending_world = [(i, identity) for i in reversed(roots)]
    while pending_world:
        i, parent = pending_world.pop()
        node = nodes[i]
        with np.errstate(over="ignore", invalid="ignore"):
            world = parent @ _gltf_transform(node)
        if not np.isfinite(world).all():
            raise ValueError("glTF node hierarchy produces a non-finite world transform")
        if "mesh" in node:
            if "skin" in node:
                raise ValueError("Skinned glTF meshes are not supported")
            yield _gltf_index(node["mesh"], meshes, "mesh index"), world
        pending_world.extend((child, world) for child in reversed(children[i]))


def _gltf_invalid_constant(token: str) -> None:
    raise ValueError(f"Invalid glTF JSON constant: {token}")


def load_glb(
    path: str | Path, *, scale: float = 1.0, unit_scale_mm: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Read static triangles from GLB 2.0 or embedded-base64 glTF as an FP64 mesh.

    Use the selected scene (or the first scene if unspecified), baking matrix
    or TRS node transforms into positions. With no scene, use the root nodes
    or, for a mesh-only document, every mesh once. External buffers, sparse or
    compressed accessors, skins, morph targets, and non-triangle modes are
    not supported. Animations are not evaluated.
    Coordinates retain their source units by default; set ``scale=1000.0`` or
    ``unit_scale_mm=True`` to convert meters to mm. The factors multiply if both
    are supplied. Invalid or missing files raise ``ValueError``.
    """
    try:
        merged = _MeshInstances(_mesh_scale(scale) * (1000.0 if unit_scale_mm else 1.0))
        file = _mesh_file(path)
        with file.open("rb") as stream:
            raw = stream.read(_MAX_CONTAINER_BYTES + 1)
        if len(raw) > _MAX_CONTAINER_BYTES:
            raise ValueError("glTF file exceeds the input limit")
        if raw.startswith(b"glTF") or file.suffix.lower() == ".glb":
            document, binary = _glb_chunks(raw)
            text = document.tobytes().decode("utf-8")
        else:
            text, binary = raw.decode("utf-8"), None
        doc = _gltf_object(json.loads(text, parse_constant=_gltf_invalid_constant), "document")
        asset = _gltf_object(doc.get("asset"), "asset")
        if asset.get("version") != "2.0" or asset.get("minVersion", "2.0") != "2.0":
            raise ValueError("Expected a glTF 2.0 asset")
        if doc.get("extensionsRequired", []):
            raise ValueError("Required glTF extensions are not supported")
        buffers = _gltf_buffers(doc, binary)
        meshes = _gltf_list(doc.get("meshes"), "meshes")
        cache: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for i, transform in _gltf_instances(doc, meshes):
            if i in cache:
                for verts, tris in cache[i]:
                    merged.append(verts, tris, transform)
                continue
            mesh = _gltf_object(meshes[i], "mesh")
            cache[i] = []
            for entry in _gltf_list(mesh.get("primitives"), "primitives"):
                prim = _gltf_object(entry, "primitive")
                if _gltf_int(prim.get("mode", 4), "primitive mode") != 4:
                    raise ValueError("Only glTF TRIANGLES primitives are supported")
                if "targets" in prim:
                    raise ValueError("glTF morph targets are not supported")
                attrs = _gltf_object(prim.get("attributes"), "primitive attributes")
                verts = _gltf_accessor(doc, buffers, attrs.get("POSITION"), position=True)
                if "indices" in prim:
                    indices = _gltf_accessor(doc, buffers, prim["indices"], position=False).ravel()
                    if int(indices.max()) >= len(verts):
                        raise ValueError("glTF triangle index out of bounds")
                else:
                    indices = np.arange(len(verts), dtype=np.int32)
                if len(indices) % 3:
                    raise ValueError("glTF triangle index or vertex count must be a multiple of three")
                tris = indices.reshape(-1, 3)
                merged.append(verts, tris, transform)
                cache[i].append((verts, tris))
            if not cache[i]:
                raise ValueError("glTF mesh requires at least one primitive")
        return merged.merge()
    except (OSError, ValueError, RecursionError, OverflowError) as exc:
        raise ValueError(f"Invalid glTF/GLB: {exc}") from exc


def load_mesh(path: str | Path, *, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Load a local triangle mesh by extension, then apply a positive uniform scale."""
    file = Path(path)
    suffix = file.suffix.lower()
    if suffix == ".3mf":
        return load_3mf(file, scale=scale)
    if suffix in (".glb", ".gltf"):
        return load_glb(file, scale=scale)
    if suffix not in (".stl", ".obj"):
        raise ValueError(f"Unsupported triangle mesh extension {suffix!r} for {file}")
    factor = _mesh_scale(scale)
    verts, tris = (load_stl if suffix == ".stl" else load_obj)(file)
    if factor != 1.0:
        with np.errstate(over="ignore", invalid="ignore"):
            verts = verts * factor
        if not np.isfinite(verts).all():
            raise ValueError("Mesh contains non-finite scaled coordinates")
    return verts, tris


def write_binary_stl(
    path: str | Path,
    verts_mm: np.ndarray,
    tris: np.ndarray,
    *,
    header: str = "runout binary STL",
) -> Path:
    """Write a triangle mesh ``(verts_mm, tris)`` to a little-endian binary STL file."""
    verts = np.asarray(verts_mm, dtype=np.float64).reshape(-1, 3)
    tri_idx = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    n_tris = int(tri_idx.shape[0])

    if n_tris > 0:
        if verts.shape[0] == 0:
            raise ValueError("Cannot write binary STL with triangles but zero vertices")
        if int(tri_idx.min()) < 0 or int(tri_idx.max()) >= int(verts.shape[0]):
            raise ValueError("Triangle vertex indices out of bounds for verts_mm")
        if not np.all(np.isfinite(verts)):
            raise ValueError("Cannot write binary STL with non-finite vertex coordinates")

    hdr_bytes = str(header).encode("ascii", errors="replace")[:80].ljust(80, b"\x00")
    records = np.empty(n_tris, dtype=_BINARY_STL_DTYPE)
    if n_tris > 0:
        tv = verts[tri_idx]  # (T, 3, 3) float64
        cross = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        lens = np.linalg.norm(cross, axis=1)
        normals = np.zeros((n_tris, 3), dtype=np.float64)
        valid = lens > 1.0e-30
        normals[valid] = cross[valid] / lens[valid, None]
        records["normal"] = normals.astype("<f4", copy=False)
        records["verts"] = tv.astype("<f4", copy=False)
        records["attr"] = 0

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(hdr_bytes)
        fh.write(struct.pack("<I", n_tris))
        if n_tris > 0:
            fh.write(records.tobytes())
    return out_path


def load_part_from_file(
    path: str | Path,
    *,
    name: str | None = None,
    transform_4x4: np.ndarray | Sequence[Sequence[float]] | None = None,
    linear_deflection_mm: float = 0.03,
    angular_deflection_rad: float = 0.20,
    density_g_mm3: float = 2.70e-3,
    device: str | None = None,
) -> GpuBvhPart:
    """Load a :class:`GpuBvhPart` from a STEP or supported triangle mesh file."""
    from .part import GpuBvhPart

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"CAD/mesh file not found: {file_path}")

    part_name = file_path.stem if name is None else str(name)
    suffix = file_path.suffix.lower()

    if suffix in (".step", ".stp"):
        return GpuBvhPart.from_step(
            part_name,
            file_path,
            transform_4x4=transform_4x4,
            linear_deflection_mm=linear_deflection_mm,
            angular_deflection_rad=angular_deflection_rad,
            density_g_mm3=density_g_mm3,
            device=device,
        )
    if suffix in _TRIANGLE_MESH_SUFFIXES:
        # Part geometry is millimeter-based; glTF's declared linear unit is meters.
        verts, tris = load_mesh(file_path, scale=1000.0 if suffix in (".glb", ".gltf") else 1.0)
        return GpuBvhPart.from_mesh(
            part_name,
            verts,
            tris,
            transform_4x4=transform_4x4,
            density_g_mm3=density_g_mm3,
            device=device,
            metadata={"source_path": str(file_path), "source_format": suffix[1:]},
        )
    raise ValueError(
        f"Unsupported CAD/mesh file extension {file_path.suffix!r} for {file_path}; "
        f"supported extensions: {', '.join(SUPPORTED_MESH_SUFFIXES)}"
    )


def _make_manifold_fp64(
    m3d: object,
    part: GpuBvhPart,
    verts_shifted_f64: np.ndarray,
) -> object:
    """Build an outward-oriented FP64 ``manifold3d.Manifold`` and verify ``Error.NoError``."""
    tris = np.asarray(part.tris, dtype=np.int32)
    if part.watertight and part.signed_volume_mm3 < 0.0:
        tris = tris[:, [0, 2, 1]]

    use_m64 = hasattr(m3d, "Mesh64")

    def _build(tri_arr: np.ndarray) -> object:
        if use_m64:
            mesh = m3d.Mesh64(  # type: ignore[attr-defined]
                vert_properties=np.ascontiguousarray(verts_shifted_f64, dtype=np.float64),
                tri_verts=np.ascontiguousarray(tri_arr, dtype=np.uint64),
            )
        else:
            mesh = m3d.Mesh(  # type: ignore[attr-defined]
                vert_properties=np.ascontiguousarray(verts_shifted_f64, dtype=np.float32),
                tri_verts=np.ascontiguousarray(tri_arr, dtype=np.uint32),
            )
        mesh.merge()
        return m3d.Manifold(mesh)  # type: ignore[attr-defined]

    no_err = m3d.Error.NoError  # type: ignore[attr-defined]
    man = _build(tris)
    if man.status() != no_err:  # type: ignore[attr-defined]
        raise ValueError(
            f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
            f"{part.name!r} (manifold3d status: {man.status()})"  # type: ignore[attr-defined]
        )
    vol = float(man.volume())  # type: ignore[attr-defined]
    if math.isfinite(vol) and vol < 0.0:
        man = _build(tris[:, [0, 2, 1]])
        if man.status() != no_err:  # type: ignore[attr-defined]
            raise ValueError(
                f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
                f"{part.name!r} (manifold3d status: {man.status()})"  # type: ignore[attr-defined]
            )
    return man


def overlap_mesh_fp64(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    offset_a_mm: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute the exact 3D boolean intersection mesh in FP64 world coordinates.

    Translates both solids relative to their shared midpoint before invoking ``manifold3d``
    (using ``Mesh64`` FP64 vertices when available and outward-orienting negative-volume
    closed solids) to preserve sub-micron intersection fidelity at large world offsets, then
    shifts the resulting clash mesh back into FP64 world space.

    Raises ``ValueError`` if either input mesh is non-manifold/open or if the boolean
    intersection reports a ``manifold3d`` error status.

    Returns ``(verts_mm_f64, tris_i32, volume_mm3)``.
    """
    empty_v = np.zeros((0, 3), dtype=np.float64)
    empty_t = np.zeros((0, 3), dtype=np.int32)

    off = np.asarray(offset_a_mm, dtype=np.float64).reshape(3)
    lo_a = part_a.aabb_min_mm + off
    hi_a = part_a.aabb_max_mm + off
    if _aabb_gap_f64(lo_a, hi_a, part_b.aabb_min_mm, part_b.aabb_max_mm) > 1.0e-7:
        return empty_v, empty_t, 0.0

    # Center both solids at their shared midpoint in FP64 before manifold3d boolean op.
    m3d = _lazy_manifold3d()
    no_err = m3d.Error.NoError
    common = 0.5 * ((part_a.origin_mm + off) + part_b.origin_mm)
    ma = part_a._manifold_centered
    mb = part_b._manifold_centered

    if ma is not None and mb is not None:
        if ma.status() != no_err:
            raise ValueError(
                f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
                f"{part_a.name!r} (manifold3d status: {ma.status()})"
            )
        if mb.status() != no_err:
            raise ValueError(
                f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
                f"{part_b.name!r} (manifold3d status: {mb.status()})"
            )
        shift_a = (part_a.origin_mm + off) - common
        shift_b = part_b.origin_mm - common
        if float(ma.volume()) < 0.0:
            ma_w = _make_manifold_fp64(m3d, part_a, part_a.verts_mm + (off - common))
        else:
            ma_w = ma.translate([float(shift_a[0]), float(shift_a[1]), float(shift_a[2])])
        if float(mb.volume()) < 0.0:
            mb_w = _make_manifold_fp64(m3d, part_b, part_b.verts_mm - common)
        else:
            mb_w = mb.translate([float(shift_b[0]), float(shift_b[1]), float(shift_b[2])])
    else:
        ma_w = _make_manifold_fp64(m3d, part_a, part_a.verts_mm + (off - common))
        mb_w = _make_manifold_fp64(m3d, part_b, part_b.verts_mm - common)

    if ma_w.status() != no_err:  # type: ignore[attr-defined]
        raise ValueError(
            f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
            f"{part_a.name!r} (manifold3d status: {ma_w.status()})"  # type: ignore[attr-defined]
        )
    if mb_w.status() != no_err:  # type: ignore[attr-defined]
        raise ValueError(
            f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
            f"{part_b.name!r} (manifold3d status: {mb_w.status()})"  # type: ignore[attr-defined]
        )

    inter = ma_w ^ mb_w  # type: ignore[operator]
    if inter.status() != no_err:
        raise ValueError(
            f"Cannot compute exact boolean clash mesh for ({part_a.name!r}, {part_b.name!r}) "
            f"(manifold3d status: {inter.status()})"
        )
    if inter.is_empty():
        return empty_v, empty_t, 0.0

    vol = float(inter.volume())
    vol = max(0.0, vol) if math.isfinite(vol) else 0.0
    md = inter.to_mesh64() if hasattr(inter, "to_mesh64") else inter.to_mesh()
    raw_v = np.asarray(md.vert_properties[:, :3], dtype=np.float64).reshape(-1, 3)
    raw_t = np.asarray(md.tri_verts, dtype=np.int32).reshape(-1, 3)
    if raw_v.shape[0] == 0 or raw_t.shape[0] == 0:
        return empty_v, empty_t, 0.0

    verts_world = np.ascontiguousarray(raw_v + common[None, :], dtype=np.float64)
    tris_out = np.ascontiguousarray(raw_t, dtype=np.int32)
    return verts_world, tris_out, vol


def export_overlap_stl(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    out_path: str | Path,
    *,
    offset_a_mm: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> float:
    """Export the 3D boolean clash solid of ``(part_a + offset_a_mm) & part_b`` to a binary STL.

    Writes ``out_path`` only when the intersection contains at least one triangle, and returns
    the exact clash volume in mm^3.
    """
    verts, tris, vol = overlap_mesh_fp64(part_a, part_b, offset_a_mm=offset_a_mm)
    if tris.shape[0] > 0:
        write_binary_stl(
            out_path,
            verts,
            tris,
            header=f"runout clash {part_a.name} vs {part_b.name}",
        )
    return vol
