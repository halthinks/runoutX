"""Offline pose-control benchmarks for contact-rich 3D insertion.

The environments implement Gymnasium's reset/step tuple protocol without
importing Gymnasium or a simulator. These are discrete, kinematic benchmarks:
clearance is measured on the posed meshes, not swept between actions, and
there is no contact impulse, friction, or dynamics integration.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from .distance import pair_distance_gpu
from .gradients import pair_clearance_gradient_gpu
from .part import GpuBvhPart

_F64 = NDArray[np.float64]
_Mesh = tuple[_F64, NDArray[np.int32]]
_Pose = tuple[float, float, float, float, float, float]
_Vec3 = tuple[float, float, float]
_ZERO = (0.0, 0.0, 0.0)
_START_Z_MM = 4.55  # All moving parts are 4 mm long below their local origin.


@dataclass(frozen=True)
class InsertionEnvConfig:
    """Benchmark limits. Step limits apply independently to each action component."""

    device: str = "numpy"
    compute_gradients: bool = True
    translation_step_limit_mm: float = 0.60
    rotation_step_limit_rad: float = 0.20
    max_penetration_mm: float = 0.15
    seat_tolerance_mm: float = 0.08
    seat_tolerance_rad: float = 0.05
    reset_position_noise_mm: float = 0.035
    reset_rotation_noise_rad: float = 0.008
    max_steps: int = 64

    def __post_init__(self) -> None:
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        for name in ("translation_step_limit_mm", "rotation_step_limit_rad"):
            if not math.isfinite(value := getattr(self, name)) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("max_penetration_mm", "seat_tolerance_mm", "seat_tolerance_rad",
                     "reset_position_noise_mm", "reset_rotation_noise_rad"):
            if not math.isfinite(value := getattr(self, name)) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class InsertionStepResult:
    """Named form of a Gymnasium step result, with :meth:`as_tuple` for agents."""

    observation: _F64
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]

    def as_tuple(self) -> tuple[_F64, float, bool, bool, dict[str, Any]]:
        return self.observation, self.reward, self.terminated, self.truncated, self.info


def _radial_mesh(angles: _F64, radii: _F64, heights: Sequence[float], filled: NDArray[np.bool_]) -> _Mesh:
    """Extract outward boundary faces of solid radial cells (z, radius, angle).

    Each quad is shared exactly by its abutting cells, so only faces adjoining
    an empty cell or the exterior are emitted. The axis collapses to one vertex
    per height, turning the end quads of the innermost band into triangles.
    """
    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    ids: dict[tuple[int, int, int], int] = {}
    unit_xy = np.column_stack((np.cos(angles), np.sin(angles)))
    nz, nr, nk = filled.shape

    def vertex(i: int, j: int, k: int) -> int:
        key = i, j, k if j else 0
        if key not in ids:
            x, y = radii[j, k] * unit_xy[k]
            ids[key] = len(vertices)
            vertices.append((float(x), float(y), heights[i]))
        return ids[key]

    def face(a: int, b: int, c: int, d: int) -> None:
        corners = tuple(dict.fromkeys((a, b, c, d)))
        if len(corners) >= 3:
            triangles.append((corners[0], corners[1], corners[2]))
        if len(corners) == 4:
            triangles.append((corners[0], corners[2], corners[3]))

    for i, j, k in np.argwhere(filled).tolist():
        q = (k + 1) % nk
        a, b, c, d = vertex(i, j, k), vertex(i, j + 1, k), vertex(i, j + 1, q), vertex(i, j, q)
        e, f, g, h = vertex(i + 1, j, k), vertex(i + 1, j + 1, k), vertex(i + 1, j + 1, q), vertex(i + 1, j, q)
        if i == 0 or not filled[i - 1, j, k]:
            face(d, c, b, a)
        if i + 1 == nz or not filled[i + 1, j, k]:
            face(e, f, g, h)
        if j and not filled[i, j - 1, k]:
            face(a, e, h, d)
        if j + 1 == nr or not filled[i, j + 1, k]:
            face(b, c, g, f)
        if not filled[i, j, (k - 1) % nk]:
            face(a, b, f, e)
        if not filled[i, j, q]:
            face(d, h, g, c)

    faces = np.array(triangles, dtype=np.int32)
    # Drop cell vertices that lie strictly in the solid interior.
    used, remap = np.unique(faces.ravel(), return_inverse=True)
    return np.array(vertices, dtype=np.float64)[used], remap.astype(np.int32).reshape(faces.shape)


def _straight_meshes(profile: _F64) -> tuple[_Mesh, _Mesh]:
    """Matching male/female profiles with radial clearance and a blind bore."""
    n = len(profile)
    angles = np.arange(n, dtype=np.float64) * (math.tau / n)
    moving = _radial_mesh(angles, np.stack((np.zeros(n), profile)), (-4.0, 0.0), np.ones((1, 1, n), bool))
    radii = np.stack((np.zeros(n), profile + 0.25, np.full(n, 3.35)))
    solid = np.ones((2, 2, n), bool)
    solid[1, 0, :] = False  # 4.3 mm blind bore gives 0.3 mm tip clearance at the target.
    fixed = _radial_mesh(angles, radii, (-4.9, -4.3, 0.0), solid)
    return moving, fixed


def _bayonet_meshes() -> tuple[_Mesh, _Mesh]:
    n = 24  # 15 degrees per sector.
    angles = np.arange(n, dtype=np.float64) * (math.tau / n)
    pin_radii = np.repeat([[0.0], [1.80], [2.55]], n, axis=1)
    pin_cells = np.zeros((3, 2, n), bool)
    pin_cells[:, 0, :] = True
    pin_cells[1, 1, 0] = True  # One integral lug spanning [-7.5, +7.5] degrees.
    pin = _radial_mesh(angles - math.pi / n, pin_radii, (-4.0, -2.8, -2.2, 0.0), pin_cells)

    socket_radii = np.repeat([[0.0], [2.04], [2.85], [3.55]], n, axis=1)
    socket_cells = np.ones((4, 3, n), bool)
    socket_cells[1:, 0, :] = False  # Blind central bore.
    socket_cells[2, 1, [n - 1, 0, 1, 2, 3, 4]] = False  # Turn channel, -15 to +75 degrees.
    socket_cells[3, 1, [n - 1, 0]] = False  # Axial entry, -15 to +15 degrees.
    socket = _radial_mesh(angles, socket_radii, (-5.55, -5.0, -3.8, -2.5, 0.0), socket_cells)
    return pin, socket


def _transform(pose: _F64) -> _F64:
    rx, ry, rz = pose[3:]
    sx, sy, sz = math.sin(rx), math.sin(ry), math.sin(rz)
    cx, cy, cz = math.cos(rx), math.cos(ry), math.cos(rz)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )
    transform[:3, 3] = pose[:3]
    return transform


def _rotation_error(r: _F64) -> float:
    # Principal SO(3) angle, conditioned near both zero and pi.
    sin_angle = 0.5 * math.hypot(r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])
    return math.atan2(sin_angle, 0.5 * (float(np.trace(r)) - 1.0))


class InsertionEnv:
    """Single moving part in a fixed socket; the base benchmark is a round peg.

    Observations are ``[x, y, z, rx, ry, rz, clearance, gx, gy, gz, progress]``
    in mm and radians, with extrinsic XYZ Euler angles (rotation ``Rz Ry Rx``).
    Actions add to these six pose coordinates. The optional six-component
    clearance gradient in ``info`` uses world-axis infinitesimal rotations
    about the moving origin, not derivatives in Euler coordinates. Normals
    undefined at contact/penetration are zero and flagged as degenerate.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}
    _moving_name = "peg"
    _fixed_name = "socket"
    _seat: _Pose = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def __init__(self, config: InsertionEnvConfig | None = None, *, device: str | None = None) -> None:
        self.config = config if config is not None else InsertionEnvConfig()
        active_device = self.config.device if device is None else device
        moving, fixed = self._make_meshes()
        self._moving = GpuBvhPart.from_mesh(self._moving_name, *moving, device=active_device, ensure_outward=False)
        self._fixed = GpuBvhPart.from_mesh(self._fixed_name, *fixed, device=active_device, ensure_outward=False)
        if not self._moving.watertight or not self._fixed.watertight:
            raise RuntimeError("procedural mesh is not watertight")
        self.device = self._moving.device
        self._rng = np.random.default_rng(0)
        self._limits = np.repeat([self.config.translation_step_limit_mm, self.config.rotation_step_limit_rad], 3)
        self._target_pose = np.array(self._seat, dtype=np.float64)
        self._target_transform = _transform(self._target_pose)
        self._pose: _F64 | None = None
        self._step_count = 0
        self._last_progress = 0.0
        self._done = False

    def _make_meshes(self) -> tuple[_Mesh, _Mesh]:
        return _straight_meshes(np.full(12, 2.0))

    @property
    def seating_pose(self) -> _F64:
        """Nominal six-coordinate target, in the same frame as the observation."""
        return self._target_pose.copy()

    def _progress(self, pose: _F64) -> float:
        dz = _START_Z_MM - self._target_pose[2]
        return float(np.clip((_START_Z_MM - pose[2]) / dz, 0.0, 1.0))

    def _observe(self, pose: _F64, step_count: int) -> tuple[_F64, dict[str, Any]]:
        transform = _transform(pose)
        translation_grad: _Vec3 = _ZERO
        rotation_grad: _Vec3 = _ZERO
        degenerate = None
        if self.config.compute_gradients:
            # The gradient query already runs the exact signed pair query.
            grad = pair_clearance_gradient_gpu(self._moving, self._fixed, transform_a=transform, pivot_a_mm=pose[:3])
            clearance, penetrating = grad.signed_clearance_mm, grad.is_penetrating
            translation_grad, rotation_grad = grad.grad_translation, grad.grad_rotation_rad
            degenerate = grad.degenerate_normal
        else:
            pair = pair_distance_gpu(self._moving, self._fixed, transform_a=transform, exact=True)
            clearance, penetrating = pair.signed_clearance_mm, pair.is_penetrating

        position_error = float(np.linalg.norm(pose[:3] - self._target_pose[:3]))
        rotation_error = _rotation_error(self._target_transform[:3, :3].T @ transform[:3, :3])
        seat_margin = self.config.seat_tolerance_mm - position_error
        rotation_margin = self.config.seat_tolerance_rad - rotation_error
        jam_margin = self.config.max_penetration_mm + clearance
        progress = self._progress(pose)
        seated = not penetrating and seat_margin >= 0.0 and rotation_margin >= 0.0
        observation = np.array([*pose, clearance, *translation_grad, progress], dtype=np.float64)
        return observation, {
            "signed_clearance_mm": clearance,
            "is_penetrating": penetrating,
            "seated": seated,
            "step_count": step_count,
            "jammed": jam_margin < 0.0,
            "progress": progress,
            "grad_translation": translation_grad,
            "grad_rotation_rad": rotation_grad,
            "gradient_degenerate": degenerate,
            "seat_position_margin_mm": seat_margin,
            "seat_rotation_margin_rad": rotation_margin,
            "jam_margin_mm": jam_margin,
        }

    def reset(self, *, seed: int | None = None) -> tuple[_F64, dict[str, Any]]:
        """Start above the entry, sampling independent uniform offsets in mm/rad."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        pose = np.array([0.0, 0.0, _START_Z_MM, 0.0, 0.0, 0.0])
        noise = np.repeat([self.config.reset_position_noise_mm, self.config.reset_rotation_noise_rad], 3)
        pose += self._rng.uniform(-1.0, 1.0, size=6) * noise
        observation, info = self._observe(pose, 0)
        self._pose, self._step_count, self._last_progress, self._done = pose, 0, info["progress"], False
        return observation, info

    def step(self, action: Sequence[float] | np.ndarray) -> tuple[_F64, float, bool, bool, dict[str, Any]]:
        """Advance by a clipped finite delta, then evaluate the new rigid pose."""
        if self._pose is None or self._done:
            raise RuntimeError("reset must be called before starting a new episode")
        raw = np.asarray(action)
        if raw.shape != (6,) or np.iscomplexobj(raw):
            raise ValueError("action must be a finite vector with shape (6,)")
        delta = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(delta).all():
            raise ValueError("action must be a finite vector with shape (6,)")
        pose = self._pose + np.clip(delta, -self._limits, self._limits)
        for i in range(3, 6):
            if abs(pose[i]) > math.pi:
                pose[i] = math.remainder(pose[i], math.tau)
        step_count = self._step_count + 1
        observation, info = self._observe(pose, step_count)
        progress, clearance = info["progress"], info["signed_clearance_mm"]
        # Progress potential minus time and clearance-buffer costs. Any overlap
        # is penalized even if advancing; a jam incurs a further terminal cost.
        near_contact = float(np.clip(1.0 - clearance / 0.15, 0.0, 1.0))
        reward = 4.0 * (progress - self._last_progress) - 0.02 - 0.10 * near_contact
        if info["is_penetrating"]:
            reward = min(reward, 0.0) - 1.0 + min(clearance, 0.0)
        if info["jammed"]:
            reward -= 2.0
        if info["seated"]:
            reward += 5.0
        terminated = info["seated"] or info["jammed"]
        truncated = step_count >= self.config.max_steps
        self._pose, self._step_count, self._last_progress = pose, step_count, progress
        self._done = terminated or truncated
        return InsertionStepResult(observation, reward, terminated, truncated, info).as_tuple()

    def as_mujoco_bridge_spec(self) -> dict[str, Any]:
        """Return geometry and argument metadata for ``runout.mujoco``.

        Pass ``parts``, ``pairs`` and ``part_unit`` to ``attach_mujoco_warp``
        along with the models and world count. The models' geom names must match
        ``part_names``. For a NumPy environment, rebuild the parts from the
        ``(vertices_mm, triangles)`` meshes on a Warp device before attaching.
        The nominal 4×4 transform poses the moving part in the socket frame.
        """
        parts = {self._moving.name: self._moving, self._fixed.name: self._fixed}
        return {
            "part_names": {"moving": self._moving.name, "fixed": self._fixed.name},
            "meshes": {name: (part.verts_mm.copy(), part.tris.copy()) for name, part in parts.items()},
            "parts": parts,
            "pairs": ((self._moving.name, self._fixed.name),),
            "part_unit": "mm",
            "nominal_seating_pose": self._target_transform.copy(),
        }


class PegInHoleInsertionEnv(InsertionEnv):
    """Round, faceted peg in a matching blind bore."""


class SplinedShaftInsertionEnv(InsertionEnv):
    """Four raised longitudinal splines and a corresponding female profile."""

    _moving_name = "splined_shaft"
    _fixed_name = "splined_housing"

    def _make_meshes(self) -> tuple[_Mesh, _Mesh]:
        return _straight_meshes(np.tile([2.20, 2.20, 1.65, 1.65], 4))


class BayonetLockInsertionEnv(InsertionEnv):
    """Insert an integral lug, twist +60 degrees in the channel, then pull up."""

    _moving_name = "bayonet_pin"
    _fixed_name = "bayonet_socket"
    _seat = (0.0, 0.0, -0.55, 0.0, 0.0, math.pi / 3.0)
    _twist_z_mm = -0.80

    def _make_meshes(self) -> tuple[_Mesh, _Mesh]:
        return _bayonet_meshes()

    @property
    def twist_pose(self) -> _F64:
        """Nominal waypoint at the start of the turn channel (zero yaw)."""
        return np.array([0.0, 0.0, self._twist_z_mm, 0.0, 0.0, 0.0], dtype=np.float64)

    def _progress(self, pose: _F64) -> float:
        depth = super()._progress(pose)
        turn = float(np.clip(1.0 - abs(math.remainder(pose[5] - self._seat[5], math.tau)) / self._seat[5], 0.0, 1.0))
        pull = float(np.clip((pose[2] - self._twist_z_mm) / (self._seat[2] - self._twist_z_mm), 0.0, 1.0))
        return depth * (0.60 + 0.30 * turn + 0.10 * turn * pull)
