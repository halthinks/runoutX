"""Contact specs and summaries, prepared data, and pair material resolution."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..part import GpuBvhPart
from .compat import _MJ_MINVAL, _to_numpy, normalize_friction_5, resolve_unit_scale_to_m


DEFAULT_MAX_CONTACTS_PER_PAIR: int = 32
DEFAULT_CAND_CAP_PER_WORLD: int = 2048

_DEFAULT_CONDIM: int = 3
_DEFAULT_FRICTION_3: tuple[float, float, float] = (1.0, 0.005, 0.0001)
_DEFAULT_SOLREF: tuple[float, float] = (0.02, 1.0)
_DEFAULT_SOLREFFRICTION: tuple[float, float] = (0.0, 0.0)
_DEFAULT_SOLIMP: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
_DEFAULT_ADHESION: float = 0.0


# =============================================================================
# Public Dataclasses
# =============================================================================


@dataclass(frozen=True)
class ContactPairSpec:
    """Configuration for one exact-CAD contact pair managed by :class:`RunoutMjWarpBridge`."""

    geom_a: str | int
    geom_b: str | int
    part_a: GpuBvhPart | None = None
    part_b: GpuBvhPart | None = None
    max_contacts: int | None = None
    margin_m: float | None = None
    margin_mm: float | None = None
    gap_m: float | None = None
    gap_mm: float | None = None
    condim: int | None = None
    friction: tuple[float, ...] | None = None
    solref: tuple[float, float] | None = None
    solreffriction: tuple[float, float] | None = None
    solimp: tuple[float, float, float, float, float] | None = None
    adhesion: float | None = None
    max_query_mm: float | None = None
    max_query_m: float | None = None
    min_depth_mm: float | None = None
    part_unit_a: str | float | None = None
    part_unit_b: str | float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.geom_a, bool) or isinstance(self.geom_b, bool):
            raise ValueError("geom_a and geom_b must be geom names (str) or integer IDs, not bool")
        if self.geom_a == self.geom_b and type(self.geom_a) is type(self.geom_b):
            raise ValueError(f"ContactPairSpec requires two distinct geoms, got ({self.geom_a!r}, {self.geom_b!r})")
        if self.max_contacts is not None and (isinstance(self.max_contacts, bool) or int(self.max_contacts) < 1):
            raise ValueError(f"max_contacts must be an integer >= 1, got {self.max_contacts!r}")
        if self.margin_m is not None and self.margin_mm is not None:
            raise ValueError("Specify at most one of margin_m and margin_mm")
        if self.gap_m is not None and self.gap_mm is not None:
            raise ValueError("Specify at most one of gap_m and gap_mm")
        if self.max_query_m is not None and self.max_query_mm is not None:
            raise ValueError("Specify at most one of max_query_m and max_query_mm")

        for fname in ("margin_m", "margin_mm", "gap_m", "gap_mm", "min_depth_mm"):
            val = getattr(self, fname)
            if val is not None:
                fval = float(val)
                if not math.isfinite(fval) or fval < 0.0:
                    raise ValueError(f"{fname} must be finite and >= 0, got {val!r}")
        for fname in ("max_query_m", "max_query_mm"):
            val = getattr(self, fname)
            if val is not None:
                fval = float(val)
                if not math.isfinite(fval) or fval <= 0.0:
                    raise ValueError(f"{fname} must be finite and > 0, got {val!r}")
        if self.condim is not None:
            if isinstance(self.condim, bool) or int(self.condim) not in (1, 3, 4, 6):
                raise ValueError(f"condim must be one of (1, 3, 4, 6), got {self.condim!r}")
        if self.friction is not None:
            normalize_friction_5(self.friction)
        if self.solref is not None:
            if len(self.solref) != 2 or not all(math.isfinite(float(x)) for x in self.solref):
                raise ValueError(f"solref must be a 2-tuple of finite floats, got {self.solref!r}")
        if self.solreffriction is not None:
            if len(self.solreffriction) != 2 or not all(
                math.isfinite(float(x)) for x in self.solreffriction
            ):
                raise ValueError(
                    f"solreffriction must be a 2-tuple of finite floats, got {self.solreffriction!r}"
                )
        if self.solimp is not None:
            if len(self.solimp) != 5 or not all(math.isfinite(float(x)) for x in self.solimp):
                raise ValueError(f"solimp must be a 5-tuple of finite floats, got {self.solimp!r}")
        if self.adhesion is not None and not math.isfinite(float(self.adhesion)):
            raise ValueError(f"adhesion must be finite, got {self.adhesion!r}")
        if self.part_unit_a is not None:
            resolve_unit_scale_to_m(self.part_unit_a)
        if self.part_unit_b is not None:
            resolve_unit_scale_to_m(self.part_unit_b)

    def resolve_margin_m(self, default_m: float = 0.0) -> float:
        """Resolve effective contact margin in meters."""
        if self.margin_m is not None:
            return float(self.margin_m)
        if self.margin_mm is not None:
            return float(self.margin_mm) * 1.0e-3
        return float(default_m)

    def resolve_gap_m(self, default_m: float = 0.0) -> float:
        """Resolve effective contact gap in meters."""
        if self.gap_m is not None:
            return float(self.gap_m)
        if self.gap_mm is not None:
            return float(self.gap_mm) * 1.0e-3
        return float(default_m)


@dataclass
class PairContactSummary:
    """Per-pair contact statistics returned inside :class:`ContactFilterStats`."""

    pair_key: tuple[str | int, str | int]
    geom_a: int
    geom_b: int
    total_contacts: int
    contacts_per_world: np.ndarray
    max_penetration_m: np.ndarray
    min_dist_m: np.ndarray
    mean_normal: np.ndarray
    cand_overflow: int = 0
    winding_fallback_calls: int = 0

    @property
    def max_penetration_mm(self) -> np.ndarray:
        """Per-world maximum penetration depth in millimeters."""
        return np.asarray(self.max_penetration_m, dtype=np.float64) * 1.0e3

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a JSON-safe dictionary."""
        return {
            "pair_key": [self.pair_key[0], self.pair_key[1]],
            "geom_a": int(self.geom_a),
            "geom_b": int(self.geom_b),
            "total_contacts": int(self.total_contacts),
            "contacts_per_world": [int(x) for x in np.asarray(self.contacts_per_world).tolist()],
            "max_penetration_m": [float(x) for x in np.asarray(self.max_penetration_m).tolist()],
            "max_penetration_mm": [float(x) for x in self.max_penetration_mm.tolist()],
            "min_dist_m": [
                None if not math.isfinite(float(x)) else float(x)
                for x in np.asarray(self.min_dist_m).tolist()
            ],
            "mean_normal": [
                [float(c) for c in row] for row in np.asarray(self.mean_normal, dtype=np.float64).tolist()
            ],
            "cand_overflow": int(self.cand_overflow),
            "winding_fallback_calls": int(self.winding_fallback_calls),
        }


@dataclass
class ContactFilterStats:
    """Aggregate contact diagnostics across all worlds and managed/unmanaged pairs."""

    nworld: int
    total_contacts: int
    managed_contacts: int
    unmanaged_contacts: int
    nacon_overflow: bool
    contacts_per_world: np.ndarray
    max_penetration_m: np.ndarray
    min_dist_m: np.ndarray
    mean_normal: np.ndarray
    per_pair: dict[tuple[str | int, str | int], PairContactSummary]
    cand_overflow_total: int = 0
    winding_fallback_total: int = 0

    @property
    def max_penetration_mm(self) -> np.ndarray:
        """Per-world maximum penetration depth in millimeters."""
        return np.asarray(self.max_penetration_m, dtype=np.float64) * 1.0e3

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostics to a JSON-safe dictionary."""
        return {
            "nworld": int(self.nworld),
            "total_contacts": int(self.total_contacts),
            "managed_contacts": int(self.managed_contacts),
            "unmanaged_contacts": int(self.unmanaged_contacts),
            "nacon_overflow": bool(self.nacon_overflow),
            "contacts_per_world": [int(x) for x in np.asarray(self.contacts_per_world).tolist()],
            "max_penetration_m": [float(x) for x in np.asarray(self.max_penetration_m).tolist()],
            "max_penetration_mm": [float(x) for x in self.max_penetration_mm.tolist()],
            "min_dist_m": [
                None if not math.isfinite(float(x)) else float(x)
                for x in np.asarray(self.min_dist_m).tolist()
            ],
            "mean_normal": [
                [float(c) for c in row] for row in np.asarray(self.mean_normal, dtype=np.float64).tolist()
            ],
            "per_pair": {f"{k[0]}:{k[1]}": v.to_dict() for k, v in self.per_pair.items()},
            "cand_overflow_total": int(self.cand_overflow_total),
            "winding_fallback_total": int(self.winding_fallback_total),
        }


# =============================================================================
# Internal Prepared Structures & Model Resolution Helpers
# =============================================================================


@dataclass
class _PreparedPart:
    part: GpuBvhPart
    wp_mesh: Any
    owns_extra_bvh: bool
    pts_f64: Any
    pts_f32: Any
    n_pts: int
    tri_n_f32: Any
    tri_adj_i32: Any
    sdf_f32: Any
    sdf_face_i32: Any
    sdf_res: int
    sdf_dx: Any
    sdf_inv_dx: Any
    sdf_safety_pad: float
    watertight: int
    outward_wt: int
    orig_d: Any
    lo_rel_f: Any
    hi_rel_f: Any
    c_rel_f: Any
    h_rel_f: Any
    aabb_center_d: Any
    principal_axis: int


@dataclass
class _PreparedPair:
    spec: ContactPairSpec
    pair_key: tuple[str | int, str | int]
    geom_a: int
    geom_b: int
    body_a: int
    body_b: int
    part_a: _PreparedPart
    part_b: _PreparedPart
    scale_a_to_m: float
    scale_b_to_m: float
    mesh_inv_a_r0: Any
    mesh_inv_a_r1: Any
    mesh_inv_a_r2: Any
    mesh_inv_a_t: Any
    mesh_inv_b_r0: Any
    mesh_inv_b_r1: Any
    mesh_inv_b_r2: Any
    mesh_inv_b_t: Any
    max_contacts: int
    margin_m: float
    gap_m: float
    detect_dist_m: float
    condim: int
    friction_v5: Any
    solref_v2: Any
    solreffriction_v2: Any
    solimp_v5: Any
    adhesion: float
    max_query_m: float
    max_query_a_u: float
    max_query_b_u: float
    min_depth_m: float
    aabb_eps_a_u: float
    aabb_eps_b_u: float
    pad_a_u: float
    pad_b_u: float
    detect_pad_a_u: float
    detect_pad_b_u: float
    ray_near_a_u: float
    ray_near_b_u: float
    max_ray_a_u: float
    max_ray_b_u: float
    score_scale: float
    ref_is_b: int
    slot_center: Any
    slot_axis: int
    geoms_pair: Any
    cand_overflow: Any
    winding_fallback: Any


def _resolve_pair_material(
    spec: ContactPairSpec,
    gid_a: int,
    gid_b: int,
    mj_model: Any | None,
    mjw_model: Any | None,
) -> tuple[
    float,
    float,
    int,
    tuple[float, float, float, float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float, float, float, float],
    float,
]:
    """Resolve MuJoCo pair/geom contact parameters with exact MuJoCo priority mixing."""
    margin_m = 0.0
    gap_m = 0.0
    condim = _DEFAULT_CONDIM
    friction = normalize_friction_5(_DEFAULT_FRICTION_3)
    solref = _DEFAULT_SOLREF
    solreffriction = _DEFAULT_SOLREFFRICTION
    solimp = _DEFAULT_SOLIMP
    adhesion = _DEFAULT_ADHESION

    src = mj_model if mj_model is not None else mjw_model
    if src is not None:
        # 1. Explicit <pair> override in model
        pair_idx = -1
        npair = int(getattr(src, "npair", 0) or 0)
        if npair > 0 and hasattr(src, "pair_geom1") and hasattr(src, "pair_geom2"):
            pg1 = _to_numpy(src.pair_geom1)
            pg2 = _to_numpy(src.pair_geom2)
            for idx in range(npair):
                g1, g2 = int(pg1[idx]), int(pg2[idx])
                if (g1 == gid_a and g2 == gid_b) or (g1 == gid_b and g2 == gid_a):
                    pair_idx = idx
                    break
        elif npair > 0 and hasattr(src, "pair_geom"):
            pg = _to_numpy(src.pair_geom)
            for idx in range(npair):
                g1, g2 = int(pg[idx, 0]), int(pg[idx, 1])
                if (g1 == gid_a and g2 == gid_b) or (g1 == gid_b and g2 == gid_a):
                    pair_idx = idx
                    break

        def _row(arr_obj: Any, idx: int) -> np.ndarray:
            arr = _to_numpy(arr_obj)
            return arr[0, idx] if arr.ndim == 3 else arr[idx]

        def _scalar(arr_obj: Any, idx: int) -> float:
            arr = _to_numpy(arr_obj)
            return float(arr[0, idx]) if arr.ndim == 2 else float(arr[idx])

        if pair_idx >= 0:
            if hasattr(src, "pair_margin"):
                margin_m = _scalar(src.pair_margin, pair_idx)
            if hasattr(src, "pair_gap"):
                gap_m = _scalar(src.pair_gap, pair_idx)
            if hasattr(src, "pair_dim"):
                condim = int(_to_numpy(src.pair_dim)[pair_idx])
            if hasattr(src, "pair_friction"):
                friction = normalize_friction_5(_row(src.pair_friction, pair_idx))
            if hasattr(src, "pair_solref"):
                sr = _row(src.pair_solref, pair_idx)
                solref = (float(sr[0]), float(sr[1]))
            if hasattr(src, "pair_solreffriction"):
                srf = _row(src.pair_solreffriction, pair_idx)
                solreffriction = (float(srf[0]), float(srf[1]))
            if hasattr(src, "pair_solimp"):
                si = _row(src.pair_solimp, pair_idx)
                solimp = tuple(float(si[k]) for k in range(5))  # type: ignore[assignment]
            if hasattr(src, "pair_adhesion"):
                adhesion = _scalar(src.pair_adhesion, pair_idx)
        elif hasattr(src, "geom_friction") and hasattr(src, "geom_solref") and hasattr(src, "geom_solimp"):
            if hasattr(src, "geom_margin"):
                margin_m = _scalar(src.geom_margin, gid_a) + _scalar(src.geom_margin, gid_b)
            if hasattr(src, "geom_gap"):
                gap_m = _scalar(src.geom_gap, gid_a) + _scalar(src.geom_gap, gid_b)

            p1 = int(_to_numpy(src.geom_priority)[gid_a]) if hasattr(src, "geom_priority") else 0
            p2 = int(_to_numpy(src.geom_priority)[gid_b]) if hasattr(src, "geom_priority") else 0
            c1 = int(_to_numpy(src.geom_condim)[gid_a]) if hasattr(src, "geom_condim") else _DEFAULT_CONDIM
            c2 = int(_to_numpy(src.geom_condim)[gid_b]) if hasattr(src, "geom_condim") else _DEFAULT_CONDIM
            f1 = np.asarray(_row(src.geom_friction, gid_a), dtype=np.float64).reshape(-1)[:3]
            f2 = np.asarray(_row(src.geom_friction, gid_b), dtype=np.float64).reshape(-1)[:3]
            sr1 = np.asarray(_row(src.geom_solref, gid_a), dtype=np.float64).reshape(-1)[:2]
            sr2 = np.asarray(_row(src.geom_solref, gid_b), dtype=np.float64).reshape(-1)[:2]
            si1 = np.asarray(_row(src.geom_solimp, gid_a), dtype=np.float64).reshape(-1)[:5]
            si2 = np.asarray(_row(src.geom_solimp, gid_b), dtype=np.float64).reshape(-1)[:5]
            a1 = _scalar(src.geom_adhesion, gid_a) if hasattr(src, "geom_adhesion") else 0.0
            a2 = _scalar(src.geom_adhesion, gid_b) if hasattr(src, "geom_adhesion") else 0.0
            has_solmix = hasattr(src, "geom_solmix")

            if p1 > p2:
                mix = 1.0
                condim = c1
                f_mix = f1
                adhesion = a1
            elif p2 > p1:
                mix = 0.0
                condim = c2
                f_mix = f2
                adhesion = a2
            else:
                if has_solmix:
                    sm1 = _scalar(src.geom_solmix, gid_a)
                    sm2 = _scalar(src.geom_solmix, gid_b)
                    if sm1 < _MJ_MINVAL and sm2 < _MJ_MINVAL:
                        mix = 0.5
                    elif sm1 < _MJ_MINVAL:
                        mix = 0.0
                    elif sm2 < _MJ_MINVAL:
                        mix = 1.0
                    else:
                        mix = sm1 / (sm1 + sm2)
                else:
                    mix = 0.5
                condim = max(c1, c2)
                f_mix = np.maximum(f1, f2)
                adhesion = a1 + a2

            if (not has_solmix) and p1 != p2:
                # MuJoCo / mujoco-warp >= 4.1 removed geom_solmix and copies the
                # higher-priority geom's solref verbatim (even if the loser is direct).
                sr_mix = sr1 if p1 > p2 else sr2
            elif sr1[0] > 0.0 and sr2[0] > 0.0:
                sr_mix = mix * sr1 + (1.0 - mix) * sr2
            else:
                sr_mix = np.minimum(sr1, sr2)

            si_mix = mix * si1 + (1.0 - mix) * si2
            friction = normalize_friction_5(f_mix)
            solref = (float(sr_mix[0]), float(sr_mix[1]))
            solimp = tuple(float(si_mix[k]) for k in range(5))  # type: ignore[assignment]
            solreffriction = _DEFAULT_SOLREFFRICTION

    # Apply explicit ContactPairSpec overrides
    margin_m = spec.resolve_margin_m(default_m=margin_m)
    gap_m = spec.resolve_gap_m(default_m=gap_m)
    if spec.condim is not None:
        condim = int(spec.condim)
    if spec.friction is not None:
        friction = normalize_friction_5(spec.friction)
    if spec.solref is not None:
        solref = (float(spec.solref[0]), float(spec.solref[1]))
    if spec.solreffriction is not None:
        solreffriction = (float(spec.solreffriction[0]), float(spec.solreffriction[1]))
    if spec.solimp is not None:
        solimp = tuple(float(spec.solimp[k]) for k in range(5))  # type: ignore[assignment]
    if spec.adhesion is not None:
        adhesion = float(spec.adhesion)

    return margin_m, gap_m, condim, friction, solref, solreffriction, solimp, adhesion
