"""Read and summarize MuJoCo Warp contact buffers on the host."""
from __future__ import annotations

from typing import Any

import numpy as np

from .bridge import RunoutMjWarpBridge
from .compat import _to_numpy
from .specs import ContactFilterStats, PairContactSummary, _PreparedPair


def _summarize_contact_subset(
    nworld: int,
    worldids: np.ndarray,
    dists: np.ndarray,
    normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cpw = np.zeros(nworld, dtype=np.int32)
    max_pen = np.zeros(nworld, dtype=np.float64)
    min_dist = np.full(nworld, np.inf, dtype=np.float64)
    normal_sum = np.zeros((nworld, 3), dtype=np.float64)

    for i in range(worldids.shape[0]):
        w = int(worldids[i])
        if w < 0 or w >= nworld:
            continue
        di = float(dists[i])
        cpw[w] += 1
        if di < min_dist[w]:
            min_dist[w] = di
        pen = -di
        if pen > max_pen[w]:
            max_pen[w] = pen
        normal_sum[w] += normals[i]

    mean_n = np.zeros((nworld, 3), dtype=np.float64)
    for w in range(nworld):
        if cpw[w] > 0:
            nrm = float(np.linalg.norm(normal_sum[w]))
            if nrm > 1.0e-12:
                mean_n[w] = normal_sum[w] / nrm
    return cpw, max_pen, min_dist, mean_n


def inspect_contacts(
    d: Any,
    bridge: RunoutMjWarpBridge | None = None,
    *,
    managed_only: bool = False,
) -> ContactFilterStats:
    """Inspect active contacts in ``mujoco_warp.Data`` and return structured per-world/pair stats."""
    nworld = int(d.nworld)
    naconmax = int(d.naconmax)
    nacon_raw = int(_to_numpy(d.nacon).reshape(-1)[0])
    nacon_overflow = nacon_raw > naconmax
    n_valid = min(max(0, nacon_raw), naconmax)

    if n_valid > 0:
        c = d.contact
        dists = _to_numpy(c.dist[:n_valid]).astype(np.float64, copy=False).reshape(-1)
        frames = _to_numpy(c.frame[:n_valid]).astype(np.float64, copy=False).reshape(n_valid, 3, 3)
        normals = frames[:, 0, :]
        geoms = _to_numpy(c.geom[:n_valid]).astype(np.int32, copy=False).reshape(n_valid, 2)
        worldids = _to_numpy(c.worldid[:n_valid]).astype(np.int32, copy=False).reshape(-1)
    else:
        dists = np.empty(0, dtype=np.float64)
        normals = np.empty((0, 3), dtype=np.float64)
        geoms = np.empty((0, 2), dtype=np.int32)
        worldids = np.empty(0, dtype=np.int32)

    managed_lookup: dict[tuple[int, int], _PreparedPair] = {}
    cand_overflow_total = 0
    winding_fallback_total = 0
    pair_overflows: dict[tuple[int, int], int] = {}
    pair_windings: dict[tuple[int, int], int] = {}

    if bridge is not None:
        for p in bridge._pairs:
            uk = (min(p.geom_a, p.geom_b), max(p.geom_a, p.geom_b))
            managed_lookup[uk] = p
            ov = int(_to_numpy(p.cand_overflow).reshape(-1)[0])
            wf = int(_to_numpy(p.winding_fallback).reshape(-1)[0])
            pair_overflows[uk] = ov
            pair_windings[uk] = wf
            cand_overflow_total += ov
            winding_fallback_total += wf

    is_managed = np.zeros(n_valid, dtype=bool)
    pair_indices: dict[tuple[str | int, str | int], list[int]] = {}
    pair_meta: dict[tuple[str | int, str | int], tuple[int, int, int, int]] = {}

    if bridge is not None:
        for p in bridge._pairs:
            uk = (min(p.geom_a, p.geom_b), max(p.geom_a, p.geom_b))
            pair_indices[p.pair_key] = []
            pair_meta[p.pair_key] = (
                p.geom_a,
                p.geom_b,
                pair_overflows[uk],
                pair_windings[uk],
            )

    for i in range(n_valid):
        g0, g1 = int(geoms[i, 0]), int(geoms[i, 1])
        uk = (min(g0, g1), max(g0, g1))
        if uk in managed_lookup:
            is_managed[i] = True
            p = managed_lookup[uk]
            pair_indices[p.pair_key].append(i)
        elif not managed_only:
            key: tuple[str | int, str | int] = (g0, g1)
            if key not in pair_indices:
                pair_indices[key] = []
                pair_meta[key] = (g0, g1, 0, 0)
            pair_indices[key].append(i)

    managed_contacts = int(np.count_nonzero(is_managed))
    unmanaged_contacts = int(n_valid - managed_contacts)

    if managed_only:
        sel = np.nonzero(is_managed)[0]
    else:
        sel = np.arange(n_valid, dtype=np.int64)

    cpw, max_pen, min_dist, mean_n = _summarize_contact_subset(
        nworld, worldids[sel], dists[sel], normals[sel]
    )

    per_pair: dict[tuple[str | int, str | int], PairContactSummary] = {}
    for pkey, idxs in pair_indices.items():
        ga, gb, ov, wf = pair_meta[pkey]
        if idxs:
            idx_arr = np.asarray(idxs, dtype=np.int64)
            p_normals = normals[idx_arr].copy()
            # Orient normals consistently from pair's (geom_a -> geom_b)
            rev_mask = (geoms[idx_arr, 0] == gb) & (geoms[idx_arr, 1] == ga)
            if np.any(rev_mask):
                p_normals[rev_mask] = -p_normals[rev_mask]
            p_cpw, p_pen, p_min_d, p_mean_n = _summarize_contact_subset(
                nworld, worldids[idx_arr], dists[idx_arr], p_normals
            )
        else:
            p_cpw = np.zeros(nworld, dtype=np.int32)
            p_pen = np.zeros(nworld, dtype=np.float64)
            p_min_d = np.full(nworld, np.inf, dtype=np.float64)
            p_mean_n = np.zeros((nworld, 3), dtype=np.float64)

        per_pair[pkey] = PairContactSummary(
            pair_key=pkey,
            geom_a=ga,
            geom_b=gb,
            total_contacts=len(idxs),
            contacts_per_world=p_cpw,
            max_penetration_m=p_pen,
            min_dist_m=p_min_d,
            mean_normal=p_mean_n,
            cand_overflow=ov,
            winding_fallback_calls=wf,
        )

    return ContactFilterStats(
        nworld=nworld,
        total_contacts=n_valid,
        managed_contacts=managed_contacts,
        unmanaged_contacts=unmanaged_contacts,
        nacon_overflow=nacon_overflow,
        contacts_per_world=cpw,
        max_penetration_m=max_pen,
        min_dist_m=min_dist,
        mean_normal=mean_n,
        per_pair=per_pair,
        cand_overflow_total=cand_overflow_total,
        winding_fallback_total=winding_fallback_total,
    )
