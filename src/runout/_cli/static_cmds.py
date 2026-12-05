"""Static assembly, pair, pose, diagnostic, and mesh conversion commands."""
from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from scipy.spatial import cKDTree

from ..cpu_bvh import _CpuBvh
from ..part import GpuBvhPart
from ..types import PairGeometryResult, PrecisionPreset
from . import _compat as cli


# ---------------------------------------------------------------------------
# Exact FP64 world-space witness point finder
# ---------------------------------------------------------------------------


@dataclass
class _WitnessMeshCache:
    verts_w: np.ndarray        # (V, 3) float64
    tri_pts: np.ndarray        # (T, 3, 3) float64
    tri_lo: np.ndarray         # (T, 3) float64
    tri_hi: np.ndarray         # (T, 3) float64
    tri_cent: np.ndarray       # (T, 3) float64
    bvh: _CpuBvh
    kd_tree: cKDTree
    pen_pts: np.ndarray        # (V+T, 3) float64
    aabb_min: np.ndarray       # (3,) float64
    aabb_max: np.ndarray       # (3,) float64
    watertight: bool


def _build_witness_cache(
    part: GpuBvhPart,
    transform_4x4: np.ndarray | None = None,
) -> _WitnessMeshCache:
    is_ident = transform_4x4 is None or np.array_equal(transform_4x4, np.eye(4, dtype=np.float64))
    if is_ident:
        verts_w = np.ascontiguousarray(part.verts_mm, dtype=np.float64)
        tri_pts_raw, bvh = part._get_cpu_orig_bvh()
        tri_pts = np.ascontiguousarray(tri_pts_raw, dtype=np.float64)
        pen_pts = part._pen_pts_mm
        aabb_min = part.aabb_min_mm
        aabb_max = part.aabb_max_mm
    else:
        assert transform_4x4 is not None
        verts_w = cli._apply_transform_points(transform_4x4, part.verts_mm)
        tri_pts = np.ascontiguousarray(verts_w[part.tris], dtype=np.float64)
        bvh = cli._build_cpu_bvh(tri_pts)
        is_pure_trans = np.array_equal(transform_4x4[:3, :3], np.eye(3, dtype=np.float64))
        if is_pure_trans:
            shift = transform_4x4[:3, 3]
            pen_pts = np.ascontiguousarray(part._pen_pts_mm + shift[None, :], dtype=np.float64)
        else:
            pen_pts = cli._apply_transform_points(transform_4x4, part._pen_pts_mm)
        aabb_min = verts_w.min(axis=0)
        aabb_max = verts_w.max(axis=0)

    tri_lo = tri_pts.min(axis=1)
    tri_hi = tri_pts.max(axis=1)
    tri_cent = tri_pts.mean(axis=1)
    kd_tree = cKDTree(tri_cent)
    return cli._WitnessMeshCache(
        verts_w=verts_w,
        tri_pts=tri_pts,
        tri_lo=tri_lo,
        tri_hi=tri_hi,
        tri_cent=tri_cent,
        bvh=bvh,
        kd_tree=kd_tree,
        pen_pts=pen_pts,
        aabb_min=aabb_min,
        aabb_max=aabb_max,
        watertight=bool(part.watertight),
    )


def _seg_seg_closest_points_batch_fp64(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact scale-invariant FP64 closest points between segment pairs `(p1,q1)` and `(p2,q2)`."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    ag = a > 1.0e-30
    eg = e > 1.0e-30
    den = a * e - b * b
    non_par = ag & eg & (den > 1.0e-18 * a * e)
    ia = 1.0 / np.where(ag, a, 1.0)
    ie = 1.0 / np.where(eg, e, 1.0)
    s = np.where(
        non_par,
        np.clip((b * f - c * e) / np.where(non_par, den, 1.0), 0.0, 1.0),
        0.0,
    )
    t = (b * s + f) * ie
    s = np.where(
        t < 0.0,
        np.clip(-c * ia, 0.0, 1.0),
        np.where(t > 1.0, np.clip((b - c) * ia, 0.0, 1.0), s),
    )
    t = np.where(eg, np.clip(t, 0.0, 1.0), 0.0)
    s = np.where(~ag, 0.0, np.where(~eg, np.clip(-c * ia, 0.0, 1.0), s))
    c1 = p1 + s[:, None] * d1
    c2 = p2 + t[:, None] * d2
    diff = c1 - c2
    d2_sq = np.maximum(0.0, (diff * diff).sum(-1))
    return d2_sq, c1, c2


def _pt_tri_closest_points_batch_fp64(
    p: np.ndarray, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP64 squared distance and closest points on triangles `t [N,3,3]` to points `p [N,3]`."""
    n = p.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    a = t[:, 0]
    ab = t[:, 1] - a
    ac = t[:, 2] - a
    ap = p - a
    ed = np.roll(t, -1, axis=1) - t
    ed_sq = np.maximum((ed * ed).sum(-1), 1.0e-30)
    proj_e = np.clip(((p[:, None, :] - t) * ed).sum(-1) / ed_sq, 0.0, 1.0)
    ec = t + proj_e[:, :, None] * ed
    ec_d2 = ((p[:, None, :] - ec) ** 2).sum(-1)
    ar = np.arange(n)
    best_e = np.argmin(ec_d2, axis=1)
    best_d2 = ec_d2[ar, best_e]
    best_q = ec[ar, best_e].copy()

    d00 = (ab * ab).sum(-1)
    d01 = (ab * ac).sum(-1)
    d11 = (ac * ac).sum(-1)
    d20 = (ap * ab).sum(-1)
    d21 = (ap * ac).sum(-1)
    den = d00 * d11 - d01 * d01
    ok = den > 1.0e-26 * (d00 * d11 + 1.0e-30)
    iv = 1.0 / np.where(ok, den, 1.0)
    u = (d11 * d20 - d01 * d21) * iv
    v = (d00 * d21 - d01 * d20) * iv
    in_f = ok & (u > 0.0) & (v > 0.0) & (u + v < 1.0)
    if np.any(in_f):
        idx = np.flatnonzero(in_f)
        qf = a[idx] + u[idx, None] * ab[idx] + v[idx, None] * ac[idx]
        df2 = ((p[idx] - qf) ** 2).sum(-1)
        imp = df2 < best_d2[idx]
        if np.any(imp):
            m = idx[imp]
            best_d2[m] = df2[imp]
            best_q[m] = qf[imp]
    return np.maximum(0.0, best_d2), best_q


def _tri_tri_closest_points_batch_fp64(
    ta: np.ndarray, tb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 distance and witness points `(dist, pa, pb)` for paired triangles `ta, tb [N,3,3]`."""
    n = ta.shape[0]
    if n == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
        )
    ii = np.repeat([0, 1, 2], 3)
    jj = np.tile([0, 1, 2], 3)
    d2_9, ca_9, cb_9 = cli._seg_seg_closest_points_batch_fp64(
        ta[:, ii].reshape(-1, 3),
        ta[:, (ii + 1) % 3].reshape(-1, 3),
        tb[:, jj].reshape(-1, 3),
        tb[:, (jj + 1) % 3].reshape(-1, 3),
    )
    d2_9 = d2_9.reshape(n, 9)
    ca_9 = ca_9.reshape(n, 9, 3)
    cb_9 = cb_9.reshape(n, 9, 3)
    ar = np.arange(n)
    b9 = np.argmin(d2_9, axis=1)
    best_d2 = d2_9[ar, b9].copy()
    best_pa = ca_9[ar, b9].copy()
    best_pb = cb_9[ar, b9].copy()

    # Vertex-to-opposite-triangle interior projections
    for a_is_src, src, dst in ((True, ta, tb), (False, tb, ta)):
        a0 = dst[:, 0]
        ab = dst[:, 1] - a0
        ac = dst[:, 2] - a0
        d00 = (ab * ab).sum(-1)
        d01 = (ab * ac).sum(-1)
        d11 = (ac * ac).sum(-1)
        den = d00 * d11 - d01 * d01
        ok = den > 1.0e-26 * (d00 * d11 + 1.0e-30)
        iv = 1.0 / np.where(ok, den, 1.0)
        ap = src - a0[:, None, :]
        d20 = (ap * ab[:, None, :]).sum(-1)
        d21 = (ap * ac[:, None, :]).sum(-1)
        u = (d11[:, None] * d20 - d01[:, None] * d21) * iv[:, None]
        v = (d00[:, None] * d21 - d01[:, None] * d20) * iv[:, None]
        in_f = ok[:, None] & (u > 0.0) & (v > 0.0) & (u + v < 1.0)
        if np.any(in_f):
            kr, kc = np.nonzero(in_f)
            qf = a0[kr] + u[kr, kc, None] * ab[kr] + v[kr, kc, None] * ac[kr]
            pv = src[kr, kc]
            dsq = ((pv - qf) ** 2).sum(-1)
            for idx_k in range(kr.size):
                r_i = int(kr[idx_k])
                val = float(dsq[idx_k])
                if val < best_d2[r_i]:
                    best_d2[r_i] = val
                    if a_is_src:
                        best_pa[r_i] = pv[idx_k]
                        best_pb[r_i] = qf[idx_k]
                    else:
                        best_pa[r_i] = qf[idx_k]
                        best_pb[r_i] = pv[idx_k]

    # Exact FP64 edge-triangle intersection for overlapping triangle AABBs
    ov = (best_d2 > 0.0) & np.all(
        (ta.max(axis=1) >= tb.min(axis=1) - 1.0e-12)
        & (tb.max(axis=1) >= ta.min(axis=1) - 1.0e-12),
        axis=1,
    )
    rem = np.flatnonzero(ov)
    if rem.size > 0:
        ra = ta[rem]
        rb = tb[rem]
        tr = np.concatenate([rb, rb, rb, ra, ra, ra], axis=0)
        oid = np.tile(rem, 6)
        p0 = np.concatenate([ra[:, 0], ra[:, 1], ra[:, 2], rb[:, 0], rb[:, 1], rb[:, 2]], axis=0)
        p1 = np.concatenate([ra[:, 1], ra[:, 2], ra[:, 0], rb[:, 1], rb[:, 2], rb[:, 0]], axis=0)
        v0, v1, v2 = tr[:, 0], tr[:, 1], tr[:, 2]
        e0 = v1 - v0
        e2_raw = v2 - v0
        n_raw = cli._cross3_np(e0, e2_raw)
        n_sq = (n_raw * n_raw).sum(-1)
        ok_n = n_sq > 1.0e-30
        inv_n = np.where(ok_n, 1.0 / np.sqrt(np.where(ok_n, n_sq, 1.0)), 0.0)
        n_unit = n_raw * inv_n[:, None]
        h0 = ((p0 - v0) * n_unit).sum(-1)
        h1 = ((p1 - v0) * n_unit).sum(-1)
        tol = 1.0e-11
        dh = h0 - h1
        ok = (
            ok_n
            & ~((h0 > tol) & (h1 > tol))
            & ~((h0 < -tol) & (h1 < -tol))
            & (np.abs(dh) > 1.0e-20)
        )
        if np.any(ok):
            t_param = np.clip(h0[ok] / dh[ok], 0.0, 1.0)
            hit = p0[ok] + t_param[:, None] * (p1[ok] - p0[ok])
            nu = n_unit[ok]
            v0o, v1o, v2o = v0[ok], v1[ok], v2[ok]
            in_plane = np.abs(((hit - v0o) * nu).sum(-1)) <= 1.0e-10
            tol_sq = tol * tol
            e0o = e0[ok]
            d0 = (cli._cross3_np(e0o, hit - v0o) * nu).sum(-1)
            ok0 = (d0 >= 0.0) | (d0 * d0 <= tol_sq * (e0o * e0o).sum(-1))
            e1o = v2o - v1o
            d1 = (cli._cross3_np(e1o, hit - v1o) * nu).sum(-1)
            ok1 = (d1 >= 0.0) | (d1 * d1 <= tol_sq * (e1o * e1o).sum(-1))
            e2o = v0o - v2o
            d2 = (cli._cross3_np(e2o, hit - v2o) * nu).sum(-1)
            ok2 = (d2 >= 0.0) | (d2 * d2 <= tol_sq * (e2o * e2o).sum(-1))
            hit_mask = in_plane & ok0 & ok1 & ok2
            if np.any(hit_mask):
                hit_oids = oid[ok][hit_mask]
                hit_pts = hit[hit_mask]
                for idx_h in range(hit_oids.size):
                    r_i = int(hit_oids[idx_h])
                    best_d2[r_i] = 0.0
                    best_pa[r_i] = hit_pts[idx_h]
                    best_pb[r_i] = hit_pts[idx_h]

    return np.sqrt(np.maximum(0.0, best_d2)), best_pa, best_pb


def _cpu_points_to_mesh_closest_fp64(
    pts: np.ndarray,
    cache: _WitnessMeshCache,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP64 distance and closest surface point on `cache` for each query point in `pts`."""
    n_p = int(pts.shape[0])
    if n_p == 0 or cache.tri_pts.shape[0] == 0:
        return np.full(n_p, np.inf, dtype=np.float64), np.zeros((n_p, 3), dtype=np.float64)

    _, nn = cache.kd_tree.query(pts, k=1)
    best_d2, best_q = cli._pt_tri_closest_points_batch_fp64(pts, cache.tri_pts[nn])
    best_d = np.sqrt(best_d2)

    bvh = cache.bvh
    qi = np.arange(n_p, dtype=np.int32)
    ni = np.zeros(n_p, dtype=np.int32)
    b_lo, b_hi = bvh.bbox_lo, bvh.bbox_hi
    while qi.size > 0:
        gap = cli._aabb_gap_batch_f64(pts[qi], pts[qi], b_lo[ni], b_hi[ni])
        keep = gap <= best_d[qi] + 1.0e-12
        qi = qi[keep]
        ni = ni[keep]
        if qi.size == 0:
            break
        lf = bvh.leaf_count[ni] > 0
        if np.any(lf):
            q_lf = qi[lf]
            n_lf = ni[lf]
            cnt = bvh.leaf_count[n_lf]
            rq = np.repeat(q_lf, cnt)
            offsets = np.arange(rq.size, dtype=np.int32) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            rt = bvh.order[np.repeat(bvh.leaf_start[n_lf], cnt) + offsets]
            d2, q_cand = cli._pt_tri_closest_points_batch_fp64(pts[rq], cache.tri_pts[rt])
            imp = d2 < best_d2[rq]
            if np.any(imp):
                rq_i = rq[imp]
                d2_i = d2[imp]
                q_i = q_cand[imp]
                order = np.argsort(d2_i, kind="mergesort")
                rq_s = rq_i[order]
                d2_s = d2_i[order]
                q_s = q_i[order]
                uniq_q, first = np.unique(rq_s, return_index=True)
                still_imp = d2_s[first] < best_d2[uniq_q]
                if np.any(still_imp):
                    m = uniq_q[still_imp]
                    f = first[still_imp]
                    best_d2[m] = d2_s[f]
                    best_q[m] = q_s[f]
                    best_d[m] = np.sqrt(np.maximum(0.0, best_d2[m]))
        if np.any(~lf):
            qi = np.concatenate([qi[~lf], qi[~lf]])
            ni = np.concatenate([bvh.left[ni[~lf]], bvh.right[ni[~lf]]])
        else:
            break
    return best_d, best_q


def _dual_bvh_closest_points_fp64(
    ca: _WitnessMeshCache,
    cb: _WitnessMeshCache,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact FP64 dual-BVH minimum-distance witness points `(dist, pt_a, pt_b)`."""
    if ca.tri_pts.shape[0] == 0 or cb.tri_pts.shape[0] == 0:
        z = np.zeros(3, dtype=np.float64)
        return float("inf"), z, z

    # Seed tight upper bound via nearest centroid pairs
    n_ta = int(ca.tri_cent.shape[0])
    sa_idx = np.arange(0, n_ta, max(1, n_ta // 256), dtype=np.int32)
    dc, nn = cb.kd_tree.query(ca.tri_cent[sa_idx], k=1)
    top = np.argsort(dc)[: min(32, sa_idx.size)]
    d_seed, pa_seed, pb_seed = cli._tri_tri_closest_points_batch_fp64(
        ca.tri_pts[sa_idx[top]], cb.tri_pts[nn[top]]
    )
    i0 = int(np.argmin(d_seed))
    best_d = float(d_seed[i0])
    best_pa = pa_seed[i0].copy()
    best_pb = pb_seed[i0].copy()
    if best_d == 0.0:
        return 0.0, best_pa, best_pb

    alo, ahi = ca.bvh.bbox_lo, ca.bvh.bbox_hi
    blo, bhi = cb.bvh.bbox_lo, cb.bvh.bbox_hi
    ext_a = (ahi - alo).max(axis=1)
    ext_b = (bhi - blo).max(axis=1)

    na = np.zeros(1, dtype=np.int32)
    nb = np.zeros(1, dtype=np.int32)

    while na.size > 0:
        ngap = cli._aabb_gap_batch_f64(alo[na], ahi[na], blo[nb], bhi[nb])
        keep = ngap <= best_d + 1.0e-12
        na = na[keep]
        nb = nb[keep]
        if na.size == 0:
            break
        la = ca.bvh.leaf_count[na] > 0
        lb = cb.bvh.leaf_count[nb] > 0
        both = la & lb
        if np.any(both):
            lna, lnb = na[both], nb[both]
            ca_n = ca.bvh.leaf_count[lna]
            cb_n = cb.bvh.leaf_count[lnb]
            prod = ca_n * cb_n
            rep = np.repeat(np.arange(lna.size, dtype=np.int32), prod)
            loc = np.arange(rep.size, dtype=np.int32) - np.repeat(np.cumsum(prod) - prod, prod)
            ia = ca.bvh.order[ca.bvh.leaf_start[lna[rep]] + loc // cb_n[rep]]
            ib = cb.bvh.order[cb.bvh.leaf_start[lnb[rep]] + loc % cb_n[rep]]
            tgap = cli._aabb_gap_batch_f64(ca.tri_lo[ia], ca.tri_hi[ia], cb.tri_lo[ib], cb.tri_hi[ib])
            kt = tgap <= best_d + 1.0e-12
            if np.any(kt):
                ia_k, ib_k = ia[kt], ib[kt]
                dt, pa_k, pb_k = cli._tri_tri_closest_points_batch_fp64(
                    ca.tri_pts[ia_k], cb.tri_pts[ib_k]
                )
                j_min = int(np.argmin(dt))
                dmin = float(dt[j_min])
                if dmin < best_d:
                    best_d = dmin
                    best_pa = pa_k[j_min].copy()
                    best_pb = pb_k[j_min].copy()
                    if best_d == 0.0:
                        return 0.0, best_pa, best_pb
        if np.any(~both):
            rna, rnb = na[~both], nb[~both]
            rla, rlb = la[~both], lb[~both]
            sp = (~rla) & (rlb | (ext_a[rna] >= ext_b[rnb]))
            na = np.concatenate([ca.bvh.left[rna[sp]], ca.bvh.right[rna[sp]], rna[~sp], rna[~sp]])
            nb = np.concatenate([rnb[sp], rnb[sp], cb.bvh.left[rnb[~sp]], cb.bvh.right[rnb[~sp]]])
        else:
            break

    return best_d, best_pa, best_pb


def _deepest_penetration_witness_fp64(
    ca: _WitnessMeshCache,
    cb: _WitnessMeshCache,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Find exact deepest interior penetration witness `(depth_mm, point_a_mm, point_b_mm)`."""
    best_depth = 0.0
    best_pa: np.ndarray | None = None
    best_pb: np.ndarray | None = None

    if cli._aabb_gap_f64(ca.aabb_min, ca.aabb_max, cb.aabb_min, cb.aabb_max) > 1.0e-9:
        return 0.0, None, None

    # Points of A inside watertight B
    if cb.watertight and ca.pen_pts.shape[0] > 0:
        in_box = np.all(
            (ca.pen_pts >= cb.aabb_min - 1.0e-9) & (ca.pen_pts <= cb.aabb_max + 1.0e-9),
            axis=1,
        )
        if np.any(in_box):
            cand_a = ca.pen_pts[in_box]
            inside = cli._cpu_point_in_mesh_parity(cand_a, cb.tri_pts, cb.bvh)
            if np.any(inside):
                in_pts = cand_a[inside]
                dists, q_on_b = cli._cpu_points_to_mesh_closest_fp64(in_pts, cb)
                idx = int(np.argmax(dists))
                d_val = float(dists[idx])
                if d_val > best_depth:
                    best_depth = d_val
                    best_pa = in_pts[idx].copy()
                    best_pb = q_on_b[idx].copy()

    # Points of B inside watertight A
    if ca.watertight and cb.pen_pts.shape[0] > 0:
        in_box = np.all(
            (cb.pen_pts >= ca.aabb_min - 1.0e-9) & (cb.pen_pts <= ca.aabb_max + 1.0e-9),
            axis=1,
        )
        if np.any(in_box):
            cand_b = cb.pen_pts[in_box]
            inside = cli._cpu_point_in_mesh_parity(cand_b, ca.tri_pts, ca.bvh)
            if np.any(inside):
                in_pts = cand_b[inside]
                dists, q_on_a = cli._cpu_points_to_mesh_closest_fp64(in_pts, ca)
                idx = int(np.argmax(dists))
                d_val = float(dists[idx])
                if d_val > best_depth:
                    best_depth = d_val
                    best_pa = q_on_a[idx].copy()
                    best_pb = in_pts[idx].copy()

    return best_depth, best_pa, best_pb


def _compute_witness_points_fp64(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    transform_a: np.ndarray | None = None,
    transform_b: np.ndarray | None = None,
    is_penetrating: bool = False,
    max_penetration_mm: float = 0.0,
    cache_map: dict[str, _WitnessMeshCache] | None = None,
) -> tuple[list[float] | None, list[float] | None]:
    """Compute exact world-space FP64 witness points `(point_a_mm, point_b_mm)`."""
    if cache_map is not None and transform_a is None:
        ca = cache_map.get(part_a.name)
        if ca is None:
            ca = cli._build_witness_cache(part_a)
            cache_map[part_a.name] = ca
    else:
        ca = cli._build_witness_cache(part_a, transform_a)

    if cache_map is not None and transform_b is None:
        cb = cache_map.get(part_b.name)
        if cb is None:
            cb = cli._build_witness_cache(part_b)
            cache_map[part_b.name] = cb
    else:
        cb = cli._build_witness_cache(part_b, transform_b)

    if is_penetrating and max_penetration_mm > 0.0:
        depth, pa_pen, pb_pen = cli._deepest_penetration_witness_fp64(ca, cb)
        if depth > 0.0 and pa_pen is not None and pb_pen is not None:
            return cli._json_vec3(pa_pen), cli._json_vec3(pb_pen)

    _, pa_surf, pb_surf = cli._dual_bvh_closest_points_fp64(ca, cb)
    return cli._json_vec3(pa_surf), cli._json_vec3(pb_surf)


# ---------------------------------------------------------------------------
# Clash STL export helper
# ---------------------------------------------------------------------------


def _export_clash_stl_for_pairs(
    export_path: str | Path,
    pair_specs: Sequence[tuple[GpuBvhPart, GpuBvhPart, np.ndarray | None, np.ndarray | None]],
) -> dict[str, Any] | None:
    if not pair_specs:
        return None
    cli._require_manifold3d("--export-clash")

    all_v: list[np.ndarray] = []
    all_t: list[np.ndarray] = []
    skipped: list[dict[str, str]] = []
    v_offset = 0
    total_vol = 0.0
    n_exported = 0

    for part_a, part_b, ta, tb in pair_specs:
        pa_eval = part_a
        pb_eval = part_b
        if ta is not None and not np.array_equal(ta, np.eye(4, dtype=np.float64)):
            pa_eval = cli.GpuBvhPart.from_mesh(
                part_a.name,
                cli._apply_transform_points(ta, part_a.verts_mm),
                part_a.tris,
                device="numpy",
            )
        if tb is not None and not np.array_equal(tb, np.eye(4, dtype=np.float64)):
            pb_eval = cli.GpuBvhPart.from_mesh(
                part_b.name,
                cli._apply_transform_points(tb, part_b.verts_mm),
                part_b.tris,
                device="numpy",
            )
        try:
            v_cl, t_cl, vol_cl = cli.overlap_mesh_fp64(pa_eval, pb_eval)
        except ValueError as exc:
            skipped.append(
                {
                    "part_a": part_a.name,
                    "part_b": part_b.name,
                    "reason": str(exc),
                }
            )
            continue
        if t_cl.shape[0] > 0:
            all_v.append(v_cl)
            all_t.append(t_cl + np.int32(v_offset))
            v_offset += int(v_cl.shape[0])
            total_vol += vol_cl
            n_exported += 1

    if not all_t:
        if skipped:
            return {
                "path": None,
                "n_pairs": 0,
                "n_triangles": 0,
                "volume_mm3": 0.0,
                "skipped": skipped,
            }
        return None

    merged_v = np.ascontiguousarray(np.vstack(all_v), dtype=np.float64)
    merged_t = np.ascontiguousarray(np.vstack(all_t), dtype=np.int32)
    out_path = cli.write_binary_stl(
        export_path,
        merged_v,
        merged_t,
        header=f"runout clashes ({n_exported} pairs)",
    )
    return {
        "path": str(out_path),
        "n_pairs": n_exported,
        "n_triangles": int(merged_t.shape[0]),
        "volume_mm3": cli._json_float(total_vol),
        "skipped": skipped,
    }


# ---------------------------------------------------------------------------
# Reusable static and pose checks (also used by verify)
# ---------------------------------------------------------------------------


def _run_static_check(
    parts_map: dict[str, GpuBvhPart],
    *,
    min_clearance: float = 0.0,
    max_dist: float | None = None,
    only_failures: bool = False,
    top: int | None = None,
    all_witnesses: bool = False,
    export_clash: str | Path | None = None,
    no_volume: bool = False,
    skip_pairs: Sequence[tuple[str, str]] = (),
    preset: PrecisionPreset,
    dev_arg: str | None,
) -> tuple[bool, dict[str, Any], str]:
    min_clr_req = cli._validate_finite_float(min_clearance, "--min-clearance", min_val=0.0)
    max_dist_req: float | None = None
    if max_dist is not None:
        max_dist_req = cli._validate_finite_float(max_dist, "--max-dist", min_val=0.0)
        if min_clr_req > max_dist_req + 1.0e-12:
            raise ValueError(
                f"--max-dist ({max_dist_req:g}) must be >= --min-clearance ({min_clr_req:g})"
            )
    if top is not None and int(top) < 1:
        raise ValueError(f"--top must be >= 1, got {top!r}")
    if export_clash is not None:
        cli._require_manifold3d("--export-clash")

    has_m3d = cli._has_manifold3d()
    use_volume = (not no_volume) and has_m3d

    t0 = time.perf_counter()
    res = cli.check_assembly_geometry_gpu(
        parts_map,
        min_clearance_mm=min_clr_req,
        max_dist_mm=max_dist_req,
        skip_pairs=skip_pairs,
        precision=preset,
        compute_overlap_volume=use_volume,
        device=dev_arg,
    )

    # Refine deferred far pairs capped at 0.25 mm when multiple pairs have
    # overlapping AABBs so min_clearance_mm and per-pair distances are exact.
    pairs_list = list(res.pairs)
    bvh_cap = max(min_clr_req, 0.05, 0.25)
    if max_dist_req is None or max_dist_req > bvh_cap + 1.0e-7:
        capped_idx = [
            idx
            for idx, p in enumerate(pairs_list)
            if p.passed
            and p.decided_by in ("gpu_bvh", "cpu_bvh")
            and p.max_penetration_mm == 0.0
            and abs(p.min_distance_mm - bvh_cap) <= 1.0e-7
        ]
        if capped_idx:
            refine_objs = [
                (parts_map[pairs_list[idx].part_a], parts_map[pairs_list[idx].part_b])
                for idx in capped_idx
            ]
            refined = cli.pair_distance_batch_gpu(
                refine_objs,
                check_penetration=False,
                max_dist_mm=max_dist_req,
                exact=True,
            )
            for idx, dr in zip(capped_idx, refined):
                prev = pairs_list[idx]
                d_val = float(dr.min_distance_mm)
                p_ok = min_clr_req <= 0.0 or d_val >= min_clr_req - 1.0e-6
                pairs_list[idx] = cli.PairGeometryResult(
                    part_a=prev.part_a,
                    part_b=prev.part_b,
                    passed=p_ok,
                    min_distance_mm=d_val,
                    max_penetration_mm=prev.max_penetration_mm,
                    signed_clearance_mm=d_val,
                    overlap_mm3=prev.overlap_mm3,
                    decided_by=prev.decided_by,
                )

    # Enforce fail-closed safety contract: never let a non-watertight or NaN/None boolean
    # result override a BVH-detected penetration into PASS / signed_clearance_mm = 0.0.
    normalized_pairs: list[tuple[PairGeometryResult, float | None]] = []
    for p in pairs_list:
        pa_obj = parts_map[p.part_a]
        pb_obj = parts_map[p.part_b]
        both_wt = bool(pa_obj.watertight) and bool(pb_obj.watertight)
        raw_ov = p.overlap_mm3
        ov_finite = (raw_ov is not None) and math.isfinite(float(raw_ov))
        is_chord_tangent = "(chord_tangent)" in p.decided_by
        is_pen_bvh = (
            (p.max_penetration_mm > 0.0)
            or (p.signed_clearance_mm < 0.0)
            or ("+manifold3d" in p.decided_by)
            or ("penetrating" in p.decided_by)
            or ("non_watertight" in p.decided_by)
        )
        if is_pen_bvh and not is_chord_tangent:
            if (not both_wt) or (not ov_finite):
                s_clr = (
                    -float(p.max_penetration_mm)
                    if p.max_penetration_mm > 0.0
                    else min(float(p.signed_clearance_mm), 0.0)
                )
                decided = (
                    p.decided_by.replace("+manifold3d", "(bvh_penetrating)")
                    if "+manifold3d" in p.decided_by
                    else p.decided_by
                )
                p_fixed = cli.PairGeometryResult(
                    part_a=p.part_a,
                    part_b=p.part_b,
                    passed=False,
                    min_distance_mm=p.min_distance_mm,
                    max_penetration_mm=p.max_penetration_mm,
                    signed_clearance_mm=s_clr,
                    overlap_mm3=0.0,
                    decided_by=decided,
                )
                normalized_pairs.append((p_fixed, None))
            else:
                normalized_pairs.append((p, float(raw_ov)))
        else:
            normalized_pairs.append((p, float(raw_ov) if ov_finite else None))

    passed_all = (
        all(p.passed for p, _ in normalized_pairs)
        and all(k.passed for k in res.keepout_clearances)
        and all(c.passed for c in res.coaxial_results)
        and (len(res.single_component_violations) == 0)
    )

    clash_export_info: dict[str, Any] | None = None
    if export_clash is not None:
        colliding_specs = [
            (parts_map[p.part_a], parts_map[p.part_b], None, None)
            for p, ov_out in normalized_pairs
            if (not p.passed)
            and (
                (ov_out is not None and ov_out > 0.0)
                or (p.max_penetration_mm > 0.0)
                or (p.signed_clearance_mm <= 0.0)
            )
        ]
        clash_export_info = cli._export_clash_stl_for_pairs(export_clash, colliding_specs)

    n_pairs_failed = sum(1 for p, _ in normalized_pairs if not p.passed)

    # Sort failures & tightest clearances first for deterministic reporting and --top N
    ordered_indices = sorted(
        range(len(normalized_pairs)),
        key=lambda i: (
            bool(normalized_pairs[i][0].passed),
            float(normalized_pairs[i][0].signed_clearance_mm),
            normalized_pairs[i][0].part_a,
            normalized_pairs[i][0].part_b,
        ),
    )
    selected_indices = (
        [i for i in ordered_indices if not normalized_pairs[i][0].passed]
        if only_failures
        else ordered_indices
    )
    if top is not None:
        selected_indices = selected_indices[: int(top)]

    effective_clearances = [float(p.signed_clearance_mm) for p, _ in normalized_pairs]
    witness_cache: dict[str, _WitnessMeshCache] = {}
    pairs_payload: list[dict[str, Any]] = []
    _DEFAULT_WITNESS_TOP_K = 10
    for rank_idx, orig_idx in enumerate(selected_indices):
        p, ov_out = normalized_pairs[orig_idx]
        is_far_culled = (
            p.decided_by == "aabb_bound"
            and max_dist_req is not None
            and p.min_distance_mm > max_dist_req + 1.0e-9
        )
        need_witness = bool(all_witnesses) or (not p.passed) or (
            rank_idx < _DEFAULT_WITNESS_TOP_K and not is_far_culled
        )
        is_pen = (
            (p.max_penetration_mm > 0.0)
            or (p.signed_clearance_mm < 0.0)
            or (ov_out is not None and ov_out > 0.0)
        )
        if not need_witness:
            pt_a, pt_b = None, None
        else:
            pt_a, pt_b = cli._compute_witness_points_fp64(
                parts_map[p.part_a],
                parts_map[p.part_b],
                is_penetrating=is_pen,
                max_penetration_mm=p.max_penetration_mm,
                cache_map=witness_cache,
            )

        min_dist_rep = float(p.min_distance_mm)
        signed_clr_rep = float(p.signed_clearance_mm)
        # Keep min_distance_mm / signed_clearance_mm strictly consistent with
        # exact FP64 witness points whenever witnesses were computed for aabb_bound pairs.
        if p.decided_by == "aabb_bound" and (not is_pen) and pt_a is not None and pt_b is not None:
            d_exact = math.sqrt(
                (pt_a[0] - pt_b[0]) ** 2
                + (pt_a[1] - pt_b[1]) ** 2
                + (pt_a[2] - pt_b[2]) ** 2
            )
            min_dist_rep = d_exact
            signed_clr_rep = d_exact
            effective_clearances[orig_idx] = d_exact

        pairs_payload.append(
            {
                "part_a": p.part_a,
                "part_b": p.part_b,
                "passed": bool(p.passed),
                "min_distance_mm": cli._json_float(min_dist_rep),
                "max_penetration_mm": cli._json_float(p.max_penetration_mm),
                "signed_clearance_mm": cli._json_float(signed_clr_rep),
                "overlap_mm3": cli._json_float(ov_out),
                "decided_by": p.decided_by,
                "point_a_mm": pt_a,
                "point_b_mm": pt_b,
            }
        )

    min_clr_all = min(effective_clearances, default=float("inf"))
    finite_ovs = [ov for _, ov in normalized_pairs if ov is not None and math.isfinite(ov)]
    has_unknown_pen_ov = any((not p.passed) and (ov is None) for p, ov in normalized_pairs)
    max_ov_num = max(finite_ovs, default=0.0)
    max_ov_out: float | None = max_ov_num if (max_ov_num > 0.0 or not has_unknown_pen_ov) else None

    wall_ms = (time.perf_counter() - t0) * 1.0e3
    problems = [
        f"Pair ({p.part_a}, {p.part_b}): clearance={p.signed_clearance_mm:.4f} mm, "
        f"overlap={cli._fmt_float(ov_out)} mm^3 ({p.decided_by})"
        for p, ov_out in normalized_pairs
        if not p.passed
    ]
    for sc in res.single_component_violations:
        problems.append(f"Part {sc}: disconnected components ({res.part_components.get(sc)})")

    payload: dict[str, Any] = {
        "command": "check",
        "passed": bool(passed_all),
        "device": res.device,
        "precision": preset.name,
        "min_clearance_required_mm": float(min_clr_req),
        "max_dist_mm": cli._json_float(max_dist_req),
        "manifold3d_available": has_m3d,
        "n_parts": len(parts_map),
        "parts": list(parts_map.keys()),
        "n_pairs_total": res.n_pairs_total,
        "n_pairs_failed": n_pairs_failed,
        "n_pairs_shown": len(pairs_payload),
        "n_pairs_bvh": res.n_pairs_bvh,
        "n_pairs_boolean": res.n_pairs_boolean,
        "min_clearance_mm": cli._json_float(min_clr_all),
        "max_overlap_mm3": cli._json_float(max_ov_out),
        "wall_ms": cli._json_float(wall_ms),
        "single_component_violations": list(res.single_component_violations),
        "pairs": pairs_payload,
        "problems": problems,
        "clash_export": clash_export_info,
    }
    summary = (
        f"min_clr={cli._fmt_float(min_clr_all)} mm, "
        f"overlap={cli._fmt_float(max_ov_out)} mm^3, "
        f"fails={n_pairs_failed}/{res.n_pairs_total}"
    )
    return passed_all, payload, summary


def _run_poses_check(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    transforms_a: np.ndarray,
    transforms_b: np.ndarray | None = None,
    mode: str,
    min_clearance: float = 0.0,
    max_dist: float | None = None,
    preset: PrecisionPreset,
) -> tuple[bool, dict[str, Any], str]:
    min_clr = cli._validate_finite_float(min_clearance, "--min-clearance", min_val=0.0)
    max_dist_req: float | None = None
    if max_dist is not None:
        max_dist_req = cli._validate_finite_float(max_dist, "--max-dist", min_val=0.0)
        if min_clr > max_dist_req + 1.0e-12:
            raise ValueError(
                f"--max-dist ({max_dist_req:g}) must be >= --min-clearance ({min_clr:g})"
            )

    ta_arr = cli._validate_rigid_batch(transforms_a, "transforms")
    tb_arr: np.ndarray | None = None
    if transforms_b is not None:
        tb_arr = cli._validate_rigid_batch(transforms_b, "transforms_b")
        if tb_arr.shape[0] != ta_arr.shape[0]:
            raise ValueError(
                f"transforms_b count ({tb_arr.shape[0]}) must match transforms count ({ta_arr.shape[0]})"
            )

    t0 = time.perf_counter()
    results = cli.pair_distance_poses_gpu(
        part_a,
        part_b,
        ta_arr,
        transforms_b=tb_arr,
        max_dist_mm=max_dist_req,
        exact=True,
        check_penetration=True,
        compute_overlap_volume=False,
    )
    elapsed_s = time.perf_counter() - t0
    elapsed_ms = elapsed_s * 1.0e3

    n_poses = len(results)
    failed_indices: list[int] = []
    worst_idx = 0
    worst_key = (True, float("inf"), 0.0)
    max_pen = 0.0

    for idx, r in enumerate(results):
        pose_ok = (not r.is_penetrating) and (
            min_clr <= 0.0 or r.signed_clearance_mm >= min_clr - 1.0e-6
        )
        if not pose_ok:
            failed_indices.append(idx)
        if r.max_penetration_mm > max_pen:
            max_pen = float(r.max_penetration_mm)
        key = (not r.is_penetrating, float(r.signed_clearance_mm), -float(r.max_penetration_mm))
        if idx == 0 or key < worst_key:
            worst_key = key
            worst_idx = idx

    worst_res = results[worst_idx]
    worst_ta = ta_arr[worst_idx]
    worst_tb = tb_arr[worst_idx] if tb_arr is not None else None
    worst_pt_a, worst_pt_b = cli._compute_witness_points_fp64(
        part_a,
        part_b,
        transform_a=worst_ta,
        transform_b=worst_tb,
        is_penetrating=worst_res.is_penetrating,
        max_penetration_mm=worst_res.max_penetration_mm,
    )

    n_failed = len(failed_indices)
    n_passed = n_poses - n_failed
    passed = n_failed == 0
    poses_per_sec = n_poses / max(elapsed_s, 1.0e-9)

    payload: dict[str, Any] = {
        "command": "poses",
        "part_a": part_a.name,
        "part_b": part_b.name,
        "passed": passed,
        "device": part_a.device,
        "precision": preset.name,
        "mode": mode,
        "min_clearance_required_mm": float(min_clr),
        "max_dist_mm": cli._json_float(max_dist_req),
        "n_poses": n_poses,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "min_clearance_mm": cli._json_float(worst_res.signed_clearance_mm),
        "worst_clearance_mm": cli._json_float(worst_res.signed_clearance_mm),
        "worst_distance_is_lower_bound": bool(
            math.isinf(worst_res.upper_bound_mm)
            or (worst_res.upper_bound_mm - worst_res.lower_bound_mm > 1.0e-6)
        ),
        "max_penetration_mm": cli._json_float(max_pen),
        "worst_pose_index": worst_idx,
        "worst_point_a_mm": worst_pt_a,
        "worst_point_b_mm": worst_pt_b,
        "poses_per_sec": cli._json_float(poses_per_sec),
        "elapsed_ms": cli._json_float(elapsed_ms),
        "failed_pose_indices": failed_indices[:200],
    }
    summary = (
        f"{n_poses} poses, min_clr={cli._fmt_float(worst_res.signed_clearance_mm)} mm "
        f"({n_failed} fails)"
    )
    return passed, payload, summary


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_doctor(args: argparse.Namespace, out: TextIO) -> int:
    dev_arg = cli._normalize_device_arg(args.device)
    active_dev = cli.resolve_device(dev_arg)
    has_warp = cli.warp_available()
    has_manifold = cli._has_manifold3d()
    step_be = cli._step_backend_available()
    has_nanocct = cli._module_available("nanocct")
    has_ocp = cli._module_available("OCP")
    has_mjw = cli._module_available("mujoco_warp")
    warp_ver: str | None = None
    cuda_avail = False
    if has_warp:
        try:
            import warp as wp

            warp_ver = str(getattr(wp, "__version__", "")) or None
            cuda_avail = bool(wp.is_cuda_available())
        except Exception:
            pass

    fp64_res = cli.fp64_precision_self_test(device=dev_arg)
    passed = bool(fp64_res["passed"])

    payload: dict[str, Any] = {
        "command": "doctor",
        "version": cli.__version__,
        "requested_device": args.device,
        "device": active_dev,
        "warp_available": has_warp,
        "warp_version": warp_ver,
        "cuda_available": cuda_avail,
        "manifold3d_available": has_manifold,
        "step_backend": step_be,
        "nanocct_available": has_nanocct,
        "mujoco_warp_available": has_mjw,
        "optional_deps": {
            "manifold3d": has_manifold,
            "nanocct": has_nanocct,
            "ocp": has_ocp,
            "mujoco_warp": has_mjw,
        },
        "fp64_self_test": {
            "device": fp64_res["device"],
            "exact": cli._json_float(fp64_res["exact"]),
            "measured": cli._json_float(fp64_res["measured"]),
            "abs_err": cli._json_float(fp64_res["abs_err"]),
            "rel_err": cli._json_float(fp64_res["rel_err"]),
            "passed": passed,
        },
        "passed": passed,
    }
    if args.json:
        cli._emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        cli._emit_line(f"runout {cli.__version__}", out)
        cli._emit_line(
            f"Device:         {active_dev} "
            f"(warp={warp_ver or 'unavailable'}, cuda={cuda_avail})",
            out,
        )
        cli._emit_line(
            f"Optional deps:  manifold3d={'available' if has_manifold else 'missing'}, "
            f"step={step_be or 'missing'}, "
            f"mujoco_warp={'available' if has_mjw else 'missing'}",
            out,
        )
        cli._emit_line(
            f"FP64 self-test: {status} "
            f"(abs_err={fp64_res['abs_err']:.2e}, rel_err={fp64_res['rel_err']:.2e})",
            out,
        )
    return 0 if passed else 1


def _cmd_info(args: argparse.Namespace, out: TextIO) -> int:
    t0 = time.perf_counter()
    dev_arg = cli._normalize_device_arg(args.device)
    preset = cli._resolve_cli_precision(args.precision)
    parts_map = cli._load_parts_from_paths(args.paths, preset=preset, device=dev_arg)
    active_dev = next(iter(parts_map.values())).device if parts_map else cli.resolve_device(dev_arg)

    parts_rows: list[dict[str, Any]] = []
    tot_v = 0
    tot_t = 0
    tot_vol = 0.0
    all_wt = True
    mins: list[np.ndarray] = []
    maxs: list[np.ndarray] = []

    for pname, part in parts_map.items():
        nv = int(part.verts_mm.shape[0])
        nt = int(part.tris.shape[0])
        wt = bool(part.watertight)
        nc = int(part.n_components)
        vol = float(part.volume_mm3)
        tot_v += nv
        tot_t += nt
        tot_vol += vol
        all_wt = all_wt and wt
        mins.append(part.aabb_min_mm)
        maxs.append(part.aabb_max_mm)
        ext = part.aabb_max_mm - part.aabb_min_mm
        parts_rows.append(
            {
                "name": pname,
                "source_path": part.metadata.get("source_path"),
                "source_format": part.metadata.get("source_format"),
                "n_vertices": nv,
                "n_triangles": nt,
                "watertight": wt,
                "n_components": nc,
                "volume_mm3": cli._json_float(vol),
                "signed_volume_mm3": cli._json_float(part.signed_volume_mm3),
                "surface_area_mm2": cli._json_float(part.surface_area_mm2),
                "aabb_min_mm": cli._json_vec3(part.aabb_min_mm),
                "aabb_max_mm": cli._json_vec3(part.aabb_max_mm),
                "extents_mm": cli._json_vec3(ext),
                "diag_mm": cli._json_float(part.diag_mm),
            }
        )

    asm_min = np.min(np.vstack(mins), axis=0) if mins else None
    asm_max = np.max(np.vstack(maxs), axis=0) if maxs else None
    wall_ms = (time.perf_counter() - t0) * 1.0e3

    payload: dict[str, Any] = {
        "command": "info",
        "device": active_dev,
        "precision": preset.name,
        "n_parts": len(parts_rows),
        "total_vertices": tot_v,
        "total_triangles": tot_t,
        "all_watertight": all_wt,
        "total_volume_mm3": cli._json_float(tot_vol),
        "assembly_aabb_min_mm": cli._json_vec3(asm_min),
        "assembly_aabb_max_mm": cli._json_vec3(asm_max),
        "parts": parts_rows,
        "wall_ms": cli._json_float(wall_ms),
    }

    if args.json:
        cli._emit_json(payload, out)
    elif not args.quiet:
        cli._emit_line(
            f"Parts: {len(parts_rows)} | Tris: {tot_t:,} | Verts: {tot_v:,} | "
            f"Watertight: {'yes' if all_wt else 'no'} | Device: {active_dev} | "
            f"Time: {wall_ms:.2f} ms",
            out,
        )
        if parts_rows:
            w_n = max(4, *(len(r["name"]) for r in parts_rows))
            cli._emit_line("", out)
            cli._emit_line(
                f"{'Part':<{w_n}}  {'Tris':>9}  {'Verts':>9}  {'WT':<3}  "
                f"{'Cmp':>3}  {'Volume (mm^3)':>14}  Extents (mm)",
                out,
            )
            cli._emit_line(
                f"{'-' * w_n}  {'-' * 9}  {'-' * 9}  {'-' * 3}  "
                f"{'-' * 3}  {'-' * 14}  {'-' * 28}",
                out,
            )
            for r in parts_rows:
                ext = r["extents_mm"] or [0.0, 0.0, 0.0]
                cli._emit_line(
                    f"{r['name']:<{w_n}}  {r['n_triangles']:>9,}  {r['n_vertices']:>9,}  "
                    f"{('yes' if r['watertight'] else 'no'):<3}  {r['n_components']:>3}  "
                    f"{cli._fmt_float(r['volume_mm3'], 3):>14}  "
                    f"{ext[0]:.3f} x {ext[1]:.3f} x {ext[2]:.3f}",
                    out,
                )
    return 0


def _cmd_check(args: argparse.Namespace, out: TextIO) -> int:
    dev_arg = cli._normalize_device_arg(args.device)
    preset = cli._resolve_cli_precision(args.precision)
    if args.export_clash is not None:
        cli._require_manifold3d("--export-clash")
    parts_map = cli._load_parts_from_paths(args.paths, preset=preset, device=dev_arg)

    passed, payload, _ = cli._run_static_check(
        parts_map,
        min_clearance=args.min_clearance,
        max_dist=args.max_dist,
        only_failures=args.only_failures,
        top=args.top,
        all_witnesses=getattr(args, "all_witnesses", False),
        export_clash=args.export_clash,
        no_volume=args.no_volume,
        preset=preset,
        dev_arg=dev_arg,
    )

    if args.json:
        cli._emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        cli._emit_line(f"Status:     {status}", out)
        cli._emit_line(
            f"Device:     {payload['device']} | Precision: {payload['precision']} | "
            f"Parts: {payload['n_parts']} | Pairs: {payload['n_pairs_total']} "
            f"(BVH: {payload['n_pairs_bvh']}, Boolean: {payload['n_pairs_boolean']})",
            out,
        )
        cli._emit_line(
            f"Min clear:  {cli._fmt_float(payload['min_clearance_mm'])} mm "
            f"(req: {args.min_clearance:.4f} mm) | "
            f"Max overlap: {cli._fmt_float(payload['max_overlap_mm3'])} mm^3 | "
            f"Time: {cli._fmt_float(payload['wall_ms'], 2)} ms",
            out,
        )
        shown = payload["pairs"]
        if shown:
            w_a = max(6, *(len(p["part_a"]) for p in shown))
            w_b = max(6, *(len(p["part_b"]) for p in shown))
            cli._emit_line("", out)
            cli._emit_line(
                f"{'Part A':<{w_a}}  {'Part B':<{w_b}}  {'Status':<6}  "
                f"{'Clearance (mm)':>14}  {'Overlap (mm^3)':>14}  Decided By",
                out,
            )
            cli._emit_line(
                f"{'-' * w_a}  {'-' * w_b}  {'-' * 6}  "
                f"{'-' * 14}  {'-' * 14}  {'-' * 20}",
                out,
            )
            for p in shown:
                pst = "PASS" if p["passed"] else "FAIL"
                cli._emit_line(
                    f"{p['part_a']:<{w_a}}  {p['part_b']:<{w_b}}  {pst:<6}  "
                    f"{cli._fmt_float(p['signed_clearance_mm']):>14}  "
                    f"{cli._fmt_float(p['overlap_mm3']):>14}  {p['decided_by']}",
                    out,
                )
        if payload["single_component_violations"]:
            cli._emit_line(
                f"Single-component violations: {', '.join(payload['single_component_violations'])}",
                out,
            )
        cl = payload["clash_export"]
        if cl is not None:
            if cl.get("path") is not None:
                cli._emit_line(
                    f"Clash STL:  {cl['path']} "
                    f"({cl['n_pairs']} pairs, {cl['n_triangles']} tris, "
                    f"{cli._fmt_float(cl['volume_mm3'])} mm^3)",
                    out,
                )
            else:
                cli._emit_line("Clash STL:  not written (no exportable watertight clashes)", out)
            for sk in cl.get("skipped") or []:
                cli._emit_line(
                    f"Clash skip: {sk['part_a']} vs {sk['part_b']} ({sk['reason']})",
                    out,
                )
    return 0 if passed else 1


def _cmd_pair(args: argparse.Namespace, out: TextIO) -> int:
    min_clr = cli._validate_finite_float(args.min_clearance, "--min-clearance", min_val=0.0)
    max_dist_req: float | None = None
    if args.max_dist is not None:
        max_dist_req = cli._validate_finite_float(args.max_dist, "--max-dist", min_val=0.0)
        if min_clr > max_dist_req + 1.0e-12:
            raise ValueError(
                f"--max-dist ({max_dist_req:g}) must be >= --min-clearance ({min_clr:g})"
            )
    if args.export_clash is not None:
        cli._require_manifold3d("--export-clash")

    off_a = cli._parse_vec3(args.offset_a, "--offset-a") if args.offset_a is not None else None
    off_b = cli._parse_vec3(args.offset_b, "--offset-b") if args.offset_b is not None else None
    t_a_raw = cli._parse_transform_4x4_arg(args.transform_a, "--transform-a")
    t_b_raw = cli._parse_transform_4x4_arg(args.transform_b, "--transform-b")
    t_a = cli._compose_transform_and_offset(t_a_raw, off_a)
    t_b = cli._compose_transform_and_offset(t_b_raw, off_b)

    dev_arg = cli._normalize_device_arg(args.device)
    preset = cli._resolve_cli_precision(args.precision)
    part_a = cli._load_single_part(args.file_a, preset=preset, device=dev_arg)
    part_b = cli._load_single_part(args.file_b, preset=preset, device=dev_arg)

    has_m3d = cli._has_manifold3d()
    both_watertight = bool(part_a.watertight) and bool(part_b.watertight)
    use_vol = (not args.no_volume) and has_m3d and both_watertight

    t0 = time.perf_counter()
    res = cli.pair_distance_gpu(
        part_a,
        part_b,
        transform_a=t_a,
        transform_b=t_b,
        check_penetration=True,
        max_dist_mm=max_dist_req,
        exact=True,
        compute_overlap_volume=use_vol,
    )

    raw_ov = res.overlap_mm3 if use_vol else None
    vol_valid = (
        use_vol
        and both_watertight
        and (raw_ov is not None)
        and math.isfinite(float(raw_ov))
    )
    ov_val: float | None = float(raw_ov) if vol_valid else None

    chord_tangent = cli._is_chord_tangent_exempt(
        part_a,
        part_b,
        max_penetration_mm=res.max_penetration_mm,
        chord_penetration_guard=preset.chord_penetration_guard,
        transform_a=t_a,
        transform_b=t_b,
        overlap_mm3=ov_val,
        overlap_tol_mm3=cli.OVERLAP_TOL_MM3,
        use_boolean_thickness=vol_valid,
    )
    eff_ov = 0.0 if chord_tangent else (0.0 if ov_val is None else ov_val)
    s_clr = float(res.signed_clearance_mm)

    if res.is_penetrating:
        if chord_tangent:
            pen_fail = False
            s_clr = max(0.0, s_clr)
        elif vol_valid:
            pen_fail = eff_ov > cli.OVERLAP_TOL_MM3
            if not pen_fail and s_clr < 0.0:
                s_clr = 0.0
        else:
            pen_fail = True
            if s_clr >= 0.0 and res.max_penetration_mm > 0.0:
                s_clr = -float(res.max_penetration_mm)
    else:
        pen_fail = False

    passed = (not pen_fail) and (min_clr <= 0.0 or s_clr >= min_clr - 1.0e-6)
    dist_is_lb = bool(
        math.isinf(res.upper_bound_mm)
        or (res.upper_bound_mm - res.lower_bound_mm > 1.0e-6)
    )

    pt_a, pt_b = cli._compute_witness_points_fp64(
        part_a,
        part_b,
        transform_a=t_a,
        transform_b=t_b,
        is_penetrating=res.is_penetrating,
        max_penetration_mm=res.max_penetration_mm,
    )

    clash_export_info: dict[str, Any] | None = None
    if (
        args.export_clash is not None
        and (not passed)
        and (res.is_penetrating or (ov_val is not None and ov_val > 0.0))
    ):
        clash_export_info = cli._export_clash_stl_for_pairs(
            args.export_clash,
            [(part_a, part_b, t_a, t_b)],
        )

    wall_ms = (time.perf_counter() - t0) * 1.0e3
    payload: dict[str, Any] = {
        "command": "pair",
        "part_a": part_a.name,
        "part_b": part_b.name,
        "passed": bool(passed),
        "device": part_a.device,
        "precision": preset.name,
        "min_clearance_required_mm": float(min_clr),
        "max_dist_mm": cli._json_float(max_dist_req),
        "min_distance_mm": cli._json_float(res.min_distance_mm),
        "max_penetration_mm": cli._json_float(res.max_penetration_mm),
        "signed_clearance_mm": cli._json_float(s_clr),
        "lower_bound_mm": cli._json_float(res.lower_bound_mm),
        "upper_bound_mm": cli._json_float(res.upper_bound_mm),
        "distance_is_lower_bound": dist_is_lb,
        "is_penetrating": bool(res.is_penetrating),
        "has_strict_crossing": bool(res.has_strict_crossing),
        "is_flush_contact": bool(res.is_flush_contact),
        "overlap_mm3": cli._json_float(ov_val),
        "point_a_mm": pt_a,
        "point_b_mm": pt_b,
        "clash_export": clash_export_info,
        "wall_ms": cli._json_float(wall_ms),
    }

    if args.json:
        cli._emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        cli._emit_line(f"Status:     {status} ({part_a.name} vs {part_b.name}, device={part_a.device})", out)
        cli._emit_line(
            f"Clearance:  {cli._fmt_float(s_clr)} mm (req: {min_clr:.4f} mm) | "
            f"Dist: {cli._fmt_float(res.min_distance_mm)} mm | "
            f"Pen: {cli._fmt_float(res.max_penetration_mm)} mm",
            out,
        )
        if use_vol or ov_val is not None:
            cli._emit_line(f"Overlap:    {cli._fmt_float(ov_val)} mm^3", out)
        cli._emit_line(f"Witness A:  {cli._fmt_vec3(pt_a)} mm", out)
        cli._emit_line(f"Witness B:  {cli._fmt_vec3(pt_b)} mm", out)
        cli._emit_line(f"Time:       {wall_ms:.2f} ms", out)
        if clash_export_info is not None:
            if clash_export_info.get("path") is not None:
                cli._emit_line(
                    f"Clash STL:  {clash_export_info['path']} "
                    f"({clash_export_info['n_triangles']} tris, "
                    f"{cli._fmt_float(clash_export_info['volume_mm3'])} mm^3)",
                    out,
                )
            else:
                cli._emit_line("Clash STL:  not written (non-manifold/open clash pair)", out)
            for sk in clash_export_info.get("skipped") or []:
                cli._emit_line(
                    f"Clash skip: {sk['part_a']} vs {sk['part_b']} ({sk['reason']})",
                    out,
                )
    return 0 if passed else 1


def _cmd_poses(args: argparse.Namespace, out: TextIO) -> int:
    has_file = args.transforms is not None
    has_rot = (args.rotate_axis is not None) or (args.angles is not None)
    has_trans = (args.translate is not None) or (args.steps is not None)

    n_modes = int(has_file) + int(has_rot) + int(has_trans)
    if n_modes == 0:
        raise ValueError(
            "Specify one pose source: --transforms <path>, "
            "--rotate-axis <x|y|z> --angles <start,end,count>, or "
            "--translate <dx,dy,dz> --steps <N>"
        )
    if n_modes > 1:
        raise ValueError(
            "--transforms, --rotate-axis/--angles, and --translate/--steps are mutually exclusive"
        )
    if args.transforms_b is not None and not has_file:
        raise ValueError("--transforms-b can only be used together with --transforms")

    transforms_b: np.ndarray | None = None
    if has_file:
        mode = "transforms"
        transforms_a = cli._load_array_from_file(
            Path(args.transforms),
            ("transforms_a", "transforms", "T_a", "matrices", "arr_0"),
        )
        if args.transforms_b is not None:
            transforms_b = cli._load_array_from_file(
                Path(args.transforms_b),
                ("transforms_b", "T_b", "transforms", "matrices", "arr_0"),
            )
    elif has_rot:
        if args.rotate_axis is None or args.angles is None:
            raise ValueError("Rotation sweep requires both --rotate-axis and --angles")
        mode = "rotate"
        axis_unit = cli._parse_axis_vec3(args.rotate_axis, "--rotate-axis")
        angles_deg = cli._parse_angles_spec(args.angles)
        pivot = cli._parse_vec3(args.pivot, "--pivot") if args.pivot is not None else (0.0, 0.0, 0.0)
        transforms_a = cli._build_rotation_sweep_transforms(axis_unit, angles_deg, pivot)
    else:
        if args.translate is None or args.steps is None:
            raise ValueError("Translation sweep requires both --translate dx,dy,dz and --steps N")
        mode = "translate"
        delta = cli._parse_vec3(args.translate, "--translate")
        transforms_a = cli._build_translation_sweep_transforms(delta, int(args.steps))

    dev_arg = cli._normalize_device_arg(args.device)
    preset = cli._resolve_cli_precision(args.precision)
    part_a = cli._load_single_part(args.file_a, preset=preset, device=dev_arg)
    part_b = cli._load_single_part(args.file_b, preset=preset, device=dev_arg)

    passed, payload, _ = cli._run_poses_check(
        part_a,
        part_b,
        transforms_a=transforms_a,
        transforms_b=transforms_b,
        mode=mode,
        min_clearance=args.min_clearance,
        max_dist=args.max_dist,
        preset=preset,
    )

    if args.json:
        cli._emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        cli._emit_line(
            f"Status:     {status} ({part_a.name} vs {part_b.name}, "
            f"{payload['n_passed']}/{payload['n_poses']} poses passed, device={payload['device']})",
            out,
        )
        cli._emit_line(
            f"Min clear:  {cli._fmt_float(payload['worst_clearance_mm'])} mm "
            f"(req: {args.min_clearance:.4f} mm) at pose #{payload['worst_pose_index']}",
            out,
        )
        cli._emit_line(f"Witness A:  {cli._fmt_vec3(payload['worst_point_a_mm'])} mm", out)
        cli._emit_line(f"Witness B:  {cli._fmt_vec3(payload['worst_point_b_mm'])} mm", out)
        cli._emit_line(
            f"Rate:       {cli._fmt_float(payload['poses_per_sec'], 1)} poses/s | "
            f"Time: {cli._fmt_float(payload['elapsed_ms'], 2)} ms",
            out,
        )
    return 0 if passed else 1


def _cmd_convert(args: argparse.Namespace, out: TextIO) -> int:
    t0 = time.perf_counter()
    in_path = Path(args.input)
    out_path = Path(args.output)
    if out_path.suffix.lower() != ".stl":
        raise ValueError(f"Output path must end with .stl, got {out_path!r}")

    dev_arg = cli._normalize_device_arg(args.device)
    preset = cli._resolve_cli_precision(args.precision)
    part = cli._load_single_part(in_path, preset=preset, device=dev_arg)

    written = cli.write_binary_stl(
        out_path,
        part.verts_mm,
        part.tris,
        header=f"runout convert {part.name} ({preset.name})",
    )
    out_bytes = int(written.stat().st_size)
    wall_ms = (time.perf_counter() - t0) * 1.0e3

    payload: dict[str, Any] = {
        "command": "convert",
        "input": str(in_path),
        "output": str(written),
        "part": part.name,
        "source_format": part.metadata.get("source_format") or in_path.suffix.lstrip(".").lower(),
        "device": part.device,
        "precision": preset.name,
        "n_vertices": int(part.verts_mm.shape[0]),
        "n_triangles": int(part.tris.shape[0]),
        "watertight": bool(part.watertight),
        "volume_mm3": cli._json_float(part.volume_mm3),
        "output_bytes": out_bytes,
        "wall_ms": cli._json_float(wall_ms),
    }

    if args.json:
        cli._emit_json(payload, out)
    elif not args.quiet:
        cli._emit_line(f"Converted:  {in_path} -> {written}", out)
        cli._emit_line(
            f"Mesh:       {payload['n_triangles']:,} tris, {payload['n_vertices']:,} verts | "
            f"Watertight: {'yes' if payload['watertight'] else 'no'} | "
            f"Volume: {cli._fmt_float(payload['volume_mm3'], 3)} mm^3",
            out,
        )
        cli._emit_line(f"Output:     {out_bytes:,} bytes | Time: {wall_ms:.2f} ms", out)
    return 0
