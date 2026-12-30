"""SemanticGeoTransformerC2F: Two-Stage Coarse-to-Fine SE(2) Neural Aligner.

First-party L2-B cloud submap registration architecture (0.25 m -> 1.0/1.5 m):
1. Stage 1 -- Exact SE(2)-Invariant Sub-Meter Local Patch Encoder (ResPointMLP):
   Voxelizes dense 0.25 m semantic road-marking contours into coarse superpoints
   (1.0 m or 1.5 m), keeping up to K_pts=8 local sub-points per superpoint.
   Projects relative offsets onto each patch's canonical PCA frame with symmetric
   (+/-) pooling so descriptors are strictly SE(2)-invariant and immune to
   180-degree eigenvector sign flips while preserving lane-width phase,
   stop-line thickness, and crosswalk stripe orientation.
2. Stage 2 -- Batched BF16 Geometric Transformer Backbone:
   Interleaved scalar pair-bias self-attention (pairwise Euclidean distance d_ij
   plus k-NN triplet angles alpha_ijk for low-VRAM attention scaling) and
   bidirectional cross-attention with exact validity masks.
3. Stage 3 -- Coarse-to-Fine Matching & Differentiable Weighted SE(2) Kabsch:
   - Coarse level: Dual-score + dustbin log-Sinkhorn optimal transport for
     partial FOV overlap handling.
   - Fine level: Context-conditioned sub-point patch descriptors (0.25 m) and
     differentiable weighted SE(2) Kabsch pose estimation.
   - Inference: Orientation-aware local-to-global registration with semantic
     chamfer scoring and multi-stage per-class Kabsch polish.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# Semantic class IDs matching crowdsourced_map.data_types.SemanticLabel
# (kept self-contained so this file runs cleanly on cloud GPUs without repo install)
LBL_GROUND = 0
LBL_LANE_LINE = 1
LBL_STOP_LINE = 2
LBL_ROAD_MARKER = 3
LBL_CROSSWALK = 4

FG_LABELS: Tuple[int, ...] = (LBL_LANE_LINE, LBL_STOP_LINE, LBL_ROAD_MARKER, LBL_CROSSWALK)
NUM_FG_CLASSES = len(FG_LABELS)
_LBL_TO_IDX = {lbl: i for i, lbl in enumerate(FG_LABELS)}


@dataclass
class C2FModelConfig:
    """Architecture and voxelization configuration for SemanticGeoTransformerC2F."""

    voxel_size_m: float = 1.0
    d_model: int = 256
    nhead: int = 8
    num_blocks: int = 6
    d_pair: int = 64
    d_fine: int = 64
    max_src_sp: int = 192
    max_dst_sp: int = 320
    k_subpts: int = 8
    sinkhorn_iters: int = 5
    dropout: float = 0.05

    def to_dict(self) -> Dict[str, float | int]:
        """Serialize configuration to a plain dict matching checkpoint metadata."""
        return {
            "voxel_size_m": float(self.voxel_size_m),
            "d_model": int(self.d_model),
            "nhead": int(self.nhead),
            "num_blocks": int(self.num_blocks),
            "d_pair": int(self.d_pair),
            "d_fine": int(self.d_fine),
            "max_src_sp": int(self.max_src_sp),
            "max_dst_sp": int(self.max_dst_sp),
            "k_subpts": int(self.k_subpts),
            "sinkhorn_iters": int(self.sinkhorn_iters),
            "dropout": float(self.dropout),
        }

    @classmethod
    def coarse_15m_pure_ot(cls) -> "C2FModelConfig":
        """Recommended 5.54M-parameter 1.5 m superpoint configuration."""
        return cls(
            voxel_size_m=1.5,
            d_model=192,
            nhead=6,
            num_blocks=6,
            d_pair=64,
            d_fine=64,
            max_src_sp=192,
            max_dst_sp=320,
            k_subpts=8,
            sinkhorn_iters=5,
            dropout=0.05,
        )

    @classmethod
    def fine_10m_full(cls) -> "C2FModelConfig":
        """Higher-capacity 9.76M-parameter 1.0 m superpoint configuration."""
        return cls(
            voxel_size_m=1.0,
            d_model=256,
            nhead=8,
            num_blocks=6,
            d_pair=64,
            d_fine=64,
            max_src_sp=192,
            max_dst_sp=320,
            k_subpts=8,
            sinkhorn_iters=5,
            dropout=0.05,
        )


@dataclass
class C2FSuperpointSet:
    """Two-scale (1.0m coarse superpoints + 0.25m local sub-points) representation."""

    coords_xy: np.ndarray  # (M, 2) float32 superpoint centroids
    sem_probs: np.ndarray  # (M, 4) float32 foreground class histogram
    geom_stats: np.ndarray  # (M, 4) float32 [mean_r, std_r, aniso, log_count]
    major_dir_xy: np.ndarray  # (M, 2) float32 unit principal stripe orientation
    sub_local_feat: np.ndarray  # (M, K, 8) float32 SE(2)-invariant [u, v, r, aniso, oh0..3]
    sub_xy: np.ndarray  # (M, K, 2) float32 actual sub-point XY coords
    sub_mask: np.ndarray  # (M, K) bool valid sub-points
    dominant_label: np.ndarray  # (M,) int32
    raw_fg_xy: np.ndarray  # (N, 2) float32 all foreground points
    raw_fg_lbl: np.ndarray  # (N,) int32


def extract_c2f_superpoints(
    pts_xy: np.ndarray,
    labels: np.ndarray,
    voxel_size_m: float = 1.0,
    max_superpoints: int = 240,
    k_subpts: int = 8,
) -> C2FSuperpointSet:
    """Extract 1.0m coarse superpoints and K=8 sub-meter local patch descriptors."""
    fg_mask = np.isin(labels, FG_LABELS)
    raw_pts = pts_xy[fg_mask, :2].astype(np.float32)
    raw_lbl = labels[fg_mask].astype(np.int32)
    if len(raw_pts) == 0:
        return C2FSuperpointSet(
            coords_xy=np.zeros((0, 2), dtype=np.float32),
            sem_probs=np.zeros((0, NUM_FG_CLASSES), dtype=np.float32),
            geom_stats=np.zeros((0, 4), dtype=np.float32),
            major_dir_xy=np.zeros((0, 2), dtype=np.float32),
            sub_local_feat=np.zeros((0, k_subpts, 8), dtype=np.float32),
            sub_xy=np.zeros((0, k_subpts, 2), dtype=np.float32),
            sub_mask=np.zeros((0, k_subpts), dtype=bool),
            dominant_label=np.zeros((0,), dtype=np.int32),
            raw_fg_xy=np.zeros((0, 2), dtype=np.float32),
            raw_fg_lbl=np.zeros((0,), dtype=np.int32),
        )

    keys = np.floor(raw_pts / voxel_size_m).astype(np.int32)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    num_cells = len(unique_keys)

    # Sort once by cell ID for fast O(N log N) slice extraction instead of np.where loop
    order = np.argsort(inverse, kind="mergesort")
    inv_sorted = inverse[order]
    split_pts = np.flatnonzero(np.diff(inv_sorted)) + 1
    starts = np.concatenate([[0], split_pts])
    ends = np.concatenate([split_pts, [len(inv_sorted)]])

    # Pre-select cells if num_cells > max_superpoints using vectorized histogram
    cell_counts = (ends - starts).astype(np.float32)
    sem_all = np.zeros((num_cells, NUM_FG_CLASSES), dtype=np.float32)
    for c_i, lv in enumerate(FG_LABELS):
        np.add.at(sem_all[:, c_i], inv_sorted, (raw_lbl[order] == lv).astype(np.float32))
    sem_probs_all = sem_all / np.maximum(cell_counts[:, None], 1.0)

    if num_cells > max_superpoints:
        # Prioritize rare semantic anchors (stop_line, crosswalk, road_marker) + balanced spatial lane coverage
        rarity = (
            sem_probs_all[:, _LBL_TO_IDX[LBL_STOP_LINE]] * 3.5
            + sem_probs_all[:, _LBL_TO_IDX[LBL_CROSSWALK]] * 2.8
            + sem_probs_all[:, _LBL_TO_IDX[LBL_ROAD_MARKER]] * 2.8
            + sem_probs_all[:, _LBL_TO_IDX[LBL_LANE_LINE]] * 0.6
        )
        priority = rarity + 0.12 * np.log1p(cell_counts)
        # Keep top rare cells + evenly strided lane cells for global spatial span
        rare_mask = rarity > 1.2
        rare_idx = np.flatnonzero(rare_mask)
        if len(rare_idx) >= max_superpoints:
            sel_idx = rare_idx[np.argsort(-priority[rare_idx])[:max_superpoints]]
        else:
            other_idx = np.flatnonzero(~rare_mask)
            need = max_superpoints - len(rare_idx)
            if len(other_idx) > need:
                # Deterministic spatially spread selection using sorted cell coords
                other_sort = other_idx[np.lexsort((unique_keys[other_idx, 1], unique_keys[other_idx, 0]))]
                pick = np.linspace(0, len(other_sort) - 1, need, dtype=int)
                sel_idx = np.concatenate([rare_idx, other_sort[pick]])
            else:
                sel_idx = np.concatenate([rare_idx, other_idx])
        sel_idx.sort()
    else:
        sel_idx = np.arange(num_cells, dtype=np.int32)

    m = len(sel_idx)
    coords = np.zeros((m, 2), dtype=np.float32)
    sem_probs = sem_probs_all[sel_idx]
    geom_stats = np.zeros((m, 4), dtype=np.float32)
    major_dir = np.zeros((m, 2), dtype=np.float32)
    sub_feat = np.zeros((m, k_subpts, 8), dtype=np.float32)
    sub_xy = np.zeros((m, k_subpts, 2), dtype=np.float32)
    sub_mask = np.zeros((m, k_subpts), dtype=bool)
    dom_lbl = np.array([FG_LABELS[int(np.argmax(sem_probs[i]))] for i in range(m)], dtype=np.int32)

    inv_vs = 1.0 / max(voxel_size_m, 1e-4)
    for out_i, cid in enumerate(sel_idx):
        p_idx = order[starts[cid]:ends[cid]]
        p = raw_pts[p_idx]
        l = raw_lbl[p_idx]
        c = p.mean(axis=0)
        coords[out_i] = c

        rel = p - c[None, :]
        radii = np.linalg.norm(rel, axis=1)
        mean_r = float(radii.mean())
        std_r = float(radii.std())

        if len(rel) >= 3:
            cov = (rel.T @ rel) / float(len(rel))
            eigvals, eigvecs = np.linalg.eigh(cov)
            l_min = max(float(eigvals[0]), 0.0)
            l_max = max(float(eigvals[1]), 0.0)
            aniso = (l_max - l_min) / (l_max + l_min + 1e-4)
            u1 = eigvecs[:, 1].astype(np.float32)
        else:
            aniso = 0.0
            u1 = np.array([1.0, 0.0], dtype=np.float32)
        n_u1 = float(np.linalg.norm(u1))
        if n_u1 > 1e-6:
            u1 = u1 / n_u1
        else:
            u1 = np.array([1.0, 0.0], dtype=np.float32)
        # Right-handed orthogonal frame [u1, u2]
        u2 = np.array([-u1[1], u1[0]], dtype=np.float32)
        major_dir[out_i] = u1
        geom_stats[out_i] = [
            mean_r * inv_vs,
            std_r * inv_vs,
            aniso,
            float(np.log1p(len(p)) / 5.0),
        ]

        # Select up to k_subpts spatially spread sub-points (including endpoints along u1)
        if len(p) > k_subpts:
            proj_u = rel @ u1
            ord_u = np.argsort(proj_u)
            pick_sub = ord_u[np.linspace(0, len(ord_u) - 1, k_subpts, dtype=int)]
        else:
            pick_sub = np.arange(len(p), dtype=int)

        np_keep = len(pick_sub)
        p_sel = p[pick_sub]
        rel_sel = rel[pick_sub]
        l_sel = l[pick_sub]
        u_coord = (rel_sel @ u1) * inv_vs
        v_coord = (rel_sel @ u2) * inv_vs
        r_coord = np.linalg.norm(rel_sel, axis=1) * inv_vs

        sub_xy[out_i, :np_keep] = p_sel
        sub_mask[out_i, :np_keep] = True
        sub_feat[out_i, :np_keep, 0] = u_coord
        sub_feat[out_i, :np_keep, 1] = v_coord
        sub_feat[out_i, :np_keep, 2] = r_coord
        sub_feat[out_i, :np_keep, 3] = aniso
        for j, lv in enumerate(l_sel):
            sub_feat[out_i, j, 4 + _LBL_TO_IDX[int(lv)]] = 1.0

    return C2FSuperpointSet(
        coords_xy=coords,
        sem_probs=sem_probs,
        geom_stats=geom_stats,
        major_dir_xy=major_dir,
        sub_local_feat=sub_feat,
        sub_xy=sub_xy,
        sub_mask=sub_mask,
        dominant_label=dom_lbl,
        raw_fg_xy=raw_pts,
        raw_fg_lbl=raw_lbl,
    )


def se2_kabsch_2d_np(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form weighted SE(2) rigid transform (R_2x2, t_2) mapping src -> dst."""
    if weights is None:
        w = np.ones((len(src_xy),), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-9)
    cs = np.sum(src_xy * w[:, None], axis=0)
    cd = np.sum(dst_xy * w[:, None], axis=0)
    H = (src_xy - cs).T @ ((dst_xy - cd) * w[:, None])
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = cd - R @ cs
    return R, t


def matrix_from_rt_2d(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:2, :2] = R
    T[:2, 3] = t
    return T


def make_se2_4x4(tx: float, ty: float, yaw_rad: float) -> np.ndarray:
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    return np.array(
        [
            [c, -s, 0.0, float(tx)],
            [s, c, 0.0, float(ty)],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def yaw_diff_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    rel = R_a.T @ R_b
    return float(abs(np.rad2deg(np.arctan2(rel[1, 0], rel[0, 0]))))


def fast_semantic_polish(
    src_xy: np.ndarray,
    src_lbl: np.ndarray,
    dst_xy: np.ndarray,
    dst_lbl: np.ndarray,
    init_T: np.ndarray,
    thresholds: Tuple[float, ...] = (1.6, 0.85, 0.45, 0.25),
    iters_per_stage: int = 4,
    dst_trees: Optional[Dict[int, object]] = None,
    dst_by_cls: Optional[Dict[int, np.ndarray]] = None,
    src_by_cls: Optional[Dict[int, np.ndarray]] = None,
) -> Tuple[np.ndarray, float, float]:
    """Multi-stage per-class KD-Tree semantic ICP polish returning (T, fitness, rmse)."""
    from scipy.spatial import cKDTree  # type: ignore

    if dst_trees is None or dst_by_cls is None or src_by_cls is None:
        dst_trees = {}
        dst_by_cls = {}
        src_by_cls = {}
        for lbl in FG_LABELS:
            dm = dst_lbl == lbl
            sm = src_lbl == lbl
            if np.any(dm) and np.any(sm):
                dst_by_cls[lbl] = dst_xy[dm].astype(np.float64)
                src_by_cls[lbl] = src_xy[sm].astype(np.float64)
                dst_trees[lbl] = cKDTree(dst_by_cls[lbl])

    if not dst_trees:
        return init_T.copy(), 0.0, float("inf")

    T = init_T.copy()
    fitness = 0.0
    rmse = float("inf")
    for thresh in thresholds:
        for _ in range(iters_per_stage):
            matched_s: List[np.ndarray] = []
            matched_d: List[np.ndarray] = []
            total_s = 0
            for lbl, tree in dst_trees.items():
                sp = src_by_cls[lbl]
                total_s += len(sp)
                sp_w = sp @ T[:2, :2].T + T[:2, 3]
                dists, nn = tree.query(sp_w, k=1, distance_upper_bound=thresh)  # type: ignore[union-attr]
                ok = np.isfinite(dists)
                if np.any(ok):
                    matched_s.append(sp_w[ok])
                    matched_d.append(dst_by_cls[lbl][nn[ok]])
            if not matched_s:
                break
            sa = np.vstack(matched_s)
            da = np.vstack(matched_d)
            if len(sa) < 4:
                break
            fitness = len(sa) / max(total_s, 1)
            rmse = float(np.sqrt(np.mean(np.sum((sa - da) ** 2, axis=1))))
            dR, dt = se2_kabsch_2d_np(sa, da)
            T = matrix_from_rt_2d(dR, dt) @ T
            if np.linalg.norm(dt) < 1e-4 and abs(np.trace(dR) - 2.0) < 1e-6:
                break
    return T, float(fitness), float(rmse)


def c2f_lgr_from_correspondences(
    src_sp: C2FSuperpointSet,
    dst_sp: C2FSuperpointSet,
    corr_src_idx: np.ndarray,
    corr_dst_idx: np.ndarray,
    corr_scores: np.ndarray,
    coarse_gps_T: Optional[np.ndarray] = None,
    max_coarse_yaw_deg: float = 55.0,
    max_coarse_trans_m: float = 12.0,
    inlier_radius_m: float = 0.65,
    extra_seed_Ts: Optional[List[np.ndarray]] = None,
    top_refine_k: int = 8,
) -> Tuple[np.ndarray, float, float]:
    """Orientation-aware Local-to-Global Registration with semantic chamfer scoring.

    Key design properties:
    - Filters pair hypotheses using canonical principal stripe orientation alignment
      (rejects perpendicular false matches immediately).
    - Evaluates top-8 diverse hypotheses (plus differentiable Kabsch pose prediction
      and coarse GPS fallback) using class-weighted fine point-to-point distance
      scoring (prioritizing stop lines, crosswalks, road markers).
    - Polishes winner with multi-stage per-class semantic Kabsch ICP.
    """
    from scipy.spatial import cKDTree  # type: ignore

    dst_trees: Dict[int, cKDTree] = {}
    dst_by_cls: Dict[int, np.ndarray] = {}
    src_by_cls: Dict[int, np.ndarray] = {}
    src_eval_cls: Dict[int, np.ndarray] = {}
    for lbl in FG_LABELS:
        dm = dst_sp.raw_fg_lbl == lbl
        sm = src_sp.raw_fg_lbl == lbl
        if np.any(dm) and np.any(sm):
            d_arr = dst_sp.raw_fg_xy[dm].astype(np.float64)
            s_arr = src_sp.raw_fg_xy[sm].astype(np.float64)
            dst_by_cls[lbl] = d_arr
            src_by_cls[lbl] = s_arr
            dst_trees[lbl] = cKDTree(d_arr)
            if len(s_arr) > 160:
                stride = max(1, len(s_arr) // 160)
                src_eval_cls[lbl] = s_arr[::stride]
            else:
                src_eval_cls[lbl] = s_arr

    if not dst_trees:
        fb = coarse_gps_T.copy() if coarse_gps_T is not None else np.eye(4, dtype=np.float64)
        return fb, 0.0, float("inf")

    s_pts = src_sp.coords_xy[corr_src_idx].astype(np.float64) if len(corr_src_idx) else np.zeros((0, 2))
    d_pts = dst_sp.coords_xy[corr_dst_idx].astype(np.float64) if len(corr_dst_idx) else np.zeros((0, 2))
    s_aniso = src_sp.geom_stats[corr_src_idx, 2] if len(corr_src_idx) else np.zeros((0,))
    d_aniso = dst_sp.geom_stats[corr_dst_idx, 2] if len(corr_dst_idx) else np.zeros((0,))
    s_dir = src_sp.major_dir_xy[corr_src_idx].astype(np.float64) if len(corr_src_idx) else np.zeros((0, 2))
    d_dir = dst_sp.major_dir_xy[corr_dst_idx].astype(np.float64) if len(corr_dst_idx) else np.zeros((0, 2))

    # Fast vectorized superpoint pre-screening per semantic class
    dst_sp_cls: Dict[int, np.ndarray] = {}
    src_sp_cls: Dict[int, np.ndarray] = {}
    for lbl in FG_LABELS:
        dm = dst_sp.dominant_label == lbl
        sm = src_sp.dominant_label == lbl
        if np.any(dm) and np.any(sm):
            dst_sp_cls[lbl] = dst_sp.coords_xy[dm].astype(np.float64)
            src_sp_cls[lbl] = src_sp.coords_xy[sm].astype(np.float64)

    def fast_sp_score(R: np.ndarray, t: np.ndarray) -> float:
        hits = 0.0
        total = 0.0
        for lbl, d_arr in dst_sp_cls.items():
            sw = src_sp_cls[lbl] @ R.T + t[None, :]
            d2 = np.sum((sw[:, None, :] - d_arr[None, :, :]) ** 2, axis=2)
            min_d2 = np.min(d2, axis=1)
            w = 2.2 if lbl != LBL_LANE_LINE else 1.0
            hits += w * float(np.sum(np.exp(-min_d2 / (2.0 * 1.15 * 1.15))))
            total += w * float(len(sw))
        return hits / max(total, 1.0)

    def fine_point_score(R: np.ndarray, t: np.ndarray) -> float:
        soft_in = 0.0
        total = 0.0
        for lbl, tree in dst_trees.items():
            pw = src_eval_cls[lbl] @ R.T + t[None, :]
            cls_w = 2.4 if lbl != LBL_LANE_LINE else 1.0
            dists, _ = tree.query(pw, k=1, distance_upper_bound=inlier_radius_m * 1.6)
            ok = np.isfinite(dists)
            if np.any(ok):
                # Sharp Gaussian kernel rewards exact sub-decimeter alignment (fixes 3.5m lane shift!)
                soft_in += cls_w * float(np.sum(np.exp(-(dists[ok] ** 2) / (2.0 * 0.28 * 0.28))))
            total += cls_w * float(len(pw))
        sp_cons = 0.0
        if len(s_pts) > 0:
            err = np.linalg.norm((s_pts @ R.T + t[None, :]) - d_pts, axis=1)
            sp_cons = float(np.sum(corr_scores * np.exp(-(err ** 2) / (2.0 * 1.0 * 1.0)))) / max(
                float(np.sum(corr_scores)), 1e-6
            )
        tie = 0.0
        if coarse_gps_T is not None:
            ye = yaw_diff_deg(R, coarse_gps_T[:2, :2])
            te = float(np.linalg.norm(t - coarse_gps_T[:2, 3]))
            # Tiny tie-break strictly for exact 90/180-deg symmetric intersections
            tie = -0.0012 * ye - 0.004 * te
        return (soft_in / max(total, 1.0)) * 3.0 + sp_cons * 0.75 + tie

    candidates: List[Tuple[float, np.ndarray, np.ndarray]] = []
    if len(corr_src_idx) >= 2:
        is_distinct = src_sp.dominant_label[corr_src_idx] != LBL_LANE_LINE
        pool_order = np.lexsort((-corr_scores, ~is_distinct))
        pool_idx = pool_order[: min(len(corr_src_idx), 44)]
        for a in range(len(pool_idx)):
            i = int(pool_idx[a])
            for b in range(a + 1, len(pool_idx)):
                j = int(pool_idx[b])
                if corr_src_idx[i] == corr_src_idx[j] or corr_dst_idx[i] == corr_dst_idx[j]:
                    continue
                vs = s_pts[j] - s_pts[i]
                vd = d_pts[j] - d_pts[i]
                ls = float(np.linalg.norm(vs))
                ld = float(np.linalg.norm(vd))
                if ls < 3.0 or ld < 3.0 or abs(ls - ld) > 1.5:
                    continue
                dR, dt = se2_kabsch_2d_np(s_pts[[i, j]], d_pts[[i, j]])
                if coarse_gps_T is not None:
                    if yaw_diff_deg(dR, coarse_gps_T[:2, :2]) > max_coarse_yaw_deg:
                        continue
                    if float(np.linalg.norm(dt - coarse_gps_T[:2, 3])) > max_coarse_trans_m:
                        continue
                # Orientation consistency check on anisotropic stripe/line superpoints
                if s_aniso[i] > 0.65 and d_aniso[i] > 0.65:
                    align_i = abs(float(np.dot(dR @ s_dir[i], d_dir[i])))
                    if align_i < 0.75:
                        continue
                if s_aniso[j] > 0.65 and d_aniso[j] > 0.65:
                    align_j = abs(float(np.dot(dR @ s_dir[j], d_dir[j])))
                    if align_j < 0.75:
                        continue
                sc = fast_sp_score(dR, dt) + 0.14 * float(corr_scores[i] + corr_scores[j])
                if coarse_gps_T is not None:
                    sc -= 0.0008 * yaw_diff_deg(dR, coarse_gps_T[:2, :2])
                candidates.append((sc, dR, dt))

    # Include differentiable Kabsch pose prediction(s) as explicit top seeds
    seed_pool: List[Tuple[np.ndarray, np.ndarray]] = []
    if extra_seed_Ts:
        for Ts in extra_seed_Ts:
            if Ts is not None and np.all(np.isfinite(Ts)):
                seed_pool.append((Ts[:2, :2].copy(), Ts[:2, 3].copy()))

    candidates.sort(key=lambda x: -x[0])
    for _, R, t in candidates:
        dup = False
        for uR, ut in seed_pool:
            if float(np.linalg.norm(t - ut)) < 0.50 and yaw_diff_deg(R, uR) < 3.0:
                dup = True
                break
        if not dup:
            seed_pool.append((R, t))
            if len(seed_pool) >= top_refine_k:
                break

    if coarse_gps_T is not None:
        seed_pool.append((coarse_gps_T[:2, :2].copy(), coarse_gps_T[:2, 3].copy()))
    if not seed_pool:
        seed_pool.append((np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64)))

    # Polish all top diverse seeds and select by fine semantic Gaussian consensus
    best_score = -1e9
    best_T = np.eye(4, dtype=np.float64)
    best_fit = 0.0
    best_rmse = float("inf")
    for R_s, t_s in seed_pool:
        T_p, fit_p, rmse_p = fast_semantic_polish(
            src_sp.raw_fg_xy,
            src_sp.raw_fg_lbl,
            dst_sp.raw_fg_xy,
            dst_sp.raw_fg_lbl,
            matrix_from_rt_2d(R_s, t_s),
            thresholds=(1.4, 0.75, 0.40, 0.22),
            iters_per_stage=4,
            dst_trees=dst_trees,
            dst_by_cls=dst_by_cls,
            src_by_cls=src_by_cls,
        )
        sc = fine_point_score(T_p[:2, :2], T_p[:2, 3])
        if sc > best_score:
            best_score = sc
            best_T = T_p
            best_fit = fit_p
            best_rmse = rmse_p
    return best_T, float(best_fit), float(best_rmse)


# ---------------------------------------------------------------------------
# Realistic On-Vehicle Degradation Augmentation (FOV wedge + wear + non-rigid)
# ---------------------------------------------------------------------------
def apply_fov_frustum_occlusion(
    pts_xy: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    fov_deg_range: Tuple[float, float] = (78.0, 122.0),
    max_range_m: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate single-pass forward camera FOV frustum wedge inside an intersection."""
    if len(pts_xy) < 20:
        return pts_xy, labels
    # Place virtual camera near one approaching edge pointing across the junction
    ang = float(rng.uniform(-np.pi, np.pi))
    cam_r = float(rng.uniform(8.0, 16.0))
    cam_xy = np.array([cam_r * np.cos(ang), cam_r * np.sin(ang)], dtype=np.float32)
    look_dir = -cam_xy / max(float(np.linalg.norm(cam_xy)), 1e-4)
    # Small aim jitter
    aim_j = float(np.deg2rad(rng.uniform(-18.0, 18.0)))
    c, s = np.cos(aim_j), np.sin(aim_j)
    look_dir = np.array([c * look_dir[0] - s * look_dir[1], s * look_dir[0] + c * look_dir[1]], dtype=np.float32)

    rel = pts_xy - cam_xy[None, :]
    rng_d = np.linalg.norm(rel, axis=1)
    cos_ang = (rel @ look_dir) / np.maximum(rng_d, 1e-4)
    half_fov = float(np.deg2rad(rng.uniform(*fov_deg_range) * 0.5))
    keep = (rng_d >= 1.5) & (rng_d <= max_range_m) & (cos_ang >= np.cos(half_fov))
    if int(np.sum(keep)) >= 35:
        return pts_xy[keep], labels[keep]
    return pts_xy, labels


def sample_augmented_pair(
    g_pts_xy: np.ndarray,
    g_labels: np.ndarray,
    rng: np.random.Generator,
    aug_mode: str = "full_fov_nonrigid",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a (local_xy, local_lbl, global_xy, global_lbl, gt_T_4x4) training pair.

    aug_mode:
      - "square_only": standard centered 25x25m crop + light noise/dropout (ablation baseline)
      - "full_fov_nonrigid": global random rotation (fixes oblique cities like WDC!),
        mixed 25/34m windows, forward camera FOV wedge occlusion, marking wear 10-45%,
        occluder box dropout, IPM pitch/roll stretch (+-2 deg), non-rigid odometry
        bending (+-0.30m / +-3 deg), and large GPS drift range (+-5.0m / +-35 deg).
    """
    # Optional global frame rotation augmentation (critical for oblique city generalization!)
    if aug_mode == "full_fov_nonrigid":
        g_yaw = float(rng.uniform(-np.pi, np.pi))
        cg, sg = np.cos(g_yaw), np.sin(g_yaw)
        Rg = np.array([[cg, -sg], [sg, cg]], dtype=np.float32)
        gw_pts = g_pts_xy @ Rg.T
    else:
        gw_pts = g_pts_xy.copy()
    gw_lbl = g_labels.copy()

    if aug_mode == "full_fov_nonrigid":
        win_m = 25.0 if rng.random() < 0.72 else 34.0
        rad = float(rng.uniform(1.5, 13.5))
    else:
        win_m = 25.0
        rad = float(rng.uniform(2.5, 11.5))

    ang = float(rng.uniform(-np.pi, np.pi))
    cx, cy = rad * float(np.cos(ang)), rad * float(np.sin(ang))
    half = win_m * 0.5
    m = (np.abs(gw_pts[:, 0] - cx) <= half) & (np.abs(gw_pts[:, 1] - cy) <= half)
    if int(np.sum(m)) < 40:
        m = (np.abs(gw_pts[:, 0]) <= half) & (np.abs(gw_pts[:, 1]) <= half)
    lw_pts = gw_pts[m].copy()
    lw_lbl = gw_lbl[m].copy()

    if aug_mode == "full_fov_nonrigid":
        # 42% chance: single-pass forward camera FOV frustum wedge occlusion
        if rng.random() < 0.42:
            lw_pts, lw_lbl = apply_fov_frustum_occlusion(lw_pts, lw_lbl, rng)

        # Random occluder box (simulating a parked/leading vehicle hiding road markings)
        if rng.random() < 0.30 and len(lw_pts) > 50:
            occ_c = lw_pts[int(rng.integers(0, len(lw_pts)))]
            occ_m = (np.abs(lw_pts[:, 0] - occ_c[0]) > 2.0) | (np.abs(lw_pts[:, 1] - occ_c[1]) > 3.2)
            if int(np.sum(occ_m)) >= 35:
                lw_pts, lw_lbl = lw_pts[occ_m], lw_lbl[occ_m]

        # Marking wear / dropout (10% - 45%)
        drop_p = float(rng.uniform(0.10, 0.45))
        keep = rng.random(len(lw_pts)) > drop_p
        if int(np.sum(keep)) >= 30:
            lw_pts, lw_lbl = lw_pts[keep], lw_lbl[keep]

        # Mild global-map wear too (0-12%) simulating aged crowdsourced map
        if rng.random() < 0.5:
            g_keep = rng.random(len(gw_pts)) > float(rng.uniform(0.0, 0.12))
            if int(np.sum(g_keep)) >= 80:
                gw_pts, gw_lbl = gw_pts[g_keep], gw_lbl[g_keep]

        # Ground-truth rigid transform: local -> global (large drift range: +-5.0m, +-35 deg)
        tx = float(rng.uniform(-5.0, 5.0))
        ty = float(rng.uniform(-5.0, 5.0))
        yaw_rad = float(np.deg2rad(rng.uniform(-35.0, 35.0)))
    else:
        drop_p = float(rng.uniform(0.05, 0.16))
        keep = rng.random(len(lw_pts)) > drop_p
        if int(np.sum(keep)) >= 25:
            lw_pts, lw_lbl = lw_pts[keep], lw_lbl[keep]
        tx = float(rng.uniform(-4.5, 4.5))
        ty = float(rng.uniform(-4.5, 4.5))
        yaw_rad = float(np.deg2rad(rng.uniform(-35.0, 35.0)))

    gt_T = make_se2_4x4(tx, ty, yaw_rad)
    T_inv = np.linalg.inv(gt_T)
    loc_xy = (lw_pts.astype(np.float64) @ T_inv[:2, :2].T + T_inv[:2, 3]).astype(np.float32)

    if aug_mode == "full_fov_nonrigid" and len(loc_xy) > 10:
        # IPM pitch/roll projective stretch (~+-2 deg => +-2.5% gentle trapezoid)
        span_x = max(float(loc_xy[:, 0].max() - loc_xy[:, 0].min()), 1.0)
        x_n = (loc_xy[:, 0] - loc_xy[:, 0].min()) / span_x - 0.5
        if rng.random() < 0.65:
            pitch_k = float(rng.uniform(-0.045, 0.045))
            roll_k = float(rng.uniform(-0.030, 0.030))
            scale = 1.0 + pitch_k * x_n
            loc_xy[:, 1] = loc_xy[:, 1] * scale + roll_k * (x_n * 8.0)
        # Low-frequency non-rigid odometry bending (+-0.30m lateral, +-2.5 deg yaw sweep)
        if rng.random() < 0.65:
            turn_bend = float(rng.uniform(-0.30, 0.30))
            yaw_b = float(np.deg2rad(rng.uniform(-2.6, 2.6))) * x_n
            cb, sb = np.cos(yaw_b), np.sin(yaw_b)
            xb = loc_xy[:, 0] * cb - loc_xy[:, 1] * sb
            yb = loc_xy[:, 0] * sb + loc_xy[:, 1] * cb + turn_bend * (x_n ** 2 - 0.08)
            loc_xy[:, 0], loc_xy[:, 1] = xb, yb
        loc_xy += rng.normal(0.0, float(rng.uniform(0.03, 0.09)), size=loc_xy.shape).astype(np.float32)
    else:
        loc_xy += rng.normal(0.0, 0.05, size=loc_xy.shape).astype(np.float32)

    return loc_xy, lw_lbl, gw_pts, gw_lbl, gt_T


# ---------------------------------------------------------------------------
# PyTorch Module: Two-Stage Coarse-to-Fine SE(2) Geometric Transformer
# ---------------------------------------------------------------------------
def build_c2f_torch_model(
    d_model: int = 256,
    nhead: int = 8,
    num_blocks: int = 6,
    d_pair: int = 64,
    d_fine: int = 64,
    sinkhorn_iters: int = 5,
    dropout: float = 0.05,
):
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    class SinusoidalEncoding(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            half = dim // 2
            freq = torch.exp(-np.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / max(half, 1))
            self.register_buffer("freq", freq)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            ang = x.unsqueeze(-1) * self.freq
            return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    class SymmetricLocalPatchEncoder(nn.Module):
        """Stage 1: Exact SE(2)-invariant ResPointMLP over K=8 0.25m sub-points per 1.0m superpoint."""

        def __init__(self, out_dim: int, fine_dim: int) -> None:
            super().__init__()
            self.pt_mlp = nn.Sequential(
                nn.Linear(8, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 128),
                nn.LayerNorm(128),
                nn.GELU(),
            )
            self.pt_res = nn.Sequential(
                nn.Linear(128, 128),
                nn.LayerNorm(128),
                nn.GELU(),
            )
            self.fine_proj = nn.Linear(128, fine_dim)
            # Combine max-pool (128) + mean-pool (128) + patch stats/sem (8) -> out_dim
            self.patch_fuse = nn.Sequential(
                nn.Linear(256 + NUM_FG_CLASSES + 4, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Linear(out_dim, out_dim),
            )

        def forward(
            self,
            sub_feat: torch.Tensor,  # (B, M, K, 8)
            sub_mask: torch.Tensor,  # (B, M, K) bool
            patch_stats: torch.Tensor,  # (B, M, 8)
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            # Exact sign-invariance under 180-deg PCA eigenvector ambiguity: f(u,v) + f(-u,-v)
            h_pos = self.pt_mlp(sub_feat)
            sub_neg = sub_feat.clone()
            sub_neg[..., 0:2] = -sub_neg[..., 0:2]
            h_neg = self.pt_mlp(sub_neg)
            h = 0.5 * (h_pos + h_neg)
            h = h + self.pt_res(h)
            fine_h = self.fine_proj(h) * sub_mask.unsqueeze(-1).to(h.dtype)

            m_f = sub_mask.unsqueeze(-1).to(h.dtype)
            h_masked_max = h.masked_fill(~sub_mask.unsqueeze(-1), -1e4).max(dim=2).values
            # Replace empty patches' -1e4 cleanly with 0
            any_valid = sub_mask.any(dim=2, keepdim=True)
            h_max = torch.where(any_valid, h_masked_max, torch.zeros_like(h_masked_max))
            h_mean = (h * m_f).sum(dim=2) / m_f.sum(dim=2).clamp_min(1.0)
            coarse_h = self.patch_fuse(torch.cat([h_max, h_mean, patch_stats], dim=-1))
            return coarse_h, fine_h

    class GeometricPairEmbedding(nn.Module):
        """Compact SE(2)-invariant pairwise (d_ij, alpha_ijk) scalar pair embedding."""

        def __init__(self, pair_dim: int, sigma_d: float = 4.0, sigma_a_deg: float = 15.0, k_angle: int = 4) -> None:
            super().__init__()
            self.sigma_d = sigma_d
            self.sigma_a = float(np.deg2rad(sigma_a_deg))
            self.k_angle = k_angle
            self.sin_d = SinusoidalEncoding(pair_dim)
            self.sin_a = SinusoidalEncoding(pair_dim)
            self.proj_d = nn.Linear(pair_dim, pair_dim)
            self.proj_a = nn.Linear(pair_dim, pair_dim)
            self.norm = nn.LayerNorm(pair_dim)

        def forward(self, coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            # Always compute pairwise distance/angle embeddings in float32 to avoid bf16 acos rounding
            with torch.amp.autocast("cuda", enabled=False):
                c32 = coords.float()
                b, n, _ = c32.shape
                diff = c32.unsqueeze(2) - c32.unsqueeze(1)  # (B, N, N, 2)
                dist = torch.norm(diff, dim=-1)  # (B, N, N)
                emb_d = self.proj_d(self.sin_d(dist / self.sigma_d))
                if n <= 1:
                    return self.norm(emb_d)
                k = min(self.k_angle, max(n - 1, 1))
                eye = torch.eye(n, device=c32.device, dtype=torch.bool).unsqueeze(0)
                invalid_j = (~mask).unsqueeze(1) | eye
                dist_m = dist.masked_fill(invalid_j, 1e5)
                _, nn_idx = torch.topk(dist_m, k=k, dim=-1, largest=False)
                nbr = torch.gather(c32.unsqueeze(1).expand(b, n, n, 2), dim=2, index=nn_idx.unsqueeze(-1).expand(b, n, k, 2))
                v_ik = F.normalize(nbr - c32.unsqueeze(2), dim=-1, eps=1e-6)
                v_ij = F.normalize(c32.unsqueeze(1) - c32.unsqueeze(2), dim=-1, eps=1e-6)
                cos_a = torch.clamp(torch.einsum("bijd,bikd->bijk", v_ij, v_ik), -1.0, 1.0)
                sin_a = torch.sqrt((1.0 - cos_a * cos_a).clamp_min(1e-12))
                angles = torch.atan2(sin_a, cos_a)
                emb_a = self.proj_a(self.sin_a(angles / self.sigma_a)).max(dim=3).values
                out_p = self.norm(emb_d + emb_a)
            return out_p.to(coords.dtype)

    class PairBiasGeoSelfAttn(nn.Module):
        """Memory-efficient Geometric Self-Attention using scalar pair bias (B, h, N, N)."""

        def __init__(self, dim: int, heads: int, pair_dim: int, drop: float = 0.05) -> None:
            super().__init__()
            self.heads = heads
            self.dh = dim // heads
            self.qkv = nn.Linear(dim, dim * 3)
            self.pair_bias = nn.Sequential(nn.GELU(), nn.Linear(pair_dim, heads))
            self.out = nn.Linear(dim, dim)
            self.n1 = nn.LayerNorm(dim)
            self.n2 = nn.LayerNorm(dim)
            self.drop = nn.Dropout(drop)
            self.ffn = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(dim * 2, dim),
            )

        def forward(self, x: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            b, n, d = x.shape
            h, dh = self.heads, self.dh
            qkv = self.qkv(self.n1(x)).reshape(b, n, 3, h, dh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]  # (B, h, N, dh)
            bias = self.pair_bias(pair).permute(0, 3, 1, 2)  # (B, h, N, N)
            key_invalid = (~mask).unsqueeze(1).unsqueeze(2)
            # Use SDPA with additive float bias when possible for speed + low VRAM
            attn_mask = bias.masked_fill(key_invalid, -1e4).to(q.dtype)
            msg = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0)
            msg = msg.transpose(1, 2).reshape(b, n, d)
            x = x + self.drop(self.out(msg))
            x = x + self.drop(self.ffn(self.n2(x)))
            return x * mask.unsqueeze(-1).to(x.dtype)

    class CrossAttnBlock(nn.Module):
        def __init__(self, dim: int, heads: int, drop: float = 0.05) -> None:
            super().__init__()
            self.heads = heads
            self.dh = dim // heads
            self.q_proj = nn.Linear(dim, dim)
            self.kv_proj = nn.Linear(dim, dim * 2)
            self.out = nn.Linear(dim, dim)
            self.n1 = nn.LayerNorm(dim)
            self.n2 = nn.LayerNorm(dim)
            self.drop = nn.Dropout(drop)
            self.ffn = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(dim * 2, dim),
            )

        def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, q_mask: torch.Tensor, kv_mask: torch.Tensor) -> torch.Tensor:
            b, nq, d = q_in.shape
            nk = kv_in.shape[1]
            h, dh = self.heads, self.dh
            q = self.q_proj(self.n1(q_in)).reshape(b, nq, h, dh).transpose(1, 2)
            kv = self.kv_proj(kv_in).reshape(b, nk, 2, h, dh).permute(2, 0, 3, 1, 4)
            k, v = kv[0], kv[1]
            # Additive mask: True=invalid -> -1e4 (avoid NaN on all-masked rows)
            attn_mask = torch.zeros((b, 1, 1, nk), device=q.device, dtype=q.dtype).masked_fill(
                (~kv_mask).unsqueeze(1).unsqueeze(2), -1e4
            )
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0)
            out = out.transpose(1, 2).reshape(b, nq, d)
            x = q_in + self.drop(self.out(out))
            x = x + self.drop(self.ffn(self.n2(x)))
            return x * q_mask.unsqueeze(-1).to(x.dtype)

    def log_sinkhorn_dustbin(
        scores: torch.Tensor,  # (B, Ms, Md)
        alpha: torch.Tensor,
        src_mask: torch.Tensor,  # (B, Ms)
        dst_mask: torch.Tensor,  # (B, Md)
        iters: int = 5,
    ) -> torch.Tensor:
        """Balanced log-Sinkhorn OT with learnable dustbin for partial FOV overlap."""
        b, ms, md = scores.shape
        # Work in float32 for numerical stability
        s = scores.float()
        s = s.masked_fill(~(src_mask.unsqueeze(2) & dst_mask.unsqueeze(1)), -1e4)
        # Pad dustbin row/col
        bins_r = alpha.float().expand(b, ms, 1)
        bins_c = alpha.float().expand(b, 1, md)
        bin_corner = alpha.float().expand(b, 1, 1)
        log_z = torch.cat([torch.cat([s, bins_r], dim=2), torch.cat([bins_c, bin_corner], dim=2)], dim=1)

        # Target marginals: valid nodes have mass 1, invalid padded nodes have mass eps
        m_s = src_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        m_d = dst_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        log_mu = torch.log(torch.cat([src_mask.float().clamp_min(1e-6), m_d], dim=1))
        log_nu = torch.log(torch.cat([dst_mask.float().clamp_min(1e-6), m_s], dim=1))

        u = torch.zeros_like(log_mu)
        v = torch.zeros_like(log_nu)
        for _ in range(iters):
            u = log_mu - torch.logsumexp(log_z + v.unsqueeze(1), dim=2)
            v = log_nu - torch.logsumexp(log_z + u.unsqueeze(2), dim=1)
        return log_z + u.unsqueeze(2) + v.unsqueeze(1)  # (B, Ms+1, Md+1)

    def differentiable_weighted_se2_kabsch(
        src_xy: torch.Tensor,  # (B, N, 2)
        dst_xy: torch.Tensor,  # (B, N, 2)
        weights: torch.Tensor,  # (B, N) >= 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable weighted SE(2) Procrustes/Kabsch solver in float32."""
        s = src_xy.float()
        d = dst_xy.float()
        w = weights.float().clamp_min(0.0)
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        cs = (s * w.unsqueeze(-1)).sum(dim=1, keepdim=True)
        cd = (d * w.unsqueeze(-1)).sum(dim=1, keepdim=True)
        sc = s - cs
        dc = d - cd
        # Cross-covariance H = sum w_i sc_i dc_i^T  (B, 2, 2)
        H = torch.einsum("bni,bnj->bij", sc * w.unsqueeze(-1), dc)
        # Closed-form exact 2D SO(2) optimal rotation (zero SVD backward NaN risk!)
        # Maximizes tr(R^T H) = (H00 + H11) cos(theta) + (H01 - H10) sin(theta)
        a = H[:, 0, 0] + H[:, 1, 1]
        b = H[:, 0, 1] - H[:, 1, 0]
        norm = torch.sqrt(a * a + b * b + 1e-2)
        cos_t = a / norm
        sin_t = b / norm
        R = torch.stack(
            [torch.stack([cos_t, -sin_t], dim=-1), torch.stack([sin_t, cos_t], dim=-1)],
            dim=-2,
        )  # (B, 2, 2)
        t = cd.squeeze(1) - torch.bmm(R, cs.transpose(1, 2)).squeeze(-1)
        return R, t

    class SemanticGeoTransformerC2FNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_enc = SymmetricLocalPatchEncoder(d_model, d_fine)
            self.pair_emb = GeometricPairEmbedding(d_pair, sigma_d=4.0, sigma_a_deg=15.0, k_angle=4)
            self.self_blocks = nn.ModuleList([PairBiasGeoSelfAttn(d_model, nhead, d_pair, drop=dropout) for _ in range(num_blocks)])
            self.cross_s2d = nn.ModuleList([CrossAttnBlock(d_model, nhead, drop=dropout) for _ in range(num_blocks)])
            self.cross_d2s = nn.ModuleList([CrossAttnBlock(d_model, nhead, drop=dropout) for _ in range(num_blocks)])
            self.coarse_proj = nn.Linear(d_model, d_model)
            self.fine_ctx = nn.Sequential(nn.Linear(d_model + d_fine, d_fine), nn.LayerNorm(d_fine), nn.GELU(), nn.Linear(d_fine, d_fine))
            self.log_temp = nn.Parameter(torch.tensor(np.log(0.10), dtype=torch.float32))
            self.dustbin_alpha = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
            self.sem_bias_w = nn.Parameter(torch.tensor(1.8, dtype=torch.float32))
            self.sinkhorn_iters = sinkhorn_iters
            self.kabsch_fn = differentiable_weighted_se2_kabsch

        def forward(
            self,
            src_coords: torch.Tensor,  # (B, Ms, 2)
            src_stats: torch.Tensor,  # (B, Ms, 8) [sem4, geom4]
            src_sem: torch.Tensor,  # (B, Ms, 4)
            src_sub_feat: torch.Tensor,  # (B, Ms, K, 8)
            src_sub_mask: torch.Tensor,  # (B, Ms, K)
            src_mask: torch.Tensor,  # (B, Ms)
            dst_coords: torch.Tensor,  # (B, Md, 2)
            dst_stats: torch.Tensor,  # (B, Md, 8)
            dst_sem: torch.Tensor,  # (B, Md, 4)
            dst_sub_feat: torch.Tensor,  # (B, Md, K, 8)
            dst_sub_mask: torch.Tensor,  # (B, Md, K)
            dst_mask: torch.Tensor,  # (B, Md)
        ) -> Dict[str, torch.Tensor]:
            # Stage 1: Exact SE(2)-invariant 0.25m -> 1.0m patch encoding
            fs, fine_s = self.patch_enc(src_sub_feat, src_sub_mask, src_stats)
            fd, fine_d = self.patch_enc(dst_sub_feat, dst_sub_mask, dst_stats)
            fs = fs * src_mask.unsqueeze(-1).to(fs.dtype)
            fd = fd * dst_mask.unsqueeze(-1).to(fd.dtype)

            # Stage 2: Compact geometric pair embeddings + interleaved attention
            ps = self.pair_emb(src_coords, src_mask)
            pd = self.pair_emb(dst_coords, dst_mask)
            for sb, csd, cds in zip(self.self_blocks, self.cross_s2d, self.cross_d2s):
                fs = sb(fs, ps, src_mask)
                fd = sb(fd, pd, dst_mask)
                fs_n = csd(fs, fd, src_mask, dst_mask)
                fd_n = cds(fd, fs, dst_mask, src_mask)
                fs, fd = fs_n, fd_n

            # Coarse matching descriptors + Sinkhorn Optimal Transport (ALWAYS float32 for precision!)
            with torch.amp.autocast("cuda", enabled=False):
                cs = F.normalize(self.coarse_proj(fs.float()), dim=-1, eps=1e-6)
                cd = F.normalize(self.coarse_proj(fd.float()), dim=-1, eps=1e-6)
                temp = torch.exp(self.log_temp.float()).clamp(0.07, 0.35)
                sem_compat = torch.bmm(src_sem.float(), dst_sem.float().transpose(1, 2))
                sim = torch.bmm(cs, cd.transpose(1, 2))
                logits = sim / temp + self.sem_bias_w.float().clamp(0.5, 4.0) * (sem_compat - 0.5)

                valid_pair = src_mask.unsqueeze(2) & dst_mask.unsqueeze(1)
                logits_m = logits.masked_fill(~valid_pair, -1e4)
                log_ot = log_sinkhorn_dustbin(logits_m, self.dustbin_alpha, src_mask, dst_mask, iters=self.sinkhorn_iters)
                ot_probs = torch.exp(log_ot[:, :-1, :-1].clamp(max=0.0)) * valid_pair.float()

                # Soft-weighted SE(2) coarse pose prediction (differentiable!)
                row_mass = ot_probs.sum(dim=2)  # (B, Ms)
                dst_exp = torch.bmm(ot_probs, dst_coords.float()) / row_mass.unsqueeze(-1).clamp_min(1e-6)
                conf_w = row_mass * (row_mass > 0.08).float() * src_mask.float()
                use_soft = (conf_w.sum(dim=1, keepdim=True) < 1e-3).float()
                conf_w = conf_w + use_soft * (F.softmax(logits_m.float(), dim=2).max(dim=2).values * src_mask.float())
                R_coarse, t_coarse = differentiable_weighted_se2_kabsch(src_coords.float(), dst_exp, conf_w)

                # Fine-level context-conditioned sub-point features (0.25m)
                fs_ctx = self.fine_ctx(torch.cat([fs.float().unsqueeze(2).expand(-1, -1, fine_s.shape[2], -1), fine_s.float()], dim=-1))
                fd_ctx = self.fine_ctx(torch.cat([fd.float().unsqueeze(2).expand(-1, -1, fine_d.shape[2], -1), fine_d.float()], dim=-1))
                fs_ctx = F.normalize(fs_ctx, dim=-1, eps=1e-6)
                fd_ctx = F.normalize(fd_ctx, dim=-1, eps=1e-6)

            return {
                "cs": cs,
                "cd": cd,
                "sim": sim,
                "logits": logits_m,
                "log_ot": log_ot,
                "ot_probs": ot_probs,
                "fine_s": fs_ctx,
                "fine_d": fd_ctx,
                "R_coarse": R_coarse,
                "t_coarse": t_coarse,
            }

    return SemanticGeoTransformerC2FNet()


class SemanticGeoTransformerC2F:
    """Lazy-PyTorch factory building the two-stage coarse-to-fine SE(2) network.

    Accepts a :class:`C2FModelConfig` or keyword arguments and returns a
    ``torch.nn.Module`` without requiring PyTorch at package import time.
    """

    def __new__(cls, config: Optional[C2FModelConfig] = None, **kwargs):
        if config is None:
            cfg = C2FModelConfig(**kwargs)
        elif kwargs:
            merged = config.to_dict()
            merged.update(kwargs)
            cfg = C2FModelConfig(**merged)  # type: ignore[arg-type]
        else:
            cfg = config
        return build_c2f_torch_model(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_blocks=cfg.num_blocks,
            d_pair=cfg.d_pair,
            d_fine=cfg.d_fine,
            sinkhorn_iters=cfg.sinkhorn_iters,
            dropout=cfg.dropout,
        )


def collate_c2f_batch(
    pairs: List[Tuple[C2FSuperpointSet, C2FSuperpointSet]],
    max_s: int,
    max_d: int,
    k_subpts: int,
    device,
):
    import torch  # type: ignore

    b = len(pairs)
    sc = np.zeros((b, max_s, 2), dtype=np.float32)
    sst = np.zeros((b, max_s, NUM_FG_CLASSES + 4), dtype=np.float32)
    ss = np.zeros((b, max_s, NUM_FG_CLASSES), dtype=np.float32)
    ssf = np.zeros((b, max_s, k_subpts, 8), dtype=np.float32)
    ssm = np.zeros((b, max_s, k_subpts), dtype=bool)
    sm = np.zeros((b, max_s), dtype=bool)

    dc = np.zeros((b, max_d, 2), dtype=np.float32)
    dst = np.zeros((b, max_d, NUM_FG_CLASSES + 4), dtype=np.float32)
    ds = np.zeros((b, max_d, NUM_FG_CLASSES), dtype=np.float32)
    dsf = np.zeros((b, max_d, k_subpts, 8), dtype=np.float32)
    dsm = np.zeros((b, max_d, k_subpts), dtype=bool)
    dm = np.zeros((b, max_d), dtype=bool)

    for bi, (s, d) in enumerate(pairs):
        ns = min(len(s.coords_xy), max_s)
        nd = min(len(d.coords_xy), max_d)
        sc[bi, :ns] = s.coords_xy[:ns]
        sst[bi, :ns] = np.hstack([s.sem_probs[:ns], s.geom_stats[:ns]])
        ss[bi, :ns] = s.sem_probs[:ns]
        ssf[bi, :ns] = s.sub_local_feat[:ns]
        ssm[bi, :ns] = s.sub_mask[:ns]
        sm[bi, :ns] = True

        dc[bi, :nd] = d.coords_xy[:nd]
        dst[bi, :nd] = np.hstack([d.sem_probs[:nd], d.geom_stats[:nd]])
        ds[bi, :nd] = d.sem_probs[:nd]
        dsf[bi, :nd] = d.sub_local_feat[:nd]
        dsm[bi, :nd] = d.sub_mask[:nd]
        dm[bi, :nd] = True

    return (
        torch.from_numpy(sc).to(device, non_blocking=True),
        torch.from_numpy(sst).to(device, non_blocking=True),
        torch.from_numpy(ss).to(device, non_blocking=True),
        torch.from_numpy(ssf).to(device, non_blocking=True),
        torch.from_numpy(ssm).to(device, non_blocking=True),
        torch.from_numpy(sm).to(device, non_blocking=True),
        torch.from_numpy(dc).to(device, non_blocking=True),
        torch.from_numpy(dst).to(device, non_blocking=True),
        torch.from_numpy(ds).to(device, non_blocking=True),
        torch.from_numpy(dsf).to(device, non_blocking=True),
        torch.from_numpy(dsm).to(device, non_blocking=True),
        torch.from_numpy(dm).to(device, non_blocking=True),
    )


class SemanticGeoTransformerC2FRunner:
    """Self-contained Cloud/Edge inference & checkpoint wrapper for C2F GeoTransformer."""

    def __init__(
        self,
        voxel_size_m: float = 1.0,
        d_model: int = 256,
        nhead: int = 8,
        num_blocks: int = 6,
        d_pair: int = 64,
        d_fine: int = 64,
        max_src_sp: int = 160,
        max_dst_sp: int = 240,
        k_subpts: int = 8,
        sinkhorn_iters: int = 5,
        dropout: float = 0.05,
        prefer_cuda: bool = True,
        config: Optional[C2FModelConfig] = None,
    ) -> None:
        import torch  # type: ignore

        if config is not None:
            cfg_obj = config
        else:
            cfg_obj = C2FModelConfig(
                voxel_size_m=voxel_size_m,
                d_model=d_model,
                nhead=nhead,
                num_blocks=num_blocks,
                d_pair=d_pair,
                d_fine=d_fine,
                max_src_sp=max_src_sp,
                max_dst_sp=max_dst_sp,
                k_subpts=k_subpts,
                sinkhorn_iters=sinkhorn_iters,
                dropout=dropout,
            )
        self.config = cfg_obj
        self.cfg = cfg_obj.to_dict()
        self.device = torch.device("cuda:0" if (prefer_cuda and torch.cuda.is_available()) else "cpu")
        self.model = SemanticGeoTransformerC2F(cfg_obj).to(self.device)
        self.train_history: List[Dict[str, float]] = []
        self.train_stats: Dict[str, object] = {}

    def register_single(
        self,
        local_xy: np.ndarray,
        local_lbl: np.ndarray,
        global_xy: np.ndarray,
        global_lbl: np.ndarray,
        coarse_gps_T: Optional[np.ndarray] = None,
        use_bf16: bool = True,
        use_fp16: bool = False,
        top_k_correspondences: int = 64,
        use_fine_kabsch_seed: bool = True,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Single-pair C2F registration returning (T_align_4x4, fitness, rmse_m, latency_ms)."""
        import torch  # type: ignore

        vs = self.cfg["voxel_size_m"]
        ks = self.cfg["k_subpts"]
        src_sp = extract_c2f_superpoints(local_xy, local_lbl, vs, self.cfg["max_src_sp"], ks)
        dst_sp = extract_c2f_superpoints(global_xy, global_lbl, vs, self.cfg["max_dst_sp"], ks)
        if len(src_sp.coords_xy) < 3 or len(dst_sp.coords_xy) < 3:
            fb = coarse_gps_T.copy() if coarse_gps_T is not None else np.eye(4, dtype=np.float64)
            return fb, 0.0, float("inf"), 0.0

        t0 = time.perf_counter()
        tensors = collate_c2f_batch(
            [(src_sp, dst_sp)],
            max_s=max(len(src_sp.coords_xy), 1),
            max_d=max(len(dst_sp.coords_xy), 1),
            k_subpts=ks,
            device=self.device,
        )
        amp_dtype = torch.float16 if use_fp16 else torch.bfloat16
        amp_ok = bool((use_bf16 or use_fp16) and self.device.type == "cuda")
        self.model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_ok):
            out = self.model(*tensors)

        ns, nd = len(src_sp.coords_xy), len(dst_sp.coords_xy)
        ot = out["ot_probs"][0, :ns, :nd].float().detach().cpu().numpy()

        extra_seeds: List[np.ndarray] = []
        if use_fine_kabsch_seed:
            # Fine-level sub-point weighted Kabsch seed from top-24 coarse OT matches
            sem_compat = src_sp.sem_probs @ dst_sp.sem_probs.T
            ot_f = np.where(sem_compat > 0.25, ot, 0.0)
            row_best_j = np.argmax(ot_f, axis=1)
            row_best_p = ot_f[np.arange(ns), row_best_j]
            top_rows = np.argsort(-row_best_p)[: min(24, ns)]
            top_rows = [int(i) for i in top_rows if row_best_p[i] > 0.06]
            if len(top_rows) >= 3:
                ti = torch.tensor(top_rows, device=self.device, dtype=torch.long)
                tj = torch.tensor([int(row_best_j[i]) for i in top_rows], device=self.device, dtype=torch.long)
                fs_p = out["fine_s"][0, ti]  # (K_c, K_sub, d_fine)
                fd_p = out["fine_d"][0, tj]
                f_sim = torch.bmm(fs_p, fd_p.transpose(1, 2)).float().cpu().numpy()
                s_xy_f, d_xy_f, w_f = [], [], []
                for ci, (si, dj) in enumerate(zip(top_rows, [int(row_best_j[i]) for i in top_rows])):
                    sm_i = src_sp.sub_mask[si]
                    dm_j = dst_sp.sub_mask[dj]
                    if not (np.any(sm_i) and np.any(dm_j)):
                        continue
                    mat = f_sim[ci]
                    mat = np.where(sm_i[:, None] & dm_j[None, :], mat, -1e4)
                    # Best mutual sub-point match per valid src sub-point
                    for p_i in np.flatnonzero(sm_i):
                        q_j = int(np.argmax(mat[p_i]))
                        if mat[p_i, q_j] > 0.15:
                            s_xy_f.append(src_sp.sub_xy[si, p_i])
                            d_xy_f.append(dst_sp.sub_xy[dj, q_j])
                            w_f.append(float(row_best_p[si] * max(mat[p_i, q_j], 0.05)))
                if len(s_xy_f) >= 4:
                    Rf, tf = se2_kabsch_2d_np(np.asarray(s_xy_f, dtype=np.float64), np.asarray(d_xy_f, dtype=np.float64), np.asarray(w_f))
                    Tf = matrix_from_rt_2d(Rf, tf)
                    if coarse_gps_T is None or (yaw_diff_deg(Rf, coarse_gps_T[:2, :2]) <= 55.0 and np.linalg.norm(tf - coarse_gps_T[:2, 3]) <= 12.0):
                        extra_seeds.append(Tf)

            Rc = out["R_coarse"][0].float().cpu().numpy()
            tc = out["t_coarse"][0].float().cpu().numpy()
            Tc = matrix_from_rt_2d(Rc, tc)
            if coarse_gps_T is None or (yaw_diff_deg(Rc, coarse_gps_T[:2, :2]) <= 55.0 and np.linalg.norm(tc - coarse_gps_T[:2, 3]) <= 12.0):
                extra_seeds.append(Tc)

        sem_compat = src_sp.sem_probs @ dst_sp.sem_probs.T
        m_filt = np.where(sem_compat > 0.25, ot, 0.0)
        row_max = np.maximum(m_filt.max(axis=1, keepdims=True), 1e-8)
        col_max = np.maximum(m_filt.max(axis=0, keepdims=True), 1e-8)
        mutual = (m_filt >= 0.65 * row_max) & (m_filt >= 0.65 * col_max)
        score_mat = np.where(mutual, m_filt * 1.6, m_filt)

        cand_s, cand_d, cand_sc = [], [], []
        for i in range(ns):
            k_j = 3 if src_sp.dominant_label[i] != LBL_LANE_LINE else 2
            top_js = np.argsort(-score_mat[i])[:k_j]
            for j in top_js:
                sc = float(score_mat[i, j])
                if sc > 1e-5:
                    cand_s.append(i)
                    cand_d.append(int(j))
                    cand_sc.append(sc)
        if len(cand_sc) < 6:
            flat_idx = np.argsort(-ot.ravel())[: min(top_k_correspondences, ot.size)]
            cand_s = [int(k // nd) for k in flat_idx]
            cand_d = [int(k % nd) for k in flat_idx]
            cand_sc = [float(ot.ravel()[k]) for k in flat_idx]

        cand_distinct = np.array([src_sp.dominant_label[s] != LBL_LANE_LINE for s in cand_s], dtype=bool)
        order = np.lexsort((-np.asarray(cand_sc, dtype=np.float32), ~cand_distinct))[: max(top_k_correspondences, 68)]
        corr_s = np.asarray([cand_s[i] for i in order], dtype=int)
        corr_d = np.asarray([cand_d[i] for i in order], dtype=int)
        corr_sc = np.asarray([cand_sc[i] for i in order], dtype=np.float32)

        T_est, fitness, rmse = c2f_lgr_from_correspondences(
            src_sp,
            dst_sp,
            corr_s,
            corr_d,
            corr_sc,
            coarse_gps_T=coarse_gps_T,
            extra_seed_Ts=extra_seeds,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return T_est, fitness, rmse, float(ms)

    def save_checkpoint(self, path: str | Path) -> None:
        import torch  # type: ignore

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": "SemanticGeoTransformerC2F",
                "config": self.cfg,
                "state_dict": self.model.state_dict(),
                "train_history": self.train_history,
                "train_stats": self.train_stats,
            },
            p,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path, prefer_cuda: bool = True) -> "SemanticGeoTransformerC2FRunner":
        import torch  # type: ignore

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        runner = cls(**cfg, prefer_cuda=prefer_cuda)
        runner.model.load_state_dict(ckpt["state_dict"])
        runner.train_history = list(ckpt.get("train_history", []))
        runner.train_stats = dict(ckpt.get("train_stats", {}))
        runner.model.eval()
        return runner
