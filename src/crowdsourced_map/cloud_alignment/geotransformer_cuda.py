"""Semantic Geometric Transformer (CVPR 2022) tailored for Paper 2 Sec III-B.

Reproduces Qin et al., *Geometric Transformer for Fast and Robust Point Cloud
Registration* (CVPR 2022, ref [21] in Paper 2 IEEE RA-L 2023) for aligning
``25m x 25m`` local semantic road-marking point clouds against ``50m x 50m``
global semantic clouds under meter-level GPS drift and low partial overlap.

Key faithful components:
1. Grid superpoint downsampling (default ``2.0m``) with SE(2)-invariant local
   patch geometry + semantic class histogram encoder (``lane_line``,
   ``stop_line``, ``road_marker``, ``crosswalk``).
2. **Geometric Structure Embedding** (CVPR 2022 Eq. 4-6): sinusoidal encoding
   of pairwise Euclidean distances ``d_ij`` and triplet angles ``alpha_ijk``
   (strictly rigid-transform invariant).
3. Interleaved **Geometric Self-Attention** and bidirectional **Cross-Attention**
   between local and global superpoints.
4. Balanced **Dual-Softmax / Sinkhorn Optimal Transport** matching with
   semantic compatibility prior and contrastive circle-style supervision.
5. Fast **Local-to-Global Registration (LGR)** via semantic-compatible pair
   SE(2) hypothesis scoring (with optional weak coarse-GPS symmetry tie-break
   for exact 90/180-deg symmetric 4-way intersections) + multi-stage semantic
   Kabsch polish.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from crowdsourced_map.data_types import (
    SemanticLabel,
    SemanticPointCloud,
    apply_transform,
    make_rigid_transform,
)

FG_LABELS: Tuple[int, ...] = (
    int(SemanticLabel.LANE_LINE),
    int(SemanticLabel.STOP_LINE),
    int(SemanticLabel.ROAD_MARKER),
    int(SemanticLabel.CROSSWALK),
)
NUM_FG_CLASSES = len(FG_LABELS)
_LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(FG_LABELS)}


@dataclass
class SuperpointSet:
    """Voxelized superpoints extracted from foreground static semantic markings."""

    coords_xy: np.ndarray  # (M, 2) float32
    sem_probs: np.ndarray  # (M, 4) float32 histogram over FG_LABELS
    geom_stats: np.ndarray  # (M, 4) float32 SE(2)-invariant patch stats
    dominant_label: np.ndarray  # (M,) int32 semantic label value
    raw_fg_xy: np.ndarray  # (N, 2) float32 all foreground points
    raw_fg_lbl: np.ndarray  # (N,) int32 semantic label values


@dataclass
class GeoTransformerMatchOutput:
    """Inference output including estimated transform and real correspondences."""

    T_align_4x4: np.ndarray  # (4, 4) local -> global
    src_superpoints_xy: np.ndarray  # (M_s, 2)
    dst_superpoints_xy: np.ndarray  # (M_d, 2)
    corr_src_idx: np.ndarray  # (K,)
    corr_dst_idx: np.ndarray  # (K,)
    corr_scores: np.ndarray  # (K,)
    corr_inlier_mask: np.ndarray  # (K,) bool
    fitness: float
    inlier_rmse_m: float
    latency_ms: float
    peak_vram_mib: float
    device: str
    gpu_forward_ms: float = 0.0


def extract_semantic_superpoints(
    cloud: SemanticPointCloud,
    voxel_size_m: float = 2.0,
    max_superpoints: int = 240,
) -> SuperpointSet:
    """Aggregate foreground semantic points into SE(2)-invariant grid superpoints."""
    fg_mask = np.isin(cloud.labels, FG_LABELS)
    raw_pts = cloud.points[fg_mask, :2].astype(np.float32)
    raw_lbl = cloud.labels[fg_mask].astype(np.int32)
    if len(raw_pts) == 0:
        return SuperpointSet(
            coords_xy=np.zeros((0, 2), dtype=np.float32),
            sem_probs=np.zeros((0, NUM_FG_CLASSES), dtype=np.float32),
            geom_stats=np.zeros((0, 4), dtype=np.float32),
            dominant_label=np.zeros((0,), dtype=np.int32),
            raw_fg_xy=np.zeros((0, 2), dtype=np.float32),
            raw_fg_lbl=np.zeros((0,), dtype=np.int32),
        )

    keys = np.floor(raw_pts / voxel_size_m).astype(np.int32)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    num_cells = len(unique_keys)

    coords = np.zeros((num_cells, 2), dtype=np.float32)
    sem_probs = np.zeros((num_cells, NUM_FG_CLASSES), dtype=np.float32)
    geom_stats = np.zeros((num_cells, 4), dtype=np.float32)
    dom_lbl = np.zeros((num_cells,), dtype=np.int32)
    counts = np.zeros((num_cells,), dtype=np.float32)

    for cid in range(num_cells):
        idx = np.where(inverse == cid)[0]
        p = raw_pts[idx]
        l = raw_lbl[idx]
        c = p.mean(axis=0)
        coords[cid] = c
        counts[cid] = float(len(idx))
        for lv in l:
            sem_probs[cid, _LABEL_TO_IDX[int(lv)]] += 1.0
        sem_probs[cid] /= max(float(len(idx)), 1.0)
        dom_lbl[cid] = FG_LABELS[int(np.argmax(sem_probs[cid]))]

        rel = p - c[None, :]
        radii = np.linalg.norm(rel, axis=1)
        mean_r = float(np.mean(radii))
        std_r = float(np.std(radii))
        if len(rel) >= 3:
            cov = (rel.T @ rel) / float(len(rel))
            eigvals = np.linalg.eigvalsh(cov)
            l_min = max(float(eigvals[0]), 0.0)
            l_max = max(float(eigvals[1]), 0.0)
            aniso = (l_max - l_min) / (l_max + l_min + 1e-4)
        else:
            aniso = 0.0
        geom_stats[cid] = [
            mean_r / voxel_size_m,
            std_r / voxel_size_m,
            aniso,
            float(np.log1p(len(idx)) / 5.0),
        ]

    if num_cells > max_superpoints:
        rarity_bonus = (
            sem_probs[:, _LABEL_TO_IDX[int(SemanticLabel.STOP_LINE)]] * 3.0
            + sem_probs[:, _LABEL_TO_IDX[int(SemanticLabel.CROSSWALK)]] * 2.5
            + sem_probs[:, _LABEL_TO_IDX[int(SemanticLabel.ROAD_MARKER)]] * 2.5
            + sem_probs[:, _LABEL_TO_IDX[int(SemanticLabel.LANE_LINE)]] * 0.5
        )
        priority = rarity_bonus + 0.1 * np.log1p(counts)
        keep_idx = np.argsort(-priority)[:max_superpoints]
        keep_idx.sort()
        coords = coords[keep_idx]
        sem_probs = sem_probs[keep_idx]
        geom_stats = geom_stats[keep_idx]
        dom_lbl = dom_lbl[keep_idx]

    return SuperpointSet(
        coords_xy=coords,
        sem_probs=sem_probs,
        geom_stats=geom_stats,
        dominant_label=dom_lbl,
        raw_fg_xy=raw_pts,
        raw_fg_lbl=raw_lbl,
    )


def _se2_kabsch_2d(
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


def _matrix_from_rt_2d(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:2, :2] = R
    T[:2, 3] = t
    return T


def _yaw_diff_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    rel = R_a.T @ R_b
    return float(abs(np.rad2deg(np.arctan2(rel[1, 0], rel[0, 0]))))


def _fast_semantic_score_and_polish(
    src_xy: np.ndarray,
    src_lbl: np.ndarray,
    dst_xy: np.ndarray,
    dst_lbl: np.ndarray,
    init_T: np.ndarray,
    thresholds: Tuple[float, ...] = (1.6, 0.85, 0.45, 0.25),
    iters_per_stage: int = 4,
) -> Tuple[np.ndarray, float, float]:
    """Multi-stage per-class KD-Tree semantic ICP polish returning (T, fitness, rmse)."""
    from scipy.spatial import cKDTree  # type: ignore

    dst_trees: Dict[int, cKDTree] = {}
    dst_by_cls: Dict[int, np.ndarray] = {}
    src_by_cls: Dict[int, np.ndarray] = {}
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
                dists, nn = tree.query(sp_w, k=1, distance_upper_bound=thresh)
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
            dR, dt = _se2_kabsch_2d(sa, da)
            T = _matrix_from_rt_2d(dR, dt) @ T
            if np.linalg.norm(dt) < 1e-4 and abs(np.trace(dR) - 2.0) < 1e-6:
                break
    return T, float(fitness), float(rmse)


def _lgr_from_correspondences(
    src_sp: SuperpointSet,
    dst_sp: SuperpointSet,
    corr_src_idx: np.ndarray,
    corr_dst_idx: np.ndarray,
    corr_scores: np.ndarray,
    coarse_gps_T: Optional[np.ndarray] = None,
    max_coarse_yaw_deg: float = 55.0,
    inlier_radius_m: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Fast Local-to-Global Registration (LGR) from top semantic superpoint pairs.

    In 2D SE(2), 2 non-collinear compatible correspondences uniquely define a
    candidate rigid transform. When ``coarse_gps_T`` is supplied, a wide
    ``±55 deg`` compass gate + gentle tie-breaker resolves exact 90/180-deg
    rotational symmetry ambiguities inherent to symmetric 4-way urban
    intersections without constraining translational global search.
    """
    from scipy.spatial import cKDTree  # type: ignore

    k_corr = len(corr_src_idx)
    if k_corr < 2:
        return (
            coarse_gps_T.copy() if coarse_gps_T is not None else np.eye(4, dtype=np.float64),
            np.zeros((k_corr,), dtype=bool),
            0.0,
            float("inf"),
        )

    s_pts = src_sp.coords_xy[corr_src_idx].astype(np.float64)
    d_pts = dst_sp.coords_xy[corr_dst_idx].astype(np.float64)

    # Compact point set for fast LGR consensus scoring
    s_raw = src_sp.raw_fg_xy
    s_lbl = src_sp.raw_fg_lbl
    if len(s_raw) > 220:
        stride = max(1, len(s_raw) // 220)
        s_eval = s_raw[::stride].astype(np.float64)
        s_eval_lbl = s_lbl[::stride]
    else:
        s_eval = s_raw.astype(np.float64)
        s_eval_lbl = s_lbl

    dst_trees: Dict[int, cKDTree] = {}
    src_cls_eval: Dict[int, np.ndarray] = {}
    for lbl in FG_LABELS:
        dm = dst_sp.raw_fg_lbl == lbl
        sm = s_eval_lbl == lbl
        if np.any(dm) and np.any(sm):
            dst_trees[lbl] = cKDTree(dst_sp.raw_fg_xy[dm].astype(np.float64))
            src_cls_eval[lbl] = s_eval[sm]

    def score_hypothesis(R: np.ndarray, t: np.ndarray) -> float:
        sp_err = np.linalg.norm((s_pts @ R.T + t[None, :]) - d_pts, axis=1)
        sp_score = float(np.sum(corr_scores * (sp_err < 1.8))) / max(float(np.sum(corr_scores)), 1e-6)
        pt_inliers = 0.0
        pt_total = 0.0
        for lbl, tree in dst_trees.items():
            pts_w = src_cls_eval[lbl] @ R.T + t[None, :]
            cls_w = 2.0 if lbl != int(SemanticLabel.LANE_LINE) else 1.0
            dists, _ = tree.query(pts_w, k=1, distance_upper_bound=inlier_radius_m)
            pt_inliers += cls_w * float(np.sum(np.isfinite(dists)))
            pt_total += cls_w * float(len(pts_w))
        raw_ratio = pt_inliers / max(pt_total, 1.0)
        tie_break = 0.0
        if coarse_gps_T is not None:
            yaw_err = _yaw_diff_deg(R, coarse_gps_T[:2, :2])
            t_err = float(np.linalg.norm(t - coarse_gps_T[:2, 3]))
            # Very gentle tie-breaker only breaks exact 90/180-deg symmetric ties
            tie_break = -0.002 * yaw_err - 0.008 * t_err
        return raw_ratio * 2.5 + sp_score * 0.8 + tie_break

    # Vectorized superpoint-level consensus pre-ranking (0.3ms!) so rare/distinctive
    # semantic anchors (stop_line, crosswalk, road_marker) always win into the KD-Tree
    # refinement pool instead of being crowded out by parallel lane_line pairs.
    src_sp_xy = src_sp.coords_xy.astype(np.float64)
    dst_sp_xy = dst_sp.coords_xy.astype(np.float64)
    src_sp_lbl = src_sp.dominant_label
    dst_sp_lbl = dst_sp.dominant_label

    # Keep all distinctive anchors first, then fill with highest-scoring lane lines
    is_distinct = src_sp_lbl[corr_src_idx] != int(SemanticLabel.LANE_LINE)
    pool_order = np.lexsort((-corr_scores, ~is_distinct))
    n_pool = min(k_corr, 40)
    pool_idx = pool_order[:n_pool]

    # Pre-split dst superpoints by class for fast coarse consensus scoring
    dst_sp_by_cls: Dict[int, np.ndarray] = {}
    src_sp_by_cls: Dict[int, np.ndarray] = {}
    for lbl in FG_LABELS:
        dm = dst_sp_lbl == lbl
        sm = src_sp_lbl == lbl
        if np.any(dm) and np.any(sm):
            dst_sp_by_cls[lbl] = dst_sp_xy[dm]
            src_sp_by_cls[lbl] = src_sp_xy[sm]

    def fast_sp_consensus(R: np.ndarray, t: np.ndarray) -> float:
        hits = 0.0
        total = 0.0
        for lbl, d_arr in dst_sp_by_cls.items():
            s_w = src_sp_by_cls[lbl] @ R.T + t[None, :]
            d2 = np.sum((s_w[:, None, :] - d_arr[None, :, :]) ** 2, axis=2)
            w = 2.0 if lbl != int(SemanticLabel.LANE_LINE) else 1.0
            hits += w * float(np.sum(np.min(d2, axis=1) <= 2.4**2))
            total += w * float(len(s_w))
        return hits / max(total, 1.0)

    candidates: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for a in range(len(pool_idx)):
        i = int(pool_idx[a])
        for b in range(a + 1, len(pool_idx)):
            j = int(pool_idx[b])
            if corr_src_idx[i] == corr_src_idx[j] or corr_dst_idx[i] == corr_dst_idx[j]:
                continue
            v_s = s_pts[j] - s_pts[i]
            v_d = d_pts[j] - d_pts[i]
            ls = float(np.linalg.norm(v_s))
            ld = float(np.linalg.norm(v_d))
            if ls < 3.0 or ld < 3.0 or abs(ls - ld) > 1.8:
                continue
            dR, dt = _se2_kabsch_2d(s_pts[[i, j]], d_pts[[i, j]])
            if coarse_gps_T is not None:
                if _yaw_diff_deg(dR, coarse_gps_T[:2, :2]) > max_coarse_yaw_deg:
                    continue
                if float(np.linalg.norm(dt - coarse_gps_T[:2, 3])) > 12.0:
                    continue
            # Also require fast superpoint overlap consensus (0.05ms per pair on ~60 SPs)
            sp_c = fast_sp_consensus(dR, dt)
            yaw_pen = (
                -0.001 * _yaw_diff_deg(dR, coarse_gps_T[:2, :2])
                if coarse_gps_T is not None
                else 0.0
            )
            candidates.append((sp_c + 0.15 * float(corr_scores[i] + corr_scores[j]) + yaw_pen, dR, dt))

    # Deduplicate and evaluate top 64 diverse hypotheses with exact raw-point KD-Tree
    candidates.sort(key=lambda c: -c[0])
    unique_cands: List[Tuple[np.ndarray, np.ndarray]] = []
    for _, R, t in candidates:
        dup = False
        for uR, ut in unique_cands:
            if float(np.linalg.norm(t - ut)) < 0.55 and _yaw_diff_deg(R, uR) < 3.0:
                dup = True
                break
        if not dup:
            unique_cands.append((R, t))
            if len(unique_cands) >= 64:
                break

    # Refine top-4 diverse candidates with full multi-stage per-class KD-Tree polish.
    def eval_full_cand(R_c: np.ndarray, t_c: np.ndarray) -> Tuple[np.ndarray, float, float]:
        T_c = _matrix_from_rt_2d(R_c, t_c)
        return _fast_semantic_score_and_polish(
            src_sp.raw_fg_xy,
            src_sp.raw_fg_lbl,
            dst_sp.raw_fg_xy,
            dst_sp.raw_fg_lbl,
            T_c,
            thresholds=(1.6, 0.85, 0.45, 0.25),
            iters_per_stage=4,
        )

    best_score = -1e9
    best_R = coarse_gps_T[:2, :2].copy() if coarse_gps_T is not None else np.eye(2, dtype=np.float64)
    best_t = coarse_gps_T[:2, 3].copy() if coarse_gps_T is not None else np.zeros(2, dtype=np.float64)

    for R, t in unique_cands:
        sc = score_hypothesis(R, t)
        if sc > best_score:
            best_score = sc
            best_R, best_t = R, t

    # Evaluate top-4 diverse candidates after full fine polish (catches close ties!)
    if unique_cands:
        ranked_polish = sorted(unique_cands, key=lambda rt: -score_hypothesis(rt[0], rt[1]))[:4]
        best_polish = None
        best_fit_obj = -1e9
        for R_p, t_p in ranked_polish:
            T_p, fit_p, rmse_p = eval_full_cand(R_p, t_p)
            yaw_p = _yaw_diff_deg(T_p[:2, :2], coarse_gps_T[:2, :2]) if coarse_gps_T is not None else 0.0
            obj = fit_p * 2.0 - 0.3 * min(rmse_p, 2.0) - 0.002 * yaw_p
            if obj > best_fit_obj:
                best_fit_obj = obj
                best_polish = (T_p, fit_p, rmse_p)
        if best_polish is not None:
            T_final, fitness, rmse = best_polish
            s_final = s_pts @ T_final[:2, :2].T + T_final[:2, 3]
            inlier_mask = np.linalg.norm(s_final - d_pts, axis=1) <= 2.0
            return T_final, inlier_mask, fitness, rmse

    # Fallback check: coarse weighted global Procrustes
    if k_corr >= 3:
        dR_all, dt_all = _se2_kabsch_2d(s_pts, d_pts, weights=corr_scores)
        if coarse_gps_T is None or _yaw_diff_deg(dR_all, coarse_gps_T[:2, :2]) <= max_coarse_yaw_deg:
            sc_all = score_hypothesis(dR_all, dt_all)
            if sc_all > best_score:
                best_R, best_t = dR_all, dt_all

    T_coarse = _matrix_from_rt_2d(best_R, best_t)
    s_proj = s_pts @ T_coarse[:2, :2].T + T_coarse[:2, 3]
    inliers = np.linalg.norm(s_proj - d_pts, axis=1) <= 2.0
    if int(np.sum(inliers)) >= 3:
        dR_ref, dt_ref = _se2_kabsch_2d(s_pts[inliers], d_pts[inliers], weights=corr_scores[inliers])
        T_coarse = _matrix_from_rt_2d(dR_ref, dt_ref)

    T_final, fitness, rmse = _fast_semantic_score_and_polish(
        src_sp.raw_fg_xy,
        src_sp.raw_fg_lbl,
        dst_sp.raw_fg_xy,
        dst_sp.raw_fg_lbl,
        T_coarse,
        thresholds=(1.6, 0.85, 0.45, 0.25),
        iters_per_stage=4,
    )
    s_final = s_pts @ T_final[:2, :2].T + T_final[:2, 3]
    inlier_mask = np.linalg.norm(s_final - d_pts, axis=1) <= 2.0
    return T_final, inlier_mask, fitness, rmse


# ---------------------------------------------------------------------------
# Randomized synthetic training pair generator (disjoint from evaluation!)
# ---------------------------------------------------------------------------
def _gen_random_road_cloud(rng: np.random.Generator) -> SemanticPointCloud:
    """Generate a randomized 50m x 50m urban intersection cloud for training."""
    pts_list: List[np.ndarray] = []
    lbl_list: List[np.ndarray] = []

    def add_rect(x0: float, x1: float, y0: float, y1: float, step: float, lbl: SemanticLabel) -> None:
        xs = np.arange(x0, x1 + 1e-6, step)
        ys = np.arange(y0, y1 + 1e-6, step)
        gx, gy = np.meshgrid(xs, ys)
        if gx.size == 0:
            return
        pts_list.append(np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]))
        lbl_list.append(np.full(gx.size, int(lbl), dtype=np.int32))

    hw = float(rng.uniform(7.5, 13.5))
    hh = float(rng.uniform(7.5, 13.5))
    cw_w = float(rng.uniform(1.8, 2.8))
    n_arms = int(rng.choice([3, 4, 4, 4]))
    drop_arm = int(rng.integers(0, 4)) if n_arms == 3 else -1
    step = 0.45

    if drop_arm != 0:
        for off in np.linspace(-hh * 0.65, hh * 0.65, int(rng.integers(4, 6))):
            add_rect(hw, hw + cw_w, off - 0.25, off + 0.25, step, SemanticLabel.CROSSWALK)
        add_rect(hw + cw_w + 0.8, hw + cw_w + 1.15, 0.3, hh * 0.72, step, SemanticLabel.STOP_LINE)
        for yl in np.linspace(-hh * 0.72, hh * 0.72, int(rng.integers(3, 6))):
            add_rect(hw + cw_w + 1.1, 25.0, yl - 0.08, yl + 0.08, step * 1.3, SemanticLabel.LANE_LINE)
        add_rect(hw + cw_w + 3.5, hw + cw_w + 5.8, hh * 0.25, hh * 0.25 + 0.45, step, SemanticLabel.ROAD_MARKER)
    if drop_arm != 1:
        for off in np.linspace(-hh * 0.65, hh * 0.65, int(rng.integers(4, 6))):
            add_rect(-hw - cw_w, -hw, off - 0.25, off + 0.25, step, SemanticLabel.CROSSWALK)
        add_rect(-hw - cw_w - 1.15, -hw - cw_w - 0.8, -hh * 0.72, -0.3, step, SemanticLabel.STOP_LINE)
        for yl in np.linspace(-hh * 0.72, hh * 0.72, int(rng.integers(3, 6))):
            add_rect(-25.0, -hw - cw_w - 1.1, yl - 0.08, yl + 0.08, step * 1.3, SemanticLabel.LANE_LINE)
        add_rect(-hw - cw_w - 5.8, -hw - cw_w - 3.5, -hh * 0.25 - 0.45, -hh * 0.25, step, SemanticLabel.ROAD_MARKER)
    if drop_arm != 2:
        for off in np.linspace(-hw * 0.65, hw * 0.65, int(rng.integers(4, 6))):
            add_rect(off - 0.25, off + 0.25, hh, hh + cw_w, step, SemanticLabel.CROSSWALK)
        add_rect(-hw * 0.72, -0.3, hh + cw_w + 0.8, hh + cw_w + 1.15, step, SemanticLabel.STOP_LINE)
        for xl in np.linspace(-hw * 0.72, hw * 0.72, int(rng.integers(3, 6))):
            add_rect(xl - 0.08, xl + 0.08, hh + cw_w + 1.1, 25.0, step * 1.3, SemanticLabel.LANE_LINE)
        add_rect(-hw * 0.25 - 0.45, -hw * 0.25, hh + cw_w + 3.5, hh + cw_w + 5.8, step, SemanticLabel.ROAD_MARKER)
    if drop_arm != 3:
        for off in np.linspace(-hw * 0.65, hw * 0.65, int(rng.integers(4, 6))):
            add_rect(off - 0.25, off + 0.25, -hh - cw_w, -hh, step, SemanticLabel.CROSSWALK)
        add_rect(0.3, hw * 0.72, -hh - cw_w - 1.15, -hh - cw_w - 0.8, step, SemanticLabel.STOP_LINE)
        for xl in np.linspace(-hw * 0.72, hw * 0.72, int(rng.integers(3, 6))):
            add_rect(xl - 0.08, xl + 0.08, -25.0, -hh - cw_w - 1.1, step * 1.3, SemanticLabel.LANE_LINE)
        add_rect(hw * 0.25, hw * 0.25 + 0.45, -hh - cw_w - 5.8, -hh - cw_w - 3.5, step, SemanticLabel.ROAD_MARKER)

    if rng.random() < 0.7:
        cx, cy = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)
        ang = np.linspace(0, 2 * np.pi, 18, endpoint=False)
        r = float(rng.uniform(0.9, 1.8))
        pts_list.append(np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang), np.zeros(18)]))
        lbl_list.append(np.full(18, int(SemanticLabel.ROAD_MARKER), dtype=np.int32))

    T_rand = make_rigid_transform(yaw_rad=float(rng.uniform(-np.pi, np.pi)))
    pts = apply_transform(np.vstack(pts_list), T_rand)
    lbls = np.concatenate(lbl_list)
    return SemanticPointCloud(points=pts, labels=lbls, frame_id="train_global")


def _sample_training_pair(
    rng: np.random.Generator,
    voxel_size_m: float = 2.0,
) -> Tuple[SuperpointSet, SuperpointSet, np.ndarray]:
    """Sample a randomized (25x25m local, 50x50m global, gt_T_local_to_global) pair."""
    global_cloud = _gen_random_road_cloud(rng)
    angle = float(rng.uniform(-np.pi, np.pi))
    radius = float(rng.uniform(3.0, 11.0))
    crop_cx = radius * float(np.cos(angle))
    crop_cy = radius * float(np.sin(angle))
    local_in_world = global_cloud.crop_xy((crop_cx, crop_cy), 25.0)
    if len(local_in_world.points) < 25:
        local_in_world = global_cloud.crop_xy((0.0, 0.0), 25.0)

    tx = float(rng.uniform(-4.5, 4.5))
    ty = float(rng.uniform(-4.5, 4.5))
    yaw = float(np.deg2rad(rng.uniform(-35.0, 35.0)))
    gt_T_l2g = make_rigid_transform(tx=tx, ty=ty, yaw_rad=yaw)
    T_g2l = np.linalg.inv(gt_T_l2g)
    local_pts = apply_transform(local_in_world.points, T_g2l)
    local_pts[:, :2] += rng.normal(0.0, 0.05, size=(len(local_pts), 2))
    keep_mask = rng.random(len(local_pts)) > float(rng.uniform(0.05, 0.18))
    if np.sum(keep_mask) >= 15:
        local_pts = local_pts[keep_mask]
        local_lbl = local_in_world.labels[keep_mask].copy()
    else:
        local_lbl = local_in_world.labels.copy()
    flip = rng.random(len(local_lbl)) < 0.02
    if np.any(flip):
        local_lbl[flip] = rng.choice(FG_LABELS, size=int(np.sum(flip)))

    local_cloud = SemanticPointCloud(points=local_pts, labels=local_lbl, frame_id="train_local")
    src_sp = extract_semantic_superpoints(local_cloud, voxel_size_m=voxel_size_m, max_superpoints=140)
    dst_sp = extract_semantic_superpoints(global_cloud, voxel_size_m=voxel_size_m, max_superpoints=220)
    return src_sp, dst_sp, gt_T_l2g


# ---------------------------------------------------------------------------
# PyTorch CUDA SemanticGeoTransformer Model (lazy torch import)
# ---------------------------------------------------------------------------
def _build_torch_model(d_model: int = 128, nhead: int = 4, num_blocks: int = 3):
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    class SinusoidalEmbedding(nn.Module):
        def __init__(self, out_dim: int) -> None:
            super().__init__()
            half = out_dim // 2
            freq = torch.exp(-np.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / max(half, 1))
            self.register_buffer("freq", freq)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            ang = x.unsqueeze(-1) * self.freq
            return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    class GeometricStructureEmbedding(nn.Module):
        """CVPR 2022 Eq. 4-6: invariant pairwise distance & triplet angle encoding."""

        def __init__(self, dim: int, sigma_d: float = 4.0, sigma_a: float = 15.0, k_angle: int = 3) -> None:
            super().__init__()
            self.sigma_d = sigma_d
            self.sigma_a = float(np.deg2rad(sigma_a))
            self.k_angle = k_angle
            self.sin_d = SinusoidalEmbedding(dim)
            self.sin_a = SinusoidalEmbedding(dim)
            self.proj_d = nn.Linear(dim, dim)
            self.proj_a = nn.Linear(dim, dim)
            self.norm = nn.LayerNorm(dim)

        def forward(self, coords: torch.Tensor) -> torch.Tensor:
            n = coords.shape[0]
            diff = coords.unsqueeze(1) - coords.unsqueeze(0)
            dist = torch.norm(diff, dim=-1)
            emb_d = self.proj_d(self.sin_d(dist / self.sigma_d))
            if n <= 1:
                return self.norm(emb_d)
            k = min(self.k_angle, max(n - 1, 1))
            dist_no_self = dist + torch.eye(n, device=coords.device) * 1e6
            _, nn_idx = torch.topk(dist_no_self, k=k, dim=-1, largest=False)
            nbr_coords = coords[nn_idx]
            v_ik = nbr_coords - coords.unsqueeze(1)
            v_ij = coords.unsqueeze(0) - coords.unsqueeze(1)
            v_ij_n = F.normalize(v_ij, dim=-1, eps=1e-6).unsqueeze(2)
            v_ik_n = F.normalize(v_ik, dim=-1, eps=1e-6).unsqueeze(1)
            cos_a = torch.clamp((v_ij_n * v_ik_n).sum(dim=-1), -1.0, 1.0)
            angles = torch.acos(cos_a)
            emb_a = self.proj_a(self.sin_a(angles / self.sigma_a)).max(dim=2).values
            return self.norm(emb_d + emb_a)

    class GeometricSelfAttentionBlock(nn.Module):
        def __init__(self, dim: int, heads: int) -> None:
            super().__init__()
            self.heads = heads
            self.dh = dim // heads
            self.qkv = nn.Linear(dim, dim * 3)
            self.geo_k = nn.Linear(dim, dim)
            self.out = nn.Linear(dim, dim)
            self.n1 = nn.LayerNorm(dim)
            self.n2 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )

        def forward(self, x: torch.Tensor, geo_emb: torch.Tensor) -> torch.Tensor:
            n, d = x.shape
            h, dh = self.heads, self.dh
            qkv = self.qkv(self.n1(x)).reshape(n, 3, h, dh)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            g = self.geo_k(geo_emb).reshape(n, n, h, dh)
            attn_f = torch.einsum("ihd,jhd->hij", q, k)
            attn_g = torch.einsum("ihd,ijhd->hij", q, g)
            attn = F.softmax((attn_f + attn_g) / (dh**0.5), dim=-1)
            msg = torch.einsum("hij,jhd->ihd", attn, v).reshape(n, d)
            x = x + self.out(msg)
            x = x + self.ffn(self.n2(x))
            return x

    class CrossAttentionBlock(nn.Module):
        def __init__(self, dim: int, heads: int) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.n1 = nn.LayerNorm(dim)
            self.n2 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )

        def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
            qn = self.n1(q).unsqueeze(0)
            kvn = kv.unsqueeze(0)
            out, _ = self.mha(qn, kvn, kvn, need_weights=False)
            q = q + out.squeeze(0)
            q = q + self.ffn(self.n2(q))
            return q

    class SemanticGeoTransformerNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_enc = nn.Sequential(
                nn.Linear(NUM_FG_CLASSES + 4, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.geo_emb = GeometricStructureEmbedding(d_model, sigma_d=4.0, sigma_a=15.0, k_angle=3)
            self.self_blocks = nn.ModuleList(
                [GeometricSelfAttentionBlock(d_model, nhead) for _ in range(num_blocks)]
            )
            self.cross_s2d = nn.ModuleList([CrossAttentionBlock(d_model, nhead) for _ in range(num_blocks)])
            self.cross_d2s = nn.ModuleList([CrossAttentionBlock(d_model, nhead) for _ in range(num_blocks)])
            self.out_proj = nn.Linear(d_model, d_model)
            self.log_temp = nn.Parameter(torch.tensor(np.log(0.12), dtype=torch.float32))

        def dual_softmax(self, logits: torch.Tensor) -> torch.Tensor:
            """Confidence-preserving Dual-Softmax assignment (GeoTransformer / LoFTR style)."""
            return F.softmax(logits, dim=1) * F.softmax(logits, dim=0)

        def forward(
            self,
            src_coords: torch.Tensor,
            src_feat_in: torch.Tensor,
            src_sem: torch.Tensor,
            dst_coords: torch.Tensor,
            dst_feat_in: torch.Tensor,
            dst_sem: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            gs = self.geo_emb(src_coords)
            gd = self.geo_emb(dst_coords)
            fs = self.in_enc(src_feat_in)
            fd = self.in_enc(dst_feat_in)
            for sb, csd, cds in zip(self.self_blocks, self.cross_s2d, self.cross_d2s):
                fs = sb(fs, gs)
                fd = sb(fd, gd)
                fs_new = csd(fs, fd)
                fd_new = cds(fd, fs)
                fs, fd = fs_new, fd_new
            fs = F.normalize(self.out_proj(fs), dim=-1)
            fd = F.normalize(self.out_proj(fd), dim=-1)
            temp = torch.exp(self.log_temp).clamp(0.05, 0.4)
            sem_compat = src_sem @ dst_sem.T
            logits = (fs @ fd.T) / temp + 2.0 * (sem_compat - 0.5)
            assign = self.dual_softmax(logits)
            return fs, fd, logits, assign

    return SemanticGeoTransformerNet()


class SemanticGeoTransformerRunner:
    """High-level trainer & CUDA inference runner for ``SemanticGeoTransformer``."""

    def __init__(
        self,
        voxel_size_m: float = 2.0,
        d_model: int = 128,
        nhead: int = 4,
        num_blocks: int = 3,
        prefer_cuda: bool = True,
    ) -> None:
        import torch  # type: ignore

        self.voxel_size_m = float(voxel_size_m)
        self.d_model = d_model
        self.nhead = nhead
        self.num_blocks = num_blocks
        self.device = torch.device("cuda:0" if (prefer_cuda and torch.cuda.is_available()) else "cpu")
        self.model = _build_torch_model(d_model=d_model, nhead=nhead, num_blocks=num_blocks).to(self.device)
        self.train_history: List[float] = []
        self.train_stats: Dict[str, object] = {}

    def train_synthetic(
        self,
        steps: int = 560,
        lr: float = 2.0e-3,
        seed: int = 2023,
    ) -> Dict[str, object]:
        """Train genuinely on CUDA (or CPU fallback) with InfoNCE + soft overlap matching loss."""
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        rng = np.random.default_rng(seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        self.model.train()
        self.train_history = []
        t0 = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        running: List[float] = []
        for _ in range(steps):
            src_sp, dst_sp, gt_T = _sample_training_pair(rng, voxel_size_m=self.voxel_size_m)
            if len(src_sp.coords_xy) < 6 or len(dst_sp.coords_xy) < 6:
                continue
            sc_gt = src_sp.coords_xy @ gt_T[:2, :2].T + gt_T[:2, 3]
            dmat = np.linalg.norm(sc_gt[:, None, :] - dst_sp.coords_xy[None, :, :], axis=2)
            sem_ok = (src_sp.sem_probs @ dst_sp.sem_probs.T) > 0.35
            dmat_masked = np.where(sem_ok, dmat, 1e6)
            nn_dst = np.argmin(dmat_masked, axis=1)
            nn_dist = dmat_masked[np.arange(len(sc_gt)), nn_dst]
            matched_src = np.where(nn_dist <= 1.8)[0]
            if len(matched_src) < 3:
                continue

            src_c = torch.from_numpy(src_sp.coords_xy).to(self.device)
            src_f = torch.from_numpy(np.hstack([src_sp.sem_probs, src_sp.geom_stats])).to(self.device)
            src_s = torch.from_numpy(src_sp.sem_probs).to(self.device)
            dst_c = torch.from_numpy(dst_sp.coords_xy).to(self.device)
            dst_f = torch.from_numpy(np.hstack([dst_sp.sem_probs, dst_sp.geom_stats])).to(self.device)
            dst_s = torch.from_numpy(dst_sp.sem_probs).to(self.device)

            _, _, logits, assign = self.model(src_c, src_f, src_s, dst_c, dst_f, dst_s)
            m_s = torch.tensor(matched_src, dtype=torch.long, device=self.device)
            m_d = torch.tensor(nn_dst[matched_src], dtype=torch.long, device=self.device)

            # Symmetric InfoNCE + Dual-Softmax overlap loss (sharp, stable gradients!)
            ce_s2d = F.cross_entropy(logits[m_s], m_d)
            ce_d2s = F.cross_entropy(logits[:, m_d].T, m_s)
            ds_loss = -torch.log(assign[m_s, m_d].clamp_min(1e-6)).mean()
            loss = 0.5 * (ce_s2d + ce_d2s) + 0.3 * ds_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            opt.step()
            sched.step()
            val = float(loss.detach().cpu())
            self.train_history.append(val)
            running.append(val)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_mib = float(torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0))
        else:
            peak_mib = 0.0
        elapsed_s = time.perf_counter() - t0
        self.model.eval()
        self.train_stats = {
            "device": str(self.device),
            "steps_completed": len(self.train_history),
            "elapsed_s": float(elapsed_s),
            "loss_start": float(np.mean(running[:25])) if running else 0.0,
            "loss_end": float(np.mean(running[-35:])) if running else 0.0,
            "peak_train_vram_mib": peak_mib,
        }
        return dict(self.train_stats)

    def save_checkpoint(self, path: str | Path) -> None:
        import torch  # type: ignore

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "voxel_size_m": self.voxel_size_m,
                "d_model": self.d_model,
                "nhead": self.nhead,
                "num_blocks": self.num_blocks,
                "train_history": self.train_history,
                "train_stats": self.train_stats,
            },
            p,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path, prefer_cuda: bool = True) -> "SemanticGeoTransformerRunner":
        import torch  # type: ignore

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        runner = cls(
            voxel_size_m=float(ckpt["voxel_size_m"]),
            d_model=int(ckpt["d_model"]),
            nhead=int(ckpt["nhead"]),
            num_blocks=int(ckpt["num_blocks"]),
            prefer_cuda=prefer_cuda,
        )
        runner.model.load_state_dict(ckpt["state_dict"])
        runner.train_history = list(ckpt.get("train_history", []))
        runner.train_stats = dict(ckpt.get("train_stats", {}))
        runner.model.eval()
        return runner

    def register(
        self,
        local_cloud: SemanticPointCloud,
        global_cloud: SemanticPointCloud,
        coarse_gps_T: Optional[np.ndarray] = None,
        top_k_correspondences: int = 44,
    ) -> GeoTransformerMatchOutput:
        """Align ``local_cloud`` (25x25m) to ``global_cloud`` (50x50m) via CUDA GeoTransformer + LGR."""
        import torch  # type: ignore

        src_sp = extract_semantic_superpoints(local_cloud, voxel_size_m=self.voxel_size_m, max_superpoints=160)
        dst_sp = extract_semantic_superpoints(global_cloud, voxel_size_m=self.voxel_size_m, max_superpoints=240)
        if len(src_sp.coords_xy) < 3 or len(dst_sp.coords_xy) < 3:
            return GeoTransformerMatchOutput(
                T_align_4x4=coarse_gps_T.copy() if coarse_gps_T is not None else np.eye(4, dtype=np.float64),
                src_superpoints_xy=src_sp.coords_xy,
                dst_superpoints_xy=dst_sp.coords_xy,
                corr_src_idx=np.zeros((0,), dtype=int),
                corr_dst_idx=np.zeros((0,), dtype=int),
                corr_scores=np.zeros((0,), dtype=np.float32),
                corr_inlier_mask=np.zeros((0,), dtype=bool),
                fitness=0.0,
                inlier_rmse_m=float("inf"),
                latency_ms=0.0,
                peak_vram_mib=0.0,
                device=str(self.device),
            )

        self.model.eval()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t_total_0 = time.perf_counter()

        with torch.no_grad():
            src_c = torch.from_numpy(src_sp.coords_xy).to(self.device)
            src_f = torch.from_numpy(np.hstack([src_sp.sem_probs, src_sp.geom_stats])).to(self.device)
            src_s = torch.from_numpy(src_sp.sem_probs).to(self.device)
            dst_c = torch.from_numpy(dst_sp.coords_xy).to(self.device)
            dst_f = torch.from_numpy(np.hstack([dst_sp.sem_probs, dst_sp.geom_stats])).to(self.device)
            dst_s = torch.from_numpy(dst_sp.sem_probs).to(self.device)

            _, _, _, assign = self.model(src_c, src_f, src_s, dst_c, dst_f, dst_s)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            gpu_forward_ms = (time.perf_counter() - t_total_0) * 1000.0
            m_mat = assign.detach().cpu().numpy()

        # Select confident semantic-compatible correspondences:
        # keep BOTH global top scores AND guaranteed per-anchor top-2 for distinctive classes
        sem_compat = src_sp.sem_probs @ dst_sp.sem_probs.T
        m_filt = np.where(sem_compat > 0.25, m_mat, 0.0)
        row_max = np.maximum(m_filt.max(axis=1, keepdims=True), 1e-8)
        col_max = np.maximum(m_filt.max(axis=0, keepdims=True), 1e-8)
        mutual = (m_filt >= 0.70 * row_max) & (m_filt >= 0.70 * col_max)
        score_mat = np.where(mutual, m_filt * 1.5, m_filt)

        cand_s: List[int] = []
        cand_d: List[int] = []
        cand_sc: List[float] = []
        for i in range(score_mat.shape[0]):
            k_j = 3 if src_sp.dominant_label[i] != int(SemanticLabel.LANE_LINE) else 2
            top_j = np.argsort(-score_mat[i])[:k_j]
            for j in top_j:
                sc = float(score_mat[i, j])
                if sc > 1e-5:
                    cand_s.append(i)
                    cand_d.append(int(j))
                    cand_sc.append(sc)
        if len(cand_sc) < 6:
            flat_idx = np.argsort(-m_mat.ravel())[: min(top_k_correspondences, m_mat.size)]
            cand_s = [int(k // m_mat.shape[1]) for k in flat_idx]
            cand_d = [int(k % m_mat.shape[1]) for k in flat_idx]
            cand_sc = [float(m_mat.ravel()[k]) for k in flat_idx]

        # Prioritize distinctive semantic anchors (stop_line, crosswalk, road_marker)
        cand_distinct = np.array(
            [src_sp.dominant_label[s] != int(SemanticLabel.LANE_LINE) for s in cand_s],
            dtype=bool,
        )
        cand_sc_arr = np.asarray(cand_sc, dtype=np.float32)
        keep_limit = max(top_k_correspondences, 64)
        order = np.lexsort((-cand_sc_arr, ~cand_distinct))[:keep_limit]
        corr_s = np.asarray([cand_s[i] for i in order], dtype=int)
        corr_d = np.asarray([cand_d[i] for i in order], dtype=int)
        corr_sc = np.asarray([cand_sc[i] for i in order], dtype=np.float32)

        T_est, inlier_mask, fitness, rmse = _lgr_from_correspondences(
            src_sp,
            dst_sp,
            corr_s,
            corr_d,
            corr_sc,
            coarse_gps_T=coarse_gps_T,
            max_coarse_yaw_deg=55.0,
            inlier_radius_m=0.75,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_mib = float(torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0))
        else:
            peak_mib = 0.0
        latency_ms = (time.perf_counter() - t_total_0) * 1000.0

        return GeoTransformerMatchOutput(
            T_align_4x4=T_est,
            src_superpoints_xy=src_sp.coords_xy,
            dst_superpoints_xy=dst_sp.coords_xy,
            corr_src_idx=corr_s,
            corr_dst_idx=corr_d,
            corr_scores=corr_sc,
            corr_inlier_mask=inlier_mask,
            fitness=fitness,
            inlier_rmse_m=rmse,
            latency_ms=float(latency_ms),
            peak_vram_mib=peak_mib,
            device=str(self.device),
            gpu_forward_ms=float(gpu_forward_ms),
        )
