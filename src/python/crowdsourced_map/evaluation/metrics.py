"""Quantitative metrics for L2-B topology (5m ADE/MDE, P/R/F1) and L2-A storage (KB/km)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Set, Tuple

import numpy as np


@dataclass(frozen=True)
class TrajectoryErrorMetrics:
    """Average and Maximum Displacement Error computed at fixed arc-length intervals."""

    ade_m: float
    mde_m: float
    num_samples: int


@dataclass(frozen=True)
class TopologyPrMetrics:
    """Precision, Recall, and F1 over directed intersection connectivity edges."""

    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int


def resample_trajectory_by_interval(
    points_xy: np.ndarray,
    interval_m: float = 5.0,
) -> np.ndarray:
    """Resample a 2D polyline at uniform ``interval_m`` spacing (default 5m)."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"Expected (N, >=2) array, got {pts.shape}")
    pts2 = pts[:, :2]
    if len(pts2) < 2:
        return pts2.copy()

    diffs = np.diff(pts2, axis=0)
    seg_len = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if total < 1e-6:
        return pts2[:1].copy()

    sample_s = np.arange(0.0, total, interval_m)
    if len(sample_s) == 0 or abs(sample_s[-1] - total) > 1e-6:
        sample_s = np.append(sample_s, total)
    xs = np.interp(sample_s, cum, pts2[:, 0])
    ys = np.interp(sample_s, cum, pts2[:, 1])
    return np.column_stack([xs, ys])


def compute_ade_mde_5m(
    pred_xy: np.ndarray,
    gt_xy: np.ndarray,
    interval_m: float = 5.0,
) -> TrajectoryErrorMetrics:
    """Compute ADE and MDE after resampling both trajectories every 5 meters."""
    pred_r = resample_trajectory_by_interval(pred_xy, interval_m=interval_m)
    gt_r = resample_trajectory_by_interval(gt_xy, interval_m=interval_m)
    n = min(len(pred_r), len(gt_r))
    if n == 0:
        return TrajectoryErrorMetrics(ade_m=0.0, mde_m=0.0, num_samples=0)

    # Point-to-curve distance check fallback vs index-aligned distance when lengths match.
    if len(pred_r) == len(gt_r):
        dists = np.linalg.norm(pred_r - gt_r, axis=1)
    else:
        dists = np.array(
            [float(np.min(np.linalg.norm(gt_r - p, axis=1))) for p in pred_r],
            dtype=np.float64,
        )
    return TrajectoryErrorMetrics(
        ade_m=float(np.mean(dists)),
        mde_m=float(np.max(dists)),
        num_samples=len(dists),
    )


def compute_topology_precision_recall(
    pred_edges: Iterable[Tuple[int, int]] | Iterable[str],
    gt_edges: Iterable[Tuple[int, int]] | Iterable[str],
) -> TopologyPrMetrics:
    """Compute Precision, Recall, and F1 over predicted vs ground-truth directed edges."""
    pred_set: Set[object] = set(pred_edges)
    gt_set: Set[object] = set(gt_edges)
    tp = len(pred_set & gt_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return TopologyPrMetrics(
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        tp=tp,
        fp=fp,
        fn=fn,
    )


def compute_compression_kb_per_km(encoded_bytes: int, road_length_m: float) -> float:
    """Compute map storage efficiency in KB/km (lightweight contour budget: <= 36 KB/km)."""
    if road_length_m <= 0.0:
        raise ValueError("road_length_m must be positive.")
    kilometers = road_length_m / 1000.0
    kilobytes = encoded_bytes / 1024.0
    return float(kilobytes / kilometers)
