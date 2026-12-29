"""Paper 2 Sec III-C (2): Traffic-flow truncation and MeanShift endpoint grouping.

1. Truncate every aligned vehicle trajectory using the Intersection Polygon:
   - Exact boundary crossing entry point -> start point (inward flow).
   - Exact boundary crossing exit point -> end point (outward flow).
2. Cluster start points into node set ``S`` and end points into node set ``E``
   via ``MeanShift(bandwidth=3.0)`` (3m lane-width prior, NO preset cluster count K).
3. Interview enhancement: optional heading-aware feature vector
   ``(x, y, w * cos_theta, w * sin_theta)`` to cleanly separate opposing or
   closely adjacent lanes (e.g., U-turn entry vs opposite exit lane).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np

from crowdsourced_map.data_types import IntersectionPolygon, Trajectory
from crowdsourced_map.topology.intersection_polygon import (
    points_in_polygon,
    segment_polygon_entry_exit,
)


@dataclass(frozen=True)
class FlowGroupingConfig:
    """Parameters for polygon truncation and MeanShift clustering."""

    meanshift_bandwidth_m: float = 3.0  # 3m lane-width prior (Paper 2 Sec III-C)
    use_heading_aware_clustering: bool = True
    heading_feature_weight: float = 1.5
    min_inside_points: int = 3
    use_exact_boundary_clip: bool = True


@dataclass
class TruncatedFlow:
    """Trajectory clipped to the interior/boundary of an Intersection Polygon."""

    trajectory: Trajectory
    start_xy: np.ndarray  # (2,)
    end_xy: np.ndarray  # (2,)
    start_heading_xy: np.ndarray  # (2,) unit vector
    end_heading_xy: np.ndarray  # (2,) unit vector


@dataclass
class GroupedFlows:
    """Result of MeanShift clustering on inward start points and outward end points."""

    truncated_flows: List[TruncatedFlow]
    start_labels: np.ndarray  # (F,) cluster id per truncated flow
    end_labels: np.ndarray  # (F,) cluster id per truncated flow
    start_nodes_xy: np.ndarray  # (M, 2)
    end_nodes_xy: np.ndarray  # (N, 2)
    start_headings_xy: np.ndarray  # (M, 2)
    end_headings_xy: np.ndarray  # (N, 2)


def _contiguous_inside_span(mask: np.ndarray) -> Tuple[int, int]:
    """Return [start, end_inclusive] indices of the longest contiguous True run."""
    best_len = 0
    best_span = (0, -1)
    cur_start = -1
    for i, val in enumerate(mask):
        if val and cur_start == -1:
            cur_start = i
        elif not val and cur_start != -1:
            run_len = i - cur_start
            if run_len > best_len:
                best_len = run_len
                best_span = (cur_start, i - 1)
            cur_start = -1
    if cur_start != -1:
        run_len = len(mask) - cur_start
        if run_len > best_len:
            best_span = (cur_start, len(mask) - 1)
    return best_span


def truncate_flows_by_polygon(
    trajectories: Iterable[Trajectory],
    polygon: IntersectionPolygon,
    min_inside_points: int = 3,
    use_exact_boundary_clip: bool = True,
) -> List[TruncatedFlow]:
    """Clip trajectories to their longest contiguous crossing inside ``polygon``."""
    truncated: List[TruncatedFlow] = []
    poly = polygon.vertices_xy
    for traj in trajectories:
        if len(traj.points) < min_inside_points:
            continue
        mask = points_in_polygon(traj.points[:, :2], poly)
        i_start, i_end_inc = _contiguous_inside_span(mask)
        if i_end_inc < i_start or (i_end_inc - i_start + 1) < min_inside_points:
            continue

        pts_clip = traj.points[i_start : i_end_inc + 1].copy()
        ts_clip = traj.timestamps[i_start : i_end_inc + 1].copy()

        if use_exact_boundary_clip:
            # Interpolate exact boundary crossing points for cleaner MeanShift ports
            if i_start > 0:
                p_out = traj.points[i_start - 1, :2]
                p_in = traj.points[i_start, :2]
                entry_xy = segment_polygon_entry_exit(p_out, p_in, poly)
                if entry_xy is not None and float(np.linalg.norm(entry_xy - pts_clip[0, :2])) > 1e-4:
                    seg_len = max(float(np.linalg.norm(p_in - p_out)), 1e-9)
                    alpha = float(np.linalg.norm(entry_xy - p_out) / seg_len)
                    z_e = traj.points[i_start - 1, 2] + alpha * (
                        traj.points[i_start, 2] - traj.points[i_start - 1, 2]
                    )
                    t_e = traj.timestamps[i_start - 1] + alpha * (
                        traj.timestamps[i_start] - traj.timestamps[i_start - 1]
                    )
                    pts_clip = np.vstack([np.array([[entry_xy[0], entry_xy[1], z_e]]), pts_clip])
                    ts_clip = np.concatenate([[t_e], ts_clip])
            if i_end_inc + 1 < len(traj.points):
                p_in = traj.points[i_end_inc, :2]
                p_out = traj.points[i_end_inc + 1, :2]
                exit_xy = segment_polygon_entry_exit(p_out, p_in, poly)
                if exit_xy is not None and float(np.linalg.norm(exit_xy - pts_clip[-1, :2])) > 1e-4:
                    seg_len = max(float(np.linalg.norm(p_out - p_in)), 1e-9)
                    alpha = float(np.linalg.norm(exit_xy - p_in) / seg_len)
                    z_x = traj.points[i_end_inc, 2] + alpha * (
                        traj.points[i_end_inc + 1, 2] - traj.points[i_end_inc, 2]
                    )
                    t_x = traj.timestamps[i_end_inc] + alpha * (
                        traj.timestamps[i_end_inc + 1] - traj.timestamps[i_end_inc]
                    )
                    pts_clip = np.vstack([pts_clip, np.array([[exit_xy[0], exit_xy[1], z_x]])])
                    ts_clip = np.concatenate([ts_clip, [t_x]])

        if len(pts_clip) < min_inside_points:
            continue
        clipped = Trajectory(
            track_id=traj.track_id,
            points=pts_clip,
            timestamps=ts_clip,
            source=traj.source,
            label_hint=traj.label_hint,
            is_outlier=traj.is_outlier,
            age_days=traj.age_days,
        )
        headings = clipped.headings_xy()
        # Average first/last few points for robust boundary heading under noise
        k_hd = min(3, len(headings))
        sh = headings[:k_hd].mean(axis=0)
        sh_n = float(np.linalg.norm(sh))
        sh = sh / sh_n if sh_n > 1e-8 else headings[0]
        eh = headings[-k_hd:].mean(axis=0)
        eh_n = float(np.linalg.norm(eh))
        eh = eh / eh_n if eh_n > 1e-8 else headings[-1]
        truncated.append(
            TruncatedFlow(
                trajectory=clipped,
                start_xy=pts_clip[0, :2].copy(),
                end_xy=pts_clip[-1, :2].copy(),
                start_heading_xy=sh.copy(),
                end_heading_xy=eh.copy(),
            )
        )
    return truncated


def _meanshift_cluster(features: np.ndarray, bandwidth: float) -> np.ndarray:
    """Cluster feature vectors with sklearn MeanShift or a pure-NumPy flat-kernel fallback."""
    if len(features) == 0:
        return np.zeros((0,), dtype=int)
    if len(features) == 1:
        return np.zeros((1,), dtype=int)
    try:
        from sklearn.cluster import MeanShift  # type: ignore

        return MeanShift(bandwidth=bandwidth, bin_seeding=False).fit_predict(features)
    except ImportError:
        pass

    shifted = features.astype(np.float64).copy()
    for _ in range(30):
        prev = shifted.copy()
        for i in range(len(shifted)):
            dists = np.linalg.norm(features - shifted[i], axis=1)
            in_bw = dists <= bandwidth
            if np.any(in_bw):
                shifted[i] = features[in_bw].mean(axis=0)
        if float(np.max(np.linalg.norm(shifted - prev, axis=1))) < 1e-3:
            break

    centers: List[np.ndarray] = []
    labels = np.full(len(features), -1, dtype=int)
    merge_radius = bandwidth * 0.5
    for i, pt in enumerate(shifted):
        assigned = -1
        for cid, center in enumerate(centers):
            if float(np.linalg.norm(pt - center)) <= merge_radius:
                assigned = cid
                break
        if assigned == -1:
            assigned = len(centers)
            centers.append(pt.copy())
        labels[i] = assigned
    return labels


def _cluster_endpoints(
    xy: np.ndarray,
    headings_xy: np.ndarray,
    config: FlowGroupingConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run MeanShift on (x, y) or heading-augmented (x, y, w*cos, w*sin)."""
    if len(xy) == 0:
        return (
            np.zeros((0,), dtype=int),
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
        )
    if config.use_heading_aware_clustering:
        feats = np.hstack([xy, headings_xy * config.heading_feature_weight])
    else:
        feats = xy
    labels = _meanshift_cluster(feats, bandwidth=config.meanshift_bandwidth_m)
    unique_ids = sorted(int(c) for c in np.unique(labels))
    remap = {old: new for new, old in enumerate(unique_ids)}
    labels = np.asarray([remap[int(c)] for c in labels], dtype=int)

    nodes_xy = np.zeros((len(unique_ids), 2), dtype=np.float64)
    node_hd = np.zeros((len(unique_ids), 2), dtype=np.float64)
    for cid in range(len(unique_ids)):
        mask = labels == cid
        nodes_xy[cid] = xy[mask].mean(axis=0)
        mean_h = headings_xy[mask].mean(axis=0)
        norm_h = float(np.linalg.norm(mean_h))
        node_hd[cid] = mean_h / norm_h if norm_h > 1e-8 else np.array([1.0, 0.0])
    return labels, nodes_xy, node_hd


def group_endpoints_meanshift(
    truncated_flows: List[TruncatedFlow],
    config: FlowGroupingConfig = FlowGroupingConfig(),
) -> GroupedFlows:
    """Group truncated flow endpoints into start nodes ``S`` and end nodes ``E``."""
    if not truncated_flows:
        empty_i = np.zeros((0,), dtype=int)
        empty_xy = np.zeros((0, 2), dtype=np.float64)
        return GroupedFlows(
            truncated_flows=[],
            start_labels=empty_i,
            end_labels=empty_i,
            start_nodes_xy=empty_xy,
            end_nodes_xy=empty_xy,
            start_headings_xy=empty_xy,
            end_headings_xy=empty_xy,
        )

    start_xy = np.vstack([f.start_xy for f in truncated_flows])
    end_xy = np.vstack([f.end_xy for f in truncated_flows])
    start_hd = np.vstack([f.start_heading_xy for f in truncated_flows])
    end_hd = np.vstack([f.end_heading_xy for f in truncated_flows])

    s_labels, s_nodes, s_node_hd = _cluster_endpoints(start_xy, start_hd, config)
    e_labels, e_nodes, e_node_hd = _cluster_endpoints(end_xy, end_hd, config)
    return GroupedFlows(
        truncated_flows=truncated_flows,
        start_labels=s_labels,
        end_labels=e_labels,
        start_nodes_xy=s_nodes,
        end_nodes_xy=e_nodes,
        start_headings_xy=s_node_hd,
        end_headings_xy=e_node_hd,
    )
