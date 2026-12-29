"""Paper 2 Sec III-C (3)-(4): Binary adjacency matrix A_mn and Medoid reference path.

- Constructs binary adjacency matrix ``A_mn`` where ``A_ij = 1`` indicates a
  valid traffic-flow connection from start node ``S_i`` to end node ``E_j``.
- Interview improvements:
  1. ``min_flow_support`` count filter to suppress rare illegal lane-change noise.
  2. Exponential time decay ``exp(-ln(2) * age_days / half_life_days)`` so
     outdated paths decay cleanly after road construction / channelization changes.
- Reference path recommendation = **Medoid** trajectory: selects the actual
  observed trajectory inside each cluster with minimal sum of distances to its
  peers, naturally preserving kinematic constraints such as **Bulb-shape U-turns**
  (pure geometric selection — no neural centerline prediction or curve fitting).
- Also provides a **rigid rule-based Hermite/Bezier baseline** strictly for
  Table II comparative ablation (showing why Medoid beats rigid HD-map rules).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from crowdsourced_map.data_types import TopologyGraph, Trajectory
from crowdsourced_map.topology.flow_grouping import GroupedFlows


@dataclass(frozen=True)
class GraphBuilderConfig:
    """Filtering and time-decay parameters for intersection topology construction."""

    min_flow_support: int = 2
    enable_time_decay: bool = True
    time_decay_half_life_days: float = 14.0
    min_effective_support: float = 1.5
    medoid_sample_points: int = 25
    medoid_distance_metric: str = "l2"  # "l2" | "hausdorff" | "combined"


def _resample_polyline(points_xy: np.ndarray, num_samples: int) -> np.ndarray:
    """Uniformly resample a 2D polyline by arc length for pairwise trajectory distance."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((num_samples, 2), dtype=np.float64)
    if len(pts) == 1:
        return np.repeat(pts, num_samples, axis=0)
    diffs = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if total < 1e-8:
        return np.repeat(pts[:1], num_samples, axis=0)
    targets = np.linspace(0.0, total, num_samples)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return np.column_stack([xs, ys])


def _symmetric_hausdorff(a_xy: np.ndarray, b_xy: np.ndarray) -> float:
    """Compute symmetric Hausdorff distance between two 2D polylines."""
    diff = a_xy[:, None, :] - b_xy[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    d_ab = float(np.max(np.min(dist, axis=1)))
    d_ba = float(np.max(np.min(dist, axis=0)))
    return max(d_ab, d_ba)


def _pairwise_trajectory_distance(
    a_xy: np.ndarray,
    b_xy: np.ndarray,
    metric: str = "l2",
) -> float:
    l2_mean = float(np.mean(np.linalg.norm(a_xy - b_xy, axis=1)))
    if metric == "l2":
        return l2_mean
    haus = _symmetric_hausdorff(a_xy, b_xy)
    if metric == "hausdorff":
        return haus
    if metric == "combined":
        return 0.6 * l2_mean + 0.4 * haus
    raise ValueError(f"Unsupported medoid_distance_metric: {metric}")


def select_medoid_trajectory(
    trajectories: List[Trajectory],
    num_samples: int = 25,
    distance_metric: str = "l2",
) -> Trajectory:
    """Return the real trajectory minimizing summed distance to all peer trajectories."""
    if not trajectories:
        raise ValueError("Cannot select medoid from an empty trajectory list.")
    if len(trajectories) == 1:
        return trajectories[0]

    resampled = [_resample_polyline(t.points[:, :2], num_samples) for t in trajectories]
    n = len(resampled)
    dist_sums = np.zeros(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = _pairwise_trajectory_distance(resampled[i], resampled[j], metric=distance_metric)
            dist_sums[i] += d
            dist_sums[j] += d
    best_idx = int(np.argmin(dist_sums))
    return trajectories[best_idx]


def fit_rule_based_reference_xy(
    start_xy: np.ndarray,
    end_xy: np.ndarray,
    start_heading_xy: np.ndarray,
    end_heading_xy: np.ndarray,
    num_samples: int = 40,
) -> np.ndarray:
    """Rigid rule-based cubic Hermite connector baseline (for Table II ablation ONLY).

    Represents a naive hand-crafted HD-map rule that connects start port ``S_i``
    and end port ``E_j`` purely from boundary poses without observing real
    human trajectories (consequently missing kinematic Bulb-shape U-turn swings
    and wide turn apex offsets).
    """
    p0 = np.asarray(start_xy, dtype=np.float64)
    p1 = np.asarray(end_xy, dtype=np.float64)
    t0 = np.asarray(start_heading_xy, dtype=np.float64)
    t1 = np.asarray(end_heading_xy, dtype=np.float64)
    n0 = float(np.linalg.norm(t0))
    n1 = float(np.linalg.norm(t1))
    t0 = t0 / n0 if n0 > 1e-8 else np.array([1.0, 0.0])
    t1 = t1 / n1 if n1 > 1e-8 else np.array([1.0, 0.0])

    chord = float(np.linalg.norm(p1 - p0))
    cos_ang = float(np.clip(np.dot(t0, t1), -1.0, 1.0))
    if cos_ang < -0.5:
        # Naive semicircle U-turn heuristic (assumes zero Ackermann outward bulge)
        mid = 0.5 * (p0 + p1)
        radius = max(0.5 * chord, 1.5)
        u0 = (p0 - mid) / max(float(np.linalg.norm(p0 - mid)), 1e-8)
        # Sweep semicircle in the forward direction of t0
        perp = np.array([-u0[1], u0[0]], dtype=np.float64)
        if float(np.dot(perp, t0)) < 0.0:
            perp = -perp
        angles = np.linspace(0.0, np.pi, num_samples)
        return mid[None, :] + radius * (
            np.cos(angles)[:, None] * u0[None, :] + np.sin(angles)[:, None] * perp[None, :]
        )
    scale = max(chord * 0.85, 4.0)

    m0 = t0 * scale
    m1 = t1 * scale
    u = np.linspace(0.0, 1.0, num_samples)[:, None]
    h00 = 2.0 * u**3 - 3.0 * u**2 + 1.0
    h10 = u**3 - 2.0 * u**2 + u
    h01 = -2.0 * u**3 + 3.0 * u**2
    h11 = u**3 - u**2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def compute_baseline_rule_reflines(
    graph: TopologyGraph,
    num_samples: int = 40,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Generate naive rule-based baseline connector curves for all active edges."""
    out: Dict[Tuple[int, int], np.ndarray] = {}
    for s_idx, e_idx in graph.edges:
        sh = (
            graph.start_headings_xy[s_idx]
            if graph.start_headings_xy is not None
            else np.array([1.0, 0.0])
        )
        eh = (
            graph.end_headings_xy[e_idx]
            if graph.end_headings_xy is not None
            else np.array([1.0, 0.0])
        )
        out[(s_idx, e_idx)] = fit_rule_based_reference_xy(
            graph.start_nodes_xy[s_idx],
            graph.end_nodes_xy[e_idx],
            sh,
            eh,
            num_samples=num_samples,
        )
    return out


def _decay_weight(age_days: float, half_life_days: float, enabled: bool) -> float:
    if not enabled or half_life_days <= 0.0:
        return 1.0
    return float(np.exp(-np.log(2.0) * max(age_days, 0.0) / half_life_days))


def build_topology_graph(
    grouped: GroupedFlows,
    config: GraphBuilderConfig = GraphBuilderConfig(),
) -> TopologyGraph:
    """Build binary adjacency matrix ``A_mn`` and extract one Medoid path per active edge."""
    num_s = len(grouped.start_nodes_xy)
    num_e = len(grouped.end_nodes_xy)
    adj = np.zeros((num_s, num_e), dtype=np.int32)
    counts = np.zeros((num_s, num_e), dtype=np.int32)
    eff_weights = np.zeros((num_s, num_e), dtype=np.float64)
    cluster_map: Dict[Tuple[int, int], List[Trajectory]] = {}

    for flow, s_idx, e_idx in zip(
        grouped.truncated_flows, grouped.start_labels, grouped.end_labels
    ):
        key = (int(s_idx), int(e_idx))
        counts[key] += 1
        eff_weights[key] += _decay_weight(
            flow.trajectory.age_days,
            config.time_decay_half_life_days,
            config.enable_time_decay,
        )
        cluster_map.setdefault(key, []).append(flow.trajectory)

    medoids: Dict[Tuple[int, int], Trajectory] = {}
    filtered_clusters: Dict[Tuple[int, int], List[Trajectory]] = {}
    for (s_idx, e_idx), trajs in cluster_map.items():
        if counts[s_idx, e_idx] < config.min_flow_support:
            continue
        if config.enable_time_decay and eff_weights[s_idx, e_idx] < config.min_effective_support:
            continue
        adj[s_idx, e_idx] = 1
        filtered_clusters[(s_idx, e_idx)] = trajs
        medoids[(s_idx, e_idx)] = select_medoid_trajectory(
            trajs,
            num_samples=config.medoid_sample_points,
            distance_metric=config.medoid_distance_metric,
        )

    return TopologyGraph(
        start_nodes_xy=grouped.start_nodes_xy.copy(),
        end_nodes_xy=grouped.end_nodes_xy.copy(),
        adjacency_matrix=adj,
        support_counts=counts,
        effective_weights=eff_weights,
        medoid_trajectories=medoids,
        cluster_trajectories=filtered_clusters,
        start_headings_xy=grouped.start_headings_xy.copy(),
        end_headings_xy=grouped.end_headings_xy.copy(),
    )
