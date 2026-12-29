"""Demo 1: Full Scene 1 reproduction of Paper 2 (IEEE RA-L 2023) Sec III-C & IV.

Experiments:
- Exp A: Controlled 4-way complex island intersection (100+ trips, Ackermann
  Bulb-shape U-turn, wide left/right turns, 5% illegal lane-change outliers,
  and outdated pre-construction closed turn):
  - Table I: Precision / Recall / F1 / ADE_5m / MDE_5m vs GT HD-map
  - Table II: Proposed Medoid vs Rigid Rule-based Hermite baseline (vs human flows!)
  - Table III: Topology completeness scaling (5 trips -> 50 trips -> 100+ trips)
  - Ablation: Naive Baseline (xy MeanShift, A_ij>=1, no decay) vs Improved
    (heading-aware MeanShift + min_flow_support + exponential time decay)
- Exp B: Real Argoverse-2 complex urban intersection (when available under
  ``$DATASETS_DIR/Argoverse-2/sensor/val`` or ``--av2-root``).

Outputs saved to ``outputs/scene1/``:
- ``fig1_pipeline_4steps.png``
- ``fig2_bulb_uturn_vs_rule.png``
- ``fig3_trips_evolution_5_50_100.png``
- ``fig4_ablation_noise_and_decay.png``
- ``fig5_real_dataset_intersection.png`` (when AV2 dataset is present)
- ``scene1_metrics_summary.json``
- ``scene1_report.md`` (Chinese engineering & interview report)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdsourced_map.data_types import IntersectionPolygon, SemanticLabel, TopologyGraph, Trajectory
from crowdsourced_map.datasets.real_intersection_loader import (
    RealIntersectionScene,
    find_best_av2_intersection,
    load_av2_real_intersection,
)
from crowdsourced_map.datasets.synthetic_intersection import generate_complex_scene1_benchmark
from crowdsourced_map.evaluation import (
    compute_ade_mde_5m,
    compute_topology_precision_recall,
    resample_trajectory_by_interval,
)
from crowdsourced_map.topology import (
    FlowGroupingConfig,
    GraphBuilderConfig,
    PolygonExtractionConfig,
    build_topology_graph,
    compute_baseline_rule_reflines,
    extract_intersection_polygon,
    group_endpoints_meanshift,
    points_in_polygon,
    polygon_area_m2,
    truncate_flows_by_polygon,
)


def _clip_gt_xy(gt_xy: np.ndarray, polygon: IntersectionPolygon) -> np.ndarray:
    mask = points_in_polygon(gt_xy, polygon.vertices_xy)
    return gt_xy[mask] if np.any(mask) else gt_xy


def _mean_curve_dist_5m(curve_a: np.ndarray, curve_b: np.ndarray) -> Tuple[float, float]:
    """Symmetry-safe 5m-resampled ADE/MDE from curve_a samples to curve_b."""
    ra = resample_trajectory_by_interval(curve_a, interval_m=5.0)
    rb = resample_trajectory_by_interval(curve_b, interval_m=5.0)
    if len(ra) == 0 or len(rb) == 0:
        return 0.0, 0.0
    # Compute nearest-point distances along curve_b for robust arc-length misalignment handling
    dmat = np.linalg.norm(ra[:, None, :] - rb[None, :, :], axis=2)
    dists = np.min(dmat, axis=1)
    return float(np.mean(dists)), float(np.max(dists))


def _evaluate_graph_vs_gt(
    graph: TopologyGraph,
    gt_reflines_xy: Dict[str, np.ndarray],
    polygon: IntersectionPolygon,
) -> Dict[str, object]:
    clean_edges = 0
    noise_edges = 0
    pred_labels = set()
    edge_ades: List[float] = []
    edge_mdes: List[float] = []

    for edge in graph.edges:
        trajs = graph.cluster_trajectories[edge]
        if all(t.is_outlier for t in trajs):
            noise_edges += 1
            continue
        clean_edges += 1
        medoid = graph.medoid_trajectories[edge]
        hint = medoid.label_hint
        if hint in gt_reflines_xy:
            pred_labels.add(hint)
            gt_clip = _clip_gt_xy(gt_reflines_xy[hint], polygon)
            m = compute_ade_mde_5m(medoid.points[:, :2], gt_clip, interval_m=5.0)
            edge_ades.append(m.ade_m)
            edge_mdes.append(m.mde_m)

    # Geometric fallback matching for edges whose medoid has no label_hint (real tracks)
    if not pred_labels and gt_reflines_xy and graph.edges:
        gt_keys = list(gt_reflines_xy.keys())
        gt_clips = [_clip_gt_xy(gt_reflines_xy[k], polygon) for k in gt_keys]
        for edge in graph.edges:
            medoid = graph.medoid_trajectories[edge]
            best_ade = float("inf")
            best_mde = float("inf")
            best_k = None
            for k, g_xy in zip(gt_keys, gt_clips):
                ade, mde = _mean_curve_dist_5m(medoid.points[:, :2], g_xy)
                if ade < best_ade:
                    best_ade = ade
                    best_mde = mde
                    best_k = k
            if best_k is not None and best_ade <= 2.5:
                pred_labels.add(best_k)
                edge_ades.append(best_ade)
                edge_mdes.append(best_mde)

    # PR over clean+noise predicted edges: count noise edges as false positives
    gt_set = set(gt_reflines_xy.keys())
    tp = len(pred_labels & gt_set)
    fp = len(pred_labels - gt_set) + noise_edges
    fn = len(gt_set - pred_labels)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "num_start_nodes": int(len(graph.start_nodes_xy)),
        "num_end_nodes": int(len(graph.end_nodes_xy)),
        "total_edges": int(len(graph.edges)),
        "clean_edges": int(clean_edges),
        "noise_or_stale_edges": int(noise_edges),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "ade_5m_mean_m": float(np.mean(edge_ades)) if edge_ades else None,
        "mde_5m_mean_m": float(np.mean(edge_mdes)) if edge_mdes else None,
        "mde_5m_max_m": float(np.max(edge_mdes)) if edge_mdes else None,
    }


def _evaluate_table2_vs_human_flows(
    graph: TopologyGraph,
) -> Dict[str, object]:
    """Compare Medoid vs rigid rule-based Hermite baseline against observed human flows."""
    rule_curves = compute_baseline_rule_reflines(graph, num_samples=44)
    per_movement: Dict[str, Dict[str, float]] = {}
    med_all_ade: List[float] = []
    med_all_mde: List[float] = []
    rule_all_ade: List[float] = []
    rule_all_mde: List[float] = []

    for edge in graph.edges:
        trajs = graph.cluster_trajectories[edge]
        if all(t.is_outlier for t in trajs):
            continue
        medoid = graph.medoid_trajectories[edge]
        rule_xy = rule_curves[edge]
        move_name = medoid.label_hint or f"edge_{edge[0]}_{edge[1]}"

        m_ades, m_mdes = [], []
        r_ades, r_mdes = [], []
        for t in trajs:
            ma, mm = _mean_curve_dist_5m(t.points[:, :2], medoid.points[:, :2])
            ra, rm = _mean_curve_dist_5m(t.points[:, :2], rule_xy)
            m_ades.append(ma)
            m_mdes.append(mm)
            r_ades.append(ra)
            r_mdes.append(rm)
            med_all_ade.append(ma)
            med_all_mde.append(mm)
            rule_all_ade.append(ra)
            rule_all_mde.append(rm)

        per_movement[move_name] = {
            "count": len(trajs),
            "medoid_ade_5m_m": float(np.mean(m_ades)),
            "medoid_mde_5m_m": float(np.mean(m_mdes)),
            "rule_ade_5m_m": float(np.mean(r_ades)),
            "rule_mde_5m_m": float(np.mean(r_mdes)),
        }

    return {
        "overall": {
            "medoid_ade_5m_m": float(np.mean(med_all_ade)) if med_all_ade else 0.0,
            "medoid_mde_5m_m": float(np.mean(med_all_mde)) if med_all_mde else 0.0,
            "rule_ade_5m_m": float(np.mean(rule_all_ade)) if rule_all_ade else 0.0,
            "rule_mde_5m_m": float(np.mean(rule_all_mde)) if rule_all_mde else 0.0,
        },
        "per_movement": per_movement,
    }


def _run_pipeline(
    semantic_map,
    seed_xy: Tuple[float, float],
    trajectories: List[Trajectory],
    poly_cfg: PolygonExtractionConfig,
    grp_cfg: FlowGroupingConfig,
    graph_cfg: GraphBuilderConfig,
):
    polygon = extract_intersection_polygon(semantic_map, seed_xy=seed_xy, config=poly_cfg)
    truncated = truncate_flows_by_polygon(
        trajectories,
        polygon,
        min_inside_points=grp_cfg.min_inside_points,
        use_exact_boundary_clip=grp_cfg.use_exact_boundary_clip,
    )
    grouped = group_endpoints_meanshift(truncated, config=grp_cfg)
    graph = build_topology_graph(grouped, config=graph_cfg)
    return polygon, truncated, grouped, graph


def _plot_semantic_bg(ax, semantic_map) -> None:
    color_map = {
        int(SemanticLabel.GROUND): ("#ECEFF1", 4, 0.45, None),
        int(SemanticLabel.LANE_LINE): ("#90A4AE", 3, 0.75, "Lane line"),
        int(SemanticLabel.STOP_LINE): ("#E53935", 7, 0.9, "Stop line"),
        int(SemanticLabel.ROAD_MARKER): ("#78909C", 6, 0.7, "Marker/Island"),
        int(SemanticLabel.CROSSWALK): ("#FB8C00", 5, 0.75, "Crosswalk"),
    }
    for lbl, (col, sz, alpha, name) in color_map.items():
        pts = semantic_map.filter_by_label(lbl)
        if len(pts) > 0:
            ax.scatter(pts[:, 0], pts[:, 1], c=col, s=sz, alpha=alpha, linewidths=0, label=name)


def _draw_polygon(ax, poly_xy: np.ndarray, color: str = "#1565C0", lw: float = 2.0, label: str = "Intersection Polygon") -> None:
    closed = np.vstack([poly_xy, poly_xy[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color=color, lw=lw, linestyle="--", label=label)


def _save_fig1_pipeline_4steps(
    out_path: Path,
    semantic_map,
    polygon: IntersectionPolygon,
    truncated,
    grouped,
    graph: TopologyGraph,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=180)
    plt.subplots_adjust(wspace=0.16, hspace=0.24)

    # Panel (a): BEV semantics + DBSCAN clusters + ConvexHull Polygon
    ax = axes[0, 0]
    _plot_semantic_bg(ax, semantic_map)
    for cw in polygon.crosswalk_clusters:
        closed = np.vstack([cw, cw[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color="#E65100", lw=1.0, alpha=0.8)
    for sl in polygon.stop_line_clusters:
        ax.plot(sl[:, 0], sl[:, 1], color="#B71C1C", lw=2.4)
    _draw_polygon(ax, polygon.vertices_xy, color="#0D47A1", lw=2.2)
    ax.set_title("(a) BEV Semantics + DBSCAN + ConvexHull Polygon")
    ax.legend(loc="upper right", fontsize=7, markerscale=1.6)

    # Panel (b): Truncated traffic flows + boundary entry/exit points
    ax = axes[0, 1]
    _plot_semantic_bg(ax, semantic_map)
    _draw_polygon(ax, polygon.vertices_xy, color="#0D47A1", lw=1.8)
    for f in truncated:
        col = "#D32F2F" if f.trajectory.is_outlier else "#26A69A"
        alpha = 0.65 if f.trajectory.is_outlier else 0.25
        ax.plot(f.trajectory.points[:, 0], f.trajectory.points[:, 1], color=col, lw=1.0, alpha=alpha)
    starts = np.vstack([f.start_xy for f in truncated])
    ends = np.vstack([f.end_xy for f in truncated])
    ax.scatter(starts[:, 0], starts[:, 1], c="#1E88E5", s=18, zorder=5, label="Entry (Inward)")
    ax.scatter(ends[:, 0], ends[:, 1], c="#43A047", s=18, marker="s", zorder=5, label="Exit (Outward)")
    ax.set_title("(b) Polygon-Truncated Flows & Boundary Crossing Points")
    ax.legend(loc="upper right", fontsize=7)

    # Panel (c): MeanShift(bw=3.0m) start nodes S & end nodes E
    ax = axes[1, 0]
    _plot_semantic_bg(ax, semantic_map)
    _draw_polygon(ax, polygon.vertices_xy, color="#0D47A1", lw=1.8)
    ax.scatter(grouped.start_nodes_xy[:, 0], grouped.start_nodes_xy[:, 1], c="#1565C0", s=120, zorder=6, edgecolors="white", label=f"Start nodes S ({len(grouped.start_nodes_xy)})")
    ax.scatter(grouped.end_nodes_xy[:, 0], grouped.end_nodes_xy[:, 1], c="#2E7D32", s=120, marker="s", zorder=6, edgecolors="white", label=f"End nodes E ({len(grouped.end_nodes_xy)})")
    for i, (x, y) in enumerate(grouped.start_nodes_xy):
        ax.text(x - 1.2, y + 1.5, f"S{i}", color="#0D47A1", fontsize=8, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.75, edgecolor="none"))
    for j, (x, y) in enumerate(grouped.end_nodes_xy):
        ax.text(x + 1.2, y - 1.9, f"E{j}", color="#1B5E20", fontsize=8, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.75, edgecolor="none"))
    ax.set_title("(c) Heading-Aware MeanShift (bandwidth=3.0m, No Preset K)")
    ax.legend(loc="upper right", fontsize=7)

    # Panel (d): Binary Adjacency A_mn & Medoid Reference Paths
    ax = axes[1, 1]
    _plot_semantic_bg(ax, semantic_map)
    _draw_polygon(ax, polygon.vertices_xy, color="#0D47A1", lw=1.5)
    cmap = plt.get_cmap("tab10")
    for k, edge in enumerate(graph.edges):
        med = graph.medoid_trajectories[edge]
        col = cmap(k % 10)
        lbl = f"{med.label_hint} (n={graph.support_counts[edge]})"
        ax.plot(med.points[:, 0], med.points[:, 1], color=col, lw=2.6, label=lbl, zorder=5)
        ax.annotate(
            "",
            xy=(med.points[-1, 0], med.points[-1, 1]),
            xytext=(med.points[-3, 0], med.points[-3, 1]),
            arrowprops=dict(arrowstyle="->", color=col, lw=2.0),
        )
    ax.scatter(graph.start_nodes_xy[:, 0], graph.start_nodes_xy[:, 1], c="#1565C0", s=70, zorder=6, edgecolors="white")
    ax.scatter(graph.end_nodes_xy[:, 0], graph.end_nodes_xy[:, 1], c="#2E7D32", s=70, marker="s", zorder=6, edgecolors="white")
    ax.set_title(f"(d) Filtered Topology A_mn ({len(graph.edges)} edges) & Medoid Paths")
    ax.legend(loc="upper right", fontsize=6.5)

    for ax in axes.ravel():
        ax.set_aspect("equal")
        ax.set_xlim(-26, 26)
        ax.set_ylim(-26, 26)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(True, alpha=0.2)

    fig.suptitle("Paper 2 Sec III-C: Pure-Geometry Intersection Topology Pipeline", fontsize=14, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_fig2_bulb_uturn_vs_rule(
    out_path: Path,
    semantic_map,
    polygon: IntersectionPolygon,
    graph: TopologyGraph,
    table2: Dict[str, object],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rule_curves = compute_baseline_rule_reflines(graph, num_samples=44)
    target_moves = ["W_uturn_W", "W_left_N", "N_right_W"]
    titles = {
        "W_uturn_W": "(a) Bulb-Shape U-Turn (Ackermann Swing)",
        "W_left_N": "(b) Wide Left Turn (Apex Offset)",
        "N_right_W": "(c) Curb-Clearing Right Turn",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=180)
    per_mv: Dict[str, Dict[str, float]] = table2["per_movement"]  # type: ignore[assignment]

    for ax, move in zip(axes, target_moves):
        _plot_semantic_bg(ax, semantic_map)
        _draw_polygon(ax, polygon.vertices_xy, color="#37474F", lw=1.2, label="Polygon")
        edge_match = next(
            (e for e in graph.edges if graph.medoid_trajectories[e].label_hint == move), None
        )
        if edge_match is not None:
            trajs = graph.cluster_trajectories[edge_match]
            for i, t in enumerate(trajs):
                ax.plot(
                    t.points[:, 0],
                    t.points[:, 1],
                    color="#78909C",
                    lw=0.9,
                    alpha=0.45,
                    label="Human Flows" if i == 0 else None,
                )
            med = graph.medoid_trajectories[edge_match]
            rule_xy = rule_curves[edge_match]
            ax.plot(rule_xy[:, 0], rule_xy[:, 1], color="#E53935", lw=2.3, linestyle="--", label="Rigid Rule Baseline")
            ax.plot(med.points[:, 0], med.points[:, 1], color="#00897B", lw=2.8, label="Proposed Medoid")

            stats = per_mv.get(move)
            if stats:
                box = (
                    f"Rule ADE/MDE: {stats['rule_ade_5m_m']:.2f} / {stats['rule_mde_5m_m']:.2f} m\n"
                    f"Medoid ADE/MDE: {stats['medoid_ade_5m_m']:.2f} / {stats['medoid_mde_5m_m']:.2f} m"
                )
                ax.text(
                    0.03,
                    0.04,
                    box,
                    transform=ax.transAxes,
                    fontsize=7.5,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="#B0BEC5"),
                )
        ax.set_title(titles[move], fontsize=10, fontweight="bold")
        ax.set_aspect("equal")
        if move == "W_uturn_W":
            ax.set_xlim(-17, 7)
            ax.set_ylim(-12, 8)
        else:
            ax.set_xlim(-18, 14)
            ax.set_ylim(-12, 18)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(True, alpha=0.2)
        ax.legend(loc="upper right", fontsize=7)

    ov = table2["overall"]  # type: ignore[assignment]
    fig.suptitle(
        f"Paper 2 Fig. 8-9 / Table II: Proposed Medoid ({ov['medoid_ade_5m_m']:.2f}m ADE) "
        f"vs Rigid Rule Baseline ({ov['rule_ade_5m_m']:.2f}m ADE)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_fig3_trips_evolution(
    out_path: Path,
    semantic_map,
    polygon: IntersectionPolygon,
    trip_results: List[Tuple[int, TopologyGraph, Dict[str, object]]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), dpi=180)
    cmap = plt.get_cmap("tab10")
    for ax, (n_trips, graph, metrics) in zip(axes, trip_results):
        _plot_semantic_bg(ax, semantic_map)
        _draw_polygon(ax, polygon.vertices_xy, color="#1565C0", lw=1.4, label="Polygon")
        for k, edge in enumerate(graph.edges):
            med = graph.medoid_trajectories[edge]
            ax.plot(med.points[:, 0], med.points[:, 1], color=cmap(k % 10), lw=2.5)
        ax.scatter(graph.start_nodes_xy[:, 0], graph.start_nodes_xy[:, 1], c="#1565C0", s=55, zorder=5, edgecolors="white")
        ax.scatter(graph.end_nodes_xy[:, 0], graph.end_nodes_xy[:, 1], c="#2E7D32", s=55, marker="s", zorder=5, edgecolors="white")
        ax.set_title(
            f"{n_trips} Trips | Edges={metrics['clean_edges']}/7\n"
            f"P={metrics['precision']:.2f}  R={metrics['recall']:.2f}  F1={metrics['f1']:.2f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_aspect("equal")
        ax.set_xlim(-22, 22)
        ax.set_ylim(-22, 22)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(True, alpha=0.2)

    fig.suptitle("Paper 2 Table III: Crowdsourced Topology Evolution (5 -> 50 -> 100 Trips)", fontsize=13, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_fig4_ablation(
    out_path: Path,
    semantic_map,
    polygon: IntersectionPolygon,
    base_graph: TopologyGraph,
    base_metrics: Dict[str, object],
    imp_graph: TopologyGraph,
    imp_metrics: Dict[str, object],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=180)

    # Panel 1: Baseline A_ij >= 1 (xy MeanShift, no support filter, no decay)
    ax = axes[0]
    _plot_semantic_bg(ax, semantic_map)
    _draw_polygon(ax, polygon.vertices_xy, color="#455A64", lw=1.2)
    for edge in base_graph.edges:
        trajs = base_graph.cluster_trajectories[edge]
        is_noise = all(t.is_outlier for t in trajs)
        med = base_graph.medoid_trajectories[edge]
        ax.plot(
            med.points[:, 0],
            med.points[:, 1],
            color="#D32F2F" if is_noise else "#00897B",
            lw=2.2 if is_noise else 1.8,
            linestyle="--" if is_noise else "-",
            alpha=0.9 if is_noise else 0.75,
        )
    ax.set_title(
        f"Baseline (A_ij>=1, No Decay)\n"
        f"Edges={base_metrics['total_edges']} (Noise/Stale={base_metrics['noise_or_stale_edges']}), "
        f"P={base_metrics['precision']:.2f}",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.set_aspect("equal")
    ax.set_xlim(-22, 22)
    ax.set_ylim(-22, 22)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, alpha=0.2)

    # Panel 2: Improved (Heading MeanShift + min_flow_support + exp time decay)
    ax = axes[1]
    _plot_semantic_bg(ax, semantic_map)
    _draw_polygon(ax, polygon.vertices_xy, color="#455A64", lw=1.2)
    for edge in imp_graph.edges:
        med = imp_graph.medoid_trajectories[edge]
        ax.plot(med.points[:, 0], med.points[:, 1], color="#00897B", lw=2.4)
    ax.set_title(
        f"Improved (+Heading +Support +Decay)\n"
        f"Edges={imp_metrics['total_edges']} (Noise/Stale={imp_metrics['noise_or_stale_edges']}), "
        f"P={imp_metrics['precision']:.2f}, R={imp_metrics['recall']:.2f}",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.set_aspect("equal")
    ax.set_xlim(-22, 22)
    ax.set_ylim(-22, 22)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, alpha=0.2)

    # Panel 3: Metric Bar Comparison
    ax = axes[2]
    names = ["Precision", "Recall", "F1-Score"]
    x = np.arange(len(names))
    w = 0.34
    b_vals = [float(base_metrics["precision"]), float(base_metrics["recall"]), float(base_metrics["f1"])]
    i_vals = [float(imp_metrics["precision"]), float(imp_metrics["recall"]), float(imp_metrics["f1"])]
    r1 = ax.bar(x - w / 2, b_vals, w, label="Baseline (Paper 2 Raw)", color="#EF5350")
    r2 = ax.bar(x + w / 2, i_vals, w, label="Improved (Interview+)", color="#26A69A")
    for rects in (r1, r2):
        for rect in rects:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Score")
    ax.set_title("Ablation Quantitative Summary", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Noise Filtering & Construction Time-Decay Ablation", fontsize=13, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_fig5_real_av2(
    out_path: Path,
    scene: RealIntersectionScene,
    polygon: IntersectionPolygon,
    graph: TopologyGraph,
    metrics: Dict[str, object],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=180)

    # Left: Real Argoverse-2 BEV map + crosswalks + stop lines + polygon + real tracks
    ax = axes[0]
    _plot_semantic_bg(ax, scene.semantic_map)
    for cw in scene.crosswalk_polygons_xy:
        closed = np.vstack([cw, cw[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color="#E65100", lw=1.0, alpha=0.8)
    for sl in scene.stop_line_segments_xy:
        ax.plot(sl[:, 0], sl[:, 1], color="#C62828", lw=2.2)
    _draw_polygon(ax, polygon.vertices_xy, color="#0D47A1", lw=2.0)
    for i, t in enumerate(scene.trajectories):
        if t.source == "real_av2_track":
            ax.plot(t.points[:, 0], t.points[:, 1], color="#6A1B9A", lw=1.3, alpha=0.85, label="Real AV2 Vehicle Track" if i == 0 else None)
    ax.set_title(
        f"Real AV2 Intersection ({scene.city}, log {scene.log_id[:8]})\n"
        f"Crosswalks={len(scene.crosswalk_polygons_xy)}, StopLines={len(scene.stop_line_segments_xy)}, "
        f"RealTracks={scene.real_track_count}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=7)

    # Right: Inferred topology & Medoid paths vs GT HD-map centerlines
    ax = axes[1]
    _plot_semantic_bg(ax, scene.semantic_map)
    _draw_polygon(ax, polygon.vertices_xy, color="#0D47A1", lw=1.4, label="Polygon")
    for k, (name, gt_xy) in enumerate(scene.gt_centerlines_xy.items()):
        ax.plot(gt_xy[:, 0], gt_xy[:, 1], color="#37474F", lw=1.5, linestyle=":", alpha=0.8, label="GT HD-Map Centerline" if k == 0 else None)
    for k, edge in enumerate(graph.edges):
        med = graph.medoid_trajectories[edge]
        ax.plot(med.points[:, 0], med.points[:, 1], color="#00897B", lw=2.3, alpha=0.9, label="Inferred Medoid Path" if k == 0 else None)
    ax.scatter(graph.start_nodes_xy[:, 0], graph.start_nodes_xy[:, 1], c="#1565C0", s=55, zorder=6, edgecolors="white", label=f"S ({len(graph.start_nodes_xy)})")
    ax.scatter(graph.end_nodes_xy[:, 0], graph.end_nodes_xy[:, 1], c="#2E7D32", s=55, marker="s", zorder=6, edgecolors="white", label=f"E ({len(graph.end_nodes_xy)})")
    ade_str = f"{metrics['ade_5m_mean_m']:.2f}m" if metrics["ade_5m_mean_m"] is not None else "N/A"
    ax.set_title(
        f"Inferred Topology vs GT HD-Map\n"
        f"P={metrics['precision']:.2f}  R={metrics['recall']:.2f}  F1={metrics['f1']:.2f}  ADE_5m={ade_str}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=7)

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-35, 35)
        ax.set_ylim(-35, 35)
        ax.set_xlabel("Local X (m)")
        ax.set_ylabel("Local Y (m)")
        ax.grid(True, alpha=0.2)

    fig.suptitle("Exp B: Argoverse-2 Real Complex Intersection Validation", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _write_scene1_report(out_path: Path, summary: Dict[str, object]) -> None:
    exp_a = summary["exp_a_synthetic_complex"]
    base = exp_a["baseline_raw"]
    imp = exp_a["improved_filtered"]
    t2 = exp_a["table2_vs_human_flows"]
    t3 = exp_a["table3_trips_evolution"]
    exp_b = summary.get("exp_b_real_av2")

    uturn_stats = t2["per_movement"].get("W_uturn_W", {})
    lines = [
        "# Scene 1 复现报告：复杂路口众包拓扑生成与灯泡形掉头（Paper 2, IEEE RA-L 2023）",
        "",
        "## 1. 实验概览",
        "",
        "本报告完整复现 **Tong Qin et al., *Traffic Flow-Based Crowdsourced Mapping in Complex Urban Scenario* (IEEE RA-L 2023)** 第 III-C 节与第 IV 节核心纯几何、无监督聚类链路（**无端到端神经网络中心线预测、无贝塞尔拓扑拟合**）：",
        "",
        "1. **Intersection Polygon 提取**：围绕 SD 种子点对 `crosswalk` 与 `stop_line` 做 `DBSCAN` 聚类，合并后取 `ConvexHull`。",
        "2. **交通流截断与 `MeanShift` 端口聚类**：精确求解轨迹与多边形边界交点（驶入 = 起点 `S`，驶出 = 终点 `E`），使用 `MeanShift(bandwidth=3.0)`（3m 车道宽度先验，无需预设 `K`），对比改进版 `(x, y, w_h*cosθ, w_h*sinθ)` 航向感知聚类。",
        "3. **二值邻接矩阵 `A_mn` + 工程消融改进**：对比论文基线（`count >= 1`）与面试改进版（`min_flow_support` 过滤 5% 非法变道噪点 + 指数时间衰减淘汰施工封闭旧转向）。",
        "4. **Medoid 拟人参考线**：选取簇内到其余真实轨迹距离之和最小的真实轨迹，并与刚性规则 Hermite 连接基线做 Table II 对比。",
        "",
        "---",
        "",
        "## 2. Exp A：可控复杂四向环岛路口（100+ 趟车流 + 灯泡形掉头）",
        "",
        f"- **路口多边形**：`{exp_a['polygon']['vertices']}` 个顶点，面积 `{exp_a['polygon']['area_m2']:.1f} m²`，斑马线簇 `{exp_a['polygon']['crosswalk_clusters']}`，停止线簇 `{exp_a['polygon']['stop_line_clusters']}`。",
        f"- **有效截断车流**：`{exp_a['truncated_flows']}` 条（含约 5% 非法变道离群轨与 3 条 `age_days=60` 施工封闭旧转向）。",
        "",
        "### Table I & 消融实验（对比 GT HD-Map）",
        "",
        "| 配置 | 起点 `S` | 终点 `E` | 总边数 | 有效边 | 噪点/过期边 | Precision | Recall | F1 | ADE (5m) | MDE (5m) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Baseline (`xy MeanShift`, `A_ij>=1`, 无衰减) | {base['num_start_nodes']} | {base['num_end_nodes']} | {base['total_edges']} | {base['clean_edges']} | {base['noise_or_stale_edges']} | {base['precision']:.3f} | {base['recall']:.3f} | {base['f1']:.3f} | {base['ade_5m_mean_m']:.3f} m | {base['mde_5m_mean_m']:.3f} m |",
        f"| **Improved** (`+航向` `+support` `+时间衰减`) | {imp['num_start_nodes']} | {imp['num_end_nodes']} | {imp['total_edges']} | {imp['clean_edges']} | {imp['noise_or_stale_edges']} | **{imp['precision']:.3f}** | **{imp['recall']:.3f}** | **{imp['f1']:.3f}** | **{imp['ade_5m_mean_m']:.3f} m** | **{imp['mde_5m_mean_m']:.3f} m** |",
        "",
        "### Table II：参考线贴合人类车流对比（Proposed Medoid vs 刚性规则基线）",
        "",
        "| 指标 / 转向 | 刚性规则基线 ADE / MDE (5m) | **Proposed Medoid** ADE / MDE (5m) |",
        "|---|---|---|",
        f"| **全路口均值** | {t2['overall']['rule_ade_5m_m']:.3f} / {t2['overall']['rule_mde_5m_m']:.3f} m | **{t2['overall']['medoid_ade_5m_m']:.3f} / {t2['overall']['medoid_mde_5m_m']:.3f} m** |",
    ]
    if uturn_stats:
        lines.append(
            f"| **灯泡形掉头 (`W_uturn_W`)** | {uturn_stats['rule_ade_5m_m']:.3f} / {uturn_stats['rule_mde_5m_m']:.3f} m | **{uturn_stats['medoid_ade_5m_m']:.3f} / {uturn_stats['medoid_mde_5m_m']:.3f} m** |"
        )
    lines.extend(
        [
            "",
            "### Table III：众包车流规模演化（5 → 50 → 100 趟）",
            "",
            "| 累计趟数 | 发现有效边 | Precision | Recall | F1 |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in t3:
        lines.append(
            f"| {row['num_trips']} | {row['clean_edges']}/7 | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |"
        )

    if exp_b is not None:
        m_b = exp_b["metrics"]
        ade_b = f"{m_b['ade_5m_mean_m']:.3f} m" if m_b["ade_5m_mean_m"] is not None else "N/A"
        lines.extend(
            [
                "",
                "---",
                "",
                "## 3. Exp B：Argoverse-2 真实复杂城市路口验证",
                "",
                f"- **数据来源**：`{exp_b['city']}` 城市场景，log `{exp_b['log_id']}`（`/data/datasets/Argoverse-2/sensor/val/`）。",
                f"- **真实地图要素**：斑马线 `{exp_b['crosswalk_count']}` 条、推断停止线 `{exp_b['stop_line_count']}` 条、路口车道段 `{exp_b['num_intersection_lanes']}` 条。",
                f"- **轨迹构成透明标注**：真实 `AV2` 自车与 3D 标注车辆轨迹 **`{exp_b['real_track_count']}` 条**；由于单条 15s 日志无法覆盖全部转向，额外基于真实 HD-map 车道中心线生成运动学扰动补充车流 **`{exp_b['augmented_track_count']}` 条**。",
                f"- **拓扑指标**：`S={m_b['num_start_nodes']}`, `E={m_b['num_end_nodes']}`, `edges={m_b['total_edges']}`, `Precision={m_b['precision']:.3f}`, `Recall={m_b['recall']:.3f}`, `F1={m_b['f1']:.3f}`, `ADE_5m={ade_b}`。",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. 可视化产物清单",
            "",
            "- `fig1_pipeline_4steps.png`：论文 Fig. 6 四步几何流水线（Polygon → 截断 → MeanShift → `A_mn` + Medoid）",
            "- `fig2_bulb_uturn_vs_rule.png`：论文 Fig. 8/9 & Table II（灯泡形掉头/左转/右转：人类车流 vs 刚性规则 vs Medoid）",
            "- `fig3_trips_evolution_5_50_100.png`：论文 Table III（5 → 50 → 100 趟拓扑完善过程）",
            "- `fig4_ablation_noise_and_decay.png`：面试改进消融（基线噪点/过期边 vs 航向+支持度+时间衰减过滤）",
            "- `fig5_real_dataset_intersection.png`：Argoverse-2 真实复杂路口验证",
            "",
            "## 5. 面试亮点速记",
            "",
            "- **为什么不用 K-Means 或曲线拟合？** 路口进出口车道数未知，3m 车道先验的 `MeanShift` 无需预设 `K`；掉头/大转弯满足阿克曼最小转弯半径，刚性规则曲线会切内弯或丢失外扩“灯泡形”特征，而 **Medoid** 直接从真实观测轨迹中挑选代表路径，天然可行驶且无需参数拟合。",
            "- **如何抗噪与适应道路施工？** 基线 `A_ij >= 1` 会被 5% 非法变道污染、且永久保留已封闭转向；引入 **`min_flow_support`** + **`(x, y, cosθ, sinθ)` 航向特征** + **指数时间衰减 `exp(-ln2·age/half_life)`** 可将误报边清零并自动淘汰旧拓扑。",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demo 1: Full Scene 1 Paper 2 intersection topology & Bulb-shape U-turn reproduction."
    )
    parser.add_argument("--seed", type=int, default=42, help="Synthetic scene random seed.")
    parser.add_argument("--bandwidth", type=float, default=3.0, help="MeanShift bandwidth (m).")
    parser.add_argument("--min-support", type=int, default=2, help="Minimum flow support filter.")
    parser.add_argument("--half-life-days", type=float, default=14.0, help="Time-decay half life (days).")
    parser.add_argument("--output-dir", type=str, default="outputs/scene1", help="Directory for artifacts.")
    parser.add_argument(
        "--av2-root",
        type=str,
        default="/data/datasets/Argoverse-2/sensor/val",
        help="Argoverse-2 sensor val directory (optional; skipped if absent).",
    )
    parser.add_argument("--skip-plots", action="store_true", help="Skip PNG generation.")
    parser.add_argument("--skip-real", action="store_true", help="Skip Argoverse-2 real dataset validation.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ===== Exp A: Controlled Complex 4-Way Island Intersection =====
    scene = generate_complex_scene1_benchmark(seed=args.seed, total_normal_trips=100)
    poly_cfg = PolygonExtractionConfig(search_window_m=50.0)

    # Baseline: xy-only MeanShift, A_ij >= 1, no time decay
    base_poly, base_trunc, _, base_graph = _run_pipeline(
        scene.global_semantic_map,
        scene.seed_xy,
        scene.trajectories,
        poly_cfg,
        FlowGroupingConfig(meanshift_bandwidth_m=args.bandwidth, use_heading_aware_clustering=False),
        GraphBuilderConfig(min_flow_support=1, enable_time_decay=False),
    )
    base_metrics = _evaluate_graph_vs_gt(base_graph, scene.gt_reflines_xy, base_poly)

    # Improved: heading-aware MeanShift + min_flow_support + exponential time decay
    imp_poly, imp_trunc, imp_grouped, imp_graph = _run_pipeline(
        scene.global_semantic_map,
        scene.seed_xy,
        scene.trajectories,
        poly_cfg,
        FlowGroupingConfig(meanshift_bandwidth_m=args.bandwidth, use_heading_aware_clustering=True),
        GraphBuilderConfig(
            min_flow_support=args.min_support,
            enable_time_decay=True,
            time_decay_half_life_days=args.half_life_days,
            min_effective_support=1.5,
        ),
    )
    imp_metrics = _evaluate_graph_vs_gt(imp_graph, scene.gt_reflines_xy, imp_poly)
    table2 = _evaluate_table2_vs_human_flows(imp_graph)

    # Table III: Evolution across 5 -> 50 -> 100 clean crowdsourced trips
    clean_trips = [t for t in scene.trajectories if not t.is_outlier]
    trip_results = []
    t3_summary = []
    for n_trips in (5, 50, min(100, len(clean_trips))):
        _, _, _, g_n = _run_pipeline(
            scene.global_semantic_map,
            scene.seed_xy,
            clean_trips[:n_trips],
            poly_cfg,
            FlowGroupingConfig(meanshift_bandwidth_m=args.bandwidth, use_heading_aware_clustering=True),
            GraphBuilderConfig(min_flow_support=1 if n_trips <= 5 else args.min_support, enable_time_decay=False),
        )
        m_n = _evaluate_graph_vs_gt(g_n, scene.gt_reflines_xy, imp_poly)
        trip_results.append((n_trips, g_n, m_n))
        t3_summary.append({"num_trips": n_trips, **m_n})

    print(
        f"[Exp A Polygon] vertices={len(imp_poly.vertices_xy)}, "
        f"area={polygon_area_m2(imp_poly.vertices_xy):.1f}m2, "
        f"crosswalks={len(imp_poly.crosswalk_clusters)}, "
        f"stop_lines={len(imp_poly.stop_line_clusters)}, "
        f"truncated_flows={len(imp_trunc)}"
    )
    print(
        f"[Exp A Baseline] S={base_metrics['num_start_nodes']}, E={base_metrics['num_end_nodes']}, "
        f"edges={base_metrics['total_edges']} (clean={base_metrics['clean_edges']}, "
        f"noise_or_stale={base_metrics['noise_or_stale_edges']}) | "
        f"P={base_metrics['precision']:.3f}, R={base_metrics['recall']:.3f}, F1={base_metrics['f1']:.3f}"
    )
    print(
        f"[Exp A Improved] S={imp_metrics['num_start_nodes']}, E={imp_metrics['num_end_nodes']}, "
        f"edges={imp_metrics['total_edges']} (clean={imp_metrics['clean_edges']}, "
        f"noise_or_stale={imp_metrics['noise_or_stale_edges']}) | "
        f"P={imp_metrics['precision']:.3f}, R={imp_metrics['recall']:.3f}, F1={imp_metrics['f1']:.3f} | "
        f"ADE_5m={imp_metrics['ade_5m_mean_m']:.3f}m, MDE_5m={imp_metrics['mde_5m_mean_m']:.3f}m"
    )
    ov = table2["overall"]  # type: ignore[assignment]
    print(
        f"[Exp A Table II] Rule ADE/MDE={ov['rule_ade_5m_m']:.3f}/{ov['rule_mde_5m_m']:.3f}m "
        f"vs Medoid ADE/MDE={ov['medoid_ade_5m_m']:.3f}/{ov['medoid_mde_5m_m']:.3f}m"
    )
    if "W_uturn_W" in table2["per_movement"]:  # type: ignore[operator]
        u = table2["per_movement"]["W_uturn_W"]  # type: ignore[index]
        print(
            f"[Exp A Bulb U-turn] Rule ADE/MDE={u['rule_ade_5m_m']:.3f}/{u['rule_mde_5m_m']:.3f}m "
            f"vs Medoid ADE/MDE={u['medoid_ade_5m_m']:.3f}/{u['medoid_mde_5m_m']:.3f}m"
        )
    print(
        "[Exp A Table III] "
        + " | ".join(
            f"{r['num_trips']} trips: {r['clean_edges']}/7 edges (R={r['recall']:.2f})"
            for r in t3_summary
        )
    )

    if not args.skip_plots:
        _save_fig1_pipeline_4steps(
            out_dir / "fig1_pipeline_4steps.png",
            scene.global_semantic_map,
            imp_poly,
            imp_trunc,
            imp_grouped,
            imp_graph,
        )
        _save_fig2_bulb_uturn_vs_rule(
            out_dir / "fig2_bulb_uturn_vs_rule.png",
            scene.global_semantic_map,
            imp_poly,
            imp_graph,
            table2,
        )
        _save_fig3_trips_evolution(
            out_dir / "fig3_trips_evolution_5_50_100.png",
            scene.global_semantic_map,
            imp_poly,
            trip_results,
        )
        _save_fig4_ablation(
            out_dir / "fig4_ablation_noise_and_decay.png",
            scene.global_semantic_map,
            imp_poly,
            base_graph,
            base_metrics,
            imp_graph,
            imp_metrics,
        )

    # ===== Exp B: Real Argoverse-2 Complex Intersection Validation =====
    exp_b_summary: Optional[Dict[str, object]] = None
    if not args.skip_real:
        best_av2 = find_best_av2_intersection(args.av2_root)
        if best_av2 is not None:
            av2_scene = load_av2_real_intersection(
                best_av2, window_m=70.0, augment_trips_per_movement=6, max_movements=12, seed=args.seed
            )
            av2_poly_cfg = PolygonExtractionConfig(
                search_window_m=64.0,
                crosswalk_dbscan_eps_m=1.5,
                crosswalk_dbscan_min_samples=5,
                stop_line_dbscan_eps_m=1.2,
                stop_line_dbscan_min_samples=4,
                polygon_padding_m=1.5,
            )
            av2_poly, av2_trunc, _, av2_graph = _run_pipeline(
                av2_scene.semantic_map,
                av2_scene.seed_xy,
                av2_scene.trajectories,
                av2_poly_cfg,
                FlowGroupingConfig(meanshift_bandwidth_m=3.0, use_heading_aware_clustering=True),
                GraphBuilderConfig(min_flow_support=2, enable_time_decay=False),
            )
            av2_metrics = _evaluate_graph_vs_gt(
                av2_graph, av2_scene.gt_centerlines_xy, av2_poly
            )
            exp_b_summary = {
                "log_id": av2_scene.log_id,
                "city": av2_scene.city,
                "map_json_path": av2_scene.map_json_path,
                "crosswalk_count": len(av2_scene.crosswalk_polygons_xy),
                "stop_line_count": len(av2_scene.stop_line_segments_xy),
                "num_intersection_lanes": av2_scene.num_intersection_lanes,
                "real_track_count": av2_scene.real_track_count,
                "augmented_track_count": av2_scene.augmented_track_count,
                "truncated_flows": len(av2_trunc),
                "metrics": av2_metrics,
            }
            print(
                f"[Exp B Real AV2] city={av2_scene.city}, log={av2_scene.log_id[:8]}, "
                f"real_tracks={av2_scene.real_track_count}, aug_tracks={av2_scene.augmented_track_count}, "
                f"P={av2_metrics['precision']:.3f}, R={av2_metrics['recall']:.3f}, "
                f"F1={av2_metrics['f1']:.3f}, ADE_5m={av2_metrics['ade_5m_mean_m']}"
            )
            if not args.skip_plots:
                _save_fig5_real_av2(
                    out_dir / "fig5_real_dataset_intersection.png",
                    av2_scene,
                    av2_poly,
                    av2_graph,
                    av2_metrics,
                )
        else:
            print(f"[Exp B Real AV2] skipped (dataset root not found: {args.av2_root})")

    summary: Dict[str, object] = {
        "exp_a_synthetic_complex": {
            "polygon": {
                "vertices": int(len(imp_poly.vertices_xy)),
                "area_m2": float(polygon_area_m2(imp_poly.vertices_xy)),
                "crosswalk_clusters": int(len(imp_poly.crosswalk_clusters)),
                "stop_line_clusters": int(len(imp_poly.stop_line_clusters)),
            },
            "total_input_trips": int(len(scene.trajectories)),
            "truncated_flows": int(len(imp_trunc)),
            "baseline_raw": base_metrics,
            "improved_filtered": imp_metrics,
            "table2_vs_human_flows": table2,
            "table3_trips_evolution": t3_summary,
        },
        "exp_b_real_av2": exp_b_summary,
    }
    (out_dir / "scene1_metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_scene1_report(out_dir / "scene1_report.md", summary)
    print(f"[Artifacts] saved under {out_dir}")


if __name__ == "__main__":
    main()
