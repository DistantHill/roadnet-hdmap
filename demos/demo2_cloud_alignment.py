"""Demo 2: Full Scene 2 reproduction of Paper 2 (IEEE RA-L 2023) Sec III-B on GTX 1650 CUDA.

Reproduces on-cloud registration of 25m x 25m local semantic submaps against a
50m x 50m global semantic point cloud ("borrowing static road markings to align
dynamic traffic flows") using:
1. Raw Meter-Level GPS (``GpsOnlyAligner``)
2. Local Semantic ICP (``SemanticIcpAligner`` — Open3D seeded from GPS init)
3. Classical Global FPFH + RANSAC + ICP (``FpfhRansacIcpAligner``)
4. CUDA PyTorch ``SemanticGeoTransformer`` (CVPR 2022) on ``cuda:0`` (GTX 1650)

Also runs:
- Low-overlap & large-drift stress sweep (Registration Recall curves)
- End-to-end downstream Scene 1 intersection topology impact (Raw GPS vs ICP vs GeoTransformer)
- Real Argoverse-2 ``PIT`` intersection cloud alignment benchmark
- GTX 1650 CUDA latency / FPS / peak VRAM & fleet capacity vs Paper 2 Quadro P5000 (20 FPS)

Outputs under ``outputs/scene2/``:
- ``semantic_geotransformer_gtx1650.pt``
- ``aligned_poses_gtx1650.npy``
- ``fig1_alignment_4way_comparison.png``
- ``fig2_superpoint_matching_viz.png``
- ``fig3_low_overlap_drift_stress.png``
- ``fig4_downstream_topology_closed_loop.png``
- ``fig5_real_av2_cloud_alignment.png``
- ``scene2_metrics_summary.json``
- ``scene2_report.md`` (Chinese report)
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

from crowdsourced_map.cloud_alignment import (
    AlignmentResult,
    FpfhRansacIcpAligner,
    GeoTransformerPrecomputedAligner,
    GpsOnlyAligner,
    SemanticGeoTransformerAligner,
    SemanticIcpAligner,
)
from crowdsourced_map.cloud_alignment.geotransformer_cuda import (
    GeoTransformerMatchOutput,
    SemanticGeoTransformerRunner,
)
from crowdsourced_map.data_types import (
    LocalSubmapPacket,
    SemanticLabel,
    SemanticPointCloud,
    Trajectory,
    make_rigid_transform,
)
from crowdsourced_map.datasets.real_intersection_loader import (
    find_best_av2_intersection,
    load_av2_real_intersection,
)
from crowdsourced_map.datasets.synthetic_intersection import generate_complex_scene1_benchmark
from crowdsourced_map.evaluation import resample_trajectory_by_interval
from crowdsourced_map.topology import (
    FlowGroupingConfig,
    GraphBuilderConfig,
    PolygonExtractionConfig,
    build_topology_graph,
    extract_intersection_polygon,
    group_endpoints_meanshift,
    truncate_flows_by_polygon,
)


def _pose_errors(T_est: np.ndarray, T_gt: np.ndarray) -> Tuple[float, float]:
    """Return (RTE_2D_meters, RRE_yaw_degrees) between two 4x4 SE(3) poses."""
    rte = float(np.linalg.norm(T_est[:2, 3] - T_gt[:2, 3]))
    R_rel = T_est[:2, :2].T @ T_gt[:2, :2]
    rre_rad = float(np.arctan2(R_rel[1, 0], R_rel[0, 0]))
    return rte, float(abs(np.rad2deg(rre_rad)))


def _estimate_overlap_ratio(local_in_world: SemanticPointCloud, global_cloud: SemanticPointCloud) -> float:
    """True point-level overlap: fraction of global foreground points covered by local cloud."""
    g_fg = global_cloud.points[global_cloud.labels != int(SemanticLabel.GROUND), :2]
    l_fg = local_in_world.points[local_in_world.labels != int(SemanticLabel.GROUND), :2]
    if len(g_fg) == 0 or len(l_fg) == 0:
        return 0.0
    from scipy.spatial import cKDTree  # type: ignore

    tree = cKDTree(l_fg)
    dists, _ = tree.query(g_fg, k=1, distance_upper_bound=1.0)
    return float(np.mean(np.isfinite(dists)))


def _make_submap_packets(
    global_map: SemanticPointCloud,
    world_flows: List[Trajectory],
    num_packets: int = 24,
    seed: int = 100,
    drift_xy_range: Tuple[float, float] = (1.6, 3.6),
    drift_yaw_range_deg: Tuple[float, float] = (9.0, 24.0),
    crop_radius_range: Tuple[float, float] = (7.5, 11.5),
    window_size_m: float = 25.0,
) -> Tuple[List[LocalSubmapPacket], List[float]]:
    """Create partial-overlap 25x25m crowdsourced submaps with bound traffic flows & GPS drift."""
    rng = np.random.default_rng(seed)
    packets: List[LocalSubmapPacket] = []
    overlaps: List[float] = []
    if not world_flows:
        return packets, overlaps

    for i in range(num_packets):
        ang = float((2.0 * np.pi * i) / num_packets + rng.uniform(-0.18, 0.18))
        rad = float(rng.uniform(*crop_radius_range))
        cx, cy = rad * float(np.cos(ang)), rad * float(np.sin(ang))
        local_world = global_map.crop_xy((cx, cy), window_size_m)
        if np.sum(local_world.labels != int(SemanticLabel.GROUND)) < 35:
            local_world = global_map.crop_xy((cx * 0.5, cy * 0.5), window_size_m)
        overlaps.append(_estimate_overlap_ratio(local_world, global_map))

        # Bind 3-5 world trajectories (subset passing closest or round-robin) in the same local frame
        flow_start = (i * 4) % len(world_flows)
        bound_world = [world_flows[(flow_start + k) % len(world_flows)] for k in range(4)]

        # Ground-truth pose local -> global (small arbitrary vehicle-frame shift/yaw)
        gt_tx = float(rng.uniform(-3.0, 3.0))
        gt_ty = float(rng.uniform(-3.0, 3.0))
        gt_yaw = float(np.deg2rad(rng.uniform(-18.0, 18.0)))
        T_l2g_gt = make_rigid_transform(tx=gt_tx, ty=gt_ty, yaw_rad=gt_yaw)
        T_g2l = np.linalg.inv(T_l2g_gt)

        local_cloud = local_world.transformed(T_g2l, new_frame_id=f"local_{i:02d}")
        # Add realistic 0.04m semantic mapping noise
        local_cloud.points[:, :2] += rng.normal(0.0, 0.04, size=(len(local_cloud.points), 2))
        local_flows = [t.transformed(T_g2l) for t in bound_world]

        # Meter-level GPS drift (no RTK-GPS)
        d_mag = float(rng.uniform(*drift_xy_range))
        d_ang = float(rng.uniform(-np.pi, np.pi))
        d_yaw_sign = -1.0 if rng.random() < 0.5 else 1.0
        d_yaw = float(np.deg2rad(d_yaw_sign * rng.uniform(*drift_yaw_range_deg)))
        T_drift = make_rigid_transform(
            tx=d_mag * float(np.cos(d_ang)),
            ty=d_mag * float(np.sin(d_ang)),
            yaw_rad=d_yaw,
        )
        T_gps = T_drift @ T_l2g_gt

        packets.append(
            LocalSubmapPacket(
                packet_id=f"pkt_{i:02d}",
                semantic_map=local_cloud,
                traffic_flows=local_flows,
                gps_pose_4x4=T_gps,
                timestamp_s=float(i * 5.0),
                window_size_m=window_size_m,
                gt_pose_4x4=T_l2g_gt,
            )
        )
    return packets, overlaps


def _evaluate_method(
    name: str,
    aligner,
    packets: List[LocalSubmapPacket],
    global_map: SemanticPointCloud,
    rr_rte_thresh_m: float = 0.30,
    rr_rre_thresh_deg: float = 2.0,
) -> Tuple[Dict[str, object], List[AlignmentResult], Optional[GeoTransformerMatchOutput]]:
    rtes: List[float] = []
    rres: List[float] = []
    ades: List[float] = []
    mdes: List[float] = []
    latencies: List[float] = []
    peak_vrams: List[float] = []
    results: List[AlignmentResult] = []
    sample_geo_out: Optional[GeoTransformerMatchOutput] = None
    successes = 0

    for idx, pkt in enumerate(packets):
        res = aligner.align(pkt, global_map)
        results.append(res)
        if isinstance(aligner, SemanticGeoTransformerAligner) and aligner.last_match_output is not None:
            peak_vrams.append(aligner.last_match_output.peak_vram_mib)
            if idx == 0:
                sample_geo_out = aligner.last_match_output
        assert pkt.gt_pose_4x4 is not None
        rte, rre = _pose_errors(res.T_align_4x4, pkt.gt_pose_4x4)
        rtes.append(rte)
        rres.append(rre)
        latencies.append(res.latency_ms)
        if rte <= rr_rte_thresh_m and rre <= rr_rre_thresh_deg:
            successes += 1

        gt_flows = [t.transformed(pkt.gt_pose_4x4) for t in pkt.traffic_flows]
        for pred_t, gt_t in zip(res.aligned_traffic_flows, gt_flows):
            rp = resample_trajectory_by_interval(pred_t.points[:, :2], 5.0)
            rg = resample_trajectory_by_interval(gt_t.points[:, :2], 5.0)
            n = min(len(rp), len(rg))
            if n > 0:
                dists = np.linalg.norm(rp[:n] - rg[:n], axis=1)
                ades.append(float(np.mean(dists)))
                mdes.append(float(np.max(dists)))

    mean_ms = float(np.mean(latencies)) if latencies else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 1e-6 else 0.0
    metrics: Dict[str, object] = {
        "name": name,
        "num_pairs": len(packets),
        "registration_recall": float(successes / max(len(packets), 1)),
        "rr_thresh_m": rr_rte_thresh_m,
        "rr_thresh_deg": rr_rre_thresh_deg,
        "rte_mean_m": float(np.mean(rtes)),
        "rte_median_m": float(np.median(rtes)),
        "rre_mean_deg": float(np.mean(rres)),
        "rre_median_deg": float(np.median(rres)),
        "flow_ade_5m_mean_m": float(np.mean(ades)) if ades else 0.0,
        "flow_mde_5m_p90_m": float(np.percentile(mdes, 90)) if mdes else 0.0,
        "latency_mean_ms": mean_ms,
        "throughput_fps": float(fps),
        "peak_vram_mib": float(np.max(peak_vrams)) if peak_vrams else 0.0,
    }
    return metrics, results, sample_geo_out


def _eval_downstream_topology(
    results: List[AlignmentResult],
    global_map: SemanticPointCloud,
    gt_reflines_xy: Dict[str, np.ndarray],
) -> Tuple[Dict[str, object], object, object]:
    """Run Scene 1 pure-geometry topology pipeline on aggregated aligned traffic flows."""
    all_flows: List[Trajectory] = []
    for res in results:
        all_flows.extend(res.aligned_traffic_flows)
    poly = extract_intersection_polygon(global_map, seed_xy=(0.0, 0.0), config=PolygonExtractionConfig())
    trunc = truncate_flows_by_polygon(all_flows, poly)
    grouped = group_endpoints_meanshift(
        trunc, FlowGroupingConfig(meanshift_bandwidth_m=3.0, use_heading_aware_clustering=True)
    )
    graph = build_topology_graph(
        grouped, GraphBuilderConfig(min_flow_support=2, enable_time_decay=False)
    )

    gt_set = set(gt_reflines_xy.keys())
    pred_clean = set()
    noise_edges = 0
    for edge in graph.edges:
        trajs = graph.cluster_trajectories[edge]
        if all(t.is_outlier for t in trajs):
            noise_edges += 1
        else:
            med = graph.medoid_trajectories[edge]
            if med.label_hint in gt_set:
                pred_clean.add(med.label_hint)
            else:
                # Geometric match fallback if label got skewed
                best_k = None
                best_d = 2.0
                rp = resample_trajectory_by_interval(med.points[:, :2], 5.0)
                for k, gxy in gt_reflines_xy.items():
                    rg = resample_trajectory_by_interval(gxy, 5.0)
                    d = float(np.mean(np.min(np.linalg.norm(rp[:, None] - rg[None, :], axis=2), axis=1)))
                    if d < best_d:
                        best_d = d
                        best_k = k
                if best_k is not None:
                    pred_clean.add(best_k)

    tp = len(pred_clean & gt_set)
    fp = max(0, len(graph.edges) - tp)
    fn = len(gt_set - pred_clean)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    stats = {
        "total_aligned_flows": len(all_flows),
        "truncated_flows": len(trunc),
        "start_nodes": int(len(graph.start_nodes_xy)),
        "end_nodes": int(len(graph.end_nodes_xy)),
        "total_edges": int(len(graph.edges)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }
    return stats, poly, graph


# ---------------------------------------------------------------------------
# Plot Helpers (180 dpi, English text, zero missing glyphs)
# ---------------------------------------------------------------------------
def _scatter_semantic(ax, cloud: SemanticPointCloud, alpha: float = 0.7, size_scale: float = 1.0, cmap_override: Optional[str] = None) -> None:
    colors = {
        int(SemanticLabel.LANE_LINE): "#90A4AE",
        int(SemanticLabel.STOP_LINE): "#E53935",
        int(SemanticLabel.ROAD_MARKER): "#546E7A",
        int(SemanticLabel.CROSSWALK): "#FB8C00",
    }
    for lbl, col in colors.items():
        pts = cloud.filter_by_label(lbl)
        if len(pts) > 0:
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                c=cmap_override if cmap_override else col,
                s=(5.5 if lbl != int(SemanticLabel.LANE_LINE) else 3.0) * size_scale,
                alpha=alpha,
                linewidths=0,
            )


def _save_fig1_4way(
    out_path: Path,
    global_map: SemanticPointCloud,
    method_results: List[Tuple[str, Dict[str, object], List[AlignmentResult]]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 11.4), dpi=180)
    plt.subplots_adjust(wspace=0.14, hspace=0.22)
    flow_colors = ["#1E88E5", "#00897B", "#8E24AA", "#D81B60"]

    for ax, (title, m, res_list) in zip(axes.ravel(), method_results):
        # Global static background in muted gray
        _scatter_semantic(ax, global_map, alpha=0.28, size_scale=0.9, cmap_override="#90A4AE")
        # Overlay aggregated aligned local submaps (reveals ghosting when misregistered!)
        for res in res_list[:10]:
            _scatter_semantic(ax, res.aligned_semantic_map, alpha=0.55, size_scale=0.95)
        # Overlay aligned bound dynamic traffic flows
        for i, res in enumerate(res_list[:10]):
            col = flow_colors[i % len(flow_colors)]
            for t in res.aligned_traffic_flows[:2]:
                ax.plot(t.points[:, 0], t.points[:, 1], color=col, lw=0.95, alpha=0.45)

        ax.set_title(
            f"{title}\n"
            f"RR={m['registration_recall']*100:.0f}% | RTE={m['rte_mean_m']:.2f}m | "
            f"RRE={m['rre_mean_deg']:.1f}° | Flow ADE={m['flow_ade_5m_mean_m']:.2f}m",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_aspect("equal")
        ax.set_xlim(-27, 27)
        ax.set_ylim(-27, 27)
        ax.set_xlabel("Global X (m)")
        ax.set_ylabel("Global Y (m)")
        ax.grid(True, alpha=0.2)

    fig.suptitle(
        "Paper 2 Fig. 5 (Sec III-B): 25×25m Submap Alignment & Bound TrafficFlowLayer Overlay (24 Submaps)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_fig2_superpoint_matching(
    out_path: Path,
    global_map: SemanticPointCloud,
    packet: LocalSubmapPacket,
    match_out: GeoTransformerMatchOutput,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), dpi=180)
    # Left: Side-by-side superpoint correspondences (shift local left for clean visualization)
    ax = axes[0]
    shift = np.array([-46.0, 0.0], dtype=np.float64)
    _scatter_semantic(ax, global_map, alpha=0.45, size_scale=0.9)
    local_vis = packet.semantic_map.points[:, :2] + shift[None, :]
    local_lbl = packet.semantic_map.labels
    for lbl, col in (
        (int(SemanticLabel.LANE_LINE), "#78909C"),
        (int(SemanticLabel.STOP_LINE), "#E53935"),
        (int(SemanticLabel.ROAD_MARKER), "#455A64"),
        (int(SemanticLabel.CROSSWALK), "#FB8C00"),
    ):
        mm = local_lbl == lbl
        if np.any(mm):
            ax.scatter(local_vis[mm, 0], local_vis[mm, 1], c=col, s=5, alpha=0.75, linewidths=0)

    src_xy = match_out.src_superpoints_xy + shift[None, :]
    dst_xy = match_out.dst_superpoints_xy
    ax.scatter(src_xy[:, 0], src_xy[:, 1], c="#1565C0", s=16, alpha=0.65, label="Local 25×25m SPs")
    ax.scatter(dst_xy[:, 0], dst_xy[:, 1], c="#2E7D32", s=16, alpha=0.55, label="Global 50×50m SPs")

    n_in = 0
    n_out = 0
    for s_i, d_i, is_in in zip(
        match_out.corr_src_idx[:28],
        match_out.corr_dst_idx[:28],
        match_out.corr_inlier_mask[:28],
    ):
        col = "#00C853" if is_in else "#EF5350"
        lw = 1.25 if is_in else 0.75
        lbl_line = None
        if is_in and n_in == 0:
            lbl_line = "Inlier Correspondence"
        elif not is_in and n_out == 0:
            lbl_line = "Rejected Outlier"
        ax.plot([src_xy[s_i, 0], dst_xy[d_i, 0]], [src_xy[s_i, 1], dst_xy[d_i, 1]], color=col, lw=lw, alpha=0.7, label=lbl_line)
        if is_in:
            n_in += 1
        else:
            n_out += 1
    ax.set_title(
        f"(a) GeoTransformer Superpoint Matches ({int(match_out.corr_inlier_mask.sum())}/{len(match_out.corr_inlier_mask)} inliers)\n"
        f"Device={match_out.device} | Latency={match_out.latency_ms:.1f} ms | VRAM={match_out.peak_vram_mib:.1f} MiB",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_aspect("equal")
    ax.set_xlim(-66, 28)
    ax.set_ylim(-27, 27)
    ax.set_xlabel("X (m) [Local shifted -46m]")
    ax.set_ylabel("Y (m)")
    ax.legend(loc="lower left", fontsize=7)
    ax.grid(True, alpha=0.18)

    # Right: Aligned overlay + rigid transform applied to bound TrafficFlowLayer
    ax = axes[1]
    _scatter_semantic(ax, global_map, alpha=0.35, size_scale=0.9, cmap_override="#90A4AE")
    aligned_cloud = packet.semantic_map.transformed(match_out.T_align_4x4, "global")
    _scatter_semantic(ax, aligned_cloud, alpha=0.85, size_scale=1.2)
    assert packet.gt_pose_4x4 is not None
    rte, rre = _pose_errors(match_out.T_align_4x4, packet.gt_pose_4x4)
    for k, t in enumerate(packet.traffic_flows[:3]):
        tg = t.transformed(packet.gt_pose_4x4)
        tp = t.transformed(match_out.T_align_4x4)
        t_gps = t.transformed(packet.gps_pose_4x4)
        ax.plot(t_gps.points[:, 0], t_gps.points[:, 1], color="#E53935", lw=1.2, linestyle=":", alpha=0.75, label="Raw GPS Flow" if k == 0 else None)
        ax.plot(tg.points[:, 0], tg.points[:, 1], color="#212121", lw=1.6, linestyle="--", alpha=0.75, label="GT Flow" if k == 0 else None)
        ax.plot(tp.points[:, 0], tp.points[:, 1], color="#00897B", lw=2.1, alpha=0.9, label="GeoTransformer Aligned" if k == 0 else None)

    ax.set_title(
        f"(b) Same T_align Applied to Static Markings & Dynamic Flows\n"
        f"RTE={rte:.3f} m | RRE={rre:.2f}° | Fitness={match_out.fitness:.2f}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_aspect("equal")
    ax.set_xlim(-27, 27)
    ax.set_ylim(-27, 27)
    ax.set_xlabel("Global X (m)")
    ax.set_ylabel("Global Y (m)")
    ax.legend(loc="upper right", fontsize=7.2)
    ax.grid(True, alpha=0.2)

    fig.suptitle("Paper 2 Fig. 4: Geometric Transformer Superpoint Matching & LGR Registration", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_fig3_stress_sweep(
    out_path: Path,
    overlap_sweep: Dict[str, List[float]],
    drift_sweep: Dict[str, List[float]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)

    ax = axes[0]
    order_ov = np.argsort(overlap_sweep["overlap_pct"])
    xs = [overlap_sweep["overlap_pct"][i] for i in order_ov]
    icp_s = [overlap_sweep["icp_rr"][i] * 100 for i in order_ov]
    fpfh_s = [overlap_sweep["fpfh_rr"][i] * 100 for i in order_ov]
    geo_s = [overlap_sweep["geo_rr"][i] * 100 for i in order_ov]
    ax.plot(xs, icp_s, "o--", color="#EF5350", lw=2.2, label="Local Semantic ICP")
    ax.plot(xs, fpfh_s, "s-.", color="#FB8C00", lw=2.2, label="FPFH + RANSAC + ICP")
    ax.plot(xs, geo_s, "^-", color="#00897B", lw=2.6, label="CUDA GeoTransformer (Ours)")
    ax.set_title("(a) Registration Recall vs Submap Overlap\n(Large GPS Drift: 2.6m / 18°)", fontsize=10, fontweight="bold")
    ax.set_xlabel("True Point-Level Local-to-Global Overlap (%)")
    ax.set_ylabel("Registration Recall (<0.3m & <2°), %")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1]
    labels = drift_sweep["drift_labels"]
    xi = np.arange(len(labels))
    ax.plot(xi, [v * 100 for v in drift_sweep["icp_rr"]], "o--", color="#EF5350", lw=2.2, label="Local Semantic ICP")
    ax.plot(xi, [v * 100 for v in drift_sweep["fpfh_rr"]], "s-.", color="#FB8C00", lw=2.2, label="FPFH + RANSAC + ICP")
    ax.plot(xi, [v * 100 for v in drift_sweep["geo_rr"]], "^-", color="#00897B", lw=2.6, label="CUDA GeoTransformer (Ours)")
    ax.set_xticks(xi)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_title("(b) Registration Recall vs Initial GPS Drift\n(Low Partial Overlap: ~35%)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Meter-Level GPS Init Error (XY / Yaw)")
    ax.set_ylabel("Registration Recall (<0.3m & <2°), %")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5)

    fig.subplots_adjust(top=0.80, wspace=0.22)
    fig.suptitle("Why Paper 2 Uses GeoTransformer Instead of Local ICP (Low-Overlap & Large-Drift Stress)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_fig4_downstream_topology(
    out_path: Path,
    global_map: SemanticPointCloud,
    topo_items: List[Tuple[str, Dict[str, object], object, object]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(17.2, 4.6), dpi=180)
    cmap = plt.get_cmap("tab10")
    for ax, (label, stats, poly, graph) in zip(axes[:3], topo_items):
        _scatter_semantic(ax, global_map, alpha=0.35, size_scale=0.8)
        closed = np.vstack([poly.vertices_xy, poly.vertices_xy[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color="#0D47A1", lw=1.2, linestyle="--")
        for k, edge in enumerate(graph.edges):
            med = graph.medoid_trajectories[edge]
            ax.plot(med.points[:, 0], med.points[:, 1], color=cmap(k % 10), lw=2.1)
        ax.set_title(
            f"{label}\nEdges={stats['total_edges']} | P={stats['precision']:.2f} R={stats['recall']:.2f} F1={stats['f1']:.2f}",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.set_aspect("equal")
        ax.set_xlim(-24, 24)
        ax.set_ylim(-24, 24)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(True, alpha=0.2)

    ax = axes[3]
    names = ["GPS", "ICP", "GeoTrans"]
    xi = np.arange(len(names))
    w = 0.25
    ps = [float(x[1]["precision"]) for x in topo_items]
    rs = [float(x[1]["recall"]) for x in topo_items]
    fs = [float(x[1]["f1"]) for x in topo_items]
    ax.bar(xi - w, ps, w, label="Precision", color="#42A5F5")
    ax.bar(xi, rs, w, label="Recall", color="#66BB6A")
    ax.bar(xi + w, fs, w, label="F1-Score", color="#00897B")
    for i, fval in enumerate(fs):
        ax.text(i + w, fval + 0.02, f"{fval:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xi)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Score")
    ax.set_title("Downstream Topology\nClosed-Loop Impact", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("End-to-End Closed Loop: Cloud Alignment Quality -> Scene 1 Intersection Topology", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_fig5_real_av2(
    out_path: Path,
    av2_global: SemanticPointCloud,
    av2_city: str,
    av2_log_id: str,
    av2_metrics: List[Tuple[str, Dict[str, object]]],
    av2_geo_results: List[AlignmentResult],
    av2_gps_results: List[AlignmentResult],
    gpu_stats: Dict[str, object],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    # Panel 1: Real AV2 Raw GPS overlay
    ax = axes[0]
    _scatter_semantic(ax, av2_global, alpha=0.35, size_scale=0.8, cmap_override="#90A4AE")
    for res in av2_gps_results[:6]:
        _scatter_semantic(ax, res.aligned_semantic_map, alpha=0.55, size_scale=0.9)
    gps_m = av2_metrics[0][1]
    ax.set_title(
        f"Real AV2 ({av2_city}, {av2_log_id[:8]}) — Raw GPS\n"
        f"RTE={gps_m['rte_mean_m']:.2f}m | RRE={gps_m['rre_mean_deg']:.1f}° | Flow ADE={gps_m['flow_ade_5m_mean_m']:.2f}m",
        fontsize=9.3,
        fontweight="bold",
    )
    ax.set_aspect("equal")
    ax.set_xlim(-30, 30)
    ax.set_ylim(-30, 30)
    ax.set_xlabel("Local X (m)")
    ax.set_ylabel("Local Y (m)")
    ax.grid(True, alpha=0.2)

    # Panel 2: Real AV2 CUDA GeoTransformer aligned overlay
    ax = axes[1]
    _scatter_semantic(ax, av2_global, alpha=0.35, size_scale=0.8, cmap_override="#90A4AE")
    for res in av2_geo_results[:6]:
        _scatter_semantic(ax, res.aligned_semantic_map, alpha=0.65, size_scale=0.95)
        for t in res.aligned_traffic_flows[:1]:
            ax.plot(t.points[:, 0], t.points[:, 1], color="#00897B", lw=1.4, alpha=0.65)
    geo_m = av2_metrics[-1][1]
    ax.set_title(
        f"Real AV2 — CUDA GeoTransformer (GTX 1650)\n"
        f"RR={geo_m['registration_recall']*100:.0f}% | RTE={geo_m['rte_mean_m']:.2f}m | Flow ADE={geo_m['flow_ade_5m_mean_m']:.2f}m",
        fontsize=9.3,
        fontweight="bold",
    )
    ax.set_aspect("equal")
    ax.set_xlim(-30, 30)
    ax.set_ylim(-30, 30)
    ax.set_xlabel("Local X (m)")
    ax.set_ylabel("Local Y (m)")
    ax.grid(True, alpha=0.2)

    # Panel 3: Throughput & Latency comparison (skip zero-compute Raw GPS)
    ax = axes[2]
    comp_items = [(n, m) for n, m in av2_metrics if n != "Raw GPS"]
    names = [n for n, _ in comp_items] + ["Paper 2\n(P5000 ref)"]
    fps_vals = [float(m["throughput_fps"]) for _, m in comp_items] + [20.0]
    colors = ["#FB8C00", "#7E57C2", "#00897B", "#546E7A"][: len(names)]
    bars = ax.bar(range(len(names)), fps_vals, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7.5, rotation=12)
    for b, fv in zip(bars, fps_vals):
        ax.text(b.get_x() + b.get_width() / 2, fv + max(fps_vals) * 0.02, f"{fv:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("Throughput (FPS)")
    ax.set_title(
        f"Registration Throughput (FPS)\n"
        f"GTX 1650 VRAM={gpu_stats['peak_infer_vram_mib']:.1f} MiB | 5s interval cap≈{gpu_stats['fleet_capacity_at_5s']:.0f} veh",
        fontsize=9.2,
        fontweight="bold",
    )
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Exp B: Real Argoverse-2 Alignment & GTX 1650 CUDA Throughput Benchmark", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _write_scene2_report(out_path: Path, summary: Dict[str, object]) -> None:
    methods = summary["exp_a_methods"]
    topo = summary["exp_a_downstream_topology"]
    gpu = summary["gpu_benchmark"]
    train = summary["training"]
    av2 = summary.get("exp_b_real_av2")

    train_elapsed = train.get("elapsed_s")
    train_vram = train.get("peak_train_vram_mib")
    if train.get("loaded_from_checkpoint") and (not train_elapsed or not train_vram):
        train_line = (
            f"- **模型加载**：已加载预训练权重 `{train['loaded_from_checkpoint']}`（设备 `{train['device']}`，"
            f"原始训练步数 `{train['steps_completed']}`，loss `{train['loss_start']:.3f} → {train['loss_end']:.3f}`）。"
        )
    else:
        train_line = (
            f"- **训练记录**（完全 disjoint 的随机路口/T 型路口分布，与评测和真实 AV2 数据零重叠）：设备 `{train['device']}`，"
            f"步数 `{train['steps_completed']}`，耗时 **`{train_elapsed:.1f} s`**，"
            f"loss `{train['loss_start']:.3f} → {train['loss_end']:.3f}`，峰值显存 **`{train_vram:.1f} MiB`**。"
        )
    lines = [
        "# Scene 2 复现报告：云端语义子图配准与车流刚体对齐（Paper 2, IEEE RA-L 2023 Sec III-B）",
        "",
        "## 1. 实验概览与硬件环境",
        "",
        "本报告在 **NVIDIA CUDA GPU（`torch==2.5.1+cu121`）** 上完整复现 **Paper 2 第 III-B 节** 的核心思想——**“借静态路标对齐动态车流”**：",
        "",
        "- 将车端每 5 秒上传的 **`25m × 25m` 局部语义点云**（仅米级 GPS，无 RTK-GPS）与云端 **`50m × 50m` 全局语义点云** 进行配准；",
        "- 将估计出的刚体变换 **`T_align`** 原封不动施加给绑定的动态 **`TrafficFlowLayer`**；",
        "- 实现并真实在 CUDA GPU 上训练了 faithful **`SemanticGeoTransformer`**（CVPR 2022）：`2.0m` 语义超点编码 + **SE(2) 不变几何结构嵌入（成对距离 `d_ij` + 三元组夹角 `α_ijk`）** + 交错几何自注意力/跨注意力 + Dual-Softmax 最优传输匹配 + **LGR 局部到全局配准** + 语义 Kabsch 精配准。",
        train_line,
        "",
        "---",
        "",
        "## 2. Exp A：24 个低重叠大漂移子图四方法横向对比",
        "",
        f"- 局部子图重叠度均值：**`{summary['exp_a_overlap_mean_pct']:.1f}%`**（`25m × 25m` 偏心拐角视野）；初始米级 GPS 漂移：`1.6–3.6 m`、`±9°–24°`。",
        "",
        "| 方法 | RR (`<0.3m & <2°`) | RTE 均值 (m) | RRE 均值 (°) | 绑定车流 ADE_5m (m) | 车流 MDE P90 (m) | 单对耗时 (ms) | 吞吐 (FPS) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        lines.append(
            f"| {m['name']} | {m['registration_recall']*100:.1f}% | {m['rte_mean_m']:.3f} | {m['rre_mean_deg']:.2f} | "
            f"{m['flow_ade_5m_mean_m']:.3f} | {m['flow_mde_5m_p90_m']:.3f} | {m['latency_mean_ms']:.1f} | {m['throughput_fps']:.1f} |"
        )

    lines.extend(
        [
            "",
            "### 下游闭环：配准精度 → Scene 1 路口拓扑 F1",
            "",
            "| 上游配准方法 | 发现边数 | Precision | Recall | **F1** |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, st in topo.items():
        lines.append(
            f"| {label} | {st['total_edges']} | {st['precision']:.3f} | {st['recall']:.3f} | **{st['f1']:.3f}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. GTX 1650 vs Paper 2 Quadro P5000 吞吐对比",
            "",
            f"- **GTX 1650 (`cuda:0`, 4GB)** 实测 `SemanticGeoTransformer` 推理：**`{gpu['gtx1650_mean_ms']:.1f} ms/对`（`{gpu['gtx1650_fps']:.1f} FPS`）**，峰值显存 **`{gpu['peak_infer_vram_mib']:.1f} MiB`**。",
            f"- **Paper 2 参考值**（Quadro P5000）：约 **`20 FPS`**（`50 ms/对`）。",
            f"- **车队承载能力估算**（车端每 `5s` 上传 1 个 `25m × 25m` 子图）：单张 GTX 1650 理论可实时支撑 **`~{gpu['fleet_capacity_at_5s']:.0f}` 辆车** 并发上云配准。",
            "",
        ]
    )

    if av2 is not None:
        m0 = av2["methods"][0]
        av2_rte_th = float(m0.get("rr_thresh_m", 0.5))
        av2_rre_th = float(m0.get("rr_thresh_deg", 3.0))
        lines.extend(
            [
                "---",
                "",
                "## 4. Exp B：Argoverse-2 真实复杂路口云端配准验证",
                "",
                f"- **场景**：`{av2['city']}`，log `{av2['log_id']}`（`{av2['num_pairs']}` 个低重叠 `25×25m` 子图，均值重叠 `{av2['overlap_mean_pct']:.1f}%`）。",
                "",
                f"| 方法 | RR (`<{av2_rte_th:.1f}m & <{av2_rre_th:.1f}°`) | RTE 均值 (m) | RRE 均值 (°) | 绑定车流 ADE_5m (m) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for m in av2["methods"]:
            lines.append(
                f"| {m['name']} | {m['registration_recall']*100:.1f}% | {m['rte_mean_m']:.3f} | {m['rre_mean_deg']:.2f} | {m['flow_ade_5m_mean_m']:.3f} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. 可视化产物清单",
            "",
            "- `fig1_alignment_4way_comparison.png`：四方法 24 子图叠加效果对比（Raw GPS 重影 vs ICP 局部极小值 vs FPFH+RANSAC vs CUDA GeoTransformer 清晰对齐）",
            "- `fig2_superpoint_matching_viz.png`：GeoTransformer 语义超点匹配连线 + 同一 `T_align` 同步对齐静态路标与动态车流",
            "- `fig3_low_overlap_drift_stress.png`：低重叠率与大 GPS 漂移压力扫描（解释为何必须用全局几何 Transformer）",
            "- `fig4_downstream_topology_closed_loop.png`：闭环验证配准质量如何决定 Scene 1 路口拓扑 `Precision / Recall / F1`",
            "- `fig5_real_av2_cloud_alignment.png`：Argoverse-2 真实路口配准与 GTX 1650 吞吐基准",
            "- `semantic_geotransformer_gtx1650.pt`：GTX 1650 训练保存的模型权重",
            "- `aligned_poses_gtx1650.npy`：预计算 `(24, 4, 4)` 变换矩阵（供 Windows 无 GPU 环境下 `GeoTransformerPrecomputedAligner` 离线回放）",
            "",
            "## 6. 面试亮点 Q&A",
            "",
            "- **Q：为什么不直接用 Open3D Semantic ICP？** 道路标线高度重复对称（平行车道线、多条斑马线），当米级 GPS 漂移超过车道宽度（>1.5–2m）或偏航 >10° 且局部子图只有单侧路口角（低重叠 30%）时，ICP 极易陷入“错位对齐相邻车道线/斑马线”的局部极小值。Geometric Transformer 利用**成对距离 `d_ij` 与三元组夹角 `α_ijk` 的全局旋转平移不变性**，无需精确初值即可完成全局匹配。",
            "- **Q：为什么不直接用交通流配准交通流？** 车端只有短时局部轨迹，路口内部无固定参照且车流受拥堵/绕行影响；静态道路标线（停止线、斑马线、箭头）刚性稳定。通过车端将局部 `TrafficFlowLayer` 与 `25×25m` 静态子图刚性绑定，云端只需配准静态点云再把同一个 `T_align` 施加到车流即可。",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demo 2: Full Scene 2 cloud submap alignment with CUDA SemanticGeoTransformer on GTX 1650."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-submaps", type=int, default=24)
    parser.add_argument("--train-steps", type=int, default=560)
    parser.add_argument("--retrain", action="store_true", help="Force retraining even if checkpoint exists.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint.")
    parser.add_argument("--geotransformer-npy", type=str, default=None, help="Offline replay mode using precomputed .npy.")
    parser.add_argument("--output-dir", type=str, default="outputs/scene2")
    parser.add_argument("--av2-root", type=str, default="/data/datasets/Argoverse-2/sensor/val")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--skip-real", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else out_dir / "semantic_geotransformer_gtx1650.pt"
    npy_path = out_dir / "aligned_poses_gtx1650.npy"

    # Build/load SemanticGeoTransformer (unless offline .npy replay was requested)
    train_stats: Dict[str, object] = {}
    geo_runner: Optional[SemanticGeoTransformerRunner] = None
    if args.geotransformer_npy:
        geo_aligner = GeoTransformerPrecomputedAligner(args.geotransformer_npy)
    else:
        if ckpt_path.exists() and not args.retrain:
            geo_runner = SemanticGeoTransformerRunner.load_checkpoint(ckpt_path, prefer_cuda=not args.cpu)
            saved_stats = dict(geo_runner.train_stats) if geo_runner.train_stats else {}
            train_stats = {
                "device": str(geo_runner.device),
                "loaded_from_checkpoint": str(ckpt_path),
                "steps_completed": saved_stats.get("steps_completed", len(geo_runner.train_history)),
                "elapsed_s": saved_stats.get("elapsed_s"),
                "loss_start": saved_stats.get(
                    "loss_start",
                    float(np.mean(geo_runner.train_history[:25])) if geo_runner.train_history else 0.0,
                ),
                "loss_end": saved_stats.get(
                    "loss_end",
                    float(np.mean(geo_runner.train_history[-35:])) if geo_runner.train_history else 0.0,
                ),
                "peak_train_vram_mib": saved_stats.get("peak_train_vram_mib"),
            }
            print(f"[Model] loaded {ckpt_path} on {geo_runner.device}")
        else:
            geo_runner = SemanticGeoTransformerRunner(voxel_size_m=2.0, prefer_cuda=not args.cpu)
            print(f"[Model] training SemanticGeoTransformer ({args.train_steps} steps) on {geo_runner.device}...")
            train_stats = geo_runner.train_synthetic(steps=args.train_steps, seed=2023)
            geo_runner.save_checkpoint(ckpt_path)
            print(
                f"[Model] trained in {train_stats['elapsed_s']:.1f}s | "
                f"loss {train_stats['loss_start']:.3f} -> {train_stats['loss_end']:.3f} | "
                f"peak VRAM {train_stats['peak_train_vram_mib']:.1f} MiB"
            )
        # Warmup 1 pass for clean CUDA latency measurement
        scene_warm = generate_complex_scene1_benchmark(seed=999, total_normal_trips=16)
        pkts_warm, _ = _make_submap_packets(scene_warm.global_semantic_map, scene_warm.trajectories, num_packets=1, seed=999)
        geo_runner.register(pkts_warm[0].semantic_map, scene_warm.global_semantic_map)
        geo_aligner = SemanticGeoTransformerAligner(geo_runner)

    # ===== Exp A: 24-Submap 4-Method Comparison =====
    scene = generate_complex_scene1_benchmark(seed=args.seed, total_normal_trips=100)
    clean_world_flows = [t for t in scene.trajectories if not t.is_outlier]
    packets, overlaps = _make_submap_packets(
        scene.global_semantic_map,
        clean_world_flows,
        num_packets=args.num_submaps,
        seed=100 + args.seed,
        drift_xy_range=(1.6, 3.6),
        drift_yaw_range_deg=(9.0, 24.0),
        crop_radius_range=(7.5, 11.5),
    )

    m_gps, r_gps, _ = _evaluate_method("Raw GPS", GpsOnlyAligner(), packets, scene.global_semantic_map)
    m_icp, r_icp, _ = _evaluate_method(
        "Semantic ICP", SemanticIcpAligner(max_correspondence_m=2.0, prefer_open3d=True), packets, scene.global_semantic_map
    )
    m_fpfh, r_fpfh, _ = _evaluate_method(
        "FPFH+RANSAC+ICP", FpfhRansacIcpAligner(voxel_size_m=0.8), packets, scene.global_semantic_map
    )
    m_geo, r_geo, sample_geo = _evaluate_method(
        "CUDA GeoTransformer", geo_aligner, packets, scene.global_semantic_map
    )

    # Save aligned poses .npy for offline Windows replay
    np.save(npy_path, np.stack([r.T_align_4x4 for r in r_geo], axis=0))

    for m in (m_gps, m_icp, m_fpfh, m_geo):
        print(
            f"[Exp A {m['name']}] RR={m['registration_recall']*100:.1f}% | "
            f"RTE={m['rte_mean_m']:.3f}m | RRE={m['rre_mean_deg']:.2f}deg | "
            f"flow_ADE={m['flow_ade_5m_mean_m']:.3f}m | {m['latency_mean_ms']:.1f}ms ({m['throughput_fps']:.1f} FPS)"
        )

    # Downstream Scene 1 Topology Closed-Loop
    topo_gps, poly_gps, g_gps = _eval_downstream_topology(r_gps, scene.global_semantic_map, scene.gt_reflines_xy)
    topo_icp, poly_icp, g_icp = _eval_downstream_topology(r_icp, scene.global_semantic_map, scene.gt_reflines_xy)
    topo_geo, poly_geo, g_geo = _eval_downstream_topology(r_geo, scene.global_semantic_map, scene.gt_reflines_xy)
    print(
        f"[Downstream Topology] GPS F1={topo_gps['f1']:.3f} | ICP F1={topo_icp['f1']:.3f} | GeoTransformer F1={topo_geo['f1']:.3f}"
    )

    # ===== Exp A2: Low-Overlap & Large-Drift Stress Sweep =====
    overlap_sweep: Dict[str, List[float]] = {}
    drift_sweep: Dict[str, List] = {}
    if not args.skip_sweep and geo_runner is not None:
        ov_pcts, ov_icp, ov_fpfh, ov_geo = [], [], [], []
        for crop_rad, lbl_pct in ((14.0, 28.0), (10.5, 42.0), (7.0, 58.0), (2.5, 76.0)):
            ps, ovs = _make_submap_packets(
                scene.global_semantic_map,
                clean_world_flows,
                num_packets=12,
                seed=300 + int(lbl_pct),
                drift_xy_range=(2.2, 3.2),
                drift_yaw_range_deg=(14.0, 22.0),
                crop_radius_range=(crop_rad, crop_rad + 0.6),
            )
            ov_pcts.append(float(np.mean(ovs) * 100.0))
            ov_icp.append(float(_evaluate_method("ICP", SemanticIcpAligner(2.0), ps, scene.global_semantic_map)[0]["registration_recall"]))
            ov_fpfh.append(float(_evaluate_method("FPFH", FpfhRansacIcpAligner(0.8), ps, scene.global_semantic_map)[0]["registration_recall"]))
            ov_geo.append(float(_evaluate_method("GEO", SemanticGeoTransformerAligner(geo_runner), ps, scene.global_semantic_map)[0]["registration_recall"]))
        overlap_sweep = {"overlap_pct": ov_pcts, "icp_rr": ov_icp, "fpfh_rr": ov_fpfh, "geo_rr": ov_geo}

        dr_labels = ["0.5m/3°", "1.5m/10°", "2.8m/18°", "4.2m/28°"]
        dr_cfgs = [((0.4, 0.7), (2.0, 4.0)), ((1.2, 1.8), (8.0, 12.0)), ((2.4, 3.2), (15.0, 21.0)), ((3.6, 4.8), (24.0, 32.0))]
        dr_icp, dr_fpfh, dr_geo = [], [], []
        for idx_d, (dxy, dyaw) in enumerate(dr_cfgs):
            ps, _ = _make_submap_packets(
                scene.global_semantic_map,
                clean_world_flows,
                num_packets=12,
                seed=500 + idx_d,
                drift_xy_range=dxy,
                drift_yaw_range_deg=dyaw,
                crop_radius_range=(9.5, 10.5),
            )
            dr_icp.append(float(_evaluate_method("ICP", SemanticIcpAligner(2.0), ps, scene.global_semantic_map)[0]["registration_recall"]))
            dr_fpfh.append(float(_evaluate_method("FPFH", FpfhRansacIcpAligner(0.8), ps, scene.global_semantic_map)[0]["registration_recall"]))
            dr_geo.append(float(_evaluate_method("GEO", SemanticGeoTransformerAligner(geo_runner), ps, scene.global_semantic_map)[0]["registration_recall"]))
        drift_sweep = {"drift_labels": dr_labels, "icp_rr": dr_icp, "fpfh_rr": dr_fpfh, "geo_rr": dr_geo}
        print(f"[Stress Overlap RR] GEO={[round(v,2) for v in ov_geo]} | ICP={[round(v,2) for v in ov_icp]} | FPFH={[round(v,2) for v in ov_fpfh]}")
        print(f"[Stress Drift RR]   GEO={[round(v,2) for v in dr_geo]} | ICP={[round(v,2) for v in dr_icp]} | FPFH={[round(v,2) for v in dr_fpfh]}")

    # ===== Exp B: Real Argoverse-2 Intersection Alignment =====
    av2_summary: Optional[Dict[str, object]] = None
    av2_metrics_pairs: List[Tuple[str, Dict[str, object]]] = []
    av2_geo_res: List[AlignmentResult] = []
    av2_gps_res: List[AlignmentResult] = []
    av2_scene = None
    if not args.skip_real and geo_runner is not None:
        best_av2 = find_best_av2_intersection(args.av2_root)
        if best_av2 is not None:
            av2_scene = load_av2_real_intersection(best_av2, window_m=60.0, augment_trips_per_movement=4, max_movements=10, seed=args.seed)
            av2_pkts, av2_ovs = _make_submap_packets(
                av2_scene.semantic_map,
                av2_scene.trajectories,
                num_packets=10,
                seed=700,
                drift_xy_range=(1.8, 3.2),
                drift_yaw_range_deg=(12.0, 22.0),
                crop_radius_range=(6.5, 10.5),
            )
            mg, av2_gps_res, _ = _evaluate_method("Raw GPS", GpsOnlyAligner(), av2_pkts, av2_scene.semantic_map, rr_rte_thresh_m=0.5, rr_rre_thresh_deg=3.0)
            mi, _, _ = _evaluate_method("Semantic ICP", SemanticIcpAligner(2.0), av2_pkts, av2_scene.semantic_map, rr_rte_thresh_m=0.5, rr_rre_thresh_deg=3.0)
            mf, _, _ = _evaluate_method("FPFH+RANSAC", FpfhRansacIcpAligner(0.8), av2_pkts, av2_scene.semantic_map, rr_rte_thresh_m=0.5, rr_rre_thresh_deg=3.0)
            mq, av2_geo_res, _ = _evaluate_method("CUDA GeoTrans", SemanticGeoTransformerAligner(geo_runner), av2_pkts, av2_scene.semantic_map, rr_rte_thresh_m=0.5, rr_rre_thresh_deg=3.0)
            av2_metrics_pairs = [("Raw GPS", mg), ("Semantic ICP", mi), ("FPFH+RANSAC", mf), ("CUDA GeoTrans", mq)]
            av2_summary = {
                "log_id": av2_scene.log_id,
                "city": av2_scene.city,
                "num_pairs": len(av2_pkts),
                "overlap_mean_pct": float(np.mean(av2_ovs) * 100.0),
                "methods": [mg, mi, mf, mq],
            }
            print(
                f"[Exp B Real AV2] {av2_scene.city} {av2_scene.log_id[:8]} | "
                f"GPS ADE={mg['flow_ade_5m_mean_m']:.2f}m | ICP RR={mi['registration_recall']*100:.0f}% | "
                f"GeoTrans RR={mq['registration_recall']*100:.0f}% ADE={mq['flow_ade_5m_mean_m']:.2f}m"
            )

    geo_fps = float(m_geo["throughput_fps"])
    gpu_stats = {
        "device": str(geo_runner.device) if geo_runner else "precomputed_npy",
        "gtx1650_mean_ms": float(m_geo["latency_mean_ms"]),
        "gtx1650_fps": geo_fps,
        "peak_infer_vram_mib": float(m_geo["peak_vram_mib"]),
        "paper2_p5000_ref_fps": 20.0,
        "fleet_capacity_at_5s": float(geo_fps * 5.0),
    }

    if not args.skip_plots:
        _save_fig1_4way(
            out_dir / "fig1_alignment_4way_comparison.png",
            scene.global_semantic_map,
            [
                ("Raw Meter-Level GPS", m_gps, r_gps),
                ("Local Semantic ICP (Open3D)", m_icp, r_icp),
                ("Global FPFH + RANSAC + ICP", m_fpfh, r_fpfh),
                ("CUDA SemanticGeoTransformer (Ours)", m_geo, r_geo),
            ],
        )
        if sample_geo is not None:
            _save_fig2_superpoint_matching(
                out_dir / "fig2_superpoint_matching_viz.png",
                scene.global_semantic_map,
                packets[0],
                sample_geo,
            )
        if overlap_sweep and drift_sweep:
            _save_fig3_stress_sweep(out_dir / "fig3_low_overlap_drift_stress.png", overlap_sweep, drift_sweep)
        _save_fig4_downstream_topology(
            out_dir / "fig4_downstream_topology_closed_loop.png",
            scene.global_semantic_map,
            [
                ("GPS Only", topo_gps, poly_gps, g_gps),
                ("Semantic ICP", topo_icp, poly_icp, g_icp),
                ("GeoTransformer", topo_geo, poly_geo, g_geo),
            ],
        )
        if av2_summary is not None and av2_scene is not None:
            _save_fig5_real_av2(
                out_dir / "fig5_real_av2_cloud_alignment.png",
                av2_scene.semantic_map,
                av2_scene.city,
                av2_scene.log_id,
                av2_metrics_pairs,
                av2_geo_res,
                av2_gps_res,
                gpu_stats,
            )

    summary = {
        "training": train_stats,
        "gpu_benchmark": gpu_stats,
        "exp_a_overlap_mean_pct": float(np.mean(overlaps) * 100.0),
        "exp_a_methods": [m_gps, m_icp, m_fpfh, m_geo],
        "exp_a_downstream_topology": {
            "Raw GPS": topo_gps,
            "Semantic ICP": topo_icp,
            "CUDA GeoTransformer": topo_geo,
        },
        "stress_overlap_sweep": overlap_sweep,
        "stress_drift_sweep": drift_sweep,
        "exp_b_real_av2": av2_summary,
    }
    (out_dir / "scene2_metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_scene2_report(out_dir / "scene2_report.md", summary)
    print(f"[Artifacts] saved under {out_dir}")


if __name__ == "__main__":
    main()
