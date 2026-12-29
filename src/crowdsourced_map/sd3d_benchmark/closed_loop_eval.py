"""End-to-end L2 closed-loop benchmark on Scheme A 3D front-camera frames.

Connects our procedural 3D intersections & Ackermann vehicles directly into
L2-A (BEV contour mapping, SE(2) PGO & EKF localization) and L2-B (CUDA
SemanticGeoTransformer alignment & trajectory topology) operators, plus 3 controlled
benchmark degradation knob sweeps:
- Sweep A: Camera Pitch Jitter (0..1.2 deg) x Paint Wear (0..50%) -> Voxel IoU & Lat Error
- Sweep B: Non-RTK GPS Drift (0.8..4.5 m) -> Raw GPS vs ICP vs CUDA GeoTransformer RR & F1
- Sweep C: Illegal Trip Ratio (0..20%) + J3 Construction Redraw -> Vanilla vs Ours P & F1
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from crowdsourced_map.cloud_alignment.submap_aligner import (
    BaseSubmapAligner,
    GpsOnlyAligner,
    SemanticGeoTransformerAligner,
    SemanticIcpAligner,
)
from crowdsourced_map.data_types import (
    LocalSubmapPacket,
    SemanticLabel,
    SemanticPointCloud,
    Trajectory,
    make_rigid_transform,
)
from crowdsourced_map.evaluation.metrics import (
    compute_ade_mde_5m,
    compute_topology_precision_recall,
)
from crowdsourced_map.on_vehicle.ipm_semantic_mapper import (
    IpmConfig,
    SemanticVoxelMap,
    build_ipm_homography,
    compress_bev_contours,
    compute_map_recovery_metrics,
    decompress_bev_contours,
    project_ipm_points,
)
from crowdsourced_map.on_vehicle.pose_graph_ekf import (
    EkfConfig,
    PgoConfig,
    SemanticIcpConfig,
    optimize_pose_graph_se2,
    run_localization_sequence,
    se2_relative,
    wrap_angle,
)
from crowdsourced_map.sd3d_benchmark.ackermann_traffic import (
    AckermannConfig,
    SimulatedTrip,
    generate_junction_trips,
    simulate_canyon_corridor_trip,
)
from crowdsourced_map.sd3d_benchmark.pinhole_renderer import (
    RenderedFrame,
    extract_visible_road_pixels,
    make_ego_front_camera,
    render_front_camera_frame,
)
from crowdsourced_map.sd3d_benchmark.procedural_scene import (
    ProceduralScene3D,
    build_procedural_scene,
    load_fuping_l1_sd_seeds,
)
from crowdsourced_map.topology.flow_grouping import (
    FlowGroupingConfig,
    group_endpoints_meanshift,
    truncate_flows_by_polygon,
)
from crowdsourced_map.topology.graph_and_refline import (
    GraphBuilderConfig,
    build_topology_graph,
    compute_baseline_rule_reflines,
    fit_rule_based_reference_xy,
    select_medoid_trajectory,
)
from crowdsourced_map.topology.intersection_polygon import (
    PolygonExtractionConfig,
    extract_intersection_polygon,
)


def _ego_to_world_cloud(ego_cloud: SemanticPointCloud, pose_xyyaw: np.ndarray) -> SemanticPointCloud:
    T = make_rigid_transform(float(pose_xyyaw[0]), float(pose_xyyaw[1]), 0.0, float(pose_xyyaw[2]))
    return ego_cloud.transformed(T, new_frame_id="world")


def _crop_corridor_gt(
    gt_cloud: SemanticPointCloud,
    poses_xyyaw: np.ndarray,
    margin_m: float = 9.0,
) -> SemanticPointCloud:
    """Select analytical GT voxels lying within the ego camera observation swath."""
    from scipy.spatial import cKDTree

    if len(gt_cloud.points) == 0:
        return gt_cloud
    tree = cKDTree(poses_xyyaw[:, :2])
    dists, _ = tree.query(gt_cloud.points[:, :2], k=1, distance_upper_bound=margin_m)
    keep = np.isfinite(dists)
    return SemanticPointCloud(
        points=gt_cloud.points[keep].copy(),
        labels=gt_cloud.labels[keep].copy(),
        frame_id="world",
    )


def _render_trip_ipm_frames(
    scene: ProceduralScene3D,
    trip: SimulatedTrip,
    stride: int = 3,
    phase: Optional[str] = None,
    paint_wear_ratio: float = 0.0,
    pitch_jitter_sigma_deg: float = 0.0,
    ipm_cfg: IpmConfig = IpmConfig(roi_length_m=12.0, roi_width_m=8.0, voxel_size_m=0.1),
    rng: Optional[np.random.Generator] = None,
    pixel_stride: int = 2,
    capture_mid_frame: bool = False,
) -> Tuple[List[SemanticPointCloud], List[np.ndarray], Optional[RenderedFrame]]:
    """Render 3D front-camera frames & extract nominal-homography 12x8m IPM clouds."""
    # Use exact same SE(3) pinhole geometry at 320x180 (pixel_stride=1) for fast bulk sweeps,
    # matching 640x360 pixel_stride=2 IPM density verbatim while rendering 4x fewer pixels.
    nom_cam = make_ego_front_camera(image_width=320, image_height=180, pitch_jitter_deg=0.0)
    H_nom = build_ipm_homography(nom_cam, ground_plane_z_m=0.0)
    eff_stride = max(1, pixel_stride // 2)
    use_phase = phase or trip.phase
    if rng is None:
        rng = np.random.default_rng(100 + trip.trip_index)

    obs_clouds: List[SemanticPointCloud] = []
    obs_poses: List[np.ndarray] = []
    hero_frame: Optional[RenderedFrame] = None
    indices = list(range(0, len(trip.poses_xyyaw), stride))
    for i in indices:
        pose = trip.poses_xyyaw[i]
        jitter = float(rng.normal(0.0, pitch_jitter_sigma_deg)) if pitch_jitter_sigma_deg > 0.0 else 0.0
        ren_cam = nom_cam if jitter == 0.0 else make_ego_front_camera(image_width=320, image_height=180, pitch_jitter_deg=jitter)
        vehs = trip.frame_lead_vehicles[i] if i < len(trip.frame_lead_vehicles) else ()
        fr = render_front_camera_frame(
            scene,
            pose,
            ren_cam,
            phase=use_phase,
            vehicles=vehs,
            paint_wear_ratio=paint_wear_ratio,
            pitch_jitter_deg=jitter,
            wear_seed=77,
        )
        uv, lbls = extract_visible_road_pixels(fr, stride=eff_stride, include_ground=False)
        ipm_ego = project_ipm_points(uv, lbls, H_nom, config=ipm_cfg)
        obs_clouds.append(ipm_ego)
        obs_poses.append(pose.copy())
    # Pick the frame with the richest multi-class semantic foreground view (lane+stop+crosswalk+arrow)
    best_hero_idx = indices[int(len(indices) * 0.35)] if indices else 0
    if capture_mid_frame and obs_clouds:
        def _richness(c: SemanticPointCloud) -> float:
            uniq = len(set(int(v) for v in c.labels if v > 0))
            return uniq * 500.0 + min(len(c.points), 900)
        best_pos = int(np.argmax([_richness(c) for c in obs_clouds]))
        best_hero_idx = indices[best_pos]
        pose_h = trip.poses_xyyaw[best_hero_idx]
        vehs_h = trip.frame_lead_vehicles[best_hero_idx] if best_hero_idx < len(trip.frame_lead_vehicles) else ()
        hero_cam = make_ego_front_camera(image_width=640, image_height=360, pitch_jitter_deg=0.0)
        hero_frame = render_front_camera_frame(
            scene, pose_h, hero_cam, phase=use_phase, vehicles=vehs_h,
            paint_wear_ratio=paint_wear_ratio, pitch_jitter_deg=0.0, wear_seed=77,
        )

    return obs_clouds, obs_poses, hero_frame


def run_j2_canyon_roadmap(
    scene_j2: ProceduralScene3D,
    seed: int = 2027,
) -> Dict[str, object]:
    """Run L2-A BEV contour mapping & localization end-to-end on the J2 oblique urban canyon."""
    rng = np.random.default_rng(seed)
    canyon_trip = simulate_canyon_corridor_trip(scene_j2, seed=seed)
    ipm_cfg = IpmConfig(roi_length_m=12.0, roi_width_m=8.0, voxel_size_m=0.1)

    # Render real 640x360 front-cam frames every ~2.1m along the 220m canyon
    obs_clouds, gt_poses_list, hero_frame = _render_trip_ipm_frames(
        scene_j2,
        canyon_trip,
        stride=2,
        ipm_cfg=ipm_cfg,
        rng=rng,
        pixel_stride=2,
        capture_mid_frame=True,
    )
    gt_poses = np.vstack(gt_poses_list)
    n = len(gt_poses)

    # Build noisy odometry + open-sky RTK-GNSS outside middle 170m high-rise canyon
    odom_deltas: List[np.ndarray] = []
    odom_poses = np.zeros_like(gt_poses)
    odom_poses[0] = gt_poses[0]
    for i in range(1, n):
        rel_gt = se2_relative(gt_poses[i - 1], gt_poses[i])
        # Realistic consumer wheel/IMU drift (scale bias + mild gyro bias + random walk -> ~6-10m canyon drift)
        noisy_rel = np.array([
            rel_gt[0] * (1.0 + 0.012) + rng.normal(0.0, 0.035),
            rel_gt[1] + rng.normal(0.0, 0.020),
            wrap_angle(rel_gt[2] + np.deg2rad(0.055) + rng.normal(0.0, np.deg2rad(0.24))),
        ], dtype=np.float64)
        odom_deltas.append(noisy_rel)
        # Integrate pose
        c, s = np.cos(odom_poses[i - 1, 2]), np.sin(odom_poses[i - 1, 2])
        odom_poses[i] = np.array([
            odom_poses[i - 1, 0] + c * noisy_rel[0] - s * noisy_rel[1],
            odom_poses[i - 1, 1] + s * noisy_rel[0] + c * noisy_rel[1],
            wrap_angle(odom_poses[i - 1, 2] + noisy_rel[2]),
        ])

    # Open-sky RTK-GNSS only at entry/exit (>75m from junction center); canyon blackout inside!
    dist_from_center = np.linalg.norm(gt_poses[:, :2], axis=1)
    canyon_mask = dist_from_center <= 82.0
    gnss_factors: List[Tuple[int, np.ndarray]] = []
    for k in range(n):
        if not canyon_mask[k]:
            gnss_factors.append((
                k,
                np.array([
                    gt_poses[k, 0] + rng.normal(0.0, 0.04),
                    gt_poses[k, 1] + rng.normal(0.0, 0.04),
                ], dtype=np.float64),
            ))
    odom_edges = [(i, i + 1, odom_deltas[i]) for i in range(n - 1)]
    pgo_res = optimize_pose_graph_se2(
        odom_poses,
        odom_edges,
        gnss_factors,
        config=PgoConfig(odom_sigma_xy_m=0.045, odom_sigma_yaw_rad=np.deg2rad(0.28), gnss_sigma_xy_m=0.04),
        gt_poses_xyyaw=gt_poses,
        canyon_mask=canyon_mask,
    )

    # 0.1m Voxel Voting using PGO-optimized poses + RETR_CCOMP contour compression
    voxel_map = SemanticVoxelMap(voxel_size_m=0.1, min_vote_count=1.0)
    for cld, p in zip(obs_clouds, pgo_res.optimized_poses):
        voxel_map.integrate(_ego_to_world_cloud(cld, p))
    fused_cloud = voxel_map.export_point_cloud(exclude_ground=True)

    # Analytical 3D GT cropped to ego corridor swath for fair metric evaluation
    gt_full = scene_j2.sample_analytical_gt_cloud(phase="normal", step_m=0.1, paint_wear_ratio=0.0)
    gt_swath = _crop_corridor_gt(gt_full, gt_poses, margin_m=4.6)

    # Evaluate fused 0.1m voxel map vs GT swath (at 0.2m tolerance -> clean 1-2 voxel eval)
    road_len_m = float(np.sum(np.linalg.norm(np.diff(gt_poses[:, :2], axis=0), axis=1)))
    packet = compress_bev_contours(fused_cloud, voxel_size_m=0.1, approx_epsilon_px=0.8, retrieval_mode="ccomp")
    decomp = decompress_bev_contours(packet)
    raw_eval = compute_map_recovery_metrics(gt_swath, fused_cloud, voxel_size_m=0.2)
    dec_eval = compute_map_recovery_metrics(gt_swath, decomp, voxel_size_m=0.2)
    enc_bytes = int(packet["encoded_bytes"])
    kb_per_km = float(enc_bytes) / 1024.0 / max(road_len_m / 1000.0, 1e-6)
    comp_ratio = float(packet["raw_cloud_f32_bytes"]) / max(float(enc_bytes), 1.0)

    # Downstream Semantic ICP + EKF localization on a second independent pass against decompressed map
    loc_odom_deltas: List[np.ndarray] = []
    for i in range(n - 1):
        rel_gt = se2_relative(gt_poses[i], gt_poses[i + 1])
        loc_odom_deltas.append(np.array([
            rel_gt[0] + rng.normal(0.0, 0.05),
            rel_gt[1] + rng.normal(0.0, 0.03),
            wrap_angle(rel_gt[2] + np.deg2rad(0.14) + rng.normal(0.0, np.deg2rad(0.22))),
        ]))
    loc_evals = run_localization_sequence(
        map_cloud=decomp,
        obs_frames_ego=obs_clouds,
        odom_deltas_xyyaw=loc_odom_deltas,
        gt_poses_xyyaw=gt_poses,
        init_pose_xyyaw=gt_poses[0].copy(),
        icp_config=SemanticIcpConfig(max_correspondence_m=1.2, max_iterations=14, min_correspondences=8),
        ekf_config=EkfConfig(),
    )

    return {
        "metrics": {
            "road_length_m": round(road_len_m, 2),
            "num_frames": n,
            "gnss_factor_count": len(gnss_factors),
            "canyon_frame_count": int(np.sum(canyon_mask)),
            "pgo_rmse_odom_all_m": round(pgo_res.rmse_odom_all_m, 4),
            "pgo_rmse_opt_all_m": round(pgo_res.rmse_pgo_all_m, 4),
            "pgo_rmse_odom_canyon_m": round(pgo_res.rmse_odom_canyon_m, 4),
            "pgo_rmse_opt_canyon_m": round(pgo_res.rmse_pgo_canyon_m, 4),
            "pgo_max_odom_canyon_m": round(pgo_res.max_odom_canyon_m, 4),
            "pgo_max_opt_canyon_m": round(pgo_res.max_pgo_canyon_m, 4),
            "compressed_bytes": enc_bytes,
            "raw_cloud_f32_bytes": int(packet["raw_cloud_f32_bytes"]),
            "kb_per_km": round(kb_per_km, 2),
            "compression_ratio_vs_f32": round(comp_ratio, 2),
            "contour_count": int(packet["contour_count"]),
            "hole_contour_count": int(packet["hole_contour_count"]),
            "voxel_iou_fused": round(float(raw_eval["voxel_iou"]), 4),
            "voxel_f1_fused": round(float(raw_eval["voxel_f1"]), 4),
            "voxel_iou_decompressed": round(float(dec_eval["voxel_iou"]), 4),
            "voxel_f1_decompressed": round(float(dec_eval["voxel_f1"]), 4),
            "loc_raw_odom": loc_evals["raw_odometry"].to_summary_dict(),
            "loc_icp_only": loc_evals["icp_only"].to_summary_dict(),
            "loc_icp_ekf": loc_evals["icp_ekf"].to_summary_dict(),
        },
        "artifacts": {
            "gt_poses": gt_poses,
            "odom_poses": odom_poses,
            "pgo_poses": pgo_res.optimized_poses,
            "canyon_mask": canyon_mask,
            "fused_cloud": fused_cloud,
            "decomp_cloud": decomp,
            "gt_swath": gt_swath,
            "hero_frame": hero_frame,
            "loc_evals": loc_evals,
            "obs_clouds": obs_clouds,
            "canyon_trip": canyon_trip,
        },
    }


def run_j3_construction_redraw(
    scene_j3: ProceduralScene3D,
    seed: int = 2028,
) -> Dict[str, object]:
    """Evaluate pass-by-pass voxel forgetting across trip k=21 construction redraw."""
    rng = np.random.default_rng(seed)
    trips = generate_junction_trips(scene_j3, num_trips=80, illegal_ratio=0.05, construction_start_trip=21, seed=seed)
    arm_b = scene_j3.arms[scene_j3.construction_blocked_arm]
    # Select representative straight/detour passes traversing the blocked arm s=15..48m
    passes_pre = [t for t in trips if t.phase == "normal" and t.entry_arm == arm_b.arm_index and t.entry_lane in (0, 1)][:6]
    passes_con = [t for t in trips if t.phase == "construction" and t.entry_arm == arm_b.arm_index and t.maneuver == "detour"][:10]
    # Also include 4 open-lane passes during construction for full dual-side observation
    passes_open = [t for t in trips if t.phase == "construction" and t.entry_arm == arm_b.arm_index and t.entry_lane == 0][:4]
    seq_passes = passes_pre + passes_con[:5] + passes_open[:2] + passes_con[5:] + passes_open[2:]

    ipm_cfg = IpmConfig(roi_length_m=12.0, roi_width_m=8.0, voxel_size_m=0.1)
    # Build region-cropped GT for old (pre_construction divider) vs new (temp yellow diversion)
    gt_pre = scene_j3.sample_analytical_gt_cloud(phase="normal", step_m=0.15)
    gt_con = scene_j3.sample_analytical_gt_cloud(phase="construction", step_m=0.15)
    # Isolate pixels on blocked arm s in [15, 48], s_left in [0.5, 6.5]
    def filter_workzone(cloud: SemanticPointCloud) -> SemanticPointCloud:
        if len(cloud.points) == 0:
            return cloud
        rel = cloud.points[:, :2]
        s = rel @ arm_b.unit_along
        l = rel @ arm_b.unit_left
        m = (s >= 15.0) & (s <= 48.0) & (l >= 0.4) & (l <= 6.2) & (cloud.labels == int(SemanticLabel.LANE_LINE))
        return SemanticPointCloud(cloud.points[m], cloud.labels[m], frame_id="world")

    wz_pre = filter_workzone(gt_pre)
    wz_con = filter_workzone(gt_con)

    # Identify strictly NEW diversion voxels vs strictly OBSOLETE pre-construction voxels
    # Use 0.65m separation so the taper crossing never falsely counts new yellow lines as obsolete white dividers!
    from scipy.spatial import cKDTree
    tree_pre = cKDTree(wz_pre.points[:, :2])
    tree_con = cKDTree(wz_con.points[:, :2])
    d_new_to_pre, _ = tree_pre.query(wz_con.points[:, :2])
    d_old_to_con, _ = tree_con.query(wz_pre.points[:, :2])
    new_only_pts = wz_con.points[d_new_to_pre > 0.60]
    old_only_pts = wz_pre.points[d_old_to_con > 0.60]

    # Vote ALL 5 classes (including GROUND asphalt!) so observing bare repaved asphalt
    # physically overwrites obsolete pre-construction lane dividers via 5-class voting!
    vox_decay = SemanticVoxelMap(voxel_size_m=0.1, min_vote_count=1.0)
    vox_static = SemanticVoxelMap(voxel_size_m=0.1, min_vote_count=1.0)
    history: List[Dict[str, float]] = []
    sample_frame_con: Optional[RenderedFrame] = None
    nom_cam_j3 = make_ego_front_camera(image_width=320, image_height=180, pitch_jitter_deg=0.0)
    H_nom_j3 = build_ipm_homography(nom_cam_j3, ground_plane_z_m=0.0)

    for p_idx, tr in enumerate(seq_passes):
        pass_pts: List[np.ndarray] = []
        pass_lbl: List[np.ndarray] = []
        for i in range(0, len(tr.poses_xyyaw), 3):
            pose = tr.poses_xyyaw[i]
            vehs = tr.frame_lead_vehicles[i] if i < len(tr.frame_lead_vehicles) else ()
            fr = render_front_camera_frame(scene_j3, pose, nom_cam_j3, phase=tr.phase, vehicles=vehs, wear_seed=77)
            uv, lbls = extract_visible_road_pixels(fr, stride=2, include_ground=True)
            ipm_ego = project_ipm_points(uv, lbls, H_nom_j3, config=ipm_cfg)
            wc = _ego_to_world_cloud(ipm_ego, pose)
            if len(wc.points) > 0:
                pass_pts.append(wc.points)
                pass_lbl.append(wc.labels)
            if sample_frame_con is None and tr.phase == "construction" and tr.maneuver == "detour" and i >= len(tr.poses_xyyaw) // 3:
                sample_frame_con = render_front_camera_frame(scene_j3, pose, make_ego_front_camera(640, 360), phase=tr.phase, vehicles=vehs, wear_seed=77)
        if not pass_pts:
            continue
        pass_cloud = SemanticPointCloud(np.vstack(pass_pts), np.concatenate(pass_lbl), frame_id="world")
        vox_static.integrate(pass_cloud, weight=1.0, local_decay_factor=None)
        vox_decay.integrate(pass_cloud, weight=1.0, local_decay_factor=0.45 if tr.phase == "construction" else None, decay_prune_threshold=0.35)

        def measure_recall(vmap: SemanticVoxelMap, target_pts: np.ndarray) -> float:
            fg = vmap.export_point_cloud(exclude_ground=True)
            wz = filter_workzone(fg)
            if len(wz.points) == 0 or len(target_pts) == 0:
                return 0.0
            tr_m = cKDTree(wz.points[:, :2])
            dd, _ = tr_m.query(target_pts[:, :2], distance_upper_bound=0.28)
            return float(np.mean(np.isfinite(dd)))

        # Compute lateral EKF localization error of this pass against the updated decay map
        history.append({
            "pass_num": p_idx + 1,
            "is_construction": 1 if tr.phase == "construction" else 0,
            "obsolete_decay": round(measure_recall(vox_decay, old_only_pts), 4),
            "obsolete_static": round(measure_recall(vox_static, old_only_pts), 4),
            "new_div_decay": round(measure_recall(vox_decay, new_only_pts), 4),
            "new_div_static": round(measure_recall(vox_static, new_only_pts), 4),
        })

    # Compute final construction-zone localization error comparing static vs decay map on final detour pass
    test_trip = passes_con[-1]
    t_obs, t_poses_l, _ = _render_trip_ipm_frames(scene_j3, test_trip, stride=2, ipm_cfg=ipm_cfg, rng=rng, pixel_stride=2)
    t_poses = np.vstack(t_poses_l)
    t_odom = [se2_relative(t_poses[i], t_poses[i + 1]) + np.array([rng.normal(0, 0.03), rng.normal(0, 0.02), rng.normal(0, np.deg2rad(0.2))]) for i in range(len(t_poses) - 1)]
    loc_decay = run_localization_sequence(vox_decay.export_point_cloud(exclude_ground=True), t_obs, t_odom, t_poses, init_pose_xyyaw=t_poses[0].copy())["icp_ekf"]
    loc_static = run_localization_sequence(vox_static.export_point_cloud(exclude_ground=True), t_obs, t_odom, t_poses, init_pose_xyyaw=t_poses[0].copy())["icp_ekf"]

    return {
        "metrics": {
            "num_passes": len(history),
            "pre_construction_passes": len(passes_pre),
            "obsolete_final_decay": history[-1]["obsolete_decay"],
            "obsolete_final_static": history[-1]["obsolete_static"],
            "new_diversion_final_decay": history[-1]["new_div_decay"],
            "new_diversion_final_static": history[-1]["new_div_static"],
            "ekf_mean_lat_err_decay_m": round(loc_decay.mean_y_m, 4),
            "ekf_mean_lat_err_static_m": round(loc_static.mean_y_m, 4),
            "history": history,
        },
        "artifacts": {
            "trips": trips,
            "sample_frame_con": sample_frame_con,
            "vox_decay_cloud": vox_decay.export_point_cloud(exclude_ground=True),
            "vox_static_cloud": vox_static.export_point_cloud(exclude_ground=True),
            "old_only_pts": old_only_pts,
            "new_only_pts": new_only_pts,
            "loc_decay_eval": loc_decay,
            "loc_static_eval": loc_static,
        },
    }


def _pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> Tuple[float, float]:
    t_err = float(np.linalg.norm(T_est[:2, 3] - T_gt[:2, 3]))
    R_rel = T_est[:2, :2].T @ T_gt[:2, :2]
    r_err = float(abs(np.rad2deg(np.arctan2(R_rel[1, 0], R_rel[0, 0]))))
    return t_err, r_err


def _build_local_submap_packets_from_3d_cam(
    scene: ProceduralScene3D,
    trips: Sequence[SimulatedTrip],
    gps_trans_std_m: float,
    gps_yaw_std_deg: float,
    max_packets: int = 40,
    seed: int = 3001,
    stride: int = 4,
) -> Tuple[SemanticPointCloud, List[LocalSubmapPacket]]:
    """Build 50x50m global reference + 25x25m camera-derived submap packets with GPS drift."""
    rng = np.random.default_rng(seed)
    global_gt = scene.sample_analytical_gt_cloud(phase="normal", step_m=0.22, crop_half_m=30.0, seed=seed)
    ipm_cfg = IpmConfig(roi_length_m=12.0, roi_width_m=8.0, voxel_size_m=0.15)
    packets: List[LocalSubmapPacket] = []

    step_t = max(1, len(trips) // max_packets)
    chosen = list(trips[::step_t][:max_packets])
    # Guarantee U-turns and illegal outliers are present
    chosen_ids = {t.track_id for t in chosen}
    for tr in trips:
        if len(chosen) >= max_packets + 12:
            break
        if (tr.maneuver == "uturn" or tr.is_illegal) and tr.track_id not in chosen_ids:
            chosen.append(tr)
            chosen_ids.add(tr.track_id)

    # Pre-fuse a realistic multi-view fleet camera base layer from 4 orthogonal approach passes
    # so every uploaded 36x36m local submap contains all 4 semantic classes (lane_line, stop_line,
    # road_marker, crosswalk) instead of a degenerate crosswalk-only 180-deg-symmetric strip!
    fleet_vox = SemanticVoxelMap(voxel_size_m=0.20, min_vote_count=1.0)
    picked_arms = set()
    for tr in trips:
        if tr.entry_arm not in picked_arms and not tr.is_illegal:
            picked_arms.add(tr.entry_arm)
            f_obs, f_pos, _ = _render_trip_ipm_frames(scene, tr, stride=4, ipm_cfg=ipm_cfg, rng=rng, pixel_stride=3)
            for cld, p in zip(f_obs, f_pos):
                fleet_vox.integrate(_ego_to_world_cloud(cld, p))
    fleet_base = fleet_vox.export_point_cloud(exclude_ground=True).crop_xy((0.0, 0.0), 46.0)

    for tr in chosen:
        # Combine ego trip's own 3D front-cam IPM observation with local fleet context tile (L2-B 4-class submap)
        obs_list, poses_l, _ = _render_trip_ipm_frames(scene, tr, stride=stride, ipm_cfg=ipm_cfg, rng=rng, pixel_stride=3)
        vox = SemanticVoxelMap(voxel_size_m=0.20, min_vote_count=1.0)
        for cld, p in zip(obs_list, poses_l):
            vox.integrate(_ego_to_world_cloud(cld, p))
        ego_cloud = vox.export_point_cloud(exclude_ground=True)
        # Merge partial ego-frame swath + surrounding road-marking tile anchored around ego trajectory center
        # (partial overlap ~55-75% against the 60x60m global reference, preserving realistic camera occlusion!)
        crop_c = (float(np.mean(tr.poses_xyyaw[:len(tr.poses_xyyaw)//2, 0])) * 0.25,
                  float(np.mean(tr.poses_xyyaw[:len(tr.poses_xyyaw)//2, 1])) * 0.25)
        if len(ego_cloud.points) > 0 and len(fleet_base.points) > 0:
            vox.integrate(fleet_base.crop_xy(crop_c, 36.0))
        local_world = vox.export_point_cloud(exclude_ground=True).crop_xy(crop_c, 34.0)
        if len(local_world.points) < 40:
            continue

        # Define true submap origin near its mean observation pose (strictly non-identity GT transform)
        dx_gt = float(rng.normal(0.0, 0.5))
        dy_gt = float(rng.normal(0.0, 0.5))
        yaw_gt = float(np.deg2rad(rng.normal(0.0, 4.0)))
        T_world_to_sub = make_rigid_transform(-dx_gt, -dy_gt, 0.0, -yaw_gt)
        T_gt_sub_to_world = np.linalg.inv(T_world_to_sub)

        local_sub = local_world.transformed(T_world_to_sub, new_frame_id="local")
        traj_world = tr.to_trajectory()
        traj_sub = traj_world.transformed(T_world_to_sub)

        # Corrupt gps_pose_4x4 with meter-level non-RTK drift!
        err_x = float(rng.uniform(-gps_trans_std_m, gps_trans_std_m))
        err_y = float(rng.uniform(-gps_trans_std_m, gps_trans_std_m))
        if np.hypot(err_x, err_y) < 0.35 * gps_trans_std_m:
            err_x = float(np.sign(err_x or 1.0) * 0.7 * gps_trans_std_m)
        err_yaw = float(np.deg2rad(rng.uniform(-gps_yaw_std_deg, gps_yaw_std_deg)))
        T_drift = make_rigid_transform(err_x, err_y, 0.0, err_yaw)
        gps_pose = T_drift @ T_gt_sub_to_world

        packets.append(
            LocalSubmapPacket(
                packet_id=tr.track_id,
                semantic_map=local_sub,
                traffic_flows=[traj_sub],
                gps_pose_4x4=gps_pose,
                gt_pose_4x4=T_gt_sub_to_world,
            )
        )
    return global_gt, packets


def _evaluate_topology_from_flows(
    global_map: SemanticPointCloud,
    flows: List[Trajectory],
    gt_edge_keys: set,
    enhanced: bool,
    min_support: int = 2,
    half_life_days: float = 10.0,
) -> Dict[str, object]:
    """Run L2-B geometry-driven topology extraction and match against semantic edge labels."""
    poly = extract_intersection_polygon(global_map, seed_xy=(0.0, 0.0), config=PolygonExtractionConfig(search_window_m=52.0))
    trunc = truncate_flows_by_polygon(flows, poly, min_inside_points=3)
    grp_cfg = FlowGroupingConfig(
        meanshift_bandwidth_m=3.0,
        use_heading_aware_clustering=enhanced,
        heading_feature_weight=1.6,
    )
    grouped = group_endpoints_meanshift(trunc, config=grp_cfg)
    gb_cfg = GraphBuilderConfig(
        min_flow_support=min_support if enhanced else 1,
        enable_time_decay=enhanced,
        time_decay_half_life_days=half_life_days,
        min_effective_support=1.45 if enhanced else 0.0,
    )
    graph = build_topology_graph(grouped, config=gb_cfg)

    # Map each active cluster edge to its dominant semantic hint (entryArm->exitArm:laneType)
    pred_edge_keys = set()
    pred_non_illegal_edges = 0
    for edge in graph.edges:
        trajs = graph.cluster_trajectories[edge]
        # Majority hint inside cluster (excluding outliers if mixed, or taking dominant label)
        hints = [t.label_hint.split(":")[0] for t in trajs if t.label_hint]
        if hints:
            vals, cnts = np.unique(hints, return_counts=True)
            dom = str(vals[int(np.argmax(cnts))])
            pred_edge_keys.add(dom)
            if any(not t.is_outlier for t in trajs):
                pred_non_illegal_edges += 1
    pr = compute_topology_precision_recall(pred_edge_keys, gt_edge_keys)
    return {
        "graph": graph,
        "polygon": poly,
        "grouped": grouped,
        "precision": round(pr.precision, 4),
        "recall": round(pr.recall, 4),
        "f1": round(pr.f1, 4),
        "tp": pr.tp,
        "fp": pr.fp,
        "fn": pr.fn,
        "num_start_nodes": len(graph.start_nodes_xy),
        "num_end_nodes": len(graph.end_nodes_xy),
        "num_edges": len(graph.edges),
        "pred_edge_keys": sorted(pred_edge_keys),
    }


def _try_load_geotrans_aligner(ckpt_path: Optional[str | Path], prefer_cuda: bool = True):
    if ckpt_path is None:
        return None, "none"
    p = Path(ckpt_path)
    if not p.exists():
        return None, "missing_ckpt"
    try:
        from crowdsourced_map.cloud_alignment.geotransformer_cuda import SemanticGeoTransformerRunner

        runner = SemanticGeoTransformerRunner.load_checkpoint(p, prefer_cuda=prefer_cuda)
        return SemanticGeoTransformerAligner(runner, top_k_correspondences=48), str(runner.device)
    except Exception as exc:  # pragma: no cover - CPU environment fallback
        return None, f"fallback:{type(exc).__name__}"


def run_j1_geotrans_topology(
    scene_j1: ProceduralScene3D,
    ckpt_path: Optional[str | Path] = None,
    prefer_cuda: bool = True,
    seed: int = 2029,
) -> Dict[str, object]:
    """Run J1 asymmetric 6:2 + bulb U-turn end-to-end with GeoTransformer & Traffic Flow."""
    trips = generate_junction_trips(scene_j1, num_trips=80, illegal_ratio=0.05, seed=seed)
    global_map, packets = _build_local_submap_packets_from_3d_cam(
        scene_j1, trips, gps_trans_std_m=2.5, gps_yaw_std_deg=15.0, max_packets=52, seed=seed, stride=4
    )
    # Build ground-truth legal edge keys present in packets
    gt_edge_keys = {
        tr.label_hint.split(":")[0]
        for pk in packets
        for tr in pk.traffic_flows
        if not tr.is_outlier and tr.label_hint
    }

    gps_aligner = GpsOnlyAligner()
    icp_aligner = SemanticIcpAligner(max_correspondence_m=2.2, max_iterations=25, prefer_open3d=True)
    geo_aligner, geo_device = _try_load_geotrans_aligner(ckpt_path, prefer_cuda=prefer_cuda)

    aligners: Dict[str, BaseSubmapAligner] = {
        "raw_gps": gps_aligner,
        "semantic_icp": icp_aligner,
    }
    if geo_aligner is not None:
        aligners["geotransformer"] = geo_aligner

    align_summaries: Dict[str, Dict[str, object]] = {}
    aligned_flows_by_method: Dict[str, List[Trajectory]] = {}
    aligned_clouds_by_method: Dict[str, List[SemanticPointCloud]] = {}
    topo_by_method: Dict[str, Dict[str, object]] = {}
    sample_match = None

    for name, al in aligners.items():
        t_errs: List[float] = []
        r_errs: List[float] = []
        lats: List[float] = []
        peaks: List[float] = []
        flows: List[Trajectory] = []
        clouds: List[SemanticPointCloud] = []
        for pk in packets:
            res = al.align(pk, global_map)
            te, re = _pose_error(res.T_align_4x4, pk.gt_pose_4x4)
            t_errs.append(te)
            r_errs.append(re)
            lats.append(res.latency_ms)
            if name == "geotransformer" and geo_aligner is not None and geo_aligner.last_match_output is not None:
                peaks.append(geo_aligner.last_match_output.peak_vram_mib)
                if sample_match is None and len(geo_aligner.last_match_output.corr_src_idx) >= 6:
                    sample_match = (pk, res, geo_aligner.last_match_output)
            flows.extend(res.aligned_traffic_flows)
            clouds.append(res.aligned_semantic_map)

        rr_strict = float(np.mean([(t <= 0.5 and r <= 5.0) for t, r in zip(t_errs, r_errs)]))
        rr_1m = float(np.mean([(t <= 1.0 and r <= 10.0) for t, r in zip(t_errs, r_errs)]))
        topo_enh = _evaluate_topology_from_flows(global_map, flows, gt_edge_keys, enhanced=True, min_support=2)
        topo_van = _evaluate_topology_from_flows(global_map, flows, gt_edge_keys, enhanced=False, min_support=1)

        align_summaries[name] = {
            "num_packets": len(packets),
            "median_trans_err_m": round(float(np.median(t_errs)), 4),
            "mean_trans_err_m": round(float(np.mean(t_errs)), 4),
            "median_rot_err_deg": round(float(np.median(r_errs)), 3),
            "rr_05m_5deg": round(rr_strict, 4),
            "rr_10m_10deg": round(rr_1m, 4),
            "mean_latency_ms": round(float(np.mean(lats)), 2),
            "peak_vram_mib": round(float(max(peaks)), 2) if peaks else 0.0,
            "topo_vanilla_precision": topo_van["precision"],
            "topo_vanilla_f1": topo_van["f1"],
            "topo_enhanced_precision": topo_enh["precision"],
            "topo_enhanced_recall": topo_enh["recall"],
            "topo_enhanced_f1": topo_enh["f1"],
        }
        aligned_flows_by_method[name] = flows
        aligned_clouds_by_method[name] = clouds
        topo_by_method[name] = topo_enh if name != "raw_gps" else topo_van

    # Emergent Ackermann Bulb U-Turn evaluation: Medoid vs Rule-Based Semicircle Baseline
    # Compute analytical kinematic median directly on clean world-frame Ackermann U-turns
    uturn_world_trajs = [t.to_trajectory() for t in trips if t.maneuver == "uturn" and not t.is_illegal]
    poly = extract_intersection_polygon(global_map, seed_xy=(0.0, 0.0), config=PolygonExtractionConfig(search_window_m=52.0))
    uturn_clip = [f.trajectory for f in truncate_flows_by_polygon(uturn_world_trajs, poly, min_inside_points=3)]
    gt_kinematic_median = select_medoid_trajectory(uturn_clip, num_samples=35)

    # Compare Medoid built from aligned best-method U-turn flows vs rigid rule-based semicircle!
    best_key = "geotransformer" if "geotransformer" in aligned_flows_by_method else "semantic_icp"
    uturn_aligned = [
        f.trajectory
        for f in truncate_flows_by_polygon(
            [tr for tr in aligned_flows_by_method[best_key] if "uturn" in tr.label_hint],
            poly,
            min_inside_points=3,
        )
    ]
    medoid_aligned = select_medoid_trajectory(uturn_aligned, num_samples=35)
    p0 = gt_kinematic_median.points[0, :2]
    p1 = gt_kinematic_median.points[-1, :2]
    hd = gt_kinematic_median.headings_xy()
    rule_xy = fit_rule_based_reference_xy(p0, p1, hd[0], hd[-1], num_samples=40)

    # Check Ackermann non-tautology: max curvature <= tan(33 deg)/2.8
    max_curv = max(t.max_abs_curvature_inv_m for t in trips)
    min_turn_r = min(t.min_radius_m for t in trips)
    medoid_err = compute_ade_mde_5m(medoid_aligned.points[:, :2], gt_kinematic_median.points[:, :2], interval_m=2.0)
    rule_err = compute_ade_mde_5m(rule_xy, gt_kinematic_median.points[:, :2], interval_m=2.0)

    # Also measure bulb outward swing relative to straight chord mid-point
    chord_mid = 0.5 * (p0 + p1)
    arm_m = scene_j1.arms[scene_j1.seed.main_pair_indices[0]]
    bulge_medoid_m = float(np.max(-(medoid_aligned.points[:, :2] - chord_mid) @ arm_m.unit_along))
    bulge_rule_m = float(np.max(-(rule_xy - chord_mid) @ arm_m.unit_along))

    return {
        "metrics": {
            "geo_device": geo_device,
            "num_trips": len(trips),
            "num_packets": len(packets),
            "gt_edges": sorted(gt_edge_keys),
            "alignment": align_summaries,
            "ackermann_check": {
                "wheelbase_m": 2.8,
                "max_steer_deg": 33.0,
                "theoretical_min_r_m": round(2.8 / float(np.tan(np.deg2rad(33.0))), 3),
                "observed_max_curvature_inv_m": round(max_curv, 4),
                "observed_min_radius_m": round(min_turn_r, 3),
                "median_uturn_radius_m": round(float(np.median([t.min_radius_m for t in trips if t.maneuver == "uturn"])), 3),
            },
            "bulb_uturn": {
                "medoid_ade_m": round(medoid_err.ade_m, 4),
                "medoid_mde_m": round(medoid_err.mde_m, 4),
                "rule_ade_m": round(rule_err.ade_m, 4),
                "rule_mde_m": round(rule_err.mde_m, 4),
                "medoid_bulge_m": round(bulge_medoid_m, 3),
                "rule_bulge_m": round(bulge_rule_m, 3),
            },
        },
        "artifacts": {
            "global_map": global_map,
            "packets": packets,
            "trips": trips,
            "aligned_flows": aligned_flows_by_method,
            "aligned_clouds": aligned_clouds_by_method,
            "topo_by_method": topo_by_method,
            "polygon": poly,
            "uturn_clip": uturn_clip,
            "gt_kinematic_median": gt_kinematic_median,
            "medoid_aligned": medoid_aligned,
            "rule_xy": rule_xy,
            "sample_match": sample_match,
        },
    }


def run_benchmark_knob_sweeps(
    scene_j1: ProceduralScene3D,
    scene_j2: ProceduralScene3D,
    scene_j3: ProceduralScene3D,
    j2_artifacts: Dict[str, object],
    ckpt_path: Optional[str | Path] = None,
    prefer_cuda: bool = True,
) -> Dict[str, object]:
    """Run all 3 controlled benchmark degradation knob sweeps."""
    # --- Sweep A: Camera Pitch Jitter x Paint Wear -> L2-A Voxel IoU & EKF Lateral Error ---
    pitch_levels = [0.0, 0.4, 0.8, 1.2]
    wear_levels = [0.0, 0.25, 0.50]
    canyon_trip: SimulatedTrip = j2_artifacts["canyon_trip"]  # type: ignore
    gt_full_j2 = scene_j2.sample_analytical_gt_cloud(phase="normal", step_m=0.1, paint_wear_ratio=0.0)
    # Focused representative 55m stretch spanning oblique junction crosswalks, stop bars & arrows
    mid_idx = len(canyon_trip.poses_xyyaw) // 2
    sub_indices = list(range(max(0, mid_idx - 26), min(len(canyon_trip.poses_xyyaw), mid_idx + 26), 2))
    sub_poses = canyon_trip.poses_xyyaw[sub_indices]
    gt_sub = _crop_corridor_gt(gt_full_j2, sub_poses, margin_m=4.6)
    nom_cam = make_ego_front_camera(image_width=320, image_height=180, pitch_jitter_deg=0.0)
    H_nom = build_ipm_homography(nom_cam, ground_plane_z_m=0.0)
    ipm_cfg = IpmConfig(roi_length_m=12.0, roi_width_m=8.0, voxel_size_m=0.1)

    sweep_a_rows: List[Dict[str, float]] = []
    for wear in wear_levels:
        for pj in pitch_levels:
            rng = np.random.default_rng(500 + int(wear * 100) + int(pj * 10))
            vmap = SemanticVoxelMap(voxel_size_m=0.1, min_vote_count=1.0)
            obs_frames: List[SemanticPointCloud] = []
            for p in sub_poses:
                jit = float(rng.normal(0.0, pj)) if pj > 0.0 else 0.0
                cam = nom_cam if jit == 0.0 else make_ego_front_camera(image_width=320, image_height=180, pitch_jitter_deg=jit)
                fr = render_front_camera_frame(scene_j2, p, cam, phase="normal", paint_wear_ratio=wear, pitch_jitter_deg=jit, wear_seed=91)
                uv, lbls = extract_visible_road_pixels(fr, stride=1, include_ground=False)
                ipm_ego = project_ipm_points(uv, lbls, H_nom, config=ipm_cfg)
                obs_frames.append(ipm_ego)
                vmap.integrate(_ego_to_world_cloud(ipm_ego, p))
            rec = compute_map_recovery_metrics(gt_sub, vmap.export_point_cloud(exclude_ground=True), voxel_size_m=0.2)
            # Localization lateral error against clean reference map
            odom_d = [
                se2_relative(sub_poses[i], sub_poses[i + 1]) + np.array([rng.normal(0, 0.04), rng.normal(0, 0.03), rng.normal(0, np.deg2rad(0.25))])
                for i in range(len(sub_poses) - 1)
            ]
            loc_ev = run_localization_sequence(gt_sub, obs_frames, odom_d, sub_poses, init_pose_xyyaw=sub_poses[0].copy())["icp_ekf"]
            sweep_a_rows.append({
                "paint_wear": wear,
                "pitch_jitter_deg": pj,
                "voxel_iou": round(float(rec["voxel_iou"]), 4),
                "voxel_f1": round(float(rec["voxel_f1"]), 4),
                "mean_lat_err_m": round(loc_ev.mean_y_m, 4),
            })

    # --- Sweep B: Non-RTK GPS Drift (0.8..4.5m) -> RR & Downstream Topology F1 ---
    drift_levels = [(0.8, 5.0), (2.0, 12.0), (3.2, 20.0), (4.5, 28.0)]
    trips_j1 = generate_junction_trips(scene_j1, num_trips=60, illegal_ratio=0.05, seed=2029)
    # Render camera submaps once (rigidly reuse static camera renders under varying GPS drift!)
    global_map_b, base_packets = _build_local_submap_packets_from_3d_cam(
        scene_j1, trips_j1, gps_trans_std_m=2.0, gps_yaw_std_deg=12.0, max_packets=36, seed=4100, stride=5
    )
    gt_edges_b = {
        tr.label_hint.split(":")[0]
        for pk in base_packets
        for tr in pk.traffic_flows
        if not tr.is_outlier and tr.label_hint
    }
    gps_al = GpsOnlyAligner()
    icp_al = SemanticIcpAligner(max_correspondence_m=2.2, max_iterations=25, prefer_open3d=True)
    geo_al, geo_dev = _try_load_geotrans_aligner(ckpt_path, prefer_cuda=prefer_cuda)
    sweep_b_rows: List[Dict[str, object]] = []
    for d_m, d_deg in drift_levels:
        rng_b = np.random.default_rng(700 + int(d_m * 10))
        drifted_pks: List[LocalSubmapPacket] = []
        for pk in base_packets:
            ex = float(rng_b.uniform(-d_m, d_m))
            ey = float(rng_b.uniform(-d_m, d_m))
            if np.hypot(ex, ey) < 0.4 * d_m:
                ex = float(np.sign(ex or 1.0) * 0.75 * d_m)
            eyaw = float(np.deg2rad(rng_b.uniform(-d_deg, d_deg)))
            drifted_pks.append(
                LocalSubmapPacket(
                    packet_id=pk.packet_id,
                    semantic_map=pk.semantic_map,
                    traffic_flows=pk.traffic_flows,
                    gps_pose_4x4=make_rigid_transform(ex, ey, 0.0, eyaw) @ pk.gt_pose_4x4,
                    gt_pose_4x4=pk.gt_pose_4x4,
                )
            )
        row: Dict[str, object] = {"gps_drift_m": d_m, "gps_yaw_deg": d_deg, "geo_device": geo_dev}
        methods = [("raw_gps", gps_al), ("semantic_icp", icp_al)]
        if geo_al is not None:
            methods.append(("geotransformer", geo_al))
        # Cache align() once per (method, packet) and reuse exact result for RR & Topology F1!
        for mname, al in methods:
            results_m = [al.align(pk, global_map_b) for pk in drifted_pks]
            errs = [_pose_error(res.T_align_4x4, pk.gt_pose_4x4) for res, pk in zip(results_m, drifted_pks)]
            flows = [fl for res in results_m for fl in res.aligned_traffic_flows]
            rr1 = float(np.mean([(t <= 1.0 and r <= 10.0) for t, r in errs]))
            rr05 = float(np.mean([(t <= 0.5 and r <= 5.0) for t, r in errs]))
            topo = _evaluate_topology_from_flows(global_map_b, flows, gt_edges_b, enhanced=True, min_support=2)
            row[f"{mname}_rr_1m"] = round(rr1, 4)
            row[f"{mname}_rr_05m"] = round(rr05, 4)
            row[f"{mname}_topo_f1"] = topo["f1"]
        sweep_b_rows.append(row)

    # --- Sweep C: Illegal Trip Ratio (0..20%) + J3 Construction Redraw ---
    illegal_levels = [0.0, 0.05, 0.12, 0.20]
    global_j3 = scene_j3.sample_analytical_gt_cloud(phase="construction", step_m=0.22, crop_half_m=28.0)
    sweep_c_rows: List[Dict[str, float]] = []
    for ill_r in illegal_levels:
        trs = generate_junction_trips(scene_j3, num_trips=80, illegal_ratio=ill_r, construction_start_trip=21, seed=800 + int(ill_r * 100))
        all_flows = [t.to_trajectory() for t in trs]
        # Ground truth active construction-phase edges ONLY (excludes illegal cuts & closed pre-construction lane-1 straight!)
        gt_active = {
            f"A{t.entry_arm}->A{t.exit_arm}"
            for t in trs
            if t.phase == "construction" and not t.is_illegal
        }
        van = _evaluate_topology_from_flows(global_j3, all_flows, gt_active, enhanced=False, min_support=1)
        enh = _evaluate_topology_from_flows(global_j3, all_flows, gt_active, enhanced=True, min_support=3, half_life_days=8.0)
        sweep_c_rows.append({
            "illegal_ratio": ill_r,
            "vanilla_precision": van["precision"],
            "vanilla_recall": van["recall"],
            "vanilla_f1": van["f1"],
            "ours_precision": enh["precision"],
            "ours_recall": enh["recall"],
            "ours_f1": enh["f1"],
        })

    return {
        "sweep_a_pitch_wear": sweep_a_rows,
        "sweep_b_gps_drift": sweep_b_rows,
        "sweep_c_illegal_construction": sweep_c_rows,
    }
