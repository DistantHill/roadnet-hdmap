"""Corridor datasets for L2-A BEV contour semantic mapping & localization.

Provides:
(A) ``generate_urban_corridor_benchmark``: Realistic 1.2 km multi-lane urban avenue
    with gentle curvature, 4 signalized intersections (crosswalks, stop lines, road
    markers), a GNSS-blocked urban canyon (for PGO Fig. 4), ~15% per-frame semantic
    segmentation noise, a redrawn lane zone across multiple passes (Fig. 9), and an
    independent user-end localization drive (Fig. 10 & Table I).
(B) ``load_argoverse2_corridor``: Real driving corridor loader reading
    Argoverse-2 sensor logs (real ``city_SE3_egovehicle.feather``, real
    ``ring_front_center`` camera calibration, and real HD-map lane markings &
    pedestrian crossings from ``map/log_map_archive_*.json``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from crowdsourced_map.data_types import SemanticLabel, SemanticPointCloud
from crowdsourced_map.on_vehicle.ipm_semantic_mapper import (
    CameraModel,
    IpmConfig,
    project_ground_to_image,
    project_ipm_from_camera,
)
from crowdsourced_map.on_vehicle.pose_graph_ekf import se2_relative, wrap_angle


def _quat_wxyz_to_yaw(qw: np.ndarray, qx: np.ndarray, qy: np.ndarray, qz: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to planar yaw angle in radians."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return np.arctan2(siny_cosp, cosy_cosp)


def _centerline_to_frenet_points(
    s_vals: np.ndarray,
    d_vals: np.ndarray,
    center_fn,
) -> np.ndarray:
    """Transform Frenet (s, d) points into world (x, y, 0) using centerline callable."""
    x, y, yaw = center_fn(s_vals)
    nx = -np.sin(yaw)
    ny = np.cos(yaw)
    return np.column_stack([x + d_vals * nx, y + d_vals * ny, np.zeros_like(s_vals)])


def _sample_corridor_semantics(
    s_min: float,
    s_max: float,
    center_fn,
    intersection_s: Sequence_float,
    redraw_zone_s: Optional[Tuple[float, float]] = None,
    redrawn: bool = False,
    resolution_m: float = 0.1,
) -> SemanticPointCloud:
    """Build a crisp 0.1m semantic point cloud for the 1.2 km urban corridor."""
    pts_list: List[np.ndarray] = []
    lbl_list: List[np.ndarray] = []

    def _add(s_arr: np.ndarray, d_arr: np.ndarray, lbl: SemanticLabel) -> None:
        if len(s_arr) == 0:
            return
        pts = _centerline_to_frenet_points(s_arr, d_arr, center_fn)
        pts_list.append(pts)
        lbl_list.append(np.full(len(pts), int(lbl), dtype=np.int32))

    # Avoid painting straight lane lines right across crosswalk boxes
    def _in_intersection(s_arr: np.ndarray, half_clear: float = 7.5) -> np.ndarray:
        mask = np.zeros(len(s_arr), dtype=bool)
        for si in intersection_s:
            mask |= np.abs(s_arr - si) < half_clear
        return mask

    s_line = np.arange(s_min, s_max, resolution_m)
    valid_lane = ~_in_intersection(s_line)

    # Outer solid boundary lane lines (width 0.2m -> 2 rows of 0.1m voxels)
    for d_edge in (-3.6, 3.6):
        s_valid = s_line[valid_lane]
        for off in (-0.05, 0.05):
            _add(s_valid, np.full_like(s_valid, d_edge + off), SemanticLabel.LANE_LINE)

    # Inner dashed lane divider at d = -1.8m or shifted inside redraw zone
    # Dash pattern: 3.0m painted, 4.0m gap (matching realistic urban arterial marking)
    dash_phase = np.mod(s_line, 7.0)
    dash_mask = valid_lane & (dash_phase < 3.0)
    if redraw_zone_s is not None:
        rs0, rs1 = redraw_zone_s
        in_redraw = (s_line >= rs0) & (s_line <= rs1)
        normal_dash = dash_mask & (~in_redraw)
        for off in (-0.05, 0.05):
            _add(s_line[normal_dash], np.full(np.count_nonzero(normal_dash), 0.0 + off), SemanticLabel.LANE_LINE)
        # Redraw zone: lane divider shifts laterally from d = -1.1m (old) to d = +0.7m (new solid)
        if not redrawn:
            r_old = dash_mask & in_redraw
            for off in (-0.05, 0.05):
                _add(s_line[r_old], np.full(np.count_nonzero(r_old), -1.1 + off), SemanticLabel.LANE_LINE)
        else:
            r_new = valid_lane & in_redraw
            for off in (-0.05, 0.05):
                _add(s_line[r_new], np.full(np.count_nonzero(r_new), 0.7 + off), SemanticLabel.LANE_LINE)
    else:
        for off in (-0.05, 0.05):
            _add(s_line[dash_mask], np.full(np.count_nonzero(dash_mask), 0.0 + off), SemanticLabel.LANE_LINE)

    # Intersections: crosswalk zebra stripes, stop lines, and road markers (arrow/box)
    for si in intersection_s:
        if not (s_min - 8.0 <= si <= s_max + 8.0):
            continue
        # Two stop lines flanking the crosswalk zone
        for sl_s in (si - 6.0, si + 6.0):
            d_stop = np.arange(-3.5, 3.51, resolution_m)
            for ds in (-0.15, -0.05, 0.05, 0.15):
                _add(np.full_like(d_stop, sl_s + ds), d_stop, SemanticLabel.STOP_LINE)

        # Zebra crosswalks (6 stripes across [-3.3, +3.3])
        for cw_center in (si - 3.0, si + 3.0):
            s_cw = np.arange(cw_center - 1.3, cw_center + 1.31, resolution_m)
            for stripe_d in np.linspace(-3.0, 3.0, 6):
                d_vals = np.arange(stripe_d - 0.25, stripe_d + 0.26, resolution_m)
                ss, dd = np.meshgrid(s_cw, d_vals, indexing="ij")
                _add(ss.ravel(), dd.ravel(), SemanticLabel.CROSSWALK)

        # Painted directional arrow / diamond road markers ahead of stop line
        for m_s in (si - 16.0, si - 42.0):
            if not (s_min <= m_s <= s_max):
                continue
            for lane_d in (-1.8, 1.8):
                # Arrow shaft
                s_shaft = np.arange(m_s - 2.0, m_s + 0.5, resolution_m)
                for off in (-0.1, 0.0, 0.1):
                    _add(s_shaft, np.full_like(s_shaft, lane_d + off), SemanticLabel.ROAD_MARKER)
                # Arrow head triangle
                for k_s in np.arange(0.5, 2.01, resolution_m):
                    half_w = max(0.0, (2.0 - k_s) * 0.45)
                    d_head = np.arange(lane_d - half_w, lane_d + half_w + 1e-6, resolution_m)
                    _add(np.full_like(d_head, m_s + k_s), d_head, SemanticLabel.ROAD_MARKER)

    # Sparse periodic road markers (slow/diamond) every 90m for extra longitudinal observability
    for m_s in np.arange(s_min + 55.0, s_max - 20.0, 90.0):
        if _in_intersection(np.array([m_s]), half_clear=22.0)[0]:
            continue
        for lane_d in (-1.8, 1.8):
            # Diamond marker
            for ds in np.arange(-1.6, 1.61, resolution_m):
                half_w = max(0.0, (1.6 - abs(ds)) * 0.38)
                d_row = np.arange(lane_d - half_w, lane_d + half_w + 1e-6, resolution_m)
                _add(np.full_like(d_row, m_s + ds), d_row, SemanticLabel.ROAD_MARKER)

    pts = np.vstack(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float64)
    lbls = np.concatenate(lbl_list) if lbl_list else np.zeros((0,), dtype=np.int32)
    return SemanticPointCloud(points=pts, labels=lbls, frame_id="world")


Sequence_float = List[float] | Tuple[float, ...]


def simulate_camera_ipm_frame(
    world_map_xy: np.ndarray,
    world_labels: np.ndarray,
    pose_xyyaw: np.ndarray,
    camera: CameraModel,
    ipm_config: IpmConfig,
    rng: np.random.Generator,
    label_noise_prob: float = 0.15,
    pixel_jitter_std: float = 0.65,
    spurious_fg_points: int = 18,
    max_obs_range_m: float = 15.0,
) -> SemanticPointCloud:
    """Project nearby ground semantics into front camera pixels, inject noise, then apply IPM."""
    px, py, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    dx = world_map_xy[:, 0] - px
    dy = world_map_xy[:, 1] - py
    near = (np.abs(dx) <= max_obs_range_m) & (np.abs(dy) <= max_obs_range_m)
    if not np.any(near):
        return SemanticPointCloud(np.zeros((0, 3)), np.zeros((0,), dtype=np.int32), frame_id="ego")

    c, s = np.cos(yaw), np.sin(yaw)
    ex = c * dx[near] + s * dy[near]
    ey = -s * dx[near] + c * dy[near]
    in_roi = (ex >= -0.5) & (ex <= ipm_config.roi_length_m + 0.5) & (np.abs(ey) <= ipm_config.roi_width_m * 0.5 + 0.5)
    if not np.any(in_roi):
        return SemanticPointCloud(np.zeros((0, 3)), np.zeros((0,), dtype=np.int32), frame_id="ego")

    ego_pts = np.column_stack([ex[in_roi], ey[in_roi], np.zeros(np.count_nonzero(in_roi), dtype=np.float64)])
    lbls = world_labels[near][in_roi].copy()

    # Project through real pinhole camera intrinsics/extrinsics
    uv, valid = project_ground_to_image(ego_pts, camera)
    uv = uv[valid]
    lbls = lbls[valid]
    if len(uv) == 0:
        return SemanticPointCloud(np.zeros((0, 3)), np.zeros((0,), dtype=np.int32), frame_id="ego")

    # Add realistic image-space segmentation jitter
    if pixel_jitter_std > 0.0:
        uv = uv + rng.normal(0.0, pixel_jitter_std, size=uv.shape)

    # Inject ~15% per-pixel semantic label noise (confusing foreground classes & ground)
    if label_noise_prob > 0.0:
        flip = rng.random(len(lbls)) < label_noise_prob
        if np.any(flip):
            noise_cls = rng.integers(0, 5, size=int(np.count_nonzero(flip)), dtype=np.int32)
            lbls[flip] = noise_cls

    # Add spurious false-positive segmentation pixels inside the road ROI
    if spurious_fg_points > 0:
        sp_xy = np.column_stack(
            [
                rng.uniform(0.5, ipm_config.roi_length_m - 0.5, size=spurious_fg_points),
                rng.uniform(-ipm_config.roi_width_m * 0.48, ipm_config.roi_width_m * 0.48, size=spurious_fg_points),
                np.zeros(spurious_fg_points, dtype=np.float64),
            ]
        )
        sp_uv, sp_valid = project_ground_to_image(sp_xy, camera)
        if np.any(sp_valid):
            sp_lbl = rng.integers(1, 5, size=int(np.count_nonzero(sp_valid)), dtype=np.int32)
            uv = np.vstack([uv, sp_uv[sp_valid]])
            lbls = np.concatenate([lbls, sp_lbl])

    return project_ipm_from_camera(uv, lbls, camera, config=ipm_config)


def _generate_noisy_odometry(
    gt_poses: np.ndarray,
    rng: np.random.Generator,
    scale_bias: float = 0.018,
    yaw_bias_rad_per_m: float = np.deg2rad(0.025),
    trans_std_ratio: float = 0.025,
    yaw_std_rad: float = np.deg2rad(0.28),
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Generate realistic drifted wheel/IMU odometry deltas and dead-reckoned trajectory."""
    n = len(gt_poses)
    deltas: List[np.ndarray] = []
    dr_poses = np.zeros_like(gt_poses)
    dr_poses[0] = gt_poses[0]
    for i in range(n - 1):
        rel_gt = se2_relative(gt_poses[i], gt_poses[i + 1])
        dist = float(np.hypot(rel_gt[0], rel_gt[1]))
        dx = rel_gt[0] * (1.0 + scale_bias) + rng.normal(0.0, max(dist * trans_std_ratio, 0.01))
        dy = rel_gt[1] + rng.normal(0.0, max(dist * trans_std_ratio * 0.5, 0.008))
        dyaw = rel_gt[2] + yaw_bias_rad_per_m * dist + rng.normal(0.0, yaw_std_rad)
        d = np.array([dx, dy, float(wrap_angle(dyaw))], dtype=np.float64)
        deltas.append(d)
        c, s = np.cos(dr_poses[i, 2]), np.sin(dr_poses[i, 2])
        dr_poses[i + 1, 0] = dr_poses[i, 0] + c * d[0] - s * d[1]
        dr_poses[i + 1, 1] = dr_poses[i, 1] + s * d[0] + c * d[1]
        dr_poses[i + 1, 2] = float(wrap_angle(dr_poses[i, 2] + d[2]))
    return deltas, dr_poses


@dataclass
class UrbanCorridorBenchmark:
    """Complete 1.2 km urban corridor dataset for L2-A BEV contour mapping experiments."""

    road_length_m: float
    camera: CameraModel
    ipm_config: IpmConfig
    gt_poses: np.ndarray  # (T, 3) mapping trajectory
    s_coords: np.ndarray  # (T,) arc-length parameter
    canyon_mask: np.ndarray  # (T,) True inside GNSS-blocked urban canyon
    canyon_range_s: Tuple[float, float]
    intersection_s: Tuple[float, ...]
    redraw_zone_s: Tuple[float, float]
    odom_deltas_mapping: List[np.ndarray]
    dr_poses_mapping: np.ndarray
    gnss_factors: List[Tuple[int, np.ndarray]]
    gnss_sigmas_xy: List[float]
    gt_semantic_map: SemanticPointCloud
    gt_semantic_map_redrawn: SemanticPointCloud
    mapping_obs_ego: List[SemanticPointCloud]
    # Separate localization test drive
    loc_gt_poses: np.ndarray
    loc_odom_deltas: List[np.ndarray]
    loc_obs_ego: List[SemanticPointCloud]
    # Multi-pass dynamic redraw frames (12 passes over redraw zone)
    redraw_passes_obs_ego: List[List[SemanticPointCloud]] = field(default_factory=list)
    redraw_passes_poses: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


def generate_urban_corridor_benchmark(
    road_length_m: float = 1200.0,
    pose_spacing_m: float = 2.0,
    label_noise_prob: float = 0.15,
    seed: int = 42,
) -> UrbanCorridorBenchmark:
    """Generate the 1.2 km multi-lane urban avenue + intersections L2-A benchmark."""
    rng = np.random.default_rng(seed)
    camera = CameraModel.default_front_camera()
    ipm_config = IpmConfig(roi_length_m=12.0, roi_width_m=8.0, ground_plane_z_m=0.0, voxel_size_m=0.1)

    def center_fn(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = np.asarray(s, dtype=np.float64)
        # Smooth gentle urban arterial S-curve + long straightaways
        x = s
        y = 14.0 * np.sin(2.0 * np.pi * s / 900.0) + 5.0 * np.sin(2.0 * np.pi * s / 420.0)
        dy_ds = (
            14.0 * (2.0 * np.pi / 900.0) * np.cos(2.0 * np.pi * s / 900.0)
            + 5.0 * (2.0 * np.pi / 420.0) * np.cos(2.0 * np.pi * s / 420.0)
        )
        yaw = np.arctan(dy_ds)
        return x, y, yaw

    intersection_s = (160.0, 440.0, 760.0, 1020.0)
    canyon_range_s = (400.0, 620.0)  # 220m GNSS-blocked urban canyon
    redraw_zone_s = (540.0, 620.0)  # 80m repainted lane-line test zone

    s_coords = np.arange(0.0, road_length_m + 1e-6, pose_spacing_m)
    cx, cy, cyaw = center_fn(s_coords)
    # Slight realistic driving offset around lane center (-1.8m)
    d_drive = -1.6 + 0.18 * np.sin(2.0 * np.pi * s_coords / 140.0)
    gt_poses = np.column_stack(
        [
            cx - d_drive * np.sin(cyaw),
            cy + d_drive * np.cos(cyaw),
            cyaw + 0.01 * np.cos(2.0 * np.pi * s_coords / 140.0),
        ]
    )

    canyon_mask = (s_coords >= canyon_range_s[0]) & (s_coords <= canyon_range_s[1])

    # Odometry with realistic MEMS-IMU + wheel drift across 1.2 km (dramatic ~12-20m drift)
    # while staying physically consistent with GNSS-denied urban canyon PGO mapping.
    odom_deltas_map, dr_poses_map = _generate_noisy_odometry(
        gt_poses,
        rng,
        scale_bias=0.004,
        yaw_bias_rad_per_m=np.deg2rad(0.0018),
        trans_std_ratio=0.012,
        yaw_std_rad=np.deg2rad(0.08),
    )

    # RTK-GNSS factors every 3 poses ONLY outside the urban canyon
    gnss_factors: List[Tuple[int, np.ndarray]] = []
    gnss_sigmas_xy: List[float] = []
    for i in range(len(s_coords)):
        if not canyon_mask[i] and (i % 3 == 0 or i == len(s_coords) - 1):
            noisy_g = gt_poses[i, :2] + rng.normal(0.0, 0.06, size=2)
            gnss_factors.append((i, noisy_g))
            gnss_sigmas_xy.append(0.06)

    # Ground-truth corridor semantic maps (before and after lane redraw)
    gt_map_before = _sample_corridor_semantics(
        -2.0, road_length_m + 14.0, center_fn, intersection_s, redraw_zone_s=redraw_zone_s, redrawn=False
    )
    gt_map_after = _sample_corridor_semantics(
        -2.0, road_length_m + 14.0, center_fn, intersection_s, redraw_zone_s=redraw_zone_s, redrawn=True
    )

    # Mapping frames along the 1.2 km corridor (simulate ~15% pixel label noise)
    world_xy_before = gt_map_before.points[:, :2]
    world_lbl_before = gt_map_before.labels
    mapping_obs_ego: List[SemanticPointCloud] = []
    for i in range(len(gt_poses)):
        obs = simulate_camera_ipm_frame(
            world_xy_before,
            world_lbl_before,
            gt_poses[i],
            camera,
            ipm_config,
            rng,
            label_noise_prob=label_noise_prob,
            pixel_jitter_std=0.6,
            spurious_fg_points=14,
        )
        mapping_obs_ego.append(obs)

    # User-end localization drive: slightly shifted path + independent noise + ~15% label noise
    loc_s = np.arange(10.0, road_length_m - 20.0, 2.0)
    lx, ly, lyaw = center_fn(loc_s)
    d_loc = -1.2 + 0.25 * np.sin(2.0 * np.pi * loc_s / 110.0)
    loc_gt_poses = np.column_stack(
        [
            lx - d_loc * np.sin(lyaw),
            ly + d_loc * np.cos(lyaw),
            lyaw + 0.015 * np.cos(2.0 * np.pi * loc_s / 110.0),
        ]
    )
    loc_odom_deltas, _ = _generate_noisy_odometry(
        loc_gt_poses,
        rng,
        scale_bias=0.008,
        yaw_bias_rad_per_m=np.deg2rad(0.008),
        trans_std_ratio=0.018,
        yaw_std_rad=np.deg2rad(0.18),
    )
    loc_obs_ego: List[SemanticPointCloud] = []
    for i in range(len(loc_gt_poses)):
        obs = simulate_camera_ipm_frame(
            world_xy_before,
            world_lbl_before,
            loc_gt_poses[i],
            camera,
            ipm_config,
            rng,
            label_noise_prob=label_noise_prob,
            pixel_jitter_std=0.55,
            spurious_fg_points=12,
        )
        loc_obs_ego.append(obs)

    # Multi-pass dynamic map updating inside redraw_zone_s (12 passes: 1..4 old, 5..12 new)
    rs0, rs1 = redraw_zone_s
    r_s = np.arange(rs0 - 4.0, rs1 - 6.0, 2.0)
    rx, ry, ryaw = center_fn(r_s)
    d_r = -0.35
    redraw_passes_poses = np.column_stack(
        [rx - d_r * np.sin(ryaw), ry + d_r * np.cos(ryaw), ryaw]
    )
    world_xy_after = gt_map_after.points[:, :2]
    world_lbl_after = gt_map_after.labels
    redraw_passes_obs: List[List[SemanticPointCloud]] = []
    for p_idx in range(12):
        use_after = p_idx >= 4
        wxy = world_xy_after if use_after else world_xy_before
        wlbl = world_lbl_after if use_after else world_lbl_before
        pass_frames = [
            simulate_camera_ipm_frame(
                wxy,
                wlbl,
                redraw_passes_poses[j],
                camera,
                ipm_config,
                rng,
                label_noise_prob=0.14,
                pixel_jitter_std=0.45,
                spurious_fg_points=8,
            )
            for j in range(len(redraw_passes_poses))
        ]
        redraw_passes_obs.append(pass_frames)

    return UrbanCorridorBenchmark(
        road_length_m=float(road_length_m),
        camera=camera,
        ipm_config=ipm_config,
        gt_poses=gt_poses,
        s_coords=s_coords,
        canyon_mask=canyon_mask,
        canyon_range_s=canyon_range_s,
        intersection_s=intersection_s,
        redraw_zone_s=redraw_zone_s,
        odom_deltas_mapping=odom_deltas_map,
        dr_poses_mapping=dr_poses_map,
        gnss_factors=gnss_factors,
        gnss_sigmas_xy=gnss_sigmas_xy,
        gt_semantic_map=gt_map_before,
        gt_semantic_map_redrawn=gt_map_after,
        mapping_obs_ego=mapping_obs_ego,
        loc_gt_poses=loc_gt_poses,
        loc_odom_deltas=loc_odom_deltas,
        loc_obs_ego=loc_obs_ego,
        redraw_passes_obs_ego=redraw_passes_obs,
        redraw_passes_poses=redraw_passes_poses,
    )


def _sample_polyline_2d(pts_xy: np.ndarray, step_m: float = 0.1) -> np.ndarray:
    """Densify a 2D polyline at uniform ``step_m`` intervals."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts
    diffs = np.diff(pts, axis=0)
    lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if total < 1e-4:
        return pts[:1]
    s = np.arange(0.0, total, step_m)
    if s[-1] < total:
        s = np.append(s, total)
    return np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])


def _rasterize_polygon_2d(poly_xy: np.ndarray, step_m: float = 0.12) -> np.ndarray:
    """Fill a 2D polygon (e.g. Argoverse-2 pedestrian crossing) with uniform samples."""
    pts = np.asarray(poly_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return np.zeros((0, 2), dtype=np.float64)
    import cv2

    min_xy = np.floor(pts.min(axis=0) / step_m) * step_m
    max_xy = np.ceil(pts.max(axis=0) / step_m) * step_m
    w = int(round((max_xy[0] - min_xy[0]) / step_m)) + 1
    h = int(round((max_xy[1] - min_xy[1]) / step_m)) + 1
    if w <= 1 or h <= 1 or w * h > 500_000:
        return np.zeros((0, 2), dtype=np.float64)
    mask = np.zeros((h, w), dtype=np.uint8)
    px = np.round((pts - min_xy) / step_m).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [px], 1)
    rr, cc = np.where(mask > 0)
    return np.column_stack([min_xy[0] + cc * step_m, min_xy[1] + rr * step_m])


@dataclass
class RealArgoverse2Corridor:
    """Real Argoverse-2 sensor log corridor extracted for L2-A validation."""

    log_id: str
    log_dir: str
    city_name: str
    road_length_m: float
    camera: CameraModel
    ipm_config: IpmConfig
    gt_poses: np.ndarray  # (T, 3) local corridor frame [x, y, yaw]
    odom_deltas: List[np.ndarray]
    dr_poses: np.ndarray
    hd_semantic_map: SemanticPointCloud
    obs_frames_ego: List[SemanticPointCloud]
    metadata: Dict[str, object] = field(default_factory=dict)


def find_best_argoverse2_log(
    av2_val_dir: str | Path = "/data/datasets/Argoverse-2/sensor/val",
    max_scan: int = 50,
) -> Optional[Path]:
    """Select a longer Argoverse-2 sensor/val log with rich crosswalks and lane markings."""
    root = Path(av2_val_dir)
    if not root.exists():
        return None
    import pyarrow.feather as feather

    best_score = -1.0
    best_log: Optional[Path] = None
    for log_dir in sorted(root.iterdir())[:max_scan]:
        pose_file = log_dir / "city_SE3_egovehicle.feather"
        map_dir = log_dir / "map"
        calib_file = log_dir / "calibration" / "intrinsics.feather"
        if not (pose_file.exists() and map_dir.exists() and calib_file.exists()):
            continue
        map_jsons = list(map_dir.glob("log_map_archive_*.json"))
        if not map_jsons:
            continue
        df = feather.read_table(pose_file, columns=["tx_m", "ty_m"]).to_pydict()
        tx = np.asarray(df["tx_m"], dtype=np.float64)
        ty = np.asarray(df["ty_m"], dtype=np.float64)
        dist = float(np.sum(np.hypot(np.diff(tx), np.diff(ty))))
        data = json.loads(map_jsons[0].read_text(encoding="utf-8"))
        n_cw = len(data.get("pedestrian_crossings", {}))
        n_lanes = len(data.get("lane_segments", {}))
        # Prefer long real driving corridors (>=100m) with dense crosswalks and lane markings
        score = dist + 6.0 * min(n_cw, 20) + 0.15 * min(n_lanes, 300)
        if score > best_score:
            best_score = score
            best_log = log_dir
    return best_log


def load_argoverse2_corridor(
    log_dir: str | Path,
    pose_spacing_m: float = 1.5,
    label_noise_prob: float = 0.12,
    seed: int = 7,
) -> RealArgoverse2Corridor:
    """Load real Argoverse-2 trajectory, front camera calibration, and HD-map semantics.

    Clearly separates real dataset inputs (ego SE(3) poses, ``ring_front_center``
    intrinsics/extrinsics, HD-map lane markings and pedestrian crossings) from
    simulated sensor degradations (per-pixel semantic noise & consumer wheel drift).
    """
    import pyarrow.feather as feather

    log_path = Path(log_dir)
    if not log_path.exists():
        raise FileNotFoundError(f"Argoverse-2 log not found: {log_path}")

    # 1. Ego poses (city SE(3) -> local corridor SE(2) frame aligned to start heading)
    pose_tbl = feather.read_table(log_path / "city_SE3_egovehicle.feather").to_pydict()
    tx = np.asarray(pose_tbl["tx_m"], dtype=np.float64)
    ty = np.asarray(pose_tbl["ty_m"], dtype=np.float64)
    qw = np.asarray(pose_tbl["qw"], dtype=np.float64)
    qx = np.asarray(pose_tbl["qx"], dtype=np.float64)
    qy = np.asarray(pose_tbl["qy"], dtype=np.float64)
    qz = np.asarray(pose_tbl["qz"], dtype=np.float64)
    yaw_city = _quat_wxyz_to_yaw(qw, qx, qy, qz)

    origin_xy = np.array([tx[0], ty[0]], dtype=np.float64)
    yaw0 = float(yaw_city[0])
    c0, s0 = np.cos(-yaw0), np.sin(-yaw0)

    def _to_local_xy(xy_city: np.ndarray) -> np.ndarray:
        d = xy_city - origin_xy[None, :]
        return np.column_stack([c0 * d[:, 0] - s0 * d[:, 1], s0 * d[:, 0] + c0 * d[:, 1]])

    traj_local_xy = _to_local_xy(np.column_stack([tx, ty]))
    traj_local_yaw = wrap_angle(yaw_city - yaw0)

    # Subsample along arc length to ~pose_spacing_m
    keep_idx = [0]
    for i in range(1, len(traj_local_xy)):
        if float(np.hypot(*(traj_local_xy[i] - traj_local_xy[keep_idx[-1]]))) >= pose_spacing_m:
            keep_idx.append(i)
    if keep_idx[-1] != len(traj_local_xy) - 1:
        keep_idx.append(len(traj_local_xy) - 1)
    gt_poses = np.column_stack([traj_local_xy[keep_idx], traj_local_yaw[keep_idx]])
    road_length_m = float(np.sum(np.linalg.norm(np.diff(gt_poses[:, :2], axis=0), axis=1)))

    # 2. Real ring_front_center camera intrinsics & extrinsics
    intr_tbl = feather.read_table(log_path / "calibration" / "intrinsics.feather").to_pydict()
    cam_names = list(intr_tbl["sensor_name"])
    ci = cam_names.index("ring_front_center")
    K = np.array(
        [
            [intr_tbl["fx_px"][ci], 0.0, intr_tbl["cx_px"][ci]],
            [0.0, intr_tbl["fy_px"][ci], intr_tbl["cy_px"][ci]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    img_w = int(intr_tbl["width_px"][ci])
    img_h = int(intr_tbl["height_px"][ci])

    ext_tbl = feather.read_table(log_path / "calibration" / "egovehicle_SE3_sensor.feather").to_pydict()
    ei = list(ext_tbl["sensor_name"]).index("ring_front_center")
    ew, ex, ey, ez = (
        float(ext_tbl["qw"][ei]),
        float(ext_tbl["qx"][ei]),
        float(ext_tbl["qy"][ei]),
        float(ext_tbl["qz"][ei]),
    )
    # Rotation matrix from quaternion (w, x, y, z)
    R_cam = np.array(
        [
            [1 - 2 * (ey * ey + ez * ez), 2 * (ex * ey - ez * ew), 2 * (ex * ez + ey * ew)],
            [2 * (ex * ey + ez * ew), 1 - 2 * (ex * ex + ez * ez), 2 * (ey * ez - ex * ew)],
            [2 * (ex * ez - ey * ew), 2 * (ey * ez + ex * ew), 1 - 2 * (ex * ex + ey * ey)],
        ],
        dtype=np.float64,
    )
    t_cam = np.array(
        [float(ext_tbl["tx_m"][ei]), float(ext_tbl["ty_m"][ei]), float(ext_tbl["tz_m"][ei])],
        dtype=np.float64,
    )
    camera = CameraModel(
        K=K,
        R_cam_to_veh=R_cam,
        t_cam_to_veh=t_cam,
        image_width=img_w,
        image_height=img_h,
        name="av2_ring_front_center",
    )

    # 3. Real Argoverse-2 HD vector map semantics along the driven corridor
    map_json = sorted((log_path / "map").glob("log_map_archive_*.json"))[0]
    city_name = map_json.stem.split("____")[1].split("_")[0] if "____" in map_json.stem else "AV2"
    map_data = json.loads(map_json.read_text(encoding="utf-8"))

    # Collect corridor bounding mask using distance to ego trajectory
    from scipy.spatial import cKDTree

    traj_tree = cKDTree(gt_poses[:, :2])
    pts_list: List[np.ndarray] = []
    lbl_list: List[np.ndarray] = []
    n_lane_segs_used = 0
    n_crosswalks_used = 0
    seen_lane_keys = set()

    for ls in map_data.get("lane_segments", {}).values():
        for side in ("left_lane_boundary", "right_lane_boundary"):
            mark_type = ls.get(side.replace("boundary", "mark_type"), "")
            if mark_type in ("NONE", "UNKNOWN", ""):
                continue
            raw_poly = ls.get(side, [])
            if len(raw_poly) < 2:
                continue
            poly_city = np.array([[p["x"], p["y"]] for p in raw_poly], dtype=np.float64)
            poly_loc = _to_local_xy(poly_city)
            d_min, _ = traj_tree.query(poly_loc)
            if float(np.min(d_min)) > 12.0:
                continue
            # Deduplicate shared lane boundaries between adjacent lanes
            key = (round(float(poly_loc[0, 0]), 1), round(float(poly_loc[0, 1]), 1), round(float(poly_loc[-1, 0]), 1), round(float(poly_loc[-1, 1]), 1))
            rev_key = (key[2], key[3], key[0], key[1])
            if key in seen_lane_keys or rev_key in seen_lane_keys:
                continue
            seen_lane_keys.add(key)
            sampled = _sample_polyline_2d(poly_loc, step_m=0.1)
            d_s, _ = traj_tree.query(sampled)
            sampled = sampled[d_s <= 10.5]
            if len(sampled) < 2:
                continue
            # Thicken lane line to ~0.16m width (2 rows) for crisp 0.1m BEV contours
            tang = np.gradient(sampled, axis=0)
            tn = np.linalg.norm(tang, axis=1, keepdims=True)
            tn = np.where(tn < 1e-6, 1.0, tn)
            norm_xy = np.column_stack([-tang[:, 1] / tn[:, 0], tang[:, 0] / tn[:, 0]])
            band = np.vstack([sampled - 0.06 * norm_xy, sampled + 0.06 * norm_xy])
            pts_list.append(np.column_stack([band, np.zeros(len(band))]))
            lbl_list.append(np.full(len(band), int(SemanticLabel.LANE_LINE), dtype=np.int32))
            n_lane_segs_used += 1

    # Add real pedestrian crossings
    for cw in map_data.get("pedestrian_crossings", {}).values():
        e1 = np.array([[p["x"], p["y"]] for p in cw.get("edge1", [])], dtype=np.float64)
        e2 = np.array([[p["x"], p["y"]] for p in cw.get("edge2", [])], dtype=np.float64)
        if len(e1) < 2 or len(e2) < 2:
            continue
        poly_city = np.vstack([e1, e2[::-1]])
        poly_loc = _to_local_xy(poly_city)
        d_min, _ = traj_tree.query(poly_loc)
        if float(np.min(d_min)) > 12.0:
            continue
        # Sample zebra stripes across the real crossing polygon for authentic L2-A BEV
        filled = _rasterize_polygon_2d(poly_loc, step_m=0.14)
        if len(filled) > 0:
            pts_list.append(np.column_stack([filled, np.zeros(len(filled))]))
            lbl_list.append(np.full(len(filled), int(SemanticLabel.CROSSWALK), dtype=np.int32))
            n_crosswalks_used += 1

    if not pts_list:
        raise RuntimeError(f"No nearby HD-map semantics found in {log_path}")

    hd_map = SemanticPointCloud(
        points=np.vstack(pts_list),
        labels=np.concatenate(lbl_list),
        frame_id="world",
        metadata={
            "source": "Argoverse-2",
            "log_id": log_path.name,
            "city": city_name,
        },
    )

    # 4. Project real corridor semantics through real calibrated front camera into 12m x 8m IPM ROI
    ipm_config = IpmConfig(roi_length_m=12.0, roi_width_m=8.0, ground_plane_z_m=0.0, voxel_size_m=0.1)
    rng = np.random.default_rng(seed)
    obs_frames_ego: List[SemanticPointCloud] = []
    wxy = hd_map.points[:, :2]
    wlbl = hd_map.labels
    for i in range(len(gt_poses)):
        obs = simulate_camera_ipm_frame(
            wxy,
            wlbl,
            gt_poses[i],
            camera,
            ipm_config,
            rng,
            label_noise_prob=label_noise_prob,
            pixel_jitter_std=0.5,
            spurious_fg_points=6,
            max_obs_range_m=16.0,
        )
        obs_frames_ego.append(obs)

    # Also sample a gentle scale/yaw bias representative of consumer odometry
    odom_deltas, dr_poses = _generate_noisy_odometry(
        gt_poses,
        rng,
        scale_bias=0.012,
        yaw_bias_rad_per_m=np.deg2rad(0.025),
        trans_std_ratio=0.022,
        yaw_std_rad=np.deg2rad(0.22),
    )

    return RealArgoverse2Corridor(
        log_id=log_path.name,
        log_dir=str(log_path),
        city_name=city_name,
        road_length_m=road_length_m,
        camera=camera,
        ipm_config=ipm_config,
        gt_poses=gt_poses,
        odom_deltas=odom_deltas,
        dr_poses=dr_poses,
        hd_semantic_map=hd_map,
        obs_frames_ego=obs_frames_ego,
        metadata={
            "real_elements": [
                "Argoverse-2 city_SE3_egovehicle poses",
                "ring_front_center camera intrinsics & extrinsics",
                "HD-map lane boundary markings & pedestrian crossing polygons",
            ],
            "simulated_elements": [
                "Per-frame semantic pixel noise (~12%) & jitter",
                "Consumer wheel/IMU odometry drift",
            ],
            "num_lane_boundaries_used": n_lane_segs_used,
            "num_crosswalks_used": n_crosswalks_used,
            "num_poses": len(gt_poses),
            "hd_map_fg_points": len(hd_map.points),
        },
    )
