"""Unit and integration tests for Scheme A SD-to-3D Procedural Benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from crowdsourced_map.data_types import SemanticLabel
from crowdsourced_map.on_vehicle.ipm_semantic_mapper import (
    IpmConfig,
    build_ipm_homography,
    project_ipm_points,
)
from crowdsourced_map.sd3d_benchmark import (
    OCCLUDED_LABEL,
    VehicleBox,
    build_procedural_scene,
    export_offline_roam_viewer_html,
    export_scene_glb,
    extract_visible_road_pixels,
    generate_junction_trips,
    load_fuping_l1_sd_seeds,
    make_ego_front_camera,
    render_front_camera_frame,
    simulate_canyon_corridor_trip,
    validate_glb_bytes,
)


def test_load_real_fuping_l1_sd_seeds() -> None:
    seeds = load_fuping_l1_sd_seeds()
    assert set(seeds.keys()) == {"J1", "J2", "J3"}
    for code, s in seeds.items():
        assert s.intersection_id > 0
        assert len(s.arms) == 4
        assert len(s.turn_evidence_rays_local) > 20
        assert 330000.0 < s.utm_x < 340000.0
        assert 3840000.0 < s.utm_y < 3855000.0
    assert seeds["J2"].min_arm_skew_deg < 70.0
    assert seeds["J1"].main_branch_vehicle_ratio > 2.0


def test_procedural_scene_and_paint_wear() -> None:
    seeds = load_fuping_l1_sd_seeds()
    sc1 = build_procedural_scene(seeds["J1"])
    sc3 = build_procedural_scene(seeds["J3"])
    assert len(sc1.median_polygons_xy) == 2
    assert len(sc3.active_cones("normal")) == 0
    assert len(sc3.active_cones("construction")) >= 10

    gt_clean = sc1.sample_analytical_gt_cloud(phase="normal", step_m=0.3, paint_wear_ratio=0.0)
    gt_worn = sc1.sample_analytical_gt_cloud(phase="normal", step_m=0.3, paint_wear_ratio=0.45)
    assert len(gt_clean.points) > 500
    assert len(gt_worn.points) < 0.72 * len(gt_clean.points)


def test_ackermann_non_tautology_and_bulb_uturn() -> None:
    seeds = load_fuping_l1_sd_seeds()
    sc1 = build_procedural_scene(seeds["J1"])
    trips = generate_junction_trips(sc1, num_trips=50, illegal_ratio=0.06, seed=101)
    max_kappa = np.tan(np.deg2rad(33.0)) / 2.8 + 1e-4
    uturns = [t for t in trips if t.maneuver == "uturn"]
    assert len(uturns) >= 5
    for tr in trips:
        assert tr.max_abs_curvature_inv_m <= max_kappa, f"{tr.track_id} violated Ackermann curvature limit"
        assert tr.min_radius_m >= 4.25

    # Verify J1 bulb U-turn swings outward past the stop-line chord (non-trivial kinematics)
    arm_m = sc1.arms[sc1.seed.main_pair_indices[0]]
    p0_in = arm_m.arm_to_world(arm_m.stop_line_dist_m, arm_m.lane_center_offset("inbound", 0))
    bulges = [float(np.max(-(u.poses_xyyaw[:, :2] - p0_in) @ arm_m.unit_along)) for u in uturns]
    assert np.median(bulges) > 4.0

    # Verify J3 construction trips dynamically detour around cones after k=21
    sc3 = build_procedural_scene(seeds["J3"])
    trips3 = generate_junction_trips(sc3, num_trips=40, illegal_ratio=0.0, construction_start_trip=21, seed=202)
    detours = [t for t in trips3 if t.maneuver == "detour"]
    assert len(detours) >= 3
    cones_xy = np.vstack([c.position_xy for c in sc3.active_cones("construction")])
    for dt_tr in detours:
        dmat = np.linalg.norm(dt_tr.poses_xyyaw[:, None, :2] - cones_xy[None, :, :], axis=2)
        assert float(dmat.min()) > 0.75, "Detour trajectory collided with 3D construction cone!"


def test_se3_pinhole_projection_consistency_and_occlusion() -> None:
    seeds = load_fuping_l1_sd_seeds()
    sc2 = build_procedural_scene(seeds["J2"])
    arm = sc2.arms[sc2.seed.main_pair_indices[1]]
    ego_pose = np.array([
        *arm.arm_to_world(arm.stop_line_dist_m + 8.5, arm.lane_center_offset("inbound", 0)),
        float(np.deg2rad(arm.angle_deg) + np.pi),
    ])
    cam = make_ego_front_camera(pitch_jitter_deg=0.0)
    H = build_ipm_homography(cam, ground_plane_z_m=0.0)

    # Render unobstructed frame and verify IPM projects back onto analytical GT markings
    fr_clear = render_front_camera_frame(sc2, ego_pose, cam, phase="normal", vehicles=())
    uv, lbls = extract_visible_road_pixels(fr_clear, stride=2, include_ground=False)
    ipm_ego = project_ipm_points(uv, lbls, H, config=IpmConfig(roi_length_m=12.0, roi_width_m=8.0))
    assert len(ipm_ego.points) > 100

    c, s = np.cos(ego_pose[2]), np.sin(ego_pose[2])
    pts_w = np.column_stack([
        c * ipm_ego.points[:, 0] - s * ipm_ego.points[:, 1] + ego_pose[0],
        s * ipm_ego.points[:, 0] + c * ipm_ego.points[:, 1] + ego_pose[1],
    ])
    gt = sc2.sample_analytical_gt_cloud(phase="normal", step_m=0.15)
    from scipy.spatial import cKDTree
    tree = cKDTree(gt.points[:, :2])
    dists, _ = tree.query(pts_w)
    assert float(np.median(dists)) < 0.14

    # Render with lead vehicle directly ahead and confirm genuine 3D occlusion masking (255)
    lead_pos = arm.arm_to_world(arm.stop_line_dist_m + 1.5, arm.lane_center_offset("inbound", 0))
    lead = VehicleBox(position_xy=lead_pos, yaw_rad=float(ego_pose[2]))
    fr_occ = render_front_camera_frame(sc2, ego_pose, cam, phase="normal", vehicles=[lead])
    assert int(np.sum(fr_occ.semantic == OCCLUDED_LABEL)) > int(np.sum(fr_clear.semantic == OCCLUDED_LABEL)) + 400


def test_glb_export_and_zero_cdn_viewer(tmp_path: Path) -> None:
    seeds = load_fuping_l1_sd_seeds()
    sc1 = build_procedural_scene(seeds["J1"])
    sc3 = build_procedural_scene(seeds["J3"])
    t1 = generate_junction_trips(sc1, num_trips=8, illegal_ratio=0.0, seed=11)
    t3 = generate_junction_trips(sc3, num_trips=25, illegal_ratio=0.0, construction_start_trip=21, seed=22)

    glb_p = tmp_path / "j1.glb"
    info = export_scene_glb(sc1, glb_p, phase="normal", vehicles=t1[0].lead_vehicles)
    assert info["triangles"] > 200
    val = validate_glb_bytes(glb_p.read_bytes())
    assert val["valid"] is True

    html_p = tmp_path / "viewer.html"
    v_info = export_offline_roam_viewer_html([(sc1, t1, "normal"), (sc3, t3, "construction")], html_p)
    assert v_info["has_external_urls"] is False
    text = html_p.read_text(encoding="utf-8")
    assert "http://" not in text and "https://" not in text
    assert "WebGL" in text and "z_cam" in text
