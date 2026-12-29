"""Unit and integration tests for L2-A BEV contour semantic mapping & localization."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from crowdsourced_map.data_types import SemanticLabel, SemanticPointCloud, make_rigid_transform
from crowdsourced_map.datasets.roadmap_sequence import (
    find_best_argoverse2_log,
    generate_urban_corridor_benchmark,
    load_argoverse2_corridor,
)
from crowdsourced_map.on_vehicle.ipm_semantic_mapper import (
    CameraModel,
    IpmConfig,
    SemanticVoxelMap,
    build_ipm_homography,
    compress_bev_contours,
    compute_map_recovery_metrics,
    decompress_bev_contours,
    deserialize_contour_payload,
    project_ground_to_image,
    project_ipm_from_camera,
    project_ipm_points,
)
from crowdsourced_map.on_vehicle.pose_graph_ekf import (
    PgoConfig,
    optimize_pose_graph_se2,
    run_localization_sequence,
)


class TestScene3BevContourMapping(unittest.TestCase):
    def test_camera_ipm_matches_homography_and_clips_roi(self) -> None:
        cam = CameraModel.default_front_camera()
        cfg = IpmConfig(roi_length_m=12.0, roi_width_m=8.0, ground_plane_z_m=0.0)
        pts_gt = np.array(
            [
                [4.0, -2.0, 0.0],
                [8.5, 0.0, 0.0],
                [11.0, 3.0, 0.0],
                [20.0, 0.0, 0.0],  # Outside 12m ROI
                [8.0, 5.2, 0.0],  # Outside +/-4m ROI, inside front camera FOV
            ],
            dtype=np.float64,
        )
        uv, valid = project_ground_to_image(pts_gt, cam)
        self.assertTrue(np.all(valid))
        lbls = np.full(len(pts_gt), int(SemanticLabel.LANE_LINE), dtype=np.int32)

        ray_cloud = project_ipm_from_camera(uv, lbls, cam, config=cfg)
        H = build_ipm_homography(cam, ground_plane_z_m=0.0)
        hom_cloud = project_ipm_points(uv, lbls, H, config=cfg)

        self.assertEqual(len(ray_cloud.points), 3)
        self.assertEqual(len(hom_cloud.points), 3)
        np.testing.assert_allclose(ray_cloud.points, pts_gt[:3], atol=1e-6)
        np.testing.assert_allclose(hom_cloud.points, pts_gt[:3], atol=1e-6)

    def test_pgo_reduces_gnss_blocked_canyon_drift(self) -> None:
        bench = generate_urban_corridor_benchmark(road_length_m=450.0, pose_spacing_m=3.0, seed=11)
        # Override a canyon window inside 450m
        canyon_mask = (bench.s_coords >= 150.0) & (bench.s_coords <= 320.0)
        gnss = [(i, bench.gt_poses[i, :2]) for i in range(0, len(bench.gt_poses), 3) if not canyon_mask[i]]
        res = optimize_pose_graph_se2(
            init_poses_xyyaw=bench.dr_poses_mapping,
            odom_edges=[(i, i + 1, bench.odom_deltas_mapping[i]) for i in range(len(bench.odom_deltas_mapping))],
            gnss_factors=gnss,
            config=PgoConfig(odom_sigma_xy_m=0.08, gnss_sigma_xy_m=0.05),
            gt_poses_xyyaw=bench.gt_poses,
            canyon_mask=canyon_mask,
        )
        self.assertTrue(res.success)
        self.assertLess(res.rmse_pgo_all_m, res.rmse_odom_all_m * 0.5)
        self.assertLess(res.rmse_pgo_canyon_m, res.rmse_odom_canyon_m * 0.6)

    def test_voxel_voting_and_temporal_decay_lane_redraw(self) -> None:
        rng = np.random.default_rng(3)
        vmap = SemanticVoxelMap(voxel_size_m=0.1, min_vote_count=1.2)
        xs = np.arange(0.0, 10.0, 0.2)
        old_line = np.column_stack([xs, np.full_like(xs, -1.0), np.zeros_like(xs)])
        new_line = np.column_stack([xs, np.full_like(xs, 1.0), np.zeros_like(xs)])
        for p in range(10):
            if p > 0:
                vmap.apply_temporal_decay(decay_factor=0.6, prune_threshold=0.2)
            base = old_line if p < 4 else new_line
            lbls = np.full(len(base), int(SemanticLabel.LANE_LINE), dtype=np.int32)
            # Inject 15% label noise
            flip = rng.random(len(lbls)) < 0.15
            lbls[flip] = int(SemanticLabel.GROUND)
            vmap.integrate(SemanticPointCloud(base, lbls))
        out = vmap.export_point_cloud(exclude_ground=True)
        self.assertGreater(len(out.points), 30)
        # After pass 10, lane line must have shifted to y = +1.0m
        self.assertGreater(float(np.mean(out.points[:, 1])), 0.85)

    def test_zlib_contour_compression_ccomp_roundtrip_with_hole(self) -> None:
        # Build a hollow square road marker to verify RETR_CCOMP hole preservation
        xs, ys = np.meshgrid(np.arange(0.0, 4.0, 0.1), np.arange(0.0, 4.0, 0.1), indexing="ij")
        ring = (xs >= 0.5) & (xs <= 3.5) & (ys >= 0.5) & (ys <= 3.5) & ~(
            (xs >= 1.5) & (xs <= 2.5) & (ys >= 1.5) & (ys <= 2.5)
        )
        pts = np.column_stack([xs[ring], ys[ring], np.zeros(np.count_nonzero(ring))])
        lbls = np.full(len(pts), int(SemanticLabel.ROAD_MARKER), dtype=np.int32)
        cloud = SemanticPointCloud(pts, lbls)

        pkt = compress_bev_contours(
            cloud,
            voxel_size_m=0.1,
            approx_epsilon_px=0.5,
            retrieval_mode="ccomp",
            use_zlib=True,
        )
        self.assertEqual(pkt["backend"], "opencv_contours")
        self.assertGreater(int(pkt["hole_contour_count"]), 0)
        payload = pkt["zlib_payload"]
        self.assertIsInstance(payload, bytes)
        decoded = deserialize_contour_payload(payload)  # type: ignore[arg-type]
        self.assertIn(int(SemanticLabel.ROAD_MARKER), decoded["contours_by_class"])

        recon = decompress_bev_contours(pkt, from_payload=True)
        rec = compute_map_recovery_metrics(cloud, recon, voxel_size_m=0.1)
        self.assertGreater(rec["voxel_iou"], 0.90)
        # Hole center (2.0, 2.0) must remain empty
        d_center = np.linalg.norm(recon.points[:, :2] - np.array([2.0, 2.0]), axis=1)
        self.assertGreater(float(np.min(d_center)), 0.35)

    def test_semantic_icp_ekf_improves_over_odometry(self) -> None:
        bench = generate_urban_corridor_benchmark(road_length_m=320.0, pose_spacing_m=2.0, seed=21)
        vmap = SemanticVoxelMap(voxel_size_m=0.1, min_vote_count=2.0)
        for i, obs in enumerate(bench.mapping_obs_ego):
            T = make_rigid_transform(bench.gt_poses[i, 0], bench.gt_poses[i, 1], yaw_rad=bench.gt_poses[i, 2])
            vmap.integrate(obs.transformed(T))
        voted = vmap.export_point_cloud(exclude_ground=True)
        pkt = compress_bev_contours(voted, voxel_size_m=0.1, approx_epsilon_px=1.0, morph_close_px=3)
        recon = decompress_bev_contours(pkt, from_payload=True)

        results = run_localization_sequence(
            map_cloud=recon,
            obs_frames_ego=bench.loc_obs_ego,
            odom_deltas_xyyaw=bench.loc_odom_deltas,
            gt_poses_xyyaw=bench.loc_gt_poses,
        )
        self.assertLess(results["icp_ekf"].rmse_xy_m, results["raw_odometry"].rmse_xy_m * 0.5)
        self.assertLess(results["icp_ekf"].p90_y_m, 0.35)
        self.assertLess(results["icp_ekf"].p90_yaw_deg, 3.0)

    def test_real_argoverse2_loader_when_available(self) -> None:
        av2_dir = Path("/data/datasets/Argoverse-2/sensor/val")
        if not av2_dir.exists():
            self.skipTest("Argoverse-2 dataset not mounted on this host.")
        best = find_best_argoverse2_log(av2_dir, max_scan=10)
        self.assertIsNotNone(best)
        corridor = load_argoverse2_corridor(best, pose_spacing_m=2.0, seed=5)  # type: ignore[arg-type]
        self.assertGreater(corridor.road_length_m, 20.0)
        self.assertGreater(len(corridor.hd_semantic_map.points), 100)
        self.assertEqual(len(corridor.obs_frames_ego), len(corridor.gt_poses))


if __name__ == "__main__":
    unittest.main()
