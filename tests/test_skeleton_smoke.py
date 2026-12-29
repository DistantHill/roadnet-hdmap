"""Stdlib unittest + NumPy smoke tests for the crowdsourced_map_demo skeleton."""

from __future__ import annotations

import unittest

import numpy as np

from crowdsourced_map.cloud_alignment import GpsOnlyAligner, SemanticIcpAligner
from crowdsourced_map.data_types import SemanticLabel, make_rigid_transform
from crowdsourced_map.datasets import (
    generate_bulb_uturn_xy,
    generate_synthetic_intersection,
)
from crowdsourced_map.evaluation import (
    compute_ade_mde_5m,
    compute_compression_kb_per_km,
    compute_topology_precision_recall,
    resample_trajectory_by_interval,
)
from crowdsourced_map.on_vehicle import (
    IpmConfig,
    SemanticVoxelMap,
    TrafficFlowCollector,
    compress_bev_contours,
    decompress_bev_contours,
    project_ipm_points,
)
from crowdsourced_map.topology import (
    FlowGroupingConfig,
    GraphBuilderConfig,
    PolygonExtractionConfig,
    build_topology_graph,
    extract_intersection_polygon,
    group_endpoints_meanshift,
    select_medoid_trajectory,
    truncate_flows_by_polygon,
)


class TestCrowdsourcedMapSkeleton(unittest.TestCase):
    def test_roadmap_ipm_voting_and_compression(self) -> None:
        cfg = IpmConfig(roi_length_m=12.0, roi_width_m=8.0, voxel_size_m=0.1)
        H = np.array([[0.1, 0.0, 0.0], [0.0, 0.1, -4.0], [0.0, 0.0, 1.0]])
        uv = np.array([[20, 20], [50, 20], [80, 20], [20, 60], [150, 20]], dtype=np.float64)
        lbls = np.full(len(uv), int(SemanticLabel.LANE_LINE), dtype=np.int32)
        cloud = project_ipm_points(uv, lbls, H, config=cfg)
        # x=15m falls outside 12m ROI and must be clipped
        self.assertEqual(len(cloud.points), 4)
        self.assertTrue(np.allclose(cloud.points[:, 2], 0.0))

        vmap = SemanticVoxelMap(voxel_size_m=0.1, min_vote_count=2)
        vmap.integrate(cloud)
        vmap.integrate(cloud)
        voted = vmap.export_point_cloud()
        self.assertEqual(len(voted.points), 4)

        packet = compress_bev_contours(voted, voxel_size_m=0.1)
        recon = decompress_bev_contours(packet)
        self.assertGreater(len(recon.points), 0)
        kb_km = compute_compression_kb_per_km(int(packet["encoded_bytes"]), 1000.0)
        self.assertGreater(kb_km, 0.0)

    def test_bulb_uturn_kinematics(self) -> None:
        uturn = generate_bulb_uturn_xy(entry_y=-2.0, exit_y=2.0, bulge_y=-5.6)
        # Bulb-shape U-turn must bulge outward past entry_y before swinging back to exit_y
        self.assertLess(uturn[:, 1].min(), -3.5)
        self.assertGreater(uturn[:, 1].max(), 1.5)

    def test_cloud_alignment_improves_bound_traffic_flows(self) -> None:
        scene = generate_synthetic_intersection(
            seed=123, gps_drift_std_xy_m=1.2, gps_drift_std_yaw_deg=2.0
        )
        pkt = scene.local_packet
        assert pkt.gt_pose_4x4 is not None
        # Ensure GPS baseline is strictly non-exact
        pkt.gps_pose_4x4 = make_rigid_transform(tx=1.2, ty=-0.6, yaw_rad=0.05) @ pkt.gt_pose_4x4

        gps_res = GpsOnlyAligner().align(pkt, scene.global_semantic_map)
        icp_res = SemanticIcpAligner(max_correspondence_m=3.5, prefer_open3d=False).align(
            pkt, scene.global_semantic_map
        )
        gps_err = float(np.linalg.norm(gps_res.T_align_4x4[:3, 3] - pkt.gt_pose_4x4[:3, 3]))
        icp_err = float(np.linalg.norm(icp_res.T_align_4x4[:3, 3] - pkt.gt_pose_4x4[:3, 3]))
        self.assertLess(icp_err, gps_err)
        self.assertEqual(len(icp_res.aligned_traffic_flows), len(pkt.traffic_flows))

    def test_intersection_topology_and_medoid_pipeline(self) -> None:
        scene = generate_synthetic_intersection(seed=42)
        collector = TrafficFlowCollector()
        kept_flows = collector.filter_tracks(scene.trajectories)
        self.assertEqual(len(kept_flows), len(scene.trajectories))

        poly = extract_intersection_polygon(
            scene.global_semantic_map,
            seed_xy=scene.seed_xy,
            config=PolygonExtractionConfig(),
        )
        self.assertGreaterEqual(len(poly.vertices_xy), 4)
        self.assertGreaterEqual(len(poly.crosswalk_clusters), 4)
        self.assertGreaterEqual(len(poly.stop_line_clusters), 4)

        truncated = truncate_flows_by_polygon(kept_flows, poly)
        self.assertGreater(len(truncated), 20)

        grouped = group_endpoints_meanshift(
            truncated,
            FlowGroupingConfig(meanshift_bandwidth_m=3.0, use_heading_aware_clustering=True),
        )
        graph = build_topology_graph(
            grouped,
            GraphBuilderConfig(
                min_flow_support=2,
                enable_time_decay=True,
                time_decay_half_life_days=14.0,
                min_effective_support=1.5,
            ),
        )
        self.assertEqual(graph.adjacency_matrix.shape[0], len(graph.start_nodes_xy))
        self.assertEqual(graph.adjacency_matrix.shape[1], len(graph.end_nodes_xy))
        self.assertGreaterEqual(len(graph.edges), len(scene.gt_movement_labels))

        # No stale/outlier-only edge should survive support + time-decay filtering
        for edge in graph.edges:
            trajs = graph.cluster_trajectories[edge]
            self.assertFalse(all(t.is_outlier for t in trajs))
            medoid = select_medoid_trajectory(trajs)
            self.assertIn(medoid.track_id, [t.track_id for t in trajs])

        pr = compute_topology_precision_recall(
            {graph.medoid_trajectories[e].label_hint for e in graph.edges},
            scene.gt_movement_labels,
        )
        self.assertAlmostEqual(pr.precision, 1.0, places=3)
        self.assertAlmostEqual(pr.recall, 1.0, places=3)

    def test_evaluation_5m_resample_ade_mde(self) -> None:
        gt = np.column_stack([np.linspace(0.0, 20.0, 21), np.zeros(21)])
        pred = gt + np.array([0.0, 1.0])
        rs = resample_trajectory_by_interval(gt, interval_m=5.0)
        self.assertEqual(len(rs), 5)  # 0, 5, 10, 15, 20 m
        metrics = compute_ade_mde_5m(pred, gt, interval_m=5.0)
        self.assertAlmostEqual(metrics.ade_m, 1.0, places=5)
        self.assertAlmostEqual(metrics.mde_m, 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
