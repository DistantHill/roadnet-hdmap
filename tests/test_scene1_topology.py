"""Unit & integration tests for full Scene 1 (Paper 2 Sec III-C & IV reproduction)."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from crowdsourced_map.data_types import Trajectory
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
    clip_polyline_to_polygon,
    compute_baseline_rule_reflines,
    extract_intersection_polygon,
    group_endpoints_meanshift,
    polygon_area_m2,
    select_medoid_trajectory,
    truncate_flows_by_polygon,
)


class TestScene1Topology(unittest.TestCase):
    def test_exact_polygon_boundary_clipping(self) -> None:
        poly = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], dtype=np.float64)
        line = np.array([[-20, 0], [-5, 0], [5, 0], [20, 0]], dtype=np.float64)
        clipped = clip_polyline_to_polygon(line, poly, use_shapely=True)
        self.assertIsNotNone(clipped)
        assert clipped is not None
        self.assertAlmostEqual(clipped[0, 0], -10.0, places=3)
        self.assertAlmostEqual(clipped[-1, 0], 10.0, places=3)
        self.assertAlmostEqual(polygon_area_m2(poly), 400.0, places=3)

    def test_heading_aware_meanshift_separates_opposing_lanes(self) -> None:
        # Two very close opposing lanes (1.5m apart < 3.0m bandwidth)
        t_east = Trajectory(
            track_id="east",
            points=np.column_stack([np.linspace(-15, 15, 31), np.full(31, -0.75), np.zeros(31)]),
            timestamps=np.linspace(0, 3, 31),
        )
        t_west = Trajectory(
            track_id="west",
            points=np.column_stack([np.linspace(15, -15, 31), np.full(31, 0.75), np.zeros(31)]),
            timestamps=np.linspace(0, 3, 31),
        )
        poly_mock = extract_intersection_polygon(
            generate_complex_scene1_benchmark(seed=1, total_normal_trips=20).global_semantic_map
        )
        trunc = truncate_flows_by_polygon([t_east, t_west], poly_mock)
        # With heading feature weight 1.5, opposing unit headings differ by distance 3.0
        # so total 4D feature distance > 3.0m bandwidth -> cleanly split into 2 start nodes
        grouped_hd = group_endpoints_meanshift(
            trunc, FlowGroupingConfig(meanshift_bandwidth_m=3.0, use_heading_aware_clustering=True)
        )
        self.assertEqual(len(grouped_hd.start_nodes_xy), 2)

    def test_scene1_medoid_beats_rule_baseline_on_bulb_uturn(self) -> None:
        scene = generate_complex_scene1_benchmark(seed=42, total_normal_trips=100)
        poly = extract_intersection_polygon(scene.global_semantic_map, scene.seed_xy)
        trunc = truncate_flows_by_polygon(scene.trajectories, poly)
        grouped = group_endpoints_meanshift(
            trunc, FlowGroupingConfig(meanshift_bandwidth_m=3.0, use_heading_aware_clustering=True)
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
        # Zero noise/stale edges should survive filtering
        for edge in graph.edges:
            self.assertFalse(all(t.is_outlier for t in graph.cluster_trajectories[edge]))

        rule_curves = compute_baseline_rule_reflines(graph, num_samples=44)
        uturn_edge = next(
            e for e in graph.edges if graph.medoid_trajectories[e].label_hint == "W_uturn_W"
        )
        trajs = graph.cluster_trajectories[uturn_edge]
        medoid = select_medoid_trajectory(trajs, distance_metric="combined")
        rule_xy = resample_trajectory_by_interval(rule_curves[uturn_edge], interval_m=5.0)
        med_xy = resample_trajectory_by_interval(medoid.points[:, :2], interval_m=5.0)

        med_err = []
        rule_err = []
        for t in trajs:
            tx = resample_trajectory_by_interval(t.points[:, :2], interval_m=5.0)
            med_err.append(float(np.mean(np.min(np.linalg.norm(tx[:, None] - med_xy[None, :], axis=2), axis=1))))
            rule_err.append(float(np.mean(np.min(np.linalg.norm(tx[:, None] - rule_xy[None, :], axis=2), axis=1))))

        self.assertLess(np.mean(med_err), np.mean(rule_err) * 0.6)

    def test_scene1_trips_scaling_5_to_100(self) -> None:
        scene = generate_complex_scene1_benchmark(seed=42, total_normal_trips=100)
        poly = extract_intersection_polygon(scene.global_semantic_map, scene.seed_xy)
        clean = [t for t in scene.trajectories if not t.is_outlier]

        edge_counts = []
        for n in (5, 50, 100):
            trunc = truncate_flows_by_polygon(clean[:n], poly)
            grouped = group_endpoints_meanshift(
                trunc, FlowGroupingConfig(meanshift_bandwidth_m=3.0, use_heading_aware_clustering=True)
            )
            graph = build_topology_graph(
                grouped,
                GraphBuilderConfig(min_flow_support=1 if n <= 5 else 2, enable_time_decay=False),
            )
            edge_counts.append(len(graph.edges))
        self.assertLess(edge_counts[0], edge_counts[1])
        self.assertEqual(edge_counts[1], len(scene.gt_movement_labels))
        self.assertEqual(edge_counts[2], len(scene.gt_movement_labels))

    def test_real_av2_intersection_loader_if_present(self) -> None:
        av2_root = Path("/data/datasets/Argoverse-2/sensor/val")
        if not av2_root.exists():
            self.skipTest("Argoverse-2 dataset not present on this host")
        best_log = find_best_av2_intersection(av2_root)
        self.assertIsNotNone(best_log)
        assert best_log is not None
        scene = load_av2_real_intersection(best_log, augment_trips_per_movement=5, max_movements=10)
        self.assertGreaterEqual(len(scene.crosswalk_polygons_xy), 4)
        self.assertGreater(len(scene.gt_centerlines_xy), 4)
        poly = extract_intersection_polygon(
            scene.semantic_map,
            seed_xy=scene.seed_xy,
            config=PolygonExtractionConfig(
                search_window_m=64.0,
                crosswalk_dbscan_eps_m=1.5,
                stop_line_dbscan_eps_m=1.2,
                polygon_padding_m=1.5,
            ),
        )
        self.assertGreaterEqual(len(poly.vertices_xy), 4)


if __name__ == "__main__":
    unittest.main()
