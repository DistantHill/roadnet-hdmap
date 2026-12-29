"""Unit tests for realistic temporal degradation, RTS smoother, and 2D BEV CSM."""

from __future__ import annotations

import unittest

import numpy as np

from crowdsourced_map.data_types import make_rigid_transform
from crowdsourced_map.datasets.synthetic_intersection import generate_complex_scene1_benchmark
from crowdsourced_map.datasets.temporal_noise import (
    TemporalNoiseConfig,
    bev_correlative_scan_match,
    build_temporal_degraded_packet,
    filter_onvehicle_tracks,
    inject_temporal_track_noise,
    spike_gate_and_rts_smooth,
)


class TestTemporalAblation(unittest.TestCase):
    def test_spike_gate_and_rts_reduces_multipath_error(self) -> None:
        rng = np.random.default_rng(123)
        ts = np.arange(50, dtype=np.float64) * 0.2
        gt_xy = np.column_stack([np.linspace(-10, 10, 50), np.sin(ts * 0.5) * 2.0])
        noisy_xy, spike_mask, _ = inject_temporal_track_noise(
            gt_xy, ts, rng, TemporalNoiseConfig(ar1_sigma_m=0.8, spike_prob=0.14)
        )
        self.assertGreater(int(np.sum(spike_mask)), 0)
        smoothed = spike_gate_and_rts_smooth(noisy_xy, ts)
        err_raw = float(np.mean(np.linalg.norm(noisy_xy - gt_xy, axis=1)))
        err_sm = float(np.mean(np.linalg.norm(smoothed - gt_xy, axis=1)))
        self.assertLess(err_sm, err_raw)

    def test_onvehicle_short_track_filter_removes_fragments(self) -> None:
        scene = generate_complex_scene1_benchmark(seed=7, total_normal_trips=20)
        rng = np.random.default_rng(7)
        pkt = build_temporal_degraded_packet(
            "t0",
            scene.global_semantic_map,
            scene.trajectories[:8],
            rng,
            crop_center_xy=(4.0, -3.0),
            gt_pose_4x4=make_rigid_transform(1.0, -1.0, yaw_rad=0.15),
        )
        kept = filter_onvehicle_tracks(pkt.raw_local_flows)
        # All 3 short 3-point fragments must be dropped
        self.assertTrue(all("short_frag" not in t.track_id for t in kept))
        self.assertGreater(pkt.nonrigid_oracle_cloud_err_m, 0.0)

    def test_2d_bev_csm_recovers_large_drift(self) -> None:
        scene = generate_complex_scene1_benchmark(seed=42, total_normal_trips=20)
        gt_T = make_rigid_transform(tx=1.5, ty=-1.0, yaw_rad=float(np.deg2rad(10.0)))
        drift_T = make_rigid_transform(tx=-2.4, ty=2.0, yaw_rad=float(np.deg2rad(-18.0))) @ gt_T
        local = scene.global_semantic_map.crop_xy((5.0, 4.0), 25.0).transformed(
            np.linalg.inv(gt_T), "loc"
        )
        T_est, _, _ = bev_correlative_scan_match(local, scene.global_semantic_map, drift_T)
        rte_init = float(np.linalg.norm(drift_T[:2, 3] - gt_T[:2, 3]))
        rte_est = float(np.linalg.norm(T_est[:2, 3] - gt_T[:2, 3]))
        self.assertLess(rte_est, rte_init * 0.25)
        self.assertLess(rte_est, 0.5)


if __name__ == "__main__":
    unittest.main()
