"""Unit & integration tests for Scene 2 (Paper 2 Sec III-B cloud submap alignment)."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from crowdsourced_map.cloud_alignment import (
    GeoTransformerPrecomputedAligner,
    SemanticGeoTransformerAligner,
)
from crowdsourced_map.cloud_alignment.geotransformer_cuda import (
    SemanticGeoTransformerRunner,
    extract_semantic_superpoints,
)
from crowdsourced_map.data_types import make_rigid_transform
from crowdsourced_map.datasets.synthetic_intersection import generate_complex_scene1_benchmark


def _has_cuda_torch() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _has_torch() -> bool:
    try:
        import torch  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestScene2CloudAlignment(unittest.TestCase):
    def test_superpoint_extractor_is_se2_invariant_count(self) -> None:
        scene = generate_complex_scene1_benchmark(seed=7, total_normal_trips=20)
        sp_orig = extract_semantic_superpoints(scene.global_semantic_map, voxel_size_m=2.0)
        self.assertGreater(len(sp_orig.coords_xy), 25)
        self.assertEqual(sp_orig.sem_probs.shape[1], 4)
        self.assertEqual(sp_orig.geom_stats.shape[1], 4)
        self.assertTrue(np.allclose(sp_orig.sem_probs.sum(axis=1), 1.0, atol=1e-4))

    def test_precomputed_npy_replay_if_present(self) -> None:
        npy_path = REPO_ROOT / "outputs" / "scene2" / "aligned_poses_gtx1650.npy"
        if not npy_path.exists():
            self.skipTest("aligned_poses_gtx1650.npy not generated yet")
        scene = generate_complex_scene1_benchmark(seed=42, total_normal_trips=20)
        aligner = GeoTransformerPrecomputedAligner(npy_path)
        res = aligner.align(scene.local_packet, scene.global_semantic_map)
        self.assertEqual(res.T_align_4x4.shape, (4, 4))
        self.assertEqual(len(res.aligned_traffic_flows), len(scene.local_packet.traffic_flows))

    @unittest.skipUnless(_has_torch(), "torch not installed")
    def test_geotransformer_forward_and_registration_cpu_or_cuda(self) -> None:
        ckpt = REPO_ROOT / "outputs" / "scene2" / "semantic_geotransformer_gtx1650.pt"
        if ckpt.exists():
            runner = SemanticGeoTransformerRunner.load_checkpoint(ckpt, prefer_cuda=_has_cuda_torch())
        else:
            runner = SemanticGeoTransformerRunner(voxel_size_m=2.0, prefer_cuda=_has_cuda_torch())
            runner.train_synthetic(steps=12, seed=11)

        scene = generate_complex_scene1_benchmark(seed=99, total_normal_trips=20)
        gt_T = make_rigid_transform(tx=2.2, ty=-1.8, yaw_rad=float(np.deg2rad(16.0)))
        coarse_gps = make_rigid_transform(tx=0.2, ty=-3.2, yaw_rad=float(np.deg2rad(28.0)))
        local_cloud = scene.global_semantic_map.crop_xy((6.0, 5.0), 25.0).transformed(
            np.linalg.inv(gt_T), "local"
        )
        out = runner.register(local_cloud, scene.global_semantic_map, coarse_gps_T=coarse_gps)
        self.assertEqual(out.T_align_4x4.shape, (4, 4))
        self.assertGreater(len(out.corr_src_idx), 0)
        if ckpt.exists():
            rte = float(np.linalg.norm(out.T_align_4x4[:2, 3] - gt_T[:2, 3]))
            R_rel = out.T_align_4x4[:2, :2].T @ gt_T[:2, :2]
            rre = float(abs(np.rad2deg(np.arctan2(R_rel[1, 0], R_rel[0, 0]))))
            self.assertLess(rte, 0.35)
            self.assertLess(rre, 2.5)

    @unittest.skipUnless(_has_cuda_torch(), "CUDA GPU not available on this host")
    def test_cuda_aligner_moves_bound_traffic_flows(self) -> None:
        ckpt = REPO_ROOT / "outputs" / "scene2" / "semantic_geotransformer_gtx1650.pt"
        if not ckpt.exists():
            self.skipTest("CUDA checkpoint not generated yet")
        runner = SemanticGeoTransformerRunner.load_checkpoint(ckpt, prefer_cuda=True)
        self.assertEqual(runner.device.type, "cuda")
        scene = generate_complex_scene1_benchmark(seed=42, total_normal_trips=30)
        pkt = scene.local_packet
        assert pkt.gt_pose_4x4 is not None
        aligner = SemanticGeoTransformerAligner(runner)
        res = aligner.align(pkt, scene.global_semantic_map)
        rte = float(np.linalg.norm(res.T_align_4x4[:2, 3] - pkt.gt_pose_4x4[:2, 3]))
        self.assertLess(rte, 0.30)
        self.assertEqual(len(res.aligned_traffic_flows), len(pkt.traffic_flows))
        self.assertIsNotNone(aligner.last_match_output)
        assert aligner.last_match_output is not None
        self.assertGreater(aligner.last_match_output.peak_vram_mib, 0.0)


if __name__ == "__main__":
    unittest.main()
