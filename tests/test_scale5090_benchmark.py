"""Unit & integration tests for the large-scale multi-city L2-B benchmark modules."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

import numpy as np
import pytest

from crowdsourced_map.cloud_alignment.geotransformer_scale import (
    SemanticGeoTransformerLargeRunner,
    load_kashiwanoha_intersections,
)
from crowdsourced_map.data_types import make_rigid_transform
from crowdsourced_map.datasets.synthetic_intersection import generate_complex_scene1_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]


def _has_torch() -> bool:
    try:
        import torch  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def _has_cuda() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


class TestScale5090Benchmark(unittest.TestCase):
    @unittest.skipUnless(_has_torch(), "torch not installed")
    def test_large_batched_model_forward_and_checkpoint(self) -> None:
        ckpt = REPO_ROOT / "outputs" / "scale5090" / "align_topo" / "geotransformer_large_rtx5090.pt"
        if ckpt.exists():
            runner = SemanticGeoTransformerLargeRunner.load_checkpoint(ckpt, prefer_cuda=_has_cuda())
        else:
            runner = SemanticGeoTransformerLargeRunner(
                voxel_size_m=1.5, d_model=64, nhead=4, num_blocks=2, prefer_cuda=_has_cuda()
            )
        scene = generate_complex_scene1_benchmark(seed=42, total_normal_trips=20)
        gt_T = make_rigid_transform(tx=2.0, ty=-1.5, yaw_rad=float(np.deg2rad(14.0)))
        gps_T = make_rigid_transform(tx=0.5, ty=-2.9, yaw_rad=float(np.deg2rad(26.0)))
        local_cloud = scene.global_semantic_map.crop_xy((6.0, 4.0), 25.0).transformed(
            np.linalg.inv(gt_T), "local"
        )
        T_est, _, _, _ = runner.register_single(
            local_cloud, scene.global_semantic_map, coarse_gps_T=gps_T, use_bf16=_has_cuda()
        )
        self.assertEqual(T_est.shape, (4, 4))
        self.assertTrue(np.isfinite(T_est).all())

    def test_kashiwanoha_loader_if_present(self) -> None:
        data_root = os.environ.get("ROADNET_SCALE_DATA_ROOT")
        candidates = []
        if data_root:
            candidates.append(Path(data_root) / "kashiwanoha_hd_sd_map" / "lanelet2_map.osm")
        candidates.extend(
            [
                Path("datasets_bundle/kashiwanoha_hd_sd_map/lanelet2_map.osm"),
                Path("/data/datasets/kashiwanoha_hd_sd_map/lanelet2_map.osm"),
            ]
        )
        osm = None
        for p in candidates:
            try:
                if p.exists():
                    osm = p
                    break
            except OSError:
                continue
        if osm is None:
            pytest.skip(
                "External Kashiwanoha Lanelet2 bundle absent; set ROADNET_SCALE_DATA_ROOT to enable"
            )
        inters = load_kashiwanoha_intersections(osm, max_intersections=4)
        self.assertGreaterEqual(len(inters), 1)
        self.assertGreater(len(inters[0].semantic_map.points), 50)

    def test_scale5090_artifacts_schema_if_present(self) -> None:
        summary_path = (
            REPO_ROOT / "outputs" / "scale5090" / "align_topo" / "scale5090_align_topo_summary.json"
        )
        if not summary_path.exists():
            pytest.skip("Optional scale5090_align_topo_summary.json artifact not generated yet")
        import json

        data = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertIn("zero_shot_eval", data)
        self.assertIn("stress_matrix_1000", data)
        self.assertEqual(data["stress_matrix_1000"]["total_pairs"], 1000)
        self.assertGreaterEqual(data["topology_20_intersections"]["num_intersections"], 15)


if __name__ == "__main__":
    unittest.main()
