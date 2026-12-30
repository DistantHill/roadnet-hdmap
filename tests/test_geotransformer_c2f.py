"""Unit tests for the two-stage coarse-to-fine SE(2) neural submap aligner."""

from __future__ import annotations

import unittest

import numpy as np

from crowdsourced_map.cloud_alignment import (
    C2FModelConfig,
    SemanticGeoTransformerC2F,
    SemanticGeoTransformerC2FRunner,
)
from crowdsourced_map.cloud_alignment.geotransformer_c2f import (
    FG_LABELS,
    collate_c2f_batch,
    extract_c2f_superpoints,
    make_se2_4x4,
)


def _has_torch() -> bool:
    try:
        import torch  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def _has_cuda_torch() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _make_synthetic_road_cloud(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Generate a lightweight synthetic intersection marking cloud (no external data)."""
    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = []
    lbls: list[np.ndarray] = []

    # Two orthogonal multi-lane road corridors (lane lines = 1)
    for x in (-7.0, -3.5, 0.0, 3.5, 7.0):
        ys = np.linspace(-18.0, 18.0, 90, dtype=np.float32)
        xs = np.full_like(ys, x)
        pts.append(np.stack([xs, ys], axis=1))
        lbls.append(np.full(len(ys), FG_LABELS[0], dtype=np.int32))
    for y in (-5.25, -1.75, 1.75, 5.25):
        xs = np.linspace(-18.0, 18.0, 90, dtype=np.float32)
        ys = np.full_like(xs, y)
        pts.append(np.stack([xs, ys], axis=1))
        lbls.append(np.full(len(xs), FG_LABELS[0], dtype=np.int32))

    # Stop lines (2) and crosswalk stripes (4)
    for sy in (-8.5, 8.5):
        xs = np.linspace(-6.5, 6.5, 32, dtype=np.float32)
        pts.append(np.stack([xs, np.full_like(xs, sy)], axis=1))
        lbls.append(np.full(len(xs), FG_LABELS[1], dtype=np.int32))
    for cx in np.linspace(-5.5, 5.5, 6, dtype=np.float32):
        ys = np.linspace(-11.2, -9.2, 8, dtype=np.float32)
        pts.append(np.stack([np.full_like(ys, cx), ys], axis=1))
        lbls.append(np.full(len(ys), FG_LABELS[3], dtype=np.int32))

    # Road markers / arrows (3)
    for mx, my in ((-3.5, -13.0), (3.5, 13.0)):
        blob = np.array([mx, my], dtype=np.float32) + rng.normal(0.0, 0.35, size=(24, 2)).astype(np.float32)
        pts.append(blob)
        lbls.append(np.full(len(blob), FG_LABELS[2], dtype=np.int32))

    all_xy = np.vstack(pts) + rng.normal(0.0, 0.03, size=(sum(len(p) for p in pts), 2)).astype(np.float32)
    all_lbl = np.concatenate(lbls)
    return all_xy, all_lbl


class TestSemanticGeoTransformerC2F(unittest.TestCase):
    def test_config_presets_and_serialization(self) -> None:
        c15 = C2FModelConfig.coarse_15m_pure_ot()
        self.assertEqual(c15.voxel_size_m, 1.5)
        self.assertEqual(c15.d_model, 192)
        self.assertEqual(c15.nhead, 6)
        self.assertEqual(c15.max_src_sp, 192)
        self.assertEqual(c15.max_dst_sp, 320)
        d15 = c15.to_dict()
        self.assertEqual(C2FModelConfig(**d15), c15)

        c10 = C2FModelConfig.fine_10m_full()
        self.assertEqual(c10.voxel_size_m, 1.0)
        self.assertEqual(c10.d_model, 256)
        self.assertEqual(c10.nhead, 8)
        self.assertEqual(C2FModelConfig(**c10.to_dict()), c10)

    def test_superpoint_extraction_shapes(self) -> None:
        xy, lbl = _make_synthetic_road_cloud(seed=3)
        sp = extract_c2f_superpoints(xy, lbl, voxel_size_m=1.5, max_superpoints=192, k_subpts=8)
        self.assertGreater(len(sp.coords_xy), 20)
        self.assertLessEqual(len(sp.coords_xy), 192)
        self.assertEqual(sp.sem_probs.shape[1], 4)
        self.assertEqual(sp.sub_local_feat.shape[1:], (8, 8))
        self.assertTrue(np.allclose(sp.sem_probs.sum(axis=1), 1.0, atol=1e-4))

    @unittest.skipUnless(_has_torch(), "torch not installed")
    def test_se2_and_pca_sign_invariance_cpu(self) -> None:
        import torch  # type: ignore

        cfg = C2FModelConfig(
            voxel_size_m=1.5,
            d_model=64,
            nhead=4,
            num_blocks=2,
            d_pair=32,
            d_fine=32,
            max_src_sp=64,
            max_dst_sp=64,
            k_subpts=8,
            sinkhorn_iters=5,
            dropout=0.0,
        )
        model = SemanticGeoTransformerC2F(cfg)
        model.eval()
        xy, lbl = _make_synthetic_road_cloud(seed=11)
        sp1 = extract_c2f_superpoints(xy, lbl, voxel_size_m=1.5, max_superpoints=64, k_subpts=8)
        sp2 = extract_c2f_superpoints(xy, lbl, voxel_size_m=1.5, max_superpoints=64, k_subpts=8)

        T = make_se2_4x4(12.3, -7.8, float(np.deg2rad(67.0)))
        sp2.coords_xy = (sp2.coords_xy.astype(np.float64) @ T[:2, :2].T + T[:2, 3]).astype(np.float32)
        sp2.sub_xy = (sp2.sub_xy.astype(np.float64) @ T[:2, :2].T + T[:2, 3]).astype(np.float32)
        sp2.major_dir_xy = (sp2.major_dir_xy.astype(np.float64) @ T[:2, :2].T).astype(np.float32)
        # Flip PCA eigenvector frame by 180 deg to verify symmetric sign invariance.
        sp2.sub_local_feat[:, :, 0:2] = -sp2.sub_local_feat[:, :, 0:2]

        device = torch.device("cpu")
        t1 = collate_c2f_batch([(sp1, sp1)], 64, 64, 8, device)
        t2 = collate_c2f_batch([(sp2, sp1)], 64, 64, 8, device)
        with torch.no_grad():
            o1 = model(*t1)
            o2 = model(*t2)
        max_diff = float((o1["cs"] - o2["cs"]).abs().max().item())
        self.assertLess(max_diff, 1e-4)

    @unittest.skipUnless(_has_torch(), "torch not installed")
    def test_forward_shapes_and_finite_backward_on_presets(self) -> None:
        import torch  # type: ignore

        xy, lbl = _make_synthetic_road_cloud(seed=19)
        devices = ["cpu"] + (["cuda:0"] if _has_cuda_torch() else [])
        for cfg in (C2FModelConfig.coarse_15m_pure_ot(), C2FModelConfig.fine_10m_full()):
            sp_s = extract_c2f_superpoints(xy, lbl, cfg.voxel_size_m, 48, cfg.k_subpts)
            sp_d = extract_c2f_superpoints(xy, lbl, cfg.voxel_size_m, 64, cfg.k_subpts)
            runner = SemanticGeoTransformerC2FRunner(config=cfg, prefer_cuda=False)
            for dev_name in devices:
                dev = torch.device(dev_name)
                model = runner.model.to(dev)
                model.train()
                model.zero_grad(set_to_none=True)
                batch = collate_c2f_batch([(sp_s, sp_d)], 48, 64, cfg.k_subpts, dev)
                out = model(*batch)
                self.assertEqual(tuple(out["cs"].shape), (1, 48, cfg.d_model))
                self.assertEqual(tuple(out["cd"].shape), (1, 64, cfg.d_model))
                self.assertEqual(tuple(out["ot_probs"].shape), (1, 48, 64))
                self.assertEqual(tuple(out["fine_s"].shape), (1, 48, cfg.k_subpts, cfg.d_fine))
                self.assertEqual(tuple(out["R_coarse"].shape), (1, 2, 2))
                self.assertEqual(tuple(out["t_coarse"].shape), (1, 2))
                for key in ("cs", "cd", "ot_probs", "fine_s", "fine_d", "R_coarse", "t_coarse"):
                    self.assertTrue(torch.isfinite(out[key]).all(), f"non-finite {key} on {dev_name}")
                loss = out["ot_probs"].sum() + out["t_coarse"].pow(2).sum() + out["R_coarse"].pow(2).sum()
                loss.backward()
                bad_grads = sum(
                    1 for p in model.parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
                )
                self.assertEqual(bad_grads, 0)
            # Validate expected parameter counts for documented presets
            n_params = sum(p.numel() for p in runner.model.parameters())
            if cfg.voxel_size_m == 1.5:
                self.assertAlmostEqual(n_params / 1e6, 5.54, delta=0.05)
            else:
                self.assertAlmostEqual(n_params / 1e6, 9.76, delta=0.05)


if __name__ == "__main__":
    unittest.main()
