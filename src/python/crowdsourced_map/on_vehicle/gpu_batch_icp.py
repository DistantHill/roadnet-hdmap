"""PyTorch CUDA GPU-batched Semantic ICP for fleet-scale L2-A BEV localization.

Executes B parallel per-frame planar SE(2) Semantic ICP alignments on GPU
(designed for RTX 5090 / CUDA, with safe CPU fallback when CUDA is absent):
- Batched exact class-masked squared-distance correspondence search on GPU
- Huber IRLS weighting with per-class weights (stop_line/crosswalk/road_marker
  upweighted to strengthen longitudinal observability)
- Batched 3x3 damped Gauss-Newton normal-equation solve via torch.linalg.solve
  with zero CPU synchronization inside the iteration loop.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from crowdsourced_map.data_types import SemanticLabel, SemanticPointCloud


@dataclass(frozen=True)
class GpuBatchIcpConfig:
    """Hyperparameters for GPU-batched planar SE(2) Semantic ICP."""

    max_iterations: int = 10
    max_correspondence_m: float = 1.8
    huber_delta_m: float = 0.25
    damping_xy: float = 0.1
    damping_yaw: float = 1.5
    max_step_xy_m: float = 0.8
    max_step_yaw_rad: float = float(np.deg2rad(6.0))
    class_weights: Tuple[Tuple[int, float], ...] = (
        (int(SemanticLabel.LANE_LINE), 1.0),
        (int(SemanticLabel.STOP_LINE), 3.0),
        (int(SemanticLabel.ROAD_MARKER), 2.5),
        (int(SemanticLabel.CROSSWALK), 2.2),
    )


@dataclass
class GpuBatchIcpOutput:
    """Aligned SE(2) poses and runtime telemetry for a batch of frames."""

    poses_xyyaw: np.ndarray  # (B, 3) float64
    mean_residuals_m: np.ndarray  # (B,) float64
    inlier_counts: np.ndarray  # (B,) int32
    elapsed_ms: float
    frames_per_sec: float
    peak_vram_mib: float
    device: str


def _wrap_angle_torch(angle):
    import torch

    return torch.remainder(angle + np.pi, 2.0 * np.pi) - np.pi


class GpuBatchSemanticIcp:
    """Vectorized PyTorch CUDA batched Semantic ICP matcher."""

    def __init__(
        self,
        config: GpuBatchIcpConfig = GpuBatchIcpConfig(),
        device: Optional[str] = None,
    ) -> None:
        import torch

        self.config = config
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        lut = np.zeros(8, dtype=np.float32)
        for cls_id, w in config.class_weights:
            if 0 <= cls_id < len(lut):
                lut[cls_id] = float(w)
        self._class_weight_lut = torch.tensor(lut, dtype=torch.float32, device=self.device)

    @staticmethod
    def pack_batch_tensors(
        obs_list: Sequence[SemanticPointCloud],
        map_crop_list: Sequence[SemanticPointCloud],
        init_poses_xyyaw: np.ndarray,
        max_obs_pts: int = 256,
        max_map_pts: int = 1024,
        seed: int = 0,
    ) -> Dict[str, np.ndarray]:
        """Pack variable-length semantic point clouds into fixed padded numpy arrays."""
        rng = np.random.default_rng(seed)
        bsz = len(obs_list)
        obs_xy = np.zeros((bsz, max_obs_pts, 2), dtype=np.float32)
        obs_lbl = np.zeros((bsz, max_obs_pts), dtype=np.int64)
        obs_mask = np.zeros((bsz, max_obs_pts), dtype=bool)

        map_xy = np.zeros((bsz, max_map_pts, 2), dtype=np.float32)
        map_lbl = np.zeros((bsz, max_map_pts), dtype=np.int64)
        map_mask = np.zeros((bsz, max_map_pts), dtype=bool)

        for b in range(bsz):
            o_fg = obs_list[b].labels != int(SemanticLabel.GROUND)
            op = obs_list[b].points[o_fg, :2]
            ol = obs_list[b].labels[o_fg]
            if len(op) > max_obs_pts:
                idx = rng.choice(len(op), size=max_obs_pts, replace=False)
                op, ol = op[idx], ol[idx]
            no = len(op)
            if no > 0:
                obs_xy[b, :no] = op.astype(np.float32)
                obs_lbl[b, :no] = ol.astype(np.int64)
                obs_mask[b, :no] = True

            m_fg = map_crop_list[b].labels != int(SemanticLabel.GROUND)
            mp = map_crop_list[b].points[m_fg, :2]
            ml = map_crop_list[b].labels[m_fg]
            if len(mp) > max_map_pts:
                idx = rng.choice(len(mp), size=max_map_pts, replace=False)
                mp, ml = mp[idx], ml[idx]
            nm = len(mp)
            if nm > 0:
                map_xy[b, :nm] = mp.astype(np.float32)
                map_lbl[b, :nm] = ml.astype(np.int64)
                map_mask[b, :nm] = True

        return {
            "obs_xy": obs_xy,
            "obs_lbl": obs_lbl,
            "obs_mask": obs_mask,
            "map_xy": map_xy,
            "map_lbl": map_lbl,
            "map_mask": map_mask,
            "init_poses": np.asarray(init_poses_xyyaw, dtype=np.float32).reshape(bsz, 3),
        }

    def align_tensors(
        self,
        obs_xy,
        obs_lbl,
        obs_mask,
        map_xy,
        map_lbl,
        map_mask,
        init_poses,
    ):
        """Run batched iterative Huber-weighted Gauss-Newton SE(2) ICP on GPU tensors."""
        import torch

        bsz = obs_xy.shape[0]
        poses = init_poses.clone()  # (B, 3)
        cfg = self.config
        max_d2 = float(cfg.max_correspondence_m**2)
        huber = float(cfg.huber_delta_m)
        inf_val = torch.tensor(1e9, dtype=torch.float32, device=self.device)

        # Precompute static class-compatibility mask: (B, M, N) bool
        # True only when both points are valid AND share the exact semantic label.
        same_cls = obs_lbl.unsqueeze(2) == map_lbl.unsqueeze(1)
        valid_pair = obs_mask.unsqueeze(2) & map_mask.unsqueeze(1) & same_cls

        # Precompute map squared norms: (B, 1, N)
        map_norm2 = (map_xy * map_xy).sum(dim=-1).unsqueeze(1)
        # Per-observation class weights: (B, M)
        cls_w = self._class_weight_lut[obs_lbl.clamp(0, len(self._class_weight_lut) - 1)]
        cls_w = torch.where(obs_mask, cls_w, torch.zeros_like(cls_w))

        damp = torch.tensor(
            [cfg.damping_xy, cfg.damping_xy, cfg.damping_yaw],
            dtype=torch.float32,
            device=self.device,
        )
        damp_mat = torch.diag(damp).unsqueeze(0).expand(bsz, 3, 3)

        last_inliers = torch.zeros(bsz, dtype=torch.int32, device=self.device)
        last_mean_res = torch.full((bsz,), 9.9, dtype=torch.float32, device=self.device)

        for _ in range(cfg.max_iterations):
            c = torch.cos(poses[:, 2]).unsqueeze(1)
            s = torch.sin(poses[:, 2]).unsqueeze(1)

            ox = obs_xy[:, :, 0]
            oy = obs_xy[:, :, 1]
            rx = c * ox - s * oy
            ry = s * ox + c * oy
            wx = rx + poses[:, 0:1]
            wy = ry + poses[:, 1:2]
            w_xy = torch.stack([wx, wy], dim=-1)  # (B, M, 2)

            # Fast batched squared Euclidean distance via BLAS/TensorCore GEMM
            w_norm2 = (w_xy * w_xy).sum(dim=-1).unsqueeze(2)  # (B, M, 1)
            dist2 = (w_norm2 + map_norm2 - 2.0 * torch.bmm(w_xy, map_xy.transpose(1, 2))).clamp_min(0.0)
            dist2_masked = torch.where(valid_pair, dist2, inf_val)

            min_d2, nn_idx = dist2_masked.min(dim=2)  # (B, M)
            inlier = obs_mask & (min_d2 <= max_d2)
            d = torch.sqrt(min_d2.clamp_min(1e-12))

            # Gather nearest map points: (B, M, 2)
            gather_idx = nn_idx.unsqueeze(2).expand(-1, -1, 2)
            nn_xy = torch.gather(map_xy, dim=1, index=gather_idx)
            ex = wx - nn_xy[:, :, 0]
            ey = wy - nn_xy[:, :, 1]

            huber_w = torch.where(d <= huber, torch.ones_like(d), huber / d.clamp_min(1e-6))
            w = torch.where(inlier, cls_w * huber_w, torch.zeros_like(d))

            # Build batched symmetric 3x3 Gauss-Newton normal system
            h00 = w.sum(dim=1)
            h02 = -(w * ry).sum(dim=1)
            h12 = (w * rx).sum(dim=1)
            h22 = (w * (rx * rx + ry * ry)).sum(dim=1)

            b0 = (w * ex).sum(dim=1)
            b1 = (w * ey).sum(dim=1)
            b2 = (w * (-ry * ex + rx * ey)).sum(dim=1)

            H = torch.zeros((bsz, 3, 3), dtype=torch.float32, device=self.device)
            H[:, 0, 0] = h00
            H[:, 1, 1] = h00
            H[:, 0, 2] = h02
            H[:, 2, 0] = h02
            H[:, 1, 2] = h12
            H[:, 2, 1] = h12
            H[:, 2, 2] = h22
            H = H + damp_mat

            rhs = -torch.stack([b0, b1, b2], dim=-1).unsqueeze(2)  # (B, 3, 1)
            step = torch.linalg.solve(H, rhs).squeeze(2)  # (B, 3)

            # Clamp steps for stability on weakly observable corridors
            step_xy = torch.linalg.norm(step[:, :2], dim=1, keepdim=True).clamp_min(1e-8)
            scale = torch.clamp(cfg.max_step_xy_m / step_xy, max=1.0)
            step_x = step[:, 0] * scale.squeeze(1)
            step_y = step[:, 1] * scale.squeeze(1)
            step_yaw = step[:, 2].clamp(-cfg.max_step_yaw_rad, cfg.max_step_yaw_rad)

            n_inl = inlier.sum(dim=1)
            active = n_inl >= 8
            poses[:, 0] = torch.where(active, poses[:, 0] + step_x, poses[:, 0])
            poses[:, 1] = torch.where(active, poses[:, 1] + step_y, poses[:, 1])
            poses[:, 2] = torch.where(active, _wrap_angle_torch(poses[:, 2] + step_yaw), poses[:, 2])

            last_inliers = n_inl.to(torch.int32)
            d_inl = torch.where(inlier, d, torch.zeros_like(d))
            last_mean_res = torch.where(
                active,
                d_inl.sum(dim=1) / n_inl.clamp_min(1).to(torch.float32),
                last_mean_res,
            )

        return poses, last_mean_res, last_inliers

    def benchmark_batch(
        self,
        packed: Dict[str, np.ndarray],
        warmup_iters: int = 3,
        timed_iters: int = 12,
    ) -> GpuBatchIcpOutput:
        """Benchmark GPU-batched ICP throughput with proper CUDA sync & peak VRAM."""
        import torch

        dev = self.device
        is_cuda = dev.type == "cuda"
        obs_xy = torch.tensor(packed["obs_xy"], device=dev)
        obs_lbl = torch.tensor(packed["obs_lbl"], device=dev)
        obs_mask = torch.tensor(packed["obs_mask"], device=dev)
        map_xy = torch.tensor(packed["map_xy"], device=dev)
        map_lbl = torch.tensor(packed["map_lbl"], device=dev)
        map_mask = torch.tensor(packed["map_mask"], device=dev)
        init_poses = torch.tensor(packed["init_poses"], device=dev)
        bsz = int(obs_xy.shape[0])

        with torch.inference_mode():
            for _ in range(warmup_iters):
                _ = self.align_tensors(obs_xy, obs_lbl, obs_mask, map_xy, map_lbl, map_mask, init_poses)
            if is_cuda:
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)

            t0 = time.perf_counter()
            for _ in range(timed_iters):
                poses, mean_res, inliers = self.align_tensors(
                    obs_xy, obs_lbl, obs_mask, map_xy, map_lbl, map_mask, init_poses
                )
            if is_cuda:
                torch.cuda.synchronize(dev)
            elapsed_s = time.perf_counter() - t0
            peak_vram = (
                float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if is_cuda else 0.0
            )

        elapsed_ms = (elapsed_s / max(timed_iters, 1)) * 1000.0
        fps = (bsz * timed_iters) / max(elapsed_s, 1e-9)
        return GpuBatchIcpOutput(
            poses_xyyaw=poses.detach().cpu().numpy().astype(np.float64),
            mean_residuals_m=mean_res.detach().cpu().numpy().astype(np.float64),
            inlier_counts=inliers.detach().cpu().numpy().astype(np.int32),
            elapsed_ms=float(elapsed_ms),
            frames_per_sec=float(fps),
            peak_vram_mib=peak_vram,
            device=str(dev),
        )
