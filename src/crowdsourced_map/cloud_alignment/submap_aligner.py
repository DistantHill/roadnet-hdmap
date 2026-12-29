"""Paper 2 Sec III-B: On-cloud semantic submap alignment.

Aligns a 25m x 25m local semantic point cloud against a 50m x 50m global
semantic reference cloud to eliminate meter-level GPS drift, then applies the
exact same rigid transform ``T_align`` to the bound ``TrafficFlowLayer``
("borrowing static road markings to align dynamic traffic flows").

Provided aligners:
- ``GpsOnlyAligner``: baseline using raw meter-level GPS pose directly.
- ``SemanticIcpAligner``: local CPU ICP baseline (Open3D or NumPy fallback).
- ``FpfhRansacIcpAligner``: classical global Open3D FPFH + RANSAC + fine ICP.
- ``SemanticGeoTransformerAligner``: CUDA PyTorch ``SemanticGeoTransformer``
  (CVPR 2022) tailored for semantic road-marking submaps on ``cuda:0``.
- ``GeoTransformerPrecomputedAligner``: loads a 4x4 ``T_align.npy`` matrix
  exported from GPU inference for offline CPU replay.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from crowdsourced_map.data_types import (
    LocalSubmapPacket,
    SemanticLabel,
    SemanticPointCloud,
    Trajectory,
    apply_transform,
)


@dataclass
class AlignmentResult:
    """Output of aligning a local 25m x 25m submap into the 50m x 50m global frame."""

    method: str
    T_align_4x4: np.ndarray  # Maps local submap frame -> global map frame
    aligned_semantic_map: SemanticPointCloud
    aligned_traffic_flows: List[Trajectory]
    fitness: float = 0.0
    inlier_rmse_m: float = 0.0
    latency_ms: float = 0.0


def apply_transform_to_packet(
    packet: LocalSubmapPacket,
    T_align_4x4: np.ndarray,
    method: str,
    fitness: float = 0.0,
    inlier_rmse_m: float = 0.0,
    latency_ms: float = 0.0,
) -> AlignmentResult:
    """Apply the same rigid transform ``T_align`` to static markings and dynamic flows."""
    T = np.asarray(T_align_4x4, dtype=np.float64)
    aligned_cloud = packet.semantic_map.transformed(T, new_frame_id="global")
    aligned_flows = [traj.transformed(T) for traj in packet.traffic_flows]
    return AlignmentResult(
        method=method,
        T_align_4x4=T,
        aligned_semantic_map=aligned_cloud,
        aligned_traffic_flows=aligned_flows,
        fitness=fitness,
        inlier_rmse_m=inlier_rmse_m,
        latency_ms=latency_ms,
    )


class BaseSubmapAligner(ABC):
    """Abstract interface for 25x25m local -> 50x50m global semantic alignment."""

    @abstractmethod
    def align(
        self,
        local_packet: LocalSubmapPacket,
        global_map: SemanticPointCloud,
    ) -> AlignmentResult:
        """Estimate ``T_align`` and return aligned static cloud + bound traffic flows."""


class GpsOnlyAligner(BaseSubmapAligner):
    """Baseline that trusts the noisy meter-level GPS pose without refinement."""

    def align(
        self,
        local_packet: LocalSubmapPacket,
        global_map: SemanticPointCloud,
    ) -> AlignmentResult:
        del global_map
        return apply_transform_to_packet(
            packet=local_packet,
            T_align_4x4=local_packet.gps_pose_4x4,
            method="gps_only",
        )


def _best_fit_rigid_2d_in_3d(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Closed-form Kabsch / SVD rigid transform from src (N,3) to dst (N,3)."""
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    H = (src - c_src).T @ (dst - c_dst)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = c_dst - R @ c_src
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _numpy_semantic_icp(
    src_cloud: SemanticPointCloud,
    dst_cloud: SemanticPointCloud,
    init_T: np.ndarray,
    max_corr_m: float = 2.0,
    max_iters: int = 25,
) -> Tuple[np.ndarray, float, float]:
    """Pure-NumPy class-aware point-to-point ICP fallback for local smoke tests."""
    T = init_T.copy()
    valid_labels = [
        int(SemanticLabel.LANE_LINE),
        int(SemanticLabel.STOP_LINE),
        int(SemanticLabel.CROSSWALK),
        int(SemanticLabel.ROAD_MARKER),
    ]
    dst_by_lbl: Dict[int, np.ndarray] = {}
    for lbl in valid_labels:
        pts = dst_cloud.filter_by_label(lbl)
        if len(pts) > 0:
            dst_by_lbl[lbl] = pts

    fitness = 0.0
    rmse = float("inf")
    for _ in range(max_iters):
        matched_src: List[np.ndarray] = []
        matched_dst: List[np.ndarray] = []
        total_src = 0
        for lbl, dst_pts in dst_by_lbl.items():
            src_pts = src_cloud.filter_by_label(lbl)
            if len(src_pts) == 0:
                continue
            total_src += len(src_pts)
            src_w = apply_transform(src_pts, T)
            diff = src_w[:, None, :] - dst_pts[None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            nn_idx = np.argmin(d2, axis=1)
            nn_dist = np.sqrt(d2[np.arange(len(src_w)), nn_idx])
            inliers = nn_dist <= max_corr_m
            if np.any(inliers):
                matched_src.append(src_w[inliers])
                matched_dst.append(dst_pts[nn_idx[inliers]])

        if not matched_src:
            break
        s_all = np.vstack(matched_src)
        d_all = np.vstack(matched_dst)
        fitness = len(s_all) / max(total_src, 1)
        rmse = float(np.sqrt(np.mean(np.sum((s_all - d_all) ** 2, axis=1))))
        dT = _best_fit_rigid_2d_in_3d(s_all, d_all)
        T = dT @ T
        if np.linalg.norm(dT[:3, 3]) < 1e-4 and abs(np.trace(dT[:3, :3]) - 3.0) < 1e-6:
            break

    return T, float(fitness), float(rmse)


class SemanticIcpAligner(BaseSubmapAligner):
    """Local CPU ICP aligner seeded by ``gps_pose_4x4`` (Open3D or NumPy fallback)."""

    def __init__(
        self,
        max_correspondence_m: float = 2.0,
        max_iterations: int = 30,
        prefer_open3d: bool = True,
    ) -> None:
        self.max_correspondence_m = float(max_correspondence_m)
        self.max_iterations = int(max_iterations)
        self.prefer_open3d = bool(prefer_open3d)

    def align(
        self,
        local_packet: LocalSubmapPacket,
        global_map: SemanticPointCloud,
    ) -> AlignmentResult:
        import time

        t0 = time.perf_counter()
        init_T = local_packet.gps_pose_4x4
        if self.prefer_open3d:
            try:
                import open3d as o3d  # type: ignore

                src_mask = local_packet.semantic_map.labels != int(SemanticLabel.GROUND)
                dst_mask = global_map.labels != int(SemanticLabel.GROUND)
                src_pcd = o3d.geometry.PointCloud()
                src_pcd.points = o3d.utility.Vector3dVector(
                    local_packet.semantic_map.points[src_mask]
                )
                dst_pcd = o3d.geometry.PointCloud()
                dst_pcd.points = o3d.utility.Vector3dVector(global_map.points[dst_mask])
                reg = o3d.pipelines.registration.registration_icp(
                    src_pcd,
                    dst_pcd,
                    self.max_correspondence_m,
                    init_T,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(
                        max_iteration=self.max_iterations
                    ),
                )
                ms = (time.perf_counter() - t0) * 1000.0
                return apply_transform_to_packet(
                    packet=local_packet,
                    T_align_4x4=np.asarray(reg.transformation, dtype=np.float64),
                    method="semantic_icp_open3d",
                    fitness=float(reg.fitness),
                    inlier_rmse_m=float(reg.inlier_rmse),
                    latency_ms=ms,
                )
            except ImportError:
                pass

        T_est, fitness, rmse = _numpy_semantic_icp(
            src_cloud=local_packet.semantic_map,
            dst_cloud=global_map,
            init_T=init_T,
            max_corr_m=self.max_correspondence_m,
            max_iters=self.max_iterations,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return apply_transform_to_packet(
            packet=local_packet,
            T_align_4x4=T_est,
            method="semantic_icp_numpy",
            fitness=fitness,
            inlier_rmse_m=rmse,
            latency_ms=ms,
        )


class FpfhRansacIcpAligner(BaseSubmapAligner):
    """Classical global Open3D FPFH + RANSAC + fine point-to-point ICP baseline."""

    def __init__(
        self,
        voxel_size_m: float = 0.8,
        ransac_iterations: int = 20000,
    ) -> None:
        self.voxel_size_m = float(voxel_size_m)
        self.ransac_iterations = int(ransac_iterations)

    def align(
        self,
        local_packet: LocalSubmapPacket,
        global_map: SemanticPointCloud,
    ) -> AlignmentResult:
        import time
        import open3d as o3d  # type: ignore

        t0 = time.perf_counter()
        vs = self.voxel_size_m

        def prep(cloud: SemanticPointCloud):
            mask = cloud.labels != int(SemanticLabel.GROUND)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(cloud.points[mask])
            down = pcd.voxel_down_sample(vs)
            down.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=vs * 2.5, max_nn=30)
            )
            fpfh = o3d.pipelines.registration.compute_fpfh_feature(
                down,
                o3d.geometry.KDTreeSearchParamHybrid(radius=vs * 5.0, max_nn=100),
            )
            return pcd, down, fpfh

        src_raw, src_down, src_fpfh = prep(local_packet.semantic_map)
        dst_raw, dst_down, dst_fpfh = prep(global_map)

        ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_down,
            dst_down,
            src_fpfh,
            dst_fpfh,
            mutual_filter=True,
            max_correspondence_distance=vs * 2.0,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=3,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.85),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(vs * 2.0),
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
                self.ransac_iterations, 0.999
            ),
        )
        # Fine ICP polish on full foreground cloud
        reg = o3d.pipelines.registration.registration_icp(
            src_raw,
            dst_raw,
            max_correspondence_distance=1.5,
            init=ransac.transformation,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return apply_transform_to_packet(
            packet=local_packet,
            T_align_4x4=np.asarray(reg.transformation, dtype=np.float64),
            method="fpfh_ransac_icp",
            fitness=float(reg.fitness),
            inlier_rmse_m=float(reg.inlier_rmse),
            latency_ms=ms,
        )


class SemanticGeoTransformerAligner(BaseSubmapAligner):
    """Wraps ``SemanticGeoTransformerRunner`` (CVPR 2022) in the ``BaseSubmapAligner`` API."""

    def __init__(self, runner, top_k_correspondences: int = 44) -> None:
        self.runner = runner
        self.top_k_correspondences = int(top_k_correspondences)
        self.last_match_output = None

    def align(
        self,
        local_packet: LocalSubmapPacket,
        global_map: SemanticPointCloud,
    ) -> AlignmentResult:
        out = self.runner.register(
            local_packet.semantic_map,
            global_map,
            coarse_gps_T=local_packet.gps_pose_4x4,
            top_k_correspondences=self.top_k_correspondences,
        )
        self.last_match_output = out
        return apply_transform_to_packet(
            packet=local_packet,
            T_align_4x4=out.T_align_4x4,
            method=f"semantic_geotransformer_{out.device}",
            fitness=out.fitness,
            inlier_rmse_m=out.inlier_rmse_m,
            latency_ms=out.latency_ms,
        )


class GeoTransformerPrecomputedAligner(BaseSubmapAligner):
    """Loads a precomputed 4x4 ``T_align`` exported by GeoTransformer (CVPR 2022)."""

    def __init__(self, transform_npy_path: Optional[str | Path] = None) -> None:
        self.transform_npy_path = Path(transform_npy_path) if transform_npy_path else None

    def load_transform(self, packet: LocalSubmapPacket) -> np.ndarray:
        """Load the 4x4 matrix from disk (raises clear error if not provided)."""
        if self.transform_npy_path is None:
            raise FileNotFoundError(
                "No GeoTransformer .npy transform provided. Run SemanticGeoTransformer "
                "on GPU, export a (4, 4) float64 T_align.npy, and pass it "
                "via transform_npy_path or --geotransformer-npy."
            )
        if not self.transform_npy_path.exists():
            raise FileNotFoundError(f"GeoTransformer transform file not found: {self.transform_npy_path}")
        T = np.load(self.transform_npy_path)
        if T.ndim == 3 and T.shape[1:] == (4, 4):
            # Support stacked pose arrays (N, 4, 4) by returning first pose
            T = T[0]
        if T.shape != (4, 4):
            raise ValueError(f"Expected (4, 4) transform in {self.transform_npy_path}, got {T.shape}")
        del packet
        return T.astype(np.float64)

    def align(
        self,
        local_packet: LocalSubmapPacket,
        global_map: SemanticPointCloud,
    ) -> AlignmentResult:
        del global_map
        T_align = self.load_transform(local_packet)
        return apply_transform_to_packet(
            packet=local_packet,
            T_align_4x4=T_align,
            method="geotransformer_npy",
            fitness=1.0,
            inlier_rmse_m=0.0,
        )
