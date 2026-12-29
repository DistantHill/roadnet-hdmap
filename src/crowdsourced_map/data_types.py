"""Core data models shared across Paper 1 (RoadMap) and Paper 2 (Traffic Flow)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np


class SemanticLabel(IntEnum):
    """Semantic classes used in RoadMap 0.1m voxel voting and Paper 2 BEV."""

    GROUND = 0
    LANE_LINE = 1
    STOP_LINE = 2
    ROAD_MARKER = 3
    CROSSWALK = 4


SEMANTIC_LABELS: Dict[int, str] = {
    int(SemanticLabel.GROUND): "ground",
    int(SemanticLabel.LANE_LINE): "lane_line",
    int(SemanticLabel.STOP_LINE): "stop_line",
    int(SemanticLabel.ROAD_MARKER): "road_marker",
    int(SemanticLabel.CROSSWALK): "crosswalk",
}


def make_rigid_transform(
    tx: float = 0.0,
    ty: float = 0.0,
    tz: float = 0.0,
    yaw_rad: float = 0.0,
) -> np.ndarray:
    """Build a 4x4 SE(3) homogeneous transform matrix for planar yaw + translation."""
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    T[0, 3] = tx
    T[1, 3] = ty
    T[2, 3] = tz
    return T


def apply_transform(points_xyz: np.ndarray, T_4x4: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform matrix to an (N, 3) point array."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.size == 0:
        return pts.reshape(0, 3).copy()
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {pts.shape}")
    T = np.asarray(T_4x4, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform matrix, got {T.shape}")
    return pts @ T[:3, :3].T + T[:3, 3]


@dataclass
class SemanticPointCloud:
    """3D semantic point cloud representing a local (25x25m) or global (50x50m) map."""

    points: np.ndarray  # shape (N, 3), float64
    labels: np.ndarray  # shape (N,), int32 matching SemanticLabel
    frame_id: str = "world"
    metadata: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 3)
        self.labels = np.asarray(self.labels, dtype=np.int32).reshape(-1)
        if len(self.points) != len(self.labels):
            raise ValueError(
                f"Point count ({len(self.points)}) != label count ({len(self.labels)})"
            )

    def filter_by_label(self, label: SemanticLabel | int) -> np.ndarray:
        """Return (M, 3) XYZ points belonging to a specific semantic class."""
        return self.points[self.labels == int(label)]

    def crop_xy(self, center_xy: Tuple[float, float], size_m: float) -> "SemanticPointCloud":
        """Crop points inside a square [size_m x size_m] window centered at center_xy."""
        half = size_m * 0.5
        cx, cy = center_xy
        mask = (
            (self.points[:, 0] >= cx - half)
            & (self.points[:, 0] <= cx + half)
            & (self.points[:, 1] >= cy - half)
            & (self.points[:, 1] <= cy + half)
        )
        return SemanticPointCloud(
            points=self.points[mask].copy(),
            labels=self.labels[mask].copy(),
            frame_id=self.frame_id,
            metadata=dict(self.metadata),
        )

    def transformed(self, T_4x4: np.ndarray, new_frame_id: str = "world") -> "SemanticPointCloud":
        """Return a rigidly transformed copy of this semantic point cloud."""
        return SemanticPointCloud(
            points=apply_transform(self.points, T_4x4),
            labels=self.labels.copy(),
            frame_id=new_frame_id,
            metadata=dict(self.metadata),
        )


@dataclass
class Trajectory:
    """3D vehicle trajectory in the ego/submap or global frame."""

    track_id: str
    points: np.ndarray  # shape (T, 3), float64
    timestamps: np.ndarray  # shape (T,), float64 seconds (unix or relative)
    source: str = "ego"  # "ego" | "surrounding_3d_track" | "outlier"
    label_hint: str = ""  # Optional tag for synthetic evaluation (e.g. "S0->E2")
    is_outlier: bool = False
    age_days: float = 0.0  # Used for exponential time decay ablation

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 3)
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64).reshape(-1)
        if len(self.points) != len(self.timestamps):
            raise ValueError(
                f"Trajectory {self.track_id}: points ({len(self.points)}) != timestamps ({len(self.timestamps)})"
            )

    @property
    def length_m(self) -> float:
        """Cumulative 2D arc length in meters."""
        if len(self.points) < 2:
            return 0.0
        diffs = np.diff(self.points[:, :2], axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    def headings_xy(self) -> np.ndarray:
        """Unit heading vectors (T, 2) estimated via finite differences."""
        n = len(self.points)
        if n == 0:
            return np.zeros((0, 2), dtype=np.float64)
        if n == 1:
            return np.array([[1.0, 0.0]], dtype=np.float64)
        deltas = np.gradient(self.points[:, :2], axis=0)
        norms = np.linalg.norm(deltas, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        return deltas / norms

    def transformed(self, T_4x4: np.ndarray) -> "Trajectory":
        """Apply rigid transform T_4x4 so bound traffic flows move with the submap."""
        return Trajectory(
            track_id=self.track_id,
            points=apply_transform(self.points, T_4x4),
            timestamps=self.timestamps.copy(),
            source=self.source,
            label_hint=self.label_hint,
            is_outlier=self.is_outlier,
            age_days=self.age_days,
        )


@dataclass
class LocalSubmapPacket:
    """Paper 2 Sec III-A upload unit: 25m x 25m local semantic map + bound traffic flows.

    No RTK-GPS is assumed; ``gps_pose_4x4`` carries meter-level GPS drift.
    """

    packet_id: str
    semantic_map: SemanticPointCloud
    traffic_flows: List[Trajectory]
    gps_pose_4x4: np.ndarray  # Coarse meter-level GPS pose (4, 4)
    timestamp_s: float = 0.0
    window_size_m: float = 25.0
    gt_pose_4x4: Optional[np.ndarray] = None  # Optional ground truth for simulation eval

    def __post_init__(self) -> None:
        self.gps_pose_4x4 = np.asarray(self.gps_pose_4x4, dtype=np.float64)
        if self.gps_pose_4x4.shape != (4, 4):
            raise ValueError(f"Expected 4x4 gps_pose_4x4, got {self.gps_pose_4x4.shape}")
        if self.gt_pose_4x4 is not None:
            self.gt_pose_4x4 = np.asarray(self.gt_pose_4x4, dtype=np.float64)
            if self.gt_pose_4x4.shape != (4, 4):
                raise ValueError(f"Expected 4x4 gt_pose_4x4, got {self.gt_pose_4x4.shape}")


@dataclass
class IntersectionPolygon:
    """Paper 2 Sec III-C (1): ConvexHull boundary over crosswalk and stop-line clusters."""

    vertices_xy: np.ndarray  # shape (V, 2) ordered CCW
    seed_xy: Tuple[float, float]
    crosswalk_clusters: List[np.ndarray] = field(default_factory=list)
    stop_line_clusters: List[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.vertices_xy = np.asarray(self.vertices_xy, dtype=np.float64).reshape(-1, 2)


@dataclass
class TopologyGraph:
    """Paper 2 Sec III-C (3)-(4): Directed intersection connectivity and Medoid reference paths."""

    start_nodes_xy: np.ndarray  # shape (M, 2)
    end_nodes_xy: np.ndarray  # shape (N, 2)
    adjacency_matrix: np.ndarray  # shape (M, N), binary {0, 1}
    support_counts: np.ndarray  # shape (M, N), raw flow counts
    effective_weights: np.ndarray  # shape (M, N), time-decayed support weights
    medoid_trajectories: Dict[Tuple[int, int], Trajectory] = field(default_factory=dict)
    cluster_trajectories: Dict[Tuple[int, int], List[Trajectory]] = field(default_factory=dict)
    start_headings_xy: Optional[np.ndarray] = None  # shape (M, 2)
    end_headings_xy: Optional[np.ndarray] = None  # shape (N, 2)

    @property
    def edges(self) -> List[Tuple[int, int]]:
        """Return list of active directed edges (start_idx, end_idx)."""
        rows, cols = np.where(self.adjacency_matrix > 0)
        return [(int(r), int(c)) for r, c in zip(rows, cols)]
