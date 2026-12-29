"""Paper 2 Sec III-A: On-vehicle TrafficFlowLayer collection & submap packaging.

Reuses the 0.1m local semantic map (25m x 25m window every ~5s, NO RTK-GPS,
meter-level GPS only) and rigidly binds filtered ego + surrounding vehicle
trajectories into the same local frame for cloud alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np

from crowdsourced_map.data_types import (
    LocalSubmapPacket,
    SemanticPointCloud,
    Trajectory,
)


@dataclass(frozen=True)
class TrafficFlowFilterConfig:
    """Filtering rules to discard short or unstable 3D object tracking fragments."""

    min_track_length_m: float = 6.0
    min_track_points: int = 5
    max_step_jump_m: float = 8.0
    local_window_size_m: float = 25.0


class TrafficFlowCollector:
    """Filters vehicle tracks and bundles them with a 25m x 25m local semantic map."""

    def __init__(self, config: TrafficFlowFilterConfig = TrafficFlowFilterConfig()) -> None:
        self.config = config

    def filter_tracks(self, tracks: Iterable[Trajectory]) -> List[Trajectory]:
        """Keep only stable trajectories meeting length, count, and continuity checks."""
        kept: List[Trajectory] = []
        for traj in tracks:
            if len(traj.points) < self.config.min_track_points:
                continue
            if traj.length_m < self.config.min_track_length_m:
                continue
            if len(traj.points) >= 2:
                step_dists = np.linalg.norm(np.diff(traj.points[:, :2], axis=0), axis=1)
                if float(step_dists.max()) > self.config.max_step_jump_m:
                    continue
            kept.append(traj)
        return kept

    def package_submap(
        self,
        packet_id: str,
        local_semantic_map: SemanticPointCloud,
        raw_tracks: Iterable[Trajectory],
        gps_pose_4x4: np.ndarray,
        center_xy: Tuple[float, float] = (0.0, 0.0),
        timestamp_s: float = 0.0,
        gt_pose_4x4: Optional[np.ndarray] = None,
    ) -> LocalSubmapPacket:
        """Crop the semantic map to 25m x 25m and bind filtered traffic flows in the same frame."""
        cropped_map = local_semantic_map.crop_xy(center_xy, self.config.local_window_size_m)
        filtered_flows = self.filter_tracks(raw_tracks)
        return LocalSubmapPacket(
            packet_id=packet_id,
            semantic_map=cropped_map,
            traffic_flows=filtered_flows,
            gps_pose_4x4=np.asarray(gps_pose_4x4, dtype=np.float64),
            timestamp_s=timestamp_s,
            window_size_m=self.config.local_window_size_m,
            gt_pose_4x4=None if gt_pose_4x4 is None else np.asarray(gt_pose_4x4, dtype=np.float64),
        )
