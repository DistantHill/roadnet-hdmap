"""Synthetic intersection generator and open-source dataset loader stubs."""

from crowdsourced_map.datasets.opensource_loaders import (
    load_nuscenes_mini_submaps,
    load_sind_csv_trajectories,
)
from crowdsourced_map.datasets.synthetic_intersection import (
    SyntheticIntersectionScene,
    generate_bulb_uturn_xy,
    generate_synthetic_intersection,
    inject_gps_drift,
)

__all__ = [
    "SyntheticIntersectionScene",
    "generate_bulb_uturn_xy",
    "generate_synthetic_intersection",
    "inject_gps_drift",
    "load_nuscenes_mini_submaps",
    "load_sind_csv_trajectories",
]
