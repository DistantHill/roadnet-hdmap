"""Open-source dataset adapter stubs for future real-data validation.

Supported targets:
- ``nuScenes-mini``: camera/lidar/ego-pose/3D-track extraction for Demo 2 & Demo 3.
- ``SinD`` (Signalized Intersection Dataset): CSV vehicle trajectories for Demo 1.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

from crowdsourced_map.data_types import LocalSubmapPacket, Trajectory


def load_sind_csv_trajectories(
    csv_path: str | Path,
    track_col: str = "track_id",
    time_col: str = "timestamp_ms",
    x_col: str = "x",
    y_col: str = "y",
) -> List[Trajectory]:
    """Load vehicle trajectories from a SinD-style CSV export.

    Groups rows by ``track_col`` and sorts samples chronologically by ``time_col``.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"SinD CSV file not found: {path}")

    grouped: Dict[str, List[tuple[float, float, float]]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = str(row[track_col])
            t_val = float(row[time_col])
            x_val = float(row[x_col])
            y_val = float(row[y_col])
            grouped.setdefault(tid, []).append((t_val, x_val, y_val))

    trajectories: List[Trajectory] = []
    for tid, records in grouped.items():
        records.sort(key=lambda r: r[0])
        arr = np.asarray(records, dtype=np.float64)
        ts = arr[:, 0] / 1000.0 if "ms" in time_col else arr[:, 0]
        pts = np.column_stack([arr[:, 1], arr[:, 2], np.zeros(len(arr), dtype=np.float64)])
        trajectories.append(
            Trajectory(track_id=tid, points=pts, timestamps=ts, source="surrounding_3d_track")
        )
    return trajectories


def load_nuscenes_mini_submaps(
    dataroot: str | Path,
    version: str = "v1.0-mini",
    window_size_m: float = 25.0,
) -> List[LocalSubmapPacket]:
    """Adapter stub for converting ``nuScenes-mini`` scenes into ``LocalSubmapPacket`` items.

    Requires ``nuscenes-devkit`` installed manually in your dedicated environment.
    """
    del window_size_m
    try:
        from nuscenes.nuscenes import NuScenes  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "nuscenes-devkit is not installed. Install it in your dedicated venv to "
            f"load {version} from {dataroot}."
        ) from exc
    raise NotImplementedError(
        "nuScenes-mini packet extraction hook is reserved for real-data extension; "
        "use generate_synthetic_intersection() for immediate CPU demos."
    )
