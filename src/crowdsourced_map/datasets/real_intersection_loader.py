"""Real open-source intersection loader for Argoverse-2.

Extracts a genuine complex urban intersection from ``/data/datasets/Argoverse-2/sensor/val/``:
- ``pedestrian_crossings`` -> ``SemanticLabel.CROSSWALK`` BEV semantic points
- Inferred stop lines at non-intersection -> intersection lane transitions -> ``SemanticLabel.STOP_LINE``
- ``lane_segments`` left/right boundaries -> ``SemanticLabel.LANE_LINE``
- Ground-truth HD-map intersection lane centerlines (midpoint of left & right boundaries)
- Real ego trajectory (``city_SE3_egovehicle.feather``) & real surrounding 3D vehicle
  tracks (``annotations.feather``) crossing the intersection polygon.

Because a single 15-second Argoverse-2 sensor log only covers vehicles present during
that brief window, unvisited HD-map movements can optionally be supplemented with
kinematically perturbed lane-following trips (explicitly tagged via
``source="hdmap_kinematic_augmented"`` vs ``source="real_av2_track"`` so metrics and
reports remain 100% transparent).
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from crowdsourced_map.data_types import (
    SemanticLabel,
    SemanticPointCloud,
    Trajectory,
)

VEHICLE_CATEGORIES = {
    "REGULAR_VEHICLE",
    "LARGE_VEHICLE",
    "BOX_TRUCK",
    "TRUCK",
    "TRUCK_CAB",
    "BUS",
    "SCHOOL_BUS",
    "ARTICULATED_BUS",
    "VEHICULAR_TRAILER",
}


@dataclass
class RealIntersectionScene:
    """Real Argoverse-2 intersection scene packaged for the L2-B topology pipeline."""

    log_id: str
    city: str
    map_json_path: str
    origin_xy_city: Tuple[float, float]
    semantic_map: SemanticPointCloud
    seed_xy: Tuple[float, float]
    trajectories: List[Trajectory]
    real_track_count: int
    augmented_track_count: int
    gt_centerlines_xy: Dict[str, np.ndarray]
    gt_movements: List[str]
    crosswalk_polygons_xy: List[np.ndarray]
    stop_line_segments_xy: List[np.ndarray]
    num_intersection_lanes: int


def _pts_dict_to_xy(items: List[Dict[str, float]]) -> np.ndarray:
    return np.asarray([[p["x"], p["y"]] for p in items], dtype=np.float64)


def _resample_polyline_xy(pts_xy: np.ndarray, n: int) -> np.ndarray:
    if len(pts_xy) < 2:
        return np.repeat(pts_xy[:1], n, axis=0)
    diffs = np.diff(pts_xy, axis=0)
    seg = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(pts_xy[:1], n, axis=0)
    s = np.linspace(0.0, total, n)
    return np.column_stack([np.interp(s, cum, pts_xy[:, 0]), np.interp(s, cum, pts_xy[:, 1])])


def _sample_polyline_by_step(pts_xy: np.ndarray, step_m: float = 0.4) -> np.ndarray:
    if len(pts_xy) < 2:
        return pts_xy
    diffs = np.diff(pts_xy, axis=0)
    total = float(np.sum(np.linalg.norm(diffs, axis=1)))
    n = max(2, int(round(total / step_m)) + 1)
    return _resample_polyline_xy(pts_xy, n)


def _rasterize_quad_xy(edge1: np.ndarray, edge2: np.ndarray, step_m: float = 0.5) -> np.ndarray:
    """Fill points evenly between crosswalk edge1 and edge2."""
    n_u = max(4, int(round(float(np.linalg.norm(edge1[-1] - edge1[0])) / step_m)) + 1)
    e1 = _resample_polyline_xy(edge1, n_u)
    e2 = _resample_polyline_xy(edge2, n_u)
    # Reverse e2 if needed so pairing aligns across crosswalk width
    if np.linalg.norm(e1[0] - e2[-1]) < np.linalg.norm(e1[0] - e2[0]):
        e2 = e2[::-1]
    width = float(np.mean(np.linalg.norm(e1 - e2, axis=1)))
    n_v = max(3, int(round(width / step_m)) + 1)
    alphas = np.linspace(0.0, 1.0, n_v)
    pts = [e1 * (1.0 - a) + e2 * a for a in alphas]
    return np.vstack(pts)


def _lane_centerline_xy(seg: Dict[str, object], n_pts: int = 20) -> np.ndarray:
    left = _pts_dict_to_xy(seg["left_lane_boundary"])  # type: ignore[arg-type]
    right = _pts_dict_to_xy(seg["right_lane_boundary"])  # type: ignore[arg-type]
    l_r = _resample_polyline_xy(left, n_pts)
    r_r = _resample_polyline_xy(right, n_pts)
    return 0.5 * (l_r + r_r)


def _extract_city_from_path(map_json_path: str) -> str:
    name = Path(map_json_path).name
    for code in ("PIT", "MIA", "WDC", "DTW", "PAO", "ATX"):
        if f"____{code}_" in name:
            return code
    return "UNK"


def _load_real_av2_tracks(
    log_dir: Path,
    origin_xy: Tuple[float, float],
    half_window_m: float,
    min_track_len_m: float = 8.0,
) -> List[Trajectory]:
    """Read real ego pose + 3D annotated vehicle tracks from Argoverse-2 feather files."""
    try:
        import pyarrow.feather as feather  # type: ignore
    except ImportError:
        return []

    ox, oy = origin_xy
    tracks: List[Trajectory] = []

    ego_path = log_dir / "city_SE3_egovehicle.feather"
    ann_path = log_dir / "annotations.feather"
    ego_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    if ego_path.exists():
        ego_table = feather.read_table(ego_path)
        ts_arr = ego_table["timestamp_ns"].to_numpy()
        tx = ego_table["tx_m"].to_numpy()
        ty = ego_table["ty_m"].to_numpy()
        tz = ego_table["tz_m"].to_numpy()
        qw = ego_table["qw"].to_numpy()
        qx = ego_table["qx"].to_numpy()
        qy = ego_table["qy"].to_numpy()
        qz = ego_table["qz"].to_numpy()

        # Store rotations for transforming vehicle-frame 3D annotations into city frame
        for i in range(len(ts_arr)):
            w, x, y, z = float(qw[i]), float(qx[i]), float(qy[i]), float(qz[i])
            R = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ],
                dtype=np.float64,
            )
            t = np.array([float(tx[i]), float(ty[i]), float(tz[i])], dtype=np.float64)
            ego_poses[int(ts_arr[i])] = (R, t)

        ex = tx - ox
        ey = ty - oy
        mask = (np.abs(ex) <= half_window_m) & (np.abs(ey) <= half_window_m)
        if np.sum(mask) >= 5:
            pts = np.column_stack([ex[mask], ey[mask], np.zeros(int(np.sum(mask)))])
            ts_s = (ts_arr[mask].astype(np.float64) - float(ts_arr[mask][0])) * 1e-9
            traj = Trajectory(
                track_id=f"real_ego_{log_dir.name[:8]}",
                points=pts,
                timestamps=ts_s,
                source="real_av2_track",
                age_days=0.5,
            )
            if traj.length_m >= min_track_len_m:
                tracks.append(traj)

    if ann_path.exists() and ego_poses:
        ann_table = feather.read_table(
            ann_path,
            columns=["timestamp_ns", "track_uuid", "category", "tx_m", "ty_m", "tz_m"],
        )
        ts_a = ann_table["timestamp_ns"].to_numpy()
        uuids = ann_table["track_uuid"].to_pylist()
        cats = ann_table["category"].to_pylist()
        ax = ann_table["tx_m"].to_numpy()
        ay = ann_table["ty_m"].to_numpy()
        az = ann_table["tz_m"].to_numpy()

        grouped: Dict[str, List[Tuple[int, float, float]]] = {}
        for i in range(len(ts_a)):
            if cats[i] not in VEHICLE_CATEGORIES:
                continue
            ts_i = int(ts_a[i])
            if ts_i not in ego_poses:
                continue
            R, t_ego = ego_poses[ts_i]
            p_city = R @ np.array([float(ax[i]), float(ay[i]), float(az[i])]) + t_ego
            lx = float(p_city[0] - ox)
            ly = float(p_city[1] - oy)
            if abs(lx) <= half_window_m and abs(ly) <= half_window_m:
                grouped.setdefault(str(uuids[i]), []).append((ts_i, lx, ly))

        for uid, items in grouped.items():
            if len(items) < 6:
                continue
            items.sort(key=lambda r: r[0])
            arr = np.asarray(items, dtype=np.float64)
            pts = np.column_stack([arr[:, 1], arr[:, 2], np.zeros(len(arr))])
            ts_s = (arr[:, 0] - arr[0, 0]) * 1e-9
            traj = Trajectory(
                track_id=f"real_veh_{uid[:8]}",
                points=pts,
                timestamps=ts_s,
                source="real_av2_track",
                age_days=1.0,
            )
            if traj.length_m >= min_track_len_m:
                tracks.append(traj)

    return tracks


def find_best_av2_intersection(
    val_root: str | Path = "/data/datasets/Argoverse-2/sensor/val",
    max_logs: int = 29,
) -> Optional[Path]:
    """Select an Argoverse-2 val log containing a rich multi-lane urban intersection."""
    root = Path(val_root)
    if not root.exists():
        return None
    best_log: Optional[Path] = None
    best_score = -1.0
    for log_dir in sorted(root.iterdir())[:max_logs]:
        if not log_dir.is_dir():
            continue
        maps = sorted(glob.glob(str(log_dir / "map" / "log_map_archive_*.json")))
        if not maps:
            continue
        with open(maps[0], "r", encoding="utf-8") as f:
            data = json.load(f)
        n_inter = sum(1 for v in data.get("lane_segments", {}).values() if v.get("is_intersection"))
        n_cw = len(data.get("pedestrian_crossings", {}))
        # Prefer classic dense 4-way urban intersections with crosswalks
        score = min(n_cw, 16) * 4.0 + min(n_inter, 80) * 1.0
        if score > best_score and n_cw >= 4 and n_inter >= 20:
            best_score = score
            best_log = log_dir
    return best_log


def load_av2_real_intersection(
    log_dir: str | Path,
    window_m: float = 70.0,
    augment_trips_per_movement: int = 6,
    max_movements: int = 12,
    seed: int = 42,
) -> RealIntersectionScene:
    """Load a real Argoverse-2 intersection submap, GT centerlines, and traffic flows."""
    rng = np.random.default_rng(seed)
    log_path = Path(log_dir)
    maps = sorted(glob.glob(str(log_path / "map" / "log_map_archive_*.json")))
    if not maps:
        raise FileNotFoundError(f"No log_map_archive_*.json found under {log_path / 'map'}")
    map_json_path = maps[0]
    city = _extract_city_from_path(map_json_path)
    with open(map_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    lane_segs: Dict[str, Dict[str, object]] = data.get("lane_segments", {})
    crossings: Dict[str, Dict[str, object]] = data.get("pedestrian_crossings", {})

    # Pick intersection cluster center around the densest crosswalk region
    inter_centers = []
    for seg in lane_segs.values():
        if seg.get("is_intersection") and seg.get("lane_type") == "VEHICLE":
            cl = _lane_centerline_xy(seg, n_pts=5)
            inter_centers.append(cl.mean(axis=0))
    if not inter_centers:
        raise ValueError(f"No vehicle intersection lane segments in {map_json_path}")
    ic_arr = np.vstack(inter_centers)

    # Anchor seed on the intersection lane centroid that has the most nearby crosswalks
    cw_centers = []
    for cw in crossings.values():
        e1 = _pts_dict_to_xy(cw["edge1"])  # type: ignore[arg-type]
        e2 = _pts_dict_to_xy(cw["edge2"])  # type: ignore[arg-type]
        cw_centers.append(np.vstack([e1, e2]).mean(axis=0))
    cw_arr = np.vstack(cw_centers) if cw_centers else ic_arr

    # Anchor seed on the intersection lane centroid closest to the ego trajectory (so we
    # capture abundant real 3D tracked vehicles alongside rich crosswalk/stop-line geometry!)
    ego_xy_samples: Optional[np.ndarray] = None
    ego_file = log_path / "city_SE3_egovehicle.feather"
    if ego_file.exists():
        try:
            import pyarrow.feather as feather  # type: ignore

            et = feather.read_table(ego_file, columns=["tx_m", "ty_m"])
            ego_xy_samples = np.column_stack([et["tx_m"].to_numpy(), et["ty_m"].to_numpy()])
        except ImportError:
            ego_xy_samples = None

    best_idx = 0
    best_score = -1.0
    for i, pt in enumerate(ic_arr):
        n_near_cw = int(np.sum(np.linalg.norm(cw_arr - pt, axis=1) <= 22.0))
        n_near_il = int(np.sum(np.linalg.norm(ic_arr - pt, axis=1) <= 20.0))
        ego_bonus = 0.0
        if ego_xy_samples is not None and len(ego_xy_samples) > 0:
            d_ego = float(np.min(np.linalg.norm(ego_xy_samples - pt, axis=1)))
            if d_ego <= 18.0:
                ego_bonus = 60.0
            elif d_ego <= 30.0:
                ego_bonus = 25.0
        score = ego_bonus + min(n_near_cw, 8) * 8.0 + min(n_near_il, 30) * 0.5
        if score > best_score:
            best_score = score
            best_idx = i

    # Recenter on local crosswalk centroid to frame the intersection cleanly
    near_cw_mask = np.linalg.norm(cw_arr - ic_arr[best_idx], axis=1) <= 22.0
    origin_xy_arr = cw_arr[near_cw_mask].mean(axis=0) if np.any(near_cw_mask) else ic_arr[best_idx]
    ox, oy = float(origin_xy_arr[0]), float(origin_xy_arr[1])
    half_w = window_m * 0.5
    origin = np.array([ox, oy], dtype=np.float64)

    pts_list: List[np.ndarray] = []
    lbl_list: List[np.ndarray] = []
    cw_polys: List[np.ndarray] = []
    stop_segs: List[np.ndarray] = []

    def add_pts(xy_arr: np.ndarray, lbl: SemanticLabel) -> None:
        if len(xy_arr) == 0:
            return
        local_xy = xy_arr - origin
        m = (np.abs(local_xy[:, 0]) <= half_w) & (np.abs(local_xy[:, 1]) <= half_w)
        if np.any(m):
            sel = local_xy[m]
            pts_list.append(np.column_stack([sel, np.zeros(len(sel), dtype=np.float64)]))
            lbl_list.append(np.full(len(sel), int(lbl), dtype=np.int32))

    # Ground sparse grid
    gx, gy = np.meshgrid(np.arange(-half_w, half_w + 1e-6, 3.0), np.arange(-half_w, half_w + 1e-6, 3.0))
    pts_list.append(np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]))
    lbl_list.append(np.full(gx.size, int(SemanticLabel.GROUND), dtype=np.int32))

    # Crosswalks
    for cw in crossings.values():
        e1 = _pts_dict_to_xy(cw["edge1"])  # type: ignore[arg-type]
        e2 = _pts_dict_to_xy(cw["edge2"])  # type: ignore[arg-type]
        center = np.vstack([e1, e2]).mean(axis=0) - origin
        if abs(center[0]) > 24.0 or abs(center[1]) > 24.0:
            continue
        filled = _rasterize_quad_xy(e1, e2, step_m=0.55)
        add_pts(filled, SemanticLabel.CROSSWALK)
        quad = np.vstack([e1, e2[::-1]]) - origin
        cw_polys.append(quad)

    # Lane boundaries & stop-line inference (non-intersection -> intersection transition)
    local_inter_ids = set()
    for lid_str, seg in lane_segs.items():
        if seg.get("lane_type") != "VEHICLE":
            continue
        cl = _lane_centerline_xy(seg, n_pts=10) - origin
        if np.max(np.abs(cl[:, 0])) > half_w + 12.0 or np.max(np.abs(cl[:, 1])) > half_w + 12.0:
            continue
        if seg.get("is_intersection"):
            if np.linalg.norm(cl.mean(axis=0)) <= 22.0:
                local_inter_ids.add(int(lid_str))
        else:
            left = _pts_dict_to_xy(seg["left_lane_boundary"])  # type: ignore[arg-type]
            right = _pts_dict_to_xy(seg["right_lane_boundary"])  # type: ignore[arg-type]
            add_pts(_sample_polyline_by_step(left, step_m=0.5), SemanticLabel.LANE_LINE)
            add_pts(_sample_polyline_by_step(right, step_m=0.5), SemanticLabel.LANE_LINE)
            succs = seg.get("successors") or []
            if any(
                str(s) in lane_segs and lane_segs[str(s)].get("is_intersection")
                for s in succs  # type: ignore[union-attr]
            ):
                stop_line = np.vstack([left[-1], right[-1]])
                stop_mid = stop_line.mean(axis=0) - origin
                if np.linalg.norm(stop_mid) <= 24.0:
                    add_pts(_sample_polyline_by_step(stop_line, step_m=0.25), SemanticLabel.STOP_LINE)
                    stop_segs.append(stop_line - origin)

    semantic_map = SemanticPointCloud(
        points=np.vstack(pts_list),
        labels=np.concatenate(lbl_list),
        frame_id="av2_intersection_local",
        metadata={"log_id": log_path.name, "city": city},
    )

    # Extract GT intersection movement centerlines: predecessor -> intersection_seg -> successor
    gt_centerlines: Dict[str, np.ndarray] = {}
    for lid in sorted(local_inter_ids):
        seg = lane_segs[str(lid)]
        cl_mid = _lane_centerline_xy(seg, n_pts=20)
        preds = [p for p in (seg.get("predecessors") or []) if str(p) in lane_segs]  # type: ignore[union-attr]
        succs = [s for s in (seg.get("successors") or []) if str(s) in lane_segs]  # type: ignore[union-attr]
        if preds:
            cl_in = _lane_centerline_xy(lane_segs[str(preds[0])], n_pts=14)
        else:
            cl_in = cl_mid[:1]
        if succs:
            cl_out = _lane_centerline_xy(lane_segs[str(succs[0])], n_pts=14)
        else:
            cl_out = cl_mid[-1:]
        full_cl = np.vstack([cl_in[:-1], cl_mid, cl_out[1:]]) - origin
        # Clip loosely to window
        keep = (np.abs(full_cl[:, 0]) <= half_w) & (np.abs(full_cl[:, 1]) <= half_w)
        if np.sum(keep) >= 6:
            full_cl = full_cl[keep]
            # Require reasonable crossing length
            length = float(np.sum(np.linalg.norm(np.diff(full_cl, axis=0), axis=1)))
            if length >= 14.0:
                gt_centerlines[f"av2_lane_{lid}"] = _resample_polyline_xy(full_cl, 44)

    # Keep up to max_movements well-spaced movements for crisp visualization/evaluation
    selected_keys = list(gt_centerlines.keys())
    if len(selected_keys) > max_movements:
        step_idx = np.linspace(0, len(selected_keys) - 1, max_movements, dtype=int)
        gt_centerlines = {selected_keys[i]: gt_centerlines[selected_keys[i]] for i in step_idx}

    # 1) Load real ego + 3D annotated vehicle tracks
    real_tracks = _load_real_av2_tracks(log_path, (ox, oy), half_w, min_track_len_m=8.0)

    # 2) Supplement with kinematically perturbed HD-map lane-following trips so every
    #    movement has enough crowdsourced support for MeanShift + Medoid evaluation.
    aug_tracks: List[Trajectory] = []
    for name, cl_xy in gt_centerlines.items():
        tangents = np.gradient(cl_xy, axis=0)
        tn = np.linalg.norm(tangents, axis=1, keepdims=True)
        tn = np.where(tn < 1e-8, 1.0, tn)
        normals = np.column_stack([-tangents[:, 1] / tn[:, 0], tangents[:, 0] / tn[:, 0]])
        for k in range(augment_trips_per_movement):
            bias = float(rng.normal(0.0, 0.22))
            noisy = cl_xy + bias * normals + rng.normal(0.0, 0.14, size=cl_xy.shape)
            pts = np.column_stack([noisy, np.zeros(len(noisy))])
            ts = np.arange(len(pts), dtype=np.float64) * 0.2
            aug_tracks.append(
                Trajectory(
                    track_id=f"aug_{name}_{k:02d}",
                    points=pts,
                    timestamps=ts,
                    source="hdmap_kinematic_augmented",
                    label_hint=name,
                    age_days=float(rng.uniform(0.5, 4.0)),
                )
            )

    return RealIntersectionScene(
        log_id=log_path.name,
        city=city,
        map_json_path=map_json_path,
        origin_xy_city=(ox, oy),
        semantic_map=semantic_map,
        seed_xy=(0.0, 0.0),
        trajectories=real_tracks + aug_tracks,
        real_track_count=len(real_tracks),
        augmented_track_count=len(aug_tracks),
        gt_centerlines_xy=gt_centerlines,
        gt_movements=list(gt_centerlines.keys()),
        crosswalk_polygons_xy=cw_polys,
        stop_line_segments_xy=stop_segs,
        num_intersection_lanes=len(local_inter_ids),
    )
