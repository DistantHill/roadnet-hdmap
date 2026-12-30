"""Scaled-up batched FP32/BF16 SemanticGeoTransformerLarge for RTX 5090 benchmarks.

Upgrades the single-pair GTX 1650 model in ``geotransformer_cuda.py`` to a
high-capacity batched GPU architecture tailored for RTX 5090 (Blackwell sm_120):
- ``d_model=192``, ``nhead=6``, ``num_blocks=6`` interleaved Geometric Structure
  Self-Attention (pairwise Euclidean distance ``d_ij`` + triplet angle ``alpha_ijk``)
  and bidirectional Cross-Attention.
- Fine ``1.5m`` semantic superpoint grid encoding (``lane_line``, ``stop_line``,
  ``road_marker``, ``crosswalk``).
- Padded batched GPU execution with exact validity masking supporting
  ``batch = 1, 16, 32, 64`` under both ``FP32`` and ``BF16`` mixed precision.
- Batched GPU superpoint weighted Procrustes / LGR hypothesis selection plus
  fast multi-stage per-class semantic Kabsch polish.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from crowdsourced_map.cloud_alignment.geotransformer_cuda import (
    FG_LABELS,
    NUM_FG_CLASSES,
    SuperpointSet,
    _fast_semantic_score_and_polish,
    _lgr_from_correspondences,
    _matrix_from_rt_2d,
    _se2_kabsch_2d,
    _yaw_diff_deg,
    extract_semantic_superpoints,
)
from crowdsourced_map.data_types import (
    SemanticLabel,
    SemanticPointCloud,
    Trajectory,
    apply_transform,
    make_rigid_transform,
)


# ---------------------------------------------------------------------------
# Multi-city real intersection extractors (Argoverse-2 + Kashiwanoha Lanelet2)
# ---------------------------------------------------------------------------
@dataclass
class MultiCityIntersection:
    """Real urban intersection extracted from Argoverse-2 or Kashiwanoha Lanelet2."""

    intersection_id: str
    source: str  # "av2" | "kashiwanoha"
    city: str
    log_id: str
    semantic_map: SemanticPointCloud
    gt_centerlines_xy: Dict[str, np.ndarray]
    trajectories: List[Trajectory]
    real_track_count: int
    split: str = "test"  # "train" | "test"


def _resample_2d(pts_xy: np.ndarray, n: int) -> np.ndarray:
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


def _sample_poly(pts_xy: np.ndarray, step_m: float = 0.45) -> np.ndarray:
    if len(pts_xy) < 2:
        return pts_xy
    total = float(np.sum(np.linalg.norm(np.diff(pts_xy, axis=0), axis=1)))
    return _resample_2d(pts_xy, max(2, int(round(total / step_m)) + 1))


def _fill_quad(e1: np.ndarray, e2: np.ndarray, step_m: float = 0.55) -> np.ndarray:
    n_u = max(4, int(round(float(np.linalg.norm(e1[-1] - e1[0])) / step_m)) + 1)
    a = _resample_2d(e1, n_u)
    b = _resample_2d(e2, n_u)
    if np.linalg.norm(a[0] - b[-1]) < np.linalg.norm(a[0] - b[0]):
        b = b[::-1]
    width = float(np.mean(np.linalg.norm(a - b, axis=1)))
    n_v = max(3, int(round(width / step_m)) + 1)
    return np.vstack([a * (1.0 - t) + b * t for t in np.linspace(0.0, 1.0, n_v)])


def _extract_city(map_path: str) -> str:
    name = Path(map_path).name
    for code in ("PIT", "MIA", "WDC", "DTW", "PAO", "ATX"):
        if f"____{code}_" in name:
            return code
    return "UNK"


def _lane_cl(seg: Dict[str, object], n_pts: int = 16) -> np.ndarray:
    l = np.asarray([[p["x"], p["y"]] for p in seg["left_lane_boundary"]], dtype=np.float64)  # type: ignore[index]
    r = np.asarray([[p["x"], p["y"]] for p in seg["right_lane_boundary"]], dtype=np.float64)  # type: ignore[index]
    return 0.5 * (_resample_2d(l, n_pts) + _resample_2d(r, n_pts))


def _load_av2_tracks_in_window(
    log_dir: Path,
    origin_xy: Tuple[float, float],
    half_w: float,
    min_len_m: float = 8.0,
) -> Tuple[List[Trajectory], Dict[str, List[Trajectory]]]:
    """Load real ego + 3D annotated vehicle tracks grouped by size class."""
    by_class: Dict[str, List[Trajectory]] = {"car": [], "large": []}
    all_tracks: List[Trajectory] = []
    try:
        import pyarrow.feather as feather  # type: ignore
    except ImportError:
        return all_tracks, by_class

    ox, oy = origin_xy
    ego_path = log_dir / "city_SE3_egovehicle.feather"
    ann_path = log_dir / "annotations.feather"
    ego_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    if ego_path.exists():
        et = feather.read_table(ego_path)
        ts = et["timestamp_ns"].to_numpy()
        tx = et["tx_m"].to_numpy()
        ty = et["ty_m"].to_numpy()
        tz = et["tz_m"].to_numpy()
        qw = et["qw"].to_numpy()
        qx = et["qx"].to_numpy()
        qy = et["qy"].to_numpy()
        qz = et["qz"].to_numpy()
        for i in range(len(ts)):
            w, x, y, z = float(qw[i]), float(qx[i]), float(qy[i]), float(qz[i])
            R = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ],
                dtype=np.float64,
            )
            ego_poses[int(ts[i])] = (R, np.array([float(tx[i]), float(ty[i]), float(tz[i])]))

        ex, ey = tx - ox, ty - oy
        mask = (np.abs(ex) <= half_w) & (np.abs(ey) <= half_w)
        if int(np.sum(mask)) >= 5:
            pts = np.column_stack([ex[mask], ey[mask], np.zeros(int(np.sum(mask)))])
            t_s = (ts[mask].astype(np.float64) - float(ts[mask][0])) * 1e-9
            tr = Trajectory(f"ego_{log_dir.name[:8]}", pts, t_s, source="real_av2_ego", age_days=0.5)
            if tr.length_m >= min_len_m:
                all_tracks.append(tr)
                by_class["car"].append(tr)

    car_cats = {"REGULAR_VEHICLE"}
    large_cats = {"LARGE_VEHICLE", "BOX_TRUCK", "TRUCK", "TRUCK_CAB", "BUS", "SCHOOL_BUS", "ARTICULATED_BUS"}
    if ann_path.exists() and ego_poses:
        at = feather.read_table(ann_path, columns=["timestamp_ns", "track_uuid", "category", "tx_m", "ty_m", "tz_m"])
        ts_a = at["timestamp_ns"].to_numpy()
        uuids = at["track_uuid"].to_pylist()
        cats = at["category"].to_pylist()
        ax = at["tx_m"].to_numpy()
        ay = at["ty_m"].to_numpy()
        az = at["tz_m"].to_numpy()

        grouped: Dict[str, Tuple[str, List[Tuple[int, float, float]]]] = {}
        for i in range(len(ts_a)):
            cat = cats[i]
            if cat in car_cats:
                cls_tag = "car"
            elif cat in large_cats:
                cls_tag = "large"
            else:
                continue
            ti = int(ts_a[i])
            if ti not in ego_poses:
                continue
            R, t_e = ego_poses[ti]
            pc = R @ np.array([float(ax[i]), float(ay[i]), float(az[i])]) + t_e
            lx, ly = float(pc[0] - ox), float(pc[1] - oy)
            if abs(lx) <= half_w and abs(ly) <= half_w:
                entry = grouped.setdefault(str(uuids[i]), (cls_tag, []))
                entry[1].append((ti, lx, ly))

        for uid, (cls_tag, items) in grouped.items():
            if len(items) < 6:
                continue
            items.sort(key=lambda r: r[0])
            arr = np.asarray(items, dtype=np.float64)
            pts = np.column_stack([arr[:, 1], arr[:, 2], np.zeros(len(arr))])
            t_s = (arr[:, 0] - arr[0, 0]) * 1e-9
            tr = Trajectory(
                f"{cls_tag}_{uid[:8]}",
                pts,
                t_s,
                source=f"real_av2_{cls_tag}",
                age_days=1.0,
            )
            if tr.length_m >= min_len_m:
                all_tracks.append(tr)
                by_class[cls_tag].append(tr)
    return all_tracks, by_class


def extract_av2_intersections(
    val_root: str | Path,
    train_ratio: float = 18.0 / 29.0,
    window_m: float = 54.0,
    seed: int = 42,
    augment_per_movement: int = 5,
    max_movements_per_inter: int = 10,
) -> List[MultiCityIntersection]:
    """Extract one primary complex intersection per Argoverse-2 val log (strict cross-log split)."""
    root = Path(val_root)
    if not root.exists():
        return []
    log_dirs = sorted(d for d in root.iterdir() if d.is_dir() and list((d / "map").glob("log_map_archive_*.json")))
    n_train = int(round(len(log_dirs) * train_ratio))
    rng = np.random.default_rng(seed)
    intersections: List[MultiCityIntersection] = []
    half_w = window_m * 0.5

    for idx, log_dir in enumerate(log_dirs):
        split = "train" if idx < n_train else "test"
        map_files = sorted(glob.glob(str(log_dir / "map" / "log_map_archive_*.json")))
        if not map_files:
            continue
        mp = map_files[0]
        city = _extract_city(mp)
        with open(mp, "r", encoding="utf-8") as f:
            data = json.load(f)

        lane_segs = data.get("lane_segments", {})
        crossings = data.get("pedestrian_crossings", {})
        inter_centers = [
            _lane_cl(seg, 5).mean(axis=0)
            for seg in lane_segs.values()
            if seg.get("is_intersection") and seg.get("lane_type") == "VEHICLE"
        ]
        if not inter_centers:
            continue
        ic_arr = np.vstack(inter_centers)
        cw_centers = []
        for cw in crossings.values():
            e1 = np.asarray([[p["x"], p["y"]] for p in cw["edge1"]], dtype=np.float64)
            e2 = np.asarray([[p["x"], p["y"]] for p in cw["edge2"]], dtype=np.float64)
            cw_centers.append(np.vstack([e1, e2]).mean(axis=0))
        cw_arr = np.vstack(cw_centers) if cw_centers else ic_arr

        # Anchor near ego trajectory when possible so real annotations overlap the intersection
        ego_xy = None
        ef = log_dir / "city_SE3_egovehicle.feather"
        if ef.exists():
            try:
                import pyarrow.feather as feather  # type: ignore

                et = feather.read_table(ef, columns=["tx_m", "ty_m"])
                ego_xy = np.column_stack([et["tx_m"].to_numpy(), et["ty_m"].to_numpy()])
            except ImportError:
                ego_xy = None

        best_i = 0
        best_sc = -1.0
        for i, pt in enumerate(ic_arr):
            n_cw = int(np.sum(np.linalg.norm(cw_arr - pt, axis=1) <= 22.0))
            n_il = int(np.sum(np.linalg.norm(ic_arr - pt, axis=1) <= 20.0))
            ego_b = 0.0
            if ego_xy is not None and len(ego_xy) > 0:
                de = float(np.min(np.linalg.norm(ego_xy - pt, axis=1)))
                ego_b = 50.0 if de <= 18.0 else (20.0 if de <= 30.0 else 0.0)
            sc = ego_b + min(n_cw, 8) * 7.0 + min(n_il, 30) * 0.5
            if sc > best_sc:
                best_sc = sc
                best_i = i

        near_cw = np.linalg.norm(cw_arr - ic_arr[best_i], axis=1) <= 22.0
        origin = cw_arr[near_cw].mean(axis=0) if np.any(near_cw) else ic_arr[best_i]
        ox, oy = float(origin[0]), float(origin[1])

        pts_list: List[np.ndarray] = []
        lbl_list: List[np.ndarray] = []

        def add_pts(xy: np.ndarray, lbl: SemanticLabel) -> None:
            if len(xy) == 0:
                return
            loc = xy - origin
            m = (np.abs(loc[:, 0]) <= half_w) & (np.abs(loc[:, 1]) <= half_w)
            if np.any(m):
                pts_list.append(np.column_stack([loc[m], np.zeros(int(np.sum(m)))]))
                lbl_list.append(np.full(int(np.sum(m)), int(lbl), dtype=np.int32))

        for cw in crossings.values():
            e1 = np.asarray([[p["x"], p["y"]] for p in cw["edge1"]], dtype=np.float64)
            e2 = np.asarray([[p["x"], p["y"]] for p in cw["edge2"]], dtype=np.float64)
            c = np.vstack([e1, e2]).mean(axis=0) - origin
            if abs(c[0]) <= 24.0 and abs(c[1]) <= 24.0:
                add_pts(_fill_quad(e1, e2, 0.55), SemanticLabel.CROSSWALK)

        local_inter_ids: List[int] = []
        for lid_s, seg in lane_segs.items():
            if seg.get("lane_type") != "VEHICLE":
                continue
            cl = _lane_cl(seg, 8) - origin
            if np.max(np.abs(cl[:, 0])) > half_w + 10.0 or np.max(np.abs(cl[:, 1])) > half_w + 10.0:
                continue
            if seg.get("is_intersection"):
                if np.linalg.norm(cl.mean(axis=0)) <= 20.0:
                    local_inter_ids.append(int(lid_s))
            else:
                l = np.asarray([[p["x"], p["y"]] for p in seg["left_lane_boundary"]], dtype=np.float64)
                r = np.asarray([[p["x"], p["y"]] for p in seg["right_lane_boundary"]], dtype=np.float64)
                add_pts(_sample_poly(l, 0.45), SemanticLabel.LANE_LINE)
                add_pts(_sample_poly(r, 0.45), SemanticLabel.LANE_LINE)
                succs = seg.get("successors") or []
                if any(str(s) in lane_segs and lane_segs[str(s)].get("is_intersection") for s in succs):
                    stop = np.vstack([l[-1], r[-1]])
                    if np.linalg.norm(stop.mean(axis=0) - origin) <= 23.0:
                        add_pts(_sample_poly(stop, 0.25), SemanticLabel.STOP_LINE)

        if not pts_list:
            continue
        sem_map = SemanticPointCloud(
            points=np.vstack(pts_list),
            labels=np.concatenate(lbl_list),
            frame_id=f"av2_{log_dir.name[:8]}",
            metadata={"city": city, "log_id": log_dir.name, "split": split},
        )
        if len(sem_map.points) < 60:
            continue

        gt_cls: Dict[str, np.ndarray] = {}
        for lid in sorted(local_inter_ids):
            seg = lane_segs[str(lid)]
            cl_m = _lane_cl(seg, 16)
            preds = [p for p in (seg.get("predecessors") or []) if str(p) in lane_segs]
            succs = [s for s in (seg.get("successors") or []) if str(s) in lane_segs]
            cl_in = _lane_cl(lane_segs[str(preds[0])], 10) if preds else cl_m[:1]
            cl_out = _lane_cl(lane_segs[str(succs[0])], 10) if succs else cl_m[-1:]
            full = np.vstack([cl_in[:-1], cl_m, cl_out[1:]]) - origin
            keep = (np.abs(full[:, 0]) <= half_w) & (np.abs(full[:, 1]) <= half_w)
            if int(np.sum(keep)) >= 6:
                full = full[keep]
                if float(np.sum(np.linalg.norm(np.diff(full, axis=0), axis=1))) >= 12.0:
                    gt_cls[f"lane_{lid}"] = _resample_2d(full, 36)

        keys = list(gt_cls.keys())
        if len(keys) > max_movements_per_inter:
            sel = np.linspace(0, len(keys) - 1, max_movements_per_inter, dtype=int)
            gt_cls = {keys[i]: gt_cls[keys[i]] for i in sel}

        real_tracks, _ = _load_av2_tracks_in_window(log_dir, (ox, oy), half_w)
        aug_tracks: List[Trajectory] = []
        if augment_per_movement > 0:
            for name, cl_xy in gt_cls.items():
                tan = np.gradient(cl_xy, axis=0)
                tn = np.where(np.linalg.norm(tan, axis=1, keepdims=True) < 1e-8, 1.0, np.linalg.norm(tan, axis=1, keepdims=True))
                nrm = np.column_stack([-tan[:, 1] / tn[:, 0], tan[:, 0] / tn[:, 0]])
                for k in range(augment_per_movement):
                    noisy = cl_xy + float(rng.normal(0.0, 0.22)) * nrm + rng.normal(0.0, 0.14, size=cl_xy.shape)
                    aug_tracks.append(
                        Trajectory(
                            f"aug_{name}_{k}",
                            np.column_stack([noisy, np.zeros(len(noisy))]),
                            np.arange(len(noisy), dtype=np.float64) * 0.2,
                            source="hdmap_kinematic_augmented",
                            label_hint=name,
                            age_days=float(rng.uniform(0.5, 4.0)),
                        )
                    )

        intersections.append(
            MultiCityIntersection(
                intersection_id=f"av2_{city}_{log_dir.name[:8]}",
                source="av2",
                city=city,
                log_id=log_dir.name,
                semantic_map=sem_map,
                gt_centerlines_xy=gt_cls,
                trajectories=real_tracks + aug_tracks,
                real_track_count=len(real_tracks),
                split=split,
            )
        )
    return intersections


def load_kashiwanoha_intersections(
    osm_path: str | Path,
    max_intersections: int = 4,
    window_m: float = 54.0,
) -> List[MultiCityIntersection]:
    """Extract real Japanese urban intersections from Kashiwanoha ``lanelet2_map.osm``."""
    p = Path(osm_path)
    if not p.exists():
        return []
    tree = ET.parse(p)
    root = tree.getroot()

    nodes_raw: Dict[str, Tuple[float, float]] = {}
    lat_vals: List[float] = []
    for nd in root.findall("node"):
        nid = nd.attrib["id"]
        tags = {t.attrib["k"]: t.attrib["v"] for t in nd.findall("tag")}
        if "local_x" in tags and "local_y" in tags:
            nodes_raw[nid] = (float(tags["local_x"]), float(tags["local_y"]))
        elif "lat" in nd.attrib and "lon" in nd.attrib:
            la = float(nd.attrib["lat"])
            lo = float(nd.attrib["lon"])
            lat_vals.append(la)
            nodes_raw[nid] = (lo, la)

    if lat_vals:
        lat0 = float(np.mean(lat_vals))
        lon_scale = 111320.0 * float(np.cos(np.deg2rad(lat0)))
        lat_scale = 111132.0
        nodes = {nid: (lo * lon_scale, la * lat_scale) for nid, (lo, la) in nodes_raw.items()}
    else:
        nodes = nodes_raw

    ways_by_type: Dict[str, List[np.ndarray]] = {
        "stop_line": [],
        "pedestrian_marking": [],
        "line_thin": [],
    }
    for way in root.findall("way"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in way.findall("tag")}
        wt = tags.get("type", "")
        if wt not in ways_by_type:
            continue
        coords = [nodes[r.attrib["ref"]] for r in way.findall("nd") if r.attrib["ref"] in nodes]
        if len(coords) >= 2:
            ways_by_type[wt].append(np.asarray(coords, dtype=np.float64))

    # Cluster pedestrian markings + stop lines into distinct intersection seeds
    anchors: List[np.ndarray] = []
    for arr in ways_by_type["pedestrian_marking"] + ways_by_type["stop_line"]:
        anchors.append(arr.mean(axis=0))
    if not anchors:
        return []
    anc = np.vstack(anchors)
    chosen_centers: List[np.ndarray] = []
    for pt in anc:
        if any(float(np.linalg.norm(pt - c)) < 38.0 for c in chosen_centers):
            continue
        n_near = int(np.sum(np.linalg.norm(anc - pt, axis=1) <= 22.0))
        if n_near >= 5:
            chosen_centers.append(pt)
            if len(chosen_centers) >= max_intersections:
                break

    out: List[MultiCityIntersection] = []
    half_w = window_m * 0.5
    label_map = {
        "stop_line": SemanticLabel.STOP_LINE,
        "pedestrian_marking": SemanticLabel.CROSSWALK,
        "line_thin": SemanticLabel.LANE_LINE,
    }
    for idx, center in enumerate(chosen_centers):
        pts_list: List[np.ndarray] = []
        lbl_list: List[np.ndarray] = []
        for wt, segs in ways_by_type.items():
            for seg in segs:
                loc = seg - center[None, :]
                if np.max(np.abs(loc[:, 0])) <= half_w + 15.0 and np.max(np.abs(loc[:, 1])) <= half_w + 15.0:
                    samp = _sample_poly(loc, step_m=0.35 if wt != "line_thin" else 0.5)
                    m = (np.abs(samp[:, 0]) <= half_w) & (np.abs(samp[:, 1]) <= half_w)
                    if np.any(m):
                        pts_list.append(np.column_stack([samp[m], np.zeros(int(np.sum(m)))]))
                        lbl_list.append(np.full(int(np.sum(m)), int(label_map[wt]), dtype=np.int32))
        if not pts_list:
            continue
        sem_map = SemanticPointCloud(
            points=np.vstack(pts_list),
            labels=np.concatenate(lbl_list),
            frame_id=f"kashiwanoha_{idx}",
            metadata={"city": "Kashiwanoha", "source": "lanelet2_osm", "split": "test"},
        )
        if len(sem_map.points) >= 80:
            out.append(
                MultiCityIntersection(
                    intersection_id=f"kashiwanoha_I{idx:02d}",
                    source="kashiwanoha",
                    city="JPN-Kashiwanoha",
                    log_id=f"lanelet2_I{idx:02d}",
                    semantic_map=sem_map,
                    gt_centerlines_xy={},
                    trajectories=[],
                    real_track_count=0,
                    split="test",
                )
            )
    return out


# ---------------------------------------------------------------------------
# Batched FP32/BF16 SemanticGeoTransformerLarge (RTX 5090 Blackwell)
# ---------------------------------------------------------------------------
def _build_large_torch_model(d_model: int = 192, nhead: int = 6, num_blocks: int = 6):
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    class SinusoidalEmbedding(nn.Module):
        def __init__(self, out_dim: int) -> None:
            super().__init__()
            half = out_dim // 2
            freq = torch.exp(-np.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / max(half, 1))
            self.register_buffer("freq", freq)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            ang = x.unsqueeze(-1) * self.freq
            return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    class BatchedGeometricStructureEmbedding(nn.Module):
        """Batched SE(2)-invariant pairwise distance d_ij & triplet angle alpha_ijk encoding."""

        def __init__(self, dim: int, sigma_d: float = 4.0, sigma_a: float = 15.0, k_angle: int = 3) -> None:
            super().__init__()
            self.sigma_d = sigma_d
            self.sigma_a = float(np.deg2rad(sigma_a))
            self.k_angle = k_angle
            self.sin_d = SinusoidalEmbedding(dim)
            self.sin_a = SinusoidalEmbedding(dim)
            self.proj_d = nn.Linear(dim, dim)
            self.proj_a = nn.Linear(dim, dim)
            self.norm = nn.LayerNorm(dim)

        def forward(self, coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            # coords: (B, N, 2), mask: (B, N) bool True=valid
            b, n, _ = coords.shape
            diff = coords.unsqueeze(2) - coords.unsqueeze(1)  # (B, N, N, 2)
            dist = torch.norm(diff, dim=-1)  # (B, N, N)
            emb_d = self.proj_d(self.sin_d(dist / self.sigma_d))

            if n <= 1:
                return self.norm(emb_d)
            k = min(self.k_angle, max(n - 1, 1))
            eye = torch.eye(n, device=coords.device, dtype=torch.bool).unsqueeze(0)
            invalid_j = (~mask).unsqueeze(1) | eye
            dist_masked = dist.masked_fill(invalid_j, 1e5)
            _, nn_idx = torch.topk(dist_masked, k=k, dim=-1, largest=False)  # (B, N, k)

            # Gather k neighbor coords: (B, N, k, 2)
            gather_idx = nn_idx.unsqueeze(-1).expand(b, n, k, 2)
            nbr = torch.gather(coords.unsqueeze(1).expand(b, n, n, 2), dim=2, index=gather_idx)
            v_ik = F.normalize(nbr - coords.unsqueeze(2), dim=-1, eps=1e-6)  # (B, N, k, 2)
            v_ij = F.normalize(coords.unsqueeze(1) - coords.unsqueeze(2), dim=-1, eps=1e-6)  # (B, N, N, 2)
            # Pairwise angle cos: (B, N, N, k)
            cos_a = torch.clamp(torch.einsum("bijd,bikd->bijk", v_ij, v_ik), -1.0, 1.0)
            angles = torch.acos(cos_a)
            emb_a = self.proj_a(self.sin_a(angles / self.sigma_a)).max(dim=3).values
            return self.norm(emb_d + emb_a)

    class BatchedGeoSelfAttn(nn.Module):
        def __init__(self, dim: int, heads: int) -> None:
            super().__init__()
            self.heads = heads
            self.dh = dim // heads
            self.qkv = nn.Linear(dim, dim * 3)
            self.geo_k = nn.Linear(dim, dim)
            self.out = nn.Linear(dim, dim)
            self.n1 = nn.LayerNorm(dim)
            self.n2 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

        def forward(self, x: torch.Tensor, geo: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            b, n, d = x.shape
            h, dh = self.heads, self.dh
            qkv = self.qkv(self.n1(x)).reshape(b, n, 3, h, dh)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, N, h, dh)
            g = self.geo_k(geo).reshape(b, n, n, h, dh)
            attn_f = torch.einsum("bihd,bjhd->bhij", q, k)
            attn_g = torch.einsum("bihd,bijhd->bhij", q, g)
            logits = (attn_f + attn_g) / (dh**0.5)
            key_invalid = (~mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
            logits = logits.masked_fill(key_invalid, -1e4)
            attn = F.softmax(logits, dim=-1)
            msg = torch.einsum("bhij,bjhd->bihd", attn, v).reshape(b, n, d)
            x = x + self.out(msg)
            x = x + self.ffn(self.n2(x))
            return x * mask.unsqueeze(-1).to(x.dtype)

    class BatchedCrossAttn(nn.Module):
        def __init__(self, dim: int, heads: int) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.n1 = nn.LayerNorm(dim)
            self.n2 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

        def forward(
            self,
            q: torch.Tensor,
            kv: torch.Tensor,
            q_mask: torch.Tensor,
            kv_mask: torch.Tensor,
        ) -> torch.Tensor:
            qn = self.n1(q)
            out, _ = self.mha(qn, kv, kv, key_padding_mask=~kv_mask, need_weights=False)
            q = q + out
            q = q + self.ffn(self.n2(q))
            return q * q_mask.unsqueeze(-1).to(q.dtype)

    class SemanticGeoTransformerLargeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_enc = nn.Sequential(
                nn.Linear(NUM_FG_CLASSES + 4, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.geo_emb = BatchedGeometricStructureEmbedding(d_model, sigma_d=4.0, sigma_a=15.0, k_angle=3)
            self.self_blocks = nn.ModuleList([BatchedGeoSelfAttn(d_model, nhead) for _ in range(num_blocks)])
            self.cross_s2d = nn.ModuleList([BatchedCrossAttn(d_model, nhead) for _ in range(num_blocks)])
            self.cross_d2s = nn.ModuleList([BatchedCrossAttn(d_model, nhead) for _ in range(num_blocks)])
            self.out_proj = nn.Linear(d_model, d_model)
            self.log_temp = nn.Parameter(torch.tensor(np.log(0.11), dtype=torch.float32))

        def forward(
            self,
            src_coords: torch.Tensor,
            src_feat: torch.Tensor,
            src_sem: torch.Tensor,
            src_mask: torch.Tensor,
            dst_coords: torch.Tensor,
            dst_feat: torch.Tensor,
            dst_sem: torch.Tensor,
            dst_mask: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            gs = self.geo_emb(src_coords, src_mask)
            gd = self.geo_emb(dst_coords, dst_mask)
            fs = self.in_enc(src_feat) * src_mask.unsqueeze(-1).to(src_feat.dtype)
            fd = self.in_enc(dst_feat) * dst_mask.unsqueeze(-1).to(dst_feat.dtype)
            for sb, csd, cds in zip(self.self_blocks, self.cross_s2d, self.cross_d2s):
                fs = sb(fs, gs, src_mask)
                fd = sb(fd, gd, dst_mask)
                fs_n = csd(fs, fd, src_mask, dst_mask)
                fd_n = cds(fd, fs, dst_mask, src_mask)
                fs, fd = fs_n, fd_n
            fs = F.normalize(self.out_proj(fs), dim=-1, eps=1e-6)
            fd = F.normalize(self.out_proj(fd), dim=-1, eps=1e-6)
            temp = torch.exp(self.log_temp).clamp(0.05, 0.4)
            sem_compat = torch.bmm(src_sem, dst_sem.transpose(1, 2))
            logits = torch.bmm(fs, fd.transpose(1, 2)) / temp + 2.0 * (sem_compat - 0.5)
            # Mask invalid pairs cleanly for Dual-Softmax
            valid_pair = src_mask.unsqueeze(2) & dst_mask.unsqueeze(1)
            logits_m = logits.masked_fill(~valid_pair, -1e4)
            assign = F.softmax(logits_m, dim=2) * F.softmax(logits_m, dim=1)
            return fs, fd, assign

    return SemanticGeoTransformerLargeNet()


def _collate_superpoints(
    pairs: List[Tuple[SuperpointSet, SuperpointSet]],
    max_s: int,
    max_d: int,
    device,
):
    import torch  # type: ignore

    b = len(pairs)
    sc = np.zeros((b, max_s, 2), dtype=np.float32)
    sf = np.zeros((b, max_s, NUM_FG_CLASSES + 4), dtype=np.float32)
    ss = np.zeros((b, max_s, NUM_FG_CLASSES), dtype=np.float32)
    sm = np.zeros((b, max_s), dtype=bool)
    dc = np.zeros((b, max_d, 2), dtype=np.float32)
    df = np.zeros((b, max_d, NUM_FG_CLASSES + 4), dtype=np.float32)
    ds = np.zeros((b, max_d, NUM_FG_CLASSES), dtype=np.float32)
    dm = np.zeros((b, max_d), dtype=bool)
    for bi, (s, d) in enumerate(pairs):
        ns = min(len(s.coords_xy), max_s)
        nd = min(len(d.coords_xy), max_d)
        sc[bi, :ns] = s.coords_xy[:ns]
        sf[bi, :ns] = np.hstack([s.sem_probs[:ns], s.geom_stats[:ns]])
        ss[bi, :ns] = s.sem_probs[:ns]
        sm[bi, :ns] = True
        dc[bi, :nd] = d.coords_xy[:nd]
        df[bi, :nd] = np.hstack([d.sem_probs[:nd], d.geom_stats[:nd]])
        ds[bi, :nd] = d.sem_probs[:nd]
        dm[bi, :nd] = True
    return (
        torch.from_numpy(sc).to(device),
        torch.from_numpy(sf).to(device),
        torch.from_numpy(ss).to(device),
        torch.from_numpy(sm).to(device),
        torch.from_numpy(dc).to(device),
        torch.from_numpy(df).to(device),
        torch.from_numpy(ds).to(device),
        torch.from_numpy(dm).to(device),
    )


class SemanticGeoTransformerLargeRunner:
    """High-capacity batched FP32/BF16 trainer, benchmarker & aligner for RTX 5090."""

    def __init__(
        self,
        voxel_size_m: float = 1.5,
        d_model: int = 192,
        nhead: int = 6,
        num_blocks: int = 6,
        max_src_sp: int = 128,
        max_dst_sp: int = 192,
        prefer_cuda: bool = True,
    ) -> None:
        import torch  # type: ignore

        self.voxel_size_m = float(voxel_size_m)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_blocks = int(num_blocks)
        self.max_src_sp = int(max_src_sp)
        self.max_dst_sp = int(max_dst_sp)
        self.device = torch.device("cuda:0" if (prefer_cuda and torch.cuda.is_available()) else "cpu")
        self.model = _build_large_torch_model(d_model=d_model, nhead=nhead, num_blocks=num_blocks).to(self.device)
        self.train_history: List[float] = []
        self.train_stats: Dict[str, object] = {}

    def train_multi_city(
        self,
        train_clouds: List[SemanticPointCloud],
        steps: int = 4000,
        batch_size: int = 8,
        lr: float = 1.0e-3,
        use_bf16: bool = True,
        seed: int = 2026,
    ) -> Dict[str, object]:
        """Train batched BF16/FP32 on real Argoverse-2 train logs + randomized synthetic layouts."""
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
        from crowdsourced_map.cloud_alignment.geotransformer_cuda import _gen_random_road_cloud

        rng = np.random.default_rng(seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
        self.model.train()
        self.train_history = []

        # Precompute destination superpoints for all real train logs for blazing GPU speed
        real_pool: List[Tuple[SemanticPointCloud, SuperpointSet]] = []
        for c in train_clouds:
            sp = extract_semantic_superpoints(c, self.voxel_size_m, self.max_dst_sp)
            if len(sp.coords_xy) >= 12:
                real_pool.append((c, sp))

        # Pre-cache 64 diverse synthetic layouts as extra regularization
        syn_pool: List[Tuple[SemanticPointCloud, SuperpointSet]] = []
        for _ in range(64):
            sc = _gen_random_road_cloud(rng)
            sp = extract_semantic_superpoints(sc, self.voxel_size_m, self.max_dst_sp)
            if len(sp.coords_xy) >= 12:
                syn_pool.append((sc, sp))

        combined_pool = real_pool + syn_pool
        if not combined_pool:
            raise ValueError("Empty training cloud pool.")

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.perf_counter()
        amp_enabled = bool(use_bf16 and self.device.type == "cuda")
        # Build reusable submap samples rapidly inside each step
        for step in range(steps):
            pairs: List[Tuple[SuperpointSet, SuperpointSet]] = []
            gt_matches: List[Tuple[np.ndarray, np.ndarray]] = []
            for _ in range(batch_size):
                # 70% real Argoverse-2 train logs, 30% randomized synthetic junctions
                if real_pool and rng.random() < 0.70:
                    g_cloud, dst_sp = real_pool[int(rng.integers(0, len(real_pool)))]
                else:
                    g_cloud, dst_sp = syn_pool[int(rng.integers(0, len(syn_pool)))]
                ang = float(rng.uniform(-np.pi, np.pi))
                rad = float(rng.uniform(2.5, 11.5))
                loc_w = g_cloud.crop_xy((rad * np.cos(ang), rad * np.sin(ang)), 25.0)
                if np.sum(loc_w.labels != int(SemanticLabel.GROUND)) < 20:
                    loc_w = g_cloud.crop_xy((0.0, 0.0), 25.0)
                gt_T = make_rigid_transform(
                    tx=float(rng.uniform(-4.5, 4.5)),
                    ty=float(rng.uniform(-4.5, 4.5)),
                    yaw_rad=float(np.deg2rad(rng.uniform(-35.0, 35.0))),
                )
                l_pts = apply_transform(loc_w.points, np.linalg.inv(gt_T))
                l_pts[:, :2] += rng.normal(0.0, 0.05, size=(len(l_pts), 2))
                keep = rng.random(len(l_pts)) > float(rng.uniform(0.05, 0.18))
                if int(np.sum(keep)) >= 12:
                    l_pts = l_pts[keep]
                    l_lbl = loc_w.labels[keep].copy()
                else:
                    l_lbl = loc_w.labels.copy()
                src_sp = extract_semantic_superpoints(
                    SemanticPointCloud(l_pts, l_lbl, "loc"), self.voxel_size_m, self.max_src_sp
                )
                if len(src_sp.coords_xy) < 5:
                    continue
                sc_gt = src_sp.coords_xy @ gt_T[:2, :2].T + gt_T[:2, 3]
                dmat = np.linalg.norm(sc_gt[:, None, :] - dst_sp.coords_xy[None, :, :], axis=2)
                sem_ok = (src_sp.sem_probs @ dst_sp.sem_probs.T) > 0.35
                dm_m = np.where(sem_ok, dmat, 1e6)
                nn_d = np.argmin(dm_m, axis=1)
                ms = np.where(dm_m[np.arange(len(sc_gt)), nn_d] <= 1.5)[0]
                if len(ms) < 3:
                    continue
                pairs.append((src_sp, dst_sp))
                gt_matches.append((ms, nn_d[ms]))

            if not pairs:
                continue

            tensors = _collate_superpoints(pairs, self.max_src_sp, self.max_dst_sp, self.device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                fs, fd, assign = self.model(*tensors)
                # Compute batch loss in float32 for numerical sharpness
                loss_acc = torch.zeros((), device=self.device, dtype=torch.float32)
                for bi, (ms, md) in enumerate(gt_matches):
                    m_s = torch.from_numpy(ms).to(self.device, dtype=torch.long)
                    m_d = torch.from_numpy(md).to(self.device, dtype=torch.long)
                    sim_bi = torch.matmul(fs[bi], fd[bi].T).float() / 0.12
                    ce_1 = F.cross_entropy(sim_bi[m_s], m_d)
                    ce_2 = F.cross_entropy(sim_bi[:, m_d].T, m_s)
                    ds_bi = -torch.log(assign[bi, m_s, m_d].float().clamp_min(1e-6)).mean()
                    loss_acc = loss_acc + (0.5 * (ce_1 + ce_2) + 0.25 * ds_bi)
                loss = loss_acc / max(len(gt_matches), 1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            opt.step()
            sched.step()
            self.train_history.append(float(loss.detach().cpu()))

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_mib = float(torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0))
        else:
            peak_mib = 0.0
        elapsed_s = time.perf_counter() - t0
        self.model.eval()
        self.train_stats = {
            "device": str(self.device),
            "precision": "bf16" if amp_enabled else "fp32",
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_blocks": self.num_blocks,
            "batch_size": batch_size,
            "steps_completed": len(self.train_history),
            "real_train_logs": len(real_pool),
            "synthetic_train_layouts": len(syn_pool),
            "elapsed_s": float(elapsed_s),
            "loss_start": float(np.mean(self.train_history[:40])) if self.train_history else 0.0,
            "loss_end": float(np.mean(self.train_history[-60:])) if self.train_history else 0.0,
            "peak_train_vram_mib": peak_mib,
        }
        return dict(self.train_stats)

    def benchmark_batched_throughput(
        self,
        sample_pairs: List[Tuple[SuperpointSet, SuperpointSet]],
        batch_sizes: Tuple[int, ...] = (1, 16, 32, 64),
        precisions: Tuple[str, ...] = ("fp32", "bf16"),
        repeats: int = 12,
    ) -> Dict[str, Dict[str, float]]:
        """Measure pure batched GPU forward throughput (submaps/sec) on RTX 5090."""
        import torch  # type: ignore

        results: Dict[str, Dict[str, float]] = {}
        self.model.eval()
        for prec in precisions:
            if prec == "bf16" and self.device.type != "cuda":
                continue
            use_bf16 = prec == "bf16"
            for bs in batch_sizes:
                batch_list = [sample_pairs[i % len(sample_pairs)] for i in range(bs)]
                tensors = _collate_superpoints(batch_list, self.max_src_sp, self.max_dst_sp, self.device)
                # Warmup
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    for _ in range(3):
                        self.model(*tensors)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                    torch.cuda.reset_peak_memory_stats(self.device)
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    for _ in range(repeats):
                        self.model(*tensors)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                    vram = float(torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0))
                else:
                    vram = 0.0
                dt_ms = (time.perf_counter() - t0) * 1000.0 / repeats
                fps = (bs * 1000.0) / max(dt_ms, 1e-6)
                results[f"{prec}_bs{bs}"] = {
                    "precision": prec,
                    "batch_size": bs,
                    "batch_latency_ms": float(dt_ms),
                    "per_pair_ms": float(dt_ms / bs),
                    "throughput_fps": float(fps),
                    "fleet_capacity_at_5s": float(fps * 5.0),
                    "peak_vram_mib": vram,
                }
        return results

    def register_single(
        self,
        local_cloud: SemanticPointCloud,
        global_cloud: SemanticPointCloud,
        coarse_gps_T: Optional[np.ndarray] = None,
        use_bf16: bool = True,
        top_k_correspondences: int = 56,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Single-pair alignment returning (T_align_4x4, fitness, rmse_m, latency_ms)."""
        import torch  # type: ignore

        src_sp = extract_semantic_superpoints(local_cloud, self.voxel_size_m, self.max_src_sp)
        dst_sp = extract_semantic_superpoints(global_cloud, self.voxel_size_m, self.max_dst_sp)
        if len(src_sp.coords_xy) < 3 or len(dst_sp.coords_xy) < 3:
            T_fb = coarse_gps_T.copy() if coarse_gps_T is not None else np.eye(4, dtype=np.float64)
            return T_fb, 0.0, float("inf"), 0.0

        t0 = time.perf_counter()
        tensors = _collate_superpoints([(src_sp, dst_sp)], self.max_src_sp, self.max_dst_sp, self.device)
        amp_ok = bool(use_bf16 and self.device.type == "cuda")
        self.model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
            _, _, assign = self.model(*tensors)
        ns, nd = len(src_sp.coords_xy), len(dst_sp.coords_xy)
        m_mat = assign[0, :ns, :nd].float().detach().cpu().numpy()

        sem_compat = src_sp.sem_probs @ dst_sp.sem_probs.T
        m_filt = np.where(sem_compat > 0.25, m_mat, 0.0)
        row_max = np.maximum(m_filt.max(axis=1, keepdims=True), 1e-8)
        col_max = np.maximum(m_filt.max(axis=0, keepdims=True), 1e-8)
        mutual = (m_filt >= 0.70 * row_max) & (m_filt >= 0.70 * col_max)
        score_mat = np.where(mutual, m_filt * 1.5, m_filt)

        cand_s: List[int] = []
        cand_d: List[int] = []
        cand_sc: List[float] = []
        for i in range(score_mat.shape[0]):
            k_j = 3 if src_sp.dominant_label[i] != int(SemanticLabel.LANE_LINE) else 2
            for j in np.argsort(-score_mat[i])[:k_j]:
                sc = float(score_mat[i, j])
                if sc > 1e-5:
                    cand_s.append(i)
                    cand_d.append(int(j))
                    cand_sc.append(sc)
        if len(cand_sc) < 6:
            flat_idx = np.argsort(-m_mat.ravel())[: min(top_k_correspondences, m_mat.size)]
            cand_s = [int(k // m_mat.shape[1]) for k in flat_idx]
            cand_d = [int(k % m_mat.shape[1]) for k in flat_idx]
            cand_sc = [float(m_mat.ravel()[k]) for k in flat_idx]

        cand_distinct = np.array(
            [src_sp.dominant_label[s] != int(SemanticLabel.LANE_LINE) for s in cand_s], dtype=bool
        )
        order = np.lexsort((-np.asarray(cand_sc, dtype=np.float32), ~cand_distinct))[: max(top_k_correspondences, 64)]
        corr_s = np.asarray([cand_s[i] for i in order], dtype=int)
        corr_d = np.asarray([cand_d[i] for i in order], dtype=int)
        corr_sc = np.asarray([cand_sc[i] for i in order], dtype=np.float32)

        T_est, _, fitness, rmse = _lgr_from_correspondences(
            src_sp, dst_sp, corr_s, corr_d, corr_sc, coarse_gps_T=coarse_gps_T, max_coarse_yaw_deg=55.0
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return T_est, fitness, rmse, float(ms)

    def save_checkpoint(self, path: str | Path) -> None:
        import torch  # type: ignore

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "voxel_size_m": self.voxel_size_m,
                "d_model": self.d_model,
                "nhead": self.nhead,
                "num_blocks": self.num_blocks,
                "max_src_sp": self.max_src_sp,
                "max_dst_sp": self.max_dst_sp,
                "train_history": self.train_history,
                "train_stats": self.train_stats,
            },
            p,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path, prefer_cuda: bool = True) -> "SemanticGeoTransformerLargeRunner":
        import torch  # type: ignore

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        runner = cls(
            voxel_size_m=float(ckpt["voxel_size_m"]),
            d_model=int(ckpt["d_model"]),
            nhead=int(ckpt["nhead"]),
            num_blocks=int(ckpt["num_blocks"]),
            max_src_sp=int(ckpt["max_src_sp"]),
            max_dst_sp=int(ckpt["max_dst_sp"]),
            prefer_cuda=prefer_cuda,
        )
        runner.model.load_state_dict(ckpt["state_dict"])
        runner.train_history = list(ckpt.get("train_history", []))
        runner.train_stats = dict(ckpt.get("train_stats", {}))
        runner.model.eval()
        return runner
