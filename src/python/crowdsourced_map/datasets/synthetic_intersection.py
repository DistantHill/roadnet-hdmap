"""Pure-NumPy synthetic 4-way complex intersection generators for Demo 1 & Demo 2.

Provides:
- ``generate_synthetic_intersection``: compact smoke-test & Demo 2 fixture.
- ``generate_complex_scene1_benchmark``: rich 120+ trip complex 4-way island
  intersection for L2-B topology & alignment benchmarking:
  - Straight, wide left-turn, curb-clearing right-turn, and pronounced
    Ackermann-kinematic **Bulb-shape U-turn** trajectories (Fig. 8a / Fig. 9).
  - ~5% illegal lane-change / cross-median outliers for ``min_flow_support``.
  - Outdated pre-construction closed-turn trips (``age_days=60``) for
    exponential time-decay ablation.
  - Balanced trip ordering for Table III scaling (5 -> 50 -> 100+ trips).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from crowdsourced_map.data_types import (
    LocalSubmapPacket,
    SemanticLabel,
    SemanticPointCloud,
    Trajectory,
    make_rigid_transform,
)


@dataclass
class SyntheticIntersectionScene:
    """Complete synthetic testbed for Demo 1 and Demo 2."""

    global_semantic_map: SemanticPointCloud
    trajectories: List[Trajectory]
    gt_movement_labels: Set[str]
    gt_reflines_xy: Dict[str, np.ndarray]
    seed_xy: Tuple[float, float]
    local_packet: LocalSubmapPacket


def _sample_rect(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    step: float,
    label: SemanticLabel,
) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.arange(x0, x1 + 1e-9, step)
    ys = np.arange(y0, y1 + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size, dtype=np.float64)])
    lbls = np.full(len(pts), int(label), dtype=np.int32)
    return pts, lbls


def _build_4way_semantic_map(voxel_step: float = 0.25) -> SemanticPointCloud:
    """Build a symmetric 4-way urban intersection inside [-25m, +25m]^2."""
    pts_list: List[np.ndarray] = []
    lbl_list: List[np.ndarray] = []

    def add(x0: float, x1: float, y0: float, y1: float, step: float, lbl: SemanticLabel) -> None:
        p, l = _sample_rect(x0, x1, y0, y1, step, lbl)
        pts_list.append(p)
        lbl_list.append(l)

    add(-25.0, 25.0, -25.0, 25.0, 2.5, SemanticLabel.GROUND)

    for stripe_offset in np.linspace(-6.0, 6.0, 5):
        add(10.5, 13.0, stripe_offset - 0.3, stripe_offset + 0.3, voxel_step, SemanticLabel.CROSSWALK)
        add(-13.0, -10.5, stripe_offset - 0.3, stripe_offset + 0.3, voxel_step, SemanticLabel.CROSSWALK)
        add(stripe_offset - 0.3, stripe_offset + 0.3, 10.5, 13.0, voxel_step, SemanticLabel.CROSSWALK)
        add(stripe_offset - 0.3, stripe_offset + 0.3, -13.0, -10.5, voxel_step, SemanticLabel.CROSSWALK)

    add(-14.2, -13.8, -6.5, -0.5, voxel_step, SemanticLabel.STOP_LINE)
    add(13.8, 14.2, 0.5, 6.5, voxel_step, SemanticLabel.STOP_LINE)
    add(0.5, 6.5, -14.2, -13.8, voxel_step, SemanticLabel.STOP_LINE)
    add(-6.5, -0.5, 13.8, 14.2, voxel_step, SemanticLabel.STOP_LINE)

    for y_lane in (-6.5, -3.5, 0.0, 3.5, 6.5):
        add(-25.0, -14.2, y_lane - 0.08, y_lane + 0.08, voxel_step * 1.5, SemanticLabel.LANE_LINE)
        add(14.2, 25.0, y_lane - 0.08, y_lane + 0.08, voxel_step * 1.5, SemanticLabel.LANE_LINE)
    for x_lane in (-6.5, -3.5, 0.0, 3.5, 6.5):
        add(x_lane - 0.08, x_lane + 0.08, -25.0, -14.2, voxel_step * 1.5, SemanticLabel.LANE_LINE)
        add(x_lane - 0.08, x_lane + 0.08, 14.2, 25.0, voxel_step * 1.5, SemanticLabel.LANE_LINE)

    add(-19.5, -17.0, -2.0, -1.6, voxel_step, SemanticLabel.ROAD_MARKER)
    add(17.0, 19.5, 1.6, 2.0, voxel_step, SemanticLabel.ROAD_MARKER)
    add(1.6, 2.0, -19.5, -17.0, voxel_step, SemanticLabel.ROAD_MARKER)
    add(-2.0, -1.6, 17.0, 19.5, voxel_step, SemanticLabel.ROAD_MARKER)

    return SemanticPointCloud(
        points=np.vstack(pts_list),
        labels=np.concatenate(lbl_list),
        frame_id="global",
        metadata={"scene": "synthetic_4way_intersection"},
    )


def _line_xy(p0: Tuple[float, float], p1: Tuple[float, float], n: int = 36) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    a = np.asarray(p0, dtype=np.float64)[None, :]
    b = np.asarray(p1, dtype=np.float64)[None, :]
    return a + t * (b - a)


def _quad_curve_xy(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    n: int = 36,
) -> np.ndarray:
    """Smooth turning arc helper used solely for synthetic ground-truth data generation."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    a = np.asarray(p0, dtype=np.float64)[None, :]
    b = np.asarray(p1, dtype=np.float64)[None, :]
    c = np.asarray(p2, dtype=np.float64)[None, :]
    return ((1.0 - t) ** 2) * a + 2.0 * (1.0 - t) * t * b + (t ** 2) * c


def generate_bulb_uturn_xy(
    entry_x: float = -22.0,
    entry_y: float = -2.0,
    exit_y: float = 2.0,
    apex_x: float = -1.5,
    bulge_y: float = -5.6,
    n_points: int = 44,
) -> np.ndarray:
    """Generate an Ackermann-kinematic Bulb-shape U-turn (Eastbound -> Westbound).

    Due to minimum turning radius ``R_min`` exceeding half the lane separation,
    human drivers swing slightly outward toward ``bulge_y`` before completing
    the tight U-turn loop back to ``exit_y``.
    """
    n_seg = max(n_points // 4, 6)
    lead = _line_xy((entry_x, entry_y), (-11.0, entry_y), n_seg)
    swing_out = _quad_curve_xy((-11.0, entry_y), (-6.5, bulge_y), (apex_x, -2.5), n_seg)
    loop_back = _quad_curve_xy((apex_x, -2.5), (1.0, 3.6), (-8.5, exit_y), n_seg)
    exit_seg = _line_xy((-8.5, exit_y), (entry_x, exit_y), n_seg)
    return np.vstack([lead[:-1], swing_out[:-1], loop_back[:-1], exit_seg])


def _make_trajectory(
    track_id: str,
    xy: np.ndarray,
    rng: np.random.Generator,
    noise_std_m: float = 0.22,
    lateral_bias_m: float = 0.0,
    source: str = "ego",
    label_hint: str = "",
    is_outlier: bool = False,
    age_days: float = 1.0,
) -> Trajectory:
    # Apply subtle per-driver lateral bias to mimic natural human variance
    tangents = np.gradient(xy, axis=0)
    tnorm = np.linalg.norm(tangents, axis=1, keepdims=True)
    tnorm = np.where(tnorm < 1e-8, 1.0, tnorm)
    normals = np.column_stack([-tangents[:, 1] / tnorm[:, 0], tangents[:, 0] / tnorm[:, 0]])
    noisy_xy = xy + lateral_bias_m * normals + rng.normal(0.0, noise_std_m, size=xy.shape)
    pts = np.column_stack([noisy_xy, np.zeros(len(noisy_xy), dtype=np.float64)])
    ts = np.arange(len(pts), dtype=np.float64) * 0.2
    return Trajectory(
        track_id=track_id,
        points=pts,
        timestamps=ts,
        source=source,
        label_hint=label_hint,
        is_outlier=is_outlier,
        age_days=age_days,
    )


def inject_gps_drift(
    gt_pose_4x4: np.ndarray,
    rng: np.random.Generator,
    std_xy_m: float = 2.5,
    std_yaw_deg: float = 4.0,
) -> np.ndarray:
    """Inject meter-level GPS drift (representing non-RTK consumer GPS)."""
    dx, dy = rng.normal(0.0, std_xy_m, size=2)
    dyaw = float(np.deg2rad(rng.normal(0.0, std_yaw_deg)))
    T_drift = make_rigid_transform(tx=float(dx), ty=float(dy), yaw_rad=dyaw)
    return T_drift @ gt_pose_4x4


def generate_synthetic_intersection(
    seed: int = 42,
    num_normal_flows_per_lane: int = 8,
    num_uturn_flows: int = 8,
    outlier_ratio: float = 0.05,
    gps_drift_std_xy_m: float = 2.5,
    gps_drift_std_yaw_deg: float = 4.0,
) -> SyntheticIntersectionScene:
    """Build a compact 4-way synthetic intersection scene for reproducible demos & smoke tests."""
    rng = np.random.default_rng(seed)
    global_map = _build_4way_semantic_map(voxel_step=0.25)

    templates: Dict[str, np.ndarray] = {
        "W_straight_E": _line_xy((-22.0, -5.0), (22.0, -5.0), 40),
        "W_left_N": _quad_curve_xy((-22.0, -2.0), (2.0, -2.0), (2.0, 22.0), 40),
        "W_uturn_W": generate_bulb_uturn_xy(n_points=44),
        "E_straight_W": _line_xy((22.0, 5.0), (-22.0, 5.0), 40),
        "S_straight_N": _line_xy((5.0, -22.0), (5.0, 22.0), 40),
        "N_straight_S": _line_xy((-5.0, 22.0), (-5.0, -22.0), 40),
        "N_right_W": _quad_curve_xy((-5.0, 22.0), (-5.0, 5.0), (-22.0, 5.0), 40),
    }

    trajectories: List[Trajectory] = []
    for name, xy in templates.items():
        count = num_uturn_flows if "uturn" in name else num_normal_flows_per_lane
        for k in range(count):
            age_days = float(rng.uniform(0.2, 4.0))
            trajectories.append(
                _make_trajectory(
                    track_id=f"{name}_{k:02d}",
                    xy=xy,
                    rng=rng,
                    noise_std_m=0.20,
                    source="ego" if k % 2 == 0 else "surrounding_3d_track",
                    label_hint=name,
                    age_days=age_days,
                )
            )

    n_outliers = max(1, int(round(len(trajectories) * outlier_ratio)))
    outlier_templates = [
        _quad_curve_xy((-22.0, -5.0), (0.0, 2.5), (22.0, 5.0), 40),
        _quad_curve_xy((22.0, 5.0), (4.0, -7.0), (-5.0, -22.0), 40),
        _quad_curve_xy((-5.0, 22.0), (6.0, 1.0), (22.0, -5.0), 40),
    ]
    for k in range(n_outliers):
        tpl = outlier_templates[k % len(outlier_templates)]
        trajectories.append(
            _make_trajectory(
                track_id=f"outlier_{k:02d}",
                xy=tpl,
                rng=rng,
                noise_std_m=0.30,
                source="outlier",
                label_hint=f"illegal_{k}",
                is_outlier=True,
                age_days=float(rng.uniform(0.5, 3.0)),
            )
        )

    stale_xy = _quad_curve_xy((5.0, -22.0), (5.0, 5.0), (-22.0, 5.0), 40)
    for k in range(2):
        trajectories.append(
            _make_trajectory(
                track_id=f"stale_closed_turn_{k:02d}",
                xy=stale_xy,
                rng=rng,
                noise_std_m=0.18,
                source="surrounding_3d_track",
                label_hint="stale_S_left_W",
                is_outlier=True,
                age_days=60.0,
            )
        )

    gt_pose = make_rigid_transform(tx=1.5, ty=-1.0, yaw_rad=float(np.deg2rad(5.0)))
    T_world_to_local = np.linalg.inv(gt_pose)
    local_cloud = global_map.crop_xy((1.5, -1.0), 25.0).transformed(
        T_world_to_local, new_frame_id="local_submap"
    )
    local_flows = [t.transformed(T_world_to_local) for t in trajectories[:6]]
    noisy_gps_pose = inject_gps_drift(
        gt_pose, rng, std_xy_m=gps_drift_std_xy_m, std_yaw_deg=gps_drift_std_yaw_deg
    )
    local_packet = LocalSubmapPacket(
        packet_id="submap_0001",
        semantic_map=local_cloud,
        traffic_flows=local_flows,
        gps_pose_4x4=noisy_gps_pose,
        timestamp_s=5.0,
        window_size_m=25.0,
        gt_pose_4x4=gt_pose,
    )

    return SyntheticIntersectionScene(
        global_semantic_map=global_map,
        trajectories=trajectories,
        gt_movement_labels=set(templates.keys()),
        gt_reflines_xy=templates,
        seed_xy=(0.0, 0.0),
        local_packet=local_packet,
    )


def generate_complex_scene1_benchmark(
    seed: int = 42,
    total_normal_trips: int = 100,
    outlier_ratio: float = 0.05,
    num_stale_closed_trips: int = 3,
) -> SyntheticIntersectionScene:
    """Rich 100+ trip complex 4-way island intersection for L2-B topology benchmarking.

    Trips are interleaved in round-robin order across movements so prefix slices
    ``[:5]``, ``[:50]``, ``[:100]`` naturally mirror Table III crowdsourced scaling.
    """
    rng = np.random.default_rng(seed)
    global_map = _build_4way_semantic_map(voxel_step=0.25)

    # Add a central island marker cluster inside the intersection for visual clarity
    island_angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    island_pts = np.column_stack(
        [1.1 * np.cos(island_angles), 1.1 * np.sin(island_angles), np.zeros(36)]
    )
    island_lbls = np.full(36, int(SemanticLabel.ROAD_MARKER), dtype=np.int32)
    global_map = SemanticPointCloud(
        points=np.vstack([global_map.points, island_pts]),
        labels=np.concatenate([global_map.labels, island_lbls]),
        frame_id="global",
        metadata={"scene": "complex_4way_island_intersection_scene1"},
    )

    # 10 clean movements across 4 approaches (incl. pronounced Bulb-shape U-turn!)
    # Human drivers take wide smooth left-turn apexes & right curb clearances.
    def wide_left_w_n() -> np.ndarray:
        lead = _line_xy((-22.0, -2.0), (-11.0, -2.0), 12)
        arc = _quad_curve_xy((-11.0, -2.0), (5.2, -1.8), (2.0, 11.5), 24)
        out = _line_xy((2.0, 11.5), (2.0, 22.0), 12)
        return np.vstack([lead[:-1], arc[:-1], out])

    def wide_right_n_w() -> np.ndarray:
        lead = _line_xy((-5.0, 22.0), (-5.0, 11.5), 12)
        arc = _quad_curve_xy((-5.0, 11.5), (-3.8, 4.2), (-11.5, 5.0), 20)
        out = _line_xy((-11.5, 5.0), (-22.0, 5.0), 12)
        return np.vstack([lead[:-1], arc[:-1], out])

    def bulb_uturn_w_w() -> np.ndarray:
        # Pronounced Ackermann bulb swing (right bulge y=-7.8m before looping around to y=+2.0m)
        lead = _line_xy((-22.0, -2.0), (-11.5, -2.0), 12)
        swing = _quad_curve_xy((-11.5, -2.0), (-5.5, -8.2), (1.8, -3.5), 18)
        loop = _quad_curve_xy((1.8, -3.5), (4.8, 4.8), (-9.5, 2.0), 18)
        out = _line_xy((-9.5, 2.0), (-22.0, 2.0), 12)
        return np.vstack([lead[:-1], swing[:-1], loop[:-1], out])

    templates: Dict[str, np.ndarray] = {
        "W_straight_E": _line_xy((-22.0, -5.0), (22.0, -5.0), 44),
        "W_left_N": wide_left_w_n(),
        "W_uturn_W": bulb_uturn_w_w(),
        "E_straight_W": _line_xy((22.0, 5.0), (-22.0, 5.0), 44),
        "S_straight_N": _line_xy((5.0, -22.0), (5.0, 22.0), 44),
        "N_straight_S": _line_xy((-5.0, 22.0), (-5.0, -22.0), 44),
        "N_right_W": wide_right_n_w(),
    }

    # Frequency-realistic order (major straights first, then turns & U-turn) so 5 trips
    # only reveals partial topology (~4-5 edges), 50 trips reveals all 7, 100 trips stabilizes.
    movement_names = list(templates.keys())
    per_move_weights = np.array([0.22, 0.14, 0.11, 0.18, 0.15, 0.12, 0.08], dtype=np.float64)
    per_move_counts = np.maximum(6, np.round(per_move_weights * total_normal_trips).astype(int))

    # Build deterministic early slice (first 5 trips only cover 4 common movements)
    ordered_labels: List[str] = [
        "W_straight_E",
        "E_straight_W",
        "S_straight_N",
        "W_straight_E",
        "N_straight_S",
    ]
    remaining: List[str] = []
    for name, cnt in zip(movement_names, per_move_counts):
        already = ordered_labels.count(name)
        remaining.extend([name] * max(0, int(cnt) - already))
    rng.shuffle(remaining)
    ordered_labels.extend(remaining)

    trajectories: List[Trajectory] = []
    for idx, name in enumerate(ordered_labels):
        xy = templates[name]
        # Realistic slight spread across drivers (~0.25m lateral bias, 0.15m tracking noise)
        bias = float(rng.normal(0.0, 0.25))
        trajectories.append(
            _make_trajectory(
                track_id=f"{name}_{idx:03d}",
                xy=xy,
                rng=rng,
                noise_std_m=0.14,
                lateral_bias_m=bias,
                source="ego" if idx % 3 == 0 else "surrounding_3d_track",
                label_hint=name,
                age_days=float(rng.uniform(0.2, 5.0)),
            )
        )

    # Inject ~5% illegal lane-change / wrong-way outliers (unique OD pairs so count == 1)
    n_outliers = max(4, int(round(len(trajectories) * outlier_ratio)))
    outlier_templates = [
        _quad_curve_xy((-22.0, -5.0), (0.0, 2.0), (22.0, 5.0), 44),    # illegal cross-median
        _quad_curve_xy((22.0, 5.0), (4.0, -8.0), (-5.0, -22.0), 44),   # wrong-way cut
        _quad_curve_xy((-5.0, 22.0), (7.0, 1.0), (22.0, -5.0), 44),    # illegal diagonal
        _quad_curve_xy((5.0, -22.0), (-2.0, 1.0), (-22.0, 2.0), 44),   # cut into opposing U-exit
        _quad_curve_xy((-22.0, -2.0), (-3.0, 6.0), (-5.0, 22.0), 44),  # wrong-way exit
    ]
    for k in range(n_outliers):
        tpl = outlier_templates[k % len(outlier_templates)]
        # Give repeats slight endpoint shifts only if count > 5; keep singletons distinct
        shift = (k // len(outlier_templates)) * 0.4
        trajectories.append(
            _make_trajectory(
                track_id=f"outlier_illegal_{k:02d}",
                xy=tpl + np.array([shift, -shift]),
                rng=rng,
                noise_std_m=0.22,
                source="outlier",
                label_hint=f"illegal_{k}",
                is_outlier=True,
                age_days=float(rng.uniform(0.5, 4.0)),
            )
        )

    # Add outdated pre-construction closed turn (count=3 >= min_flow_support, but age_days=60 -> decayed out!)
    stale_xy = _quad_curve_xy((5.0, -22.0), (4.0, 4.5), (-22.0, 5.0), 44)
    for k in range(num_stale_closed_trips):
        trajectories.append(
            _make_trajectory(
                track_id=f"stale_closed_turn_{k:02d}",
                xy=stale_xy,
                rng=rng,
                noise_std_m=0.16,
                lateral_bias_m=float(rng.normal(0.0, 0.15)),
                source="surrounding_3d_track",
                label_hint="stale_S_left_W",
                is_outlier=True,
                age_days=60.0,
            )
        )

    gt_pose = make_rigid_transform(tx=1.5, ty=-1.0, yaw_rad=float(np.deg2rad(5.0)))
    T_w2l = np.linalg.inv(gt_pose)
    local_packet = LocalSubmapPacket(
        packet_id="scene1_submap_0001",
        semantic_map=global_map.crop_xy((1.5, -1.0), 25.0).transformed(T_w2l, "local_submap"),
        traffic_flows=[t.transformed(T_w2l) for t in trajectories[:8]],
        gps_pose_4x4=inject_gps_drift(gt_pose, rng, std_xy_m=2.0, std_yaw_deg=3.5),
        timestamp_s=5.0,
        window_size_m=25.0,
        gt_pose_4x4=gt_pose,
    )

    return SyntheticIntersectionScene(
        global_semantic_map=global_map,
        trajectories=trajectories,
        gt_movement_labels=set(templates.keys()),
        gt_reflines_xy=templates,
        seed_xy=(0.0, 0.0),
        local_packet=local_packet,
    )
