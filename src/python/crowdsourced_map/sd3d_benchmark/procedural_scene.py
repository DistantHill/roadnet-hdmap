"""Cities:Skylines / OpenDRIVE-style procedural 3D junction builder from real L1 SD seeds.

Builds metric-consistent Z-up (FLU/ENU) 3D urban intersections with:
- Extruded asphalt deck & filleted intersection core
- Raised 3D sidewalks, corner curb islands & central median islands with U-turn nose
- Raised 3D painted semantic markings (lane_line, stop_line, road_marker, crosswalk)
- Dynamic construction zone 3D orange cones & yellow temporary diversion lines (J3)
- 3D urban canyon high-rise building blocks flanking GNSS-blocked corridors (J2)
- Controllable paint-wear dropout masking for benchmark degradation sweeps
- Analytical millimeter-exact 3D semantic ground-truth point cloud & topology edge set
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from crowdsourced_map.data_types import SemanticLabel, SemanticPointCloud


SEEDS_JSON_PATH = Path(__file__).resolve().parent / "fuping_l1_sd_seeds.json"


@dataclass(frozen=True)
class JunctionSeed:
    """Real RoadNet L1 Macro SD junction skeleton extracted from artifacts/44."""

    code: str
    intersection_id: int
    role: str
    description: str
    utm_x: float
    utm_y: float
    support_vehicles: int
    support_subtracks: int
    quality: float
    main_pair_indices: Tuple[int, int]
    branch_pair_indices: Tuple[int, int]
    main_branch_vehicle_ratio: float
    main_vehicle_count: int
    branch_vehicle_count: int
    min_arm_skew_deg: float
    arms: List[Dict[str, object]]
    turn_evidence_rays_local: List[Dict[str, object]]


@dataclass(frozen=True)
class RoadArmSpec:
    """Parametric lane cross-section lofted along a real L1 SD arm azimuth."""

    arm_index: int
    angle_deg: float
    road_class: str  # "arterial" | "branch"
    lanes_per_dir: int
    lane_width_m: float
    median_width_m: float
    arm_length_m: float
    stop_line_dist_m: float
    crosswalk_dist_m: float
    crosswalk_depth_m: float
    sidewalk_width_m: float
    has_median_island: bool = False
    median_start_dist_m: float = 0.0

    @property
    def unit_along(self) -> np.ndarray:
        rad = np.deg2rad(self.angle_deg)
        return np.array([np.cos(rad), np.sin(rad)], dtype=np.float64)

    @property
    def unit_left(self) -> np.ndarray:
        u = self.unit_along
        return np.array([-u[1], u[0]], dtype=np.float64)

    @property
    def half_median(self) -> float:
        return 0.5 * self.median_width_m

    @property
    def half_road_width(self) -> float:
        return self.half_median + self.lanes_per_dir * self.lane_width_m

    def arm_to_world(self, s_along: float, s_left: float) -> np.ndarray:
        return s_along * self.unit_along + s_left * self.unit_left

    def lane_center_offset(self, direction: str, lane_idx: int) -> float:
        """Signed lateral offset (s_left) for lane center under right-hand traffic.

        direction="inbound": moving toward origin (-u), occupies s_left > 0.
        direction="outbound": moving away from origin (+u), occupies s_left < 0.
        lane_idx=0 is the innermost lane adjacent to the centerline/median.
        """
        dist = self.half_median + (lane_idx + 0.5) * self.lane_width_m
        return dist if direction == "inbound" else -dist


@dataclass(frozen=True)
class MarkingPolygon:
    """Flat z=0+ painted semantic road marking polygon with exact RGB & semantic class."""

    vertices_xy: np.ndarray  # (V, 2) CCW world XY
    semantic_label: int  # SemanticLabel int value
    rgb: Tuple[int, int, int]
    phase: str = "always"  # "always" | "pre_construction" | "construction"
    tag: str = ""
    arm_index: int = -1


@dataclass(frozen=True)
class RaisedBox:
    """Axis-aligned in local frame (oriented in world XY) 3D solid box."""

    center_xy: np.ndarray
    size_lwh: Tuple[float, float, float]  # (length along yaw, width, height)
    yaw_rad: float
    z_base: float
    rgb: Tuple[int, int, int]
    kind: str  # "median" | "sidewalk" | "curb" | "building"
    phase: str = "always"


@dataclass(frozen=True)
class BuildingBox:
    """3D urban building / high-rise canyon block."""

    center_xy: np.ndarray
    size_lwh: Tuple[float, float, float]
    yaw_rad: float
    rgb: Tuple[int, int, int]
    facade_rgb: Tuple[int, int, int]


@dataclass(frozen=True)
class ConeObstacle:
    """3D orange striped construction cone with square rubber base."""

    position_xy: np.ndarray
    radius_m: float = 0.24
    height_m: float = 0.72
    phase: str = "construction"


@dataclass(frozen=True)
class VehicleBox:
    """3D dynamic traffic vehicle oriented box for rendering & occlusion."""

    position_xy: np.ndarray
    yaw_rad: float
    length_m: float = 4.5
    width_m: float = 1.9
    height_m: float = 1.52
    body_rgb: Tuple[int, int, int] = (52, 92, 138)
    vehicle_id: str = "veh"


@dataclass
class ProceduralScene3D:
    """Complete metric-consistent procedural 3D junction scene & analytical GT."""

    seed: JunctionSeed
    arms: List[RoadArmSpec]
    asphalt_polygons_xy: List[np.ndarray]
    sidewalk_polygons_xy: List[np.ndarray]
    median_polygons_xy: List[np.ndarray]
    median_height_m: float
    sidewalk_height_m: float
    markings: List[MarkingPolygon]
    buildings: List[BuildingBox]
    cones: List[ConeObstacle]
    intersection_hull_xy: np.ndarray
    canyon_zone_arm_pair: Optional[Tuple[int, int]] = None
    canyon_half_length_m: float = 0.0
    construction_blocked_arm: Optional[int] = None
    construction_blocked_lane: Optional[int] = None
    construction_s_range: Optional[Tuple[float, float]] = None
    legal_turn_hints: List[str] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)

    def active_markings(self, phase: str = "normal") -> List[MarkingPolygon]:
        """Return markings visible in the given scene phase ('normal' or 'construction')."""
        if phase == "construction":
            return [m for m in self.markings if m.phase in ("always", "construction")]
        return [m for m in self.markings if m.phase in ("always", "pre_construction")]

    def active_cones(self, phase: str = "normal") -> List[ConeObstacle]:
        if phase == "construction":
            return [c for c in self.cones if c.phase in ("always", "construction")]
        return [c for c in self.cones if c.phase == "always"]

    def world_bounds_xy(self) -> Tuple[float, float, float, float]:
        pts = [np.vstack(self.asphalt_polygons_xy)]
        if self.sidewalk_polygons_xy:
            pts.append(np.vstack(self.sidewalk_polygons_xy))
        all_xy = np.vstack(pts)
        return (
            float(all_xy[:, 0].min()),
            float(all_xy[:, 1].min()),
            float(all_xy[:, 0].max()),
            float(all_xy[:, 1].max()),
        )

    def sample_analytical_gt_cloud(
        self,
        phase: str = "normal",
        step_m: float = 0.15,
        paint_wear_ratio: float = 0.0,
        crop_half_m: Optional[float] = None,
        seed: int = 42,
    ) -> SemanticPointCloud:
        """Rasterize analytical marking polygons to an exact 3D SemanticPointCloud."""
        pts_list: List[np.ndarray] = []
        lbl_list: List[np.ndarray] = []
        rng = np.random.default_rng(seed)

        for mk in self.active_markings(phase=phase):
            verts = mk.vertices_xy
            xmin, ymin = verts.min(axis=0)
            xmax, ymax = verts.max(axis=0)
            if crop_half_m is not None:
                if xmax < -crop_half_m or xmin > crop_half_m or ymax < -crop_half_m or ymin > crop_half_m:
                    continue
                xmin = max(xmin, -crop_half_m)
                xmax = min(xmax, crop_half_m)
                ymin = max(ymin, -crop_half_m)
                ymax = min(ymax, crop_half_m)
            xs = np.arange(xmin, xmax + 0.5 * step_m, step_m)
            ys = np.arange(ymin, ymax + 0.5 * step_m, step_m)
            if len(xs) == 0 or len(ys) == 0:
                continue
            gx, gy = np.meshgrid(xs, ys)
            cand = np.column_stack([gx.ravel(), gy.ravel()])
            inside = _points_in_convex_or_simple_poly(cand, verts)
            if not np.any(inside):
                continue
            p_in = cand[inside]
            if paint_wear_ratio > 0.0 and mk.semantic_label != int(SemanticLabel.GROUND):
                # Deterministic spatially correlated wear along polygon
                keep = _paint_wear_keep_mask(p_in, paint_wear_ratio, mk.tag, rng)
                p_in = p_in[keep]
            if len(p_in) == 0:
                continue
            z_col = np.full((len(p_in), 1), 0.02, dtype=np.float64)
            pts_list.append(np.hstack([p_in, z_col]))
            lbl_list.append(np.full(len(p_in), int(mk.semantic_label), dtype=np.int32))

        if not pts_list:
            return SemanticPointCloud(
                points=np.zeros((0, 3), dtype=np.float64),
                labels=np.zeros((0,), dtype=np.int32),
                frame_id="world",
            )
        return SemanticPointCloud(
            points=np.vstack(pts_list),
            labels=np.concatenate(lbl_list),
            frame_id="world",
            metadata={
                "scene_code": self.seed.code,
                "intersection_id": self.seed.intersection_id,
                "phase": phase,
                "step_m": step_m,
                "paint_wear_ratio": paint_wear_ratio,
            },
        )


def _paint_wear_keep_mask(
    pts_xy: np.ndarray,
    wear_ratio: float,
    tag: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Spatially coherent paint-wear dropout (patchy tire-track abrasion)."""
    if wear_ratio <= 0.0:
        return np.ones(len(pts_xy), dtype=bool)
    phase = (hash(tag) % 1000) * 0.01
    wave = (
        0.5
        + 0.28 * np.sin(pts_xy[:, 0] * 0.72 + pts_xy[:, 1] * 0.35 + phase)
        + 0.22 * np.cos(pts_xy[:, 0] * 0.41 - pts_xy[:, 1] * 0.88 + phase * 1.7)
    )
    noise = rng.uniform(-0.18, 0.18, size=len(pts_xy))
    score = wave + noise
    thresh = np.quantile(score, float(np.clip(wear_ratio, 0.0, 0.85)))
    return score >= thresh


def _points_in_convex_or_simple_poly(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    x = pts[:, 0]
    y = pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i, 0], poly[i, 1]
        xj, yj = poly[j, 0], poly[j, 1]
        hit = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi)
        inside ^= hit
        j = i
    return inside


def _rect_arm_poly(arm: RoadArmSpec, s0: float, s1: float, lat0: float, lat1: float) -> np.ndarray:
    """Build CCW rectangle in world XY from arm-local longitudinal & lateral extents."""
    c0 = arm.arm_to_world(s0, lat0)
    c1 = arm.arm_to_world(s1, lat0)
    c2 = arm.arm_to_world(s1, lat1)
    c3 = arm.arm_to_world(s0, lat1)
    return np.vstack([c0, c1, c2, c3])


def _stadium_median_poly(
    arm: RoadArmSpec,
    s_start: float,
    s_end: float,
    half_width: float,
    n_arc: int = 12,
) -> np.ndarray:
    """Build raised median island with rounded U-turn nose facing the junction."""
    r = half_width
    nose_s = s_start + r
    angles = np.linspace(0.5 * np.pi, 1.5 * np.pi, n_arc)
    pts: List[np.ndarray] = []
    # Back corners (away from intersection)
    pts.append(arm.arm_to_world(s_end, -r))
    pts.append(arm.arm_to_world(s_end, r))
    # Rounded nose facing intersection (-u direction)
    for a in angles:
        pts.append(arm.arm_to_world(nose_s + r * float(np.cos(a)), r * float(np.sin(a))))
    return np.asarray(pts, dtype=np.float64)


def _arrow_poly(
    arm: RoadArmSpec,
    s_center: float,
    lat_center: float,
    arrow_type: str = "through",
    length_m: float = 3.8,
    width_m: float = 1.35,
) -> np.ndarray:
    """Build crisp painted directional road arrow pointing inbound (-unit_along)."""
    hl = 0.5 * length_m
    sw = 0.19 * width_m
    hw = 0.5 * width_m
    # Arrow points along -s (toward intersection)
    if arrow_type == "through":
        local = [
            (hl, -sw),
            (hl, sw),
            (-hl * 0.15, sw),
            (-hl * 0.15, hw),
            (-hl, 0.0),
            (-hl * 0.15, -hw),
            (-hl * 0.15, -sw),
        ]
    elif arrow_type == "left":
        # Left relative to inbound vehicle (-u) is -unit_left!
        local = [
            (hl, -sw),
            (hl, sw),
            (-0.15 * hl, sw),
            (-0.15 * hl, -0.35 * hw),
            (-0.45 * hl, -0.35 * hw),
            (-0.45 * hl, -1.15 * hw),
            (-hl * 0.85, -0.10 * hw),
            (-0.45 * hl, 0.45 * hw),
            (-0.45 * hl, -0.02 * hw),
            (hl * 0.0, -sw),
        ]
        # Clean crisp L-turn arrow pointing left (-s_left)
        local = [
            (hl, -0.18),
            (hl, 0.18),
            (-0.55, 0.18),
            (-0.55, -0.35),
            (-0.15, -0.35),
            (-0.95, -0.98),
            (-1.75, -0.35),
            (-1.35, -0.35),
            (-1.35, -0.18),
        ]
    elif arrow_type == "right":
        # Right relative to inbound vehicle (-u) is +unit_left
        local = [
            (hl, -0.18),
            (hl, 0.18),
            (-1.35, 0.18),
            (-1.35, 0.35),
            (-1.75, 0.35),
            (-0.95, 0.98),
            (-0.15, 0.35),
            (-0.55, 0.35),
            (-0.55, -0.18),
        ]
    elif arrow_type == "uturn":
        # U-turn arrow: shaft moving inbound (-s) turning left (-s_left) and back (+s)
        local = [
            (hl, -0.52),
            (hl, -0.18),
            (-0.95, -0.18),
            (-1.28, 0.12),
            (-0.95, 0.42),
            (-0.15, 0.42),
            (-0.15, 0.15),
            (0.65, 0.58),
            (-0.15, 1.01),
            (-0.15, 0.74),
            (-1.12, 0.74),
            (-1.72, 0.12),
            (-1.12, -0.52),
        ]
        # Flip lat so U-turn arcs LEFT (-s_left) toward the median nose!
        local = [(ds, -dl) for ds, dl in local]
    else:
        local = [(hl, -sw), (hl, sw), (-hl, sw), (-hl, -sw)]

    pts = [arm.arm_to_world(s_center + ds, lat_center + dl) for ds, dl in local]
    return np.asarray(pts, dtype=np.float64)


def _convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    pts = np.unique(np.asarray(pts, dtype=np.float64), axis=0)
    if len(pts) < 3:
        return pts
    from scipy.spatial import ConvexHull

    hull = ConvexHull(pts)
    return pts[hull.vertices]


def _oriented_box_corners(center_xy: np.ndarray, length: float, width: float, yaw_rad: float) -> np.ndarray:
    hl, hw = 0.5 * length, 0.5 * width
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    u = np.array([c, s])
    v = np.array([-s, c])
    return np.vstack([
        center_xy - hl * u - hw * v,
        center_xy + hl * u - hw * v,
        center_xy + hl * u + hw * v,
        center_xy - hl * u + hw * v,
    ])


def _point_clearance_to_roads(pt: np.ndarray, arms: Sequence[RoadArmSpec], core_radius: float) -> float:
    d_core = float(np.linalg.norm(pt)) - core_radius
    best = d_core
    for arm in arms:
        s = float(np.dot(pt, arm.unit_along))
        l = abs(float(np.dot(pt, arm.unit_left)))
        if -4.0 <= s <= arm.arm_length_m + 6.0:
            d_arm = l - (arm.half_road_width + arm.sidewalk_width_m)
            best = min(best, d_arm)
    return best


def load_fuping_l1_sd_seeds(path: Optional[str | Path] = None) -> Dict[str, JunctionSeed]:
    """Load the 3 real Fuping L1 SD junction seeds exported from artifacts/44."""
    p = Path(path) if path is not None else SEEDS_JSON_PATH
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    seeds: Dict[str, JunctionSeed] = {}
    for s in raw["seeds"]:
        seeds[s["code"]] = JunctionSeed(
            code=str(s["code"]),
            intersection_id=int(s["intersection_id"]),
            role=str(s["role"]),
            description=str(s["description"]),
            utm_x=float(s["utm_x"]),
            utm_y=float(s["utm_y"]),
            support_vehicles=int(s["support_vehicles"]),
            support_subtracks=int(s["support_subtracks"]),
            quality=float(s["quality"]),
            main_pair_indices=(int(s["main_pair_indices"][0]), int(s["main_pair_indices"][1])),
            branch_pair_indices=(int(s["branch_pair_indices"][0]), int(s["branch_pair_indices"][1])),
            main_branch_vehicle_ratio=float(s["main_branch_vehicle_ratio"]),
            main_vehicle_count=int(s["main_vehicle_count"]),
            branch_vehicle_count=int(s["branch_vehicle_count"]),
            min_arm_skew_deg=float(s["min_arm_skew_deg"]),
            arms=list(s["arms"]),
            turn_evidence_rays_local=list(s.get("turn_evidence_rays_local", [])),
        )
    return seeds


def build_procedural_scene(
    seed: JunctionSeed,
    paint_wear_ratio: float = 0.0,
) -> ProceduralScene3D:
    """Loft a real L1 SD JunctionSeed into a metric-consistent 3D urban intersection."""
    del paint_wear_ratio  # Applied dynamically during rendering & GT cloud sampling
    code = seed.code.upper()
    lane_w = 3.5
    arms: List[RoadArmSpec] = []
    canyon_pair: Optional[Tuple[int, int]] = None
    canyon_half_len = 0.0
    blocked_arm: Optional[int] = None
    blocked_lane: Optional[int] = None
    blocked_s_range: Optional[Tuple[float, float]] = None

    if code == "J1":
        # Asymmetric 6:2 arterial-branch crossroad with raised central median island on arterial
        for idx, a in enumerate(seed.arms):
            is_main = idx in seed.main_pair_indices
            lanes = 3 if is_main else 1
            med_w = 1.8 if is_main else 0.0
            stop_d = 12.2 if is_main else 16.4
            cw_d = 9.0 if is_main else 13.2
            arms.append(
                RoadArmSpec(
                    arm_index=idx,
                    angle_deg=float(a["angle_deg"]),
                    road_class="arterial" if is_main else "branch",
                    lanes_per_dir=lanes,
                    lane_width_m=lane_w,
                    median_width_m=med_w,
                    arm_length_m=62.0,
                    stop_line_dist_m=stop_d,
                    crosswalk_dist_m=cw_d,
                    crosswalk_depth_m=3.2,
                    sidewalk_width_m=3.0,
                    has_median_island=is_main,
                    median_start_dist_m=12.8 if is_main else 0.0,
                )
            )
    elif code == "J2":
        # Oblique 4-way crossroad + 220m (110m x 2) high-rise GNSS-blocked canyon corridor
        canyon_pair = seed.main_pair_indices
        canyon_half_len = 110.0
        for idx, a in enumerate(seed.arms):
            is_main = idx in seed.main_pair_indices
            stop_d = 15.8 if is_main else 16.2
            cw_d = 12.5 if is_main else 12.9
            arms.append(
                RoadArmSpec(
                    arm_index=idx,
                    angle_deg=float(a["angle_deg"]),
                    road_class="arterial" if is_main else "branch",
                    lanes_per_dir=2,
                    lane_width_m=lane_w,
                    median_width_m=0.8 if is_main else 0.0,
                    arm_length_m=118.0 if is_main else 58.0,
                    stop_line_dist_m=stop_d,
                    crosswalk_dist_m=cw_d,
                    crosswalk_depth_m=3.2,
                    sidewalk_width_m=3.2,
                    has_median_island=False,
                )
            )
    elif code == "J3":
        # Dynamic construction zone junction: arm_index=2 (approx West-bound/South-West entry ~182.9 deg)
        blocked_arm = 2
        blocked_lane = 1  # Outer right inbound lane blocked by orange cones from s=13m..44m
        blocked_s_range = (13.0, 44.0)
        for idx, a in enumerate(seed.arms):
            is_main = idx in seed.main_pair_indices
            arms.append(
                RoadArmSpec(
                    arm_index=idx,
                    angle_deg=float(a["angle_deg"]),
                    road_class="arterial" if is_main else "branch",
                    lanes_per_dir=2,
                    lane_width_m=lane_w,
                    median_width_m=0.4,
                    arm_length_m=66.0,
                    stop_line_dist_m=14.4,
                    crosswalk_dist_m=11.0,
                    crosswalk_depth_m=3.2,
                    sidewalk_width_m=3.0,
                    has_median_island=False,
                )
            )
    else:
        raise ValueError(f"Unknown junction code: {code}")

    # Asphalt deck polygons: arm rectangles + convex core hull linking arm entry corners
    asphalt_polys: List[np.ndarray] = []
    sidewalk_polys: List[np.ndarray] = []
    median_polys: List[np.ndarray] = []
    core_pts: List[np.ndarray] = []
    hull_pts: List[np.ndarray] = []

    for arm in arms:
        hw = arm.half_road_width
        sw = arm.sidewalk_width_m
        s_inner = max(arm.crosswalk_dist_m - arm.crosswalk_depth_m - 0.8, 4.0)
        asphalt_polys.append(_rect_arm_poly(arm, -2.0, arm.arm_length_m, -hw, hw))
        # Left & right raised sidewalks starting outside crosswalk zone
        sidewalk_polys.append(_rect_arm_poly(arm, arm.stop_line_dist_m - 1.0, arm.arm_length_m, hw, hw + sw))
        sidewalk_polys.append(_rect_arm_poly(arm, arm.stop_line_dist_m - 1.0, arm.arm_length_m, -(hw + sw), -hw))
        core_pts.append(arm.arm_to_world(s_inner, -hw - 1.0))
        core_pts.append(arm.arm_to_world(s_inner, hw + 1.0))
        hull_pts.append(arm.arm_to_world(arm.stop_line_dist_m + 0.6, -hw))
        hull_pts.append(arm.arm_to_world(arm.stop_line_dist_m + 0.6, hw))
        hull_pts.append(arm.arm_to_world(arm.crosswalk_dist_m - 0.5 * arm.crosswalk_depth_m, -hw))
        hull_pts.append(arm.arm_to_world(arm.crosswalk_dist_m - 0.5 * arm.crosswalk_depth_m, hw))
        if arm.has_median_island:
            median_polys.append(
                _stadium_median_poly(
                    arm,
                    s_start=arm.median_start_dist_m,
                    s_end=arm.arm_length_m - 1.0,
                    half_width=arm.half_median,
                )
            )

    core_hull = _convex_hull_2d(np.vstack(core_pts))
    asphalt_polys.insert(0, core_hull)
    intersection_hull = _convex_hull_2d(np.vstack(hull_pts))

    # Semantic road markings
    WHITE = (242, 244, 248)
    YELLOW = (232, 186, 48)
    TEMP_YELLOW = (246, 198, 28)
    markings: List[MarkingPolygon] = []

    for arm in arms:
        hw = arm.half_road_width
        hm = arm.half_median
        s_stop = arm.stop_line_dist_m
        s_cw = arm.crosswalk_dist_m
        cw_d = arm.crosswalk_depth_m

        # 1. Edge white solid lines along outer road borders
        for side in (-1.0, 1.0):
            lat = side * (hw - 0.14)
            markings.append(
                MarkingPolygon(
                    vertices_xy=_rect_arm_poly(arm, s_stop, arm.arm_length_m, lat - 0.09, lat + 0.09),
                    semantic_label=int(SemanticLabel.LANE_LINE),
                    rgb=WHITE,
                    phase="always",
                    tag=f"edge_a{arm.arm_index}_{int(side)}",
                    arm_index=arm.arm_index,
                )
            )

        # 2. Double-yellow centerline (or border strips around median island)
        if arm.has_median_island:
            for side in (-1.0, 1.0):
                lat = side * (hm + 0.10)
                markings.append(
                    MarkingPolygon(
                        vertices_xy=_rect_arm_poly(arm, arm.median_start_dist_m + 0.5, arm.arm_length_m, lat - 0.08, lat + 0.08),
                        semantic_label=int(SemanticLabel.LANE_LINE),
                        rgb=YELLOW,
                        phase="always",
                        tag=f"med_line_a{arm.arm_index}_{int(side)}",
                        arm_index=arm.arm_index,
                    )
                )
        else:
            for off in (-0.12, 0.12):
                markings.append(
                    MarkingPolygon(
                        vertices_xy=_rect_arm_poly(arm, s_stop + 0.2, arm.arm_length_m, off - 0.06, off + 0.06),
                        semantic_label=int(SemanticLabel.LANE_LINE),
                        rgb=YELLOW,
                        phase="always",
                        tag=f"center_a{arm.arm_index}_{off:+.2f}",
                        arm_index=arm.arm_index,
                    )
                )

        # 3. Lane dividers inside each direction (solid near stop bar, dashed upstream)
        for direction in ("inbound", "outbound"):
            sgn = 1.0 if direction == "inbound" else -1.0
            for div in range(1, arm.lanes_per_dir):
                lat = sgn * (hm + div * arm.lane_width_m)
                is_blocked_div = (
                    code == "J3"
                    and arm.arm_index == blocked_arm
                    and direction == "inbound"
                    and div == 1
                )
                # Near stop line: solid divider
                s_solid_end = s_stop + 14.0
                markings.append(
                    MarkingPolygon(
                        vertices_xy=_rect_arm_poly(arm, s_stop, s_solid_end, lat - 0.08, lat + 0.08),
                        semantic_label=int(SemanticLabel.LANE_LINE),
                        rgb=WHITE,
                        phase="pre_construction" if is_blocked_div else "always",
                        tag=f"div_solid_a{arm.arm_index}_{direction}_{div}",
                        arm_index=arm.arm_index,
                    )
                )
                # Upstream: dashed dividers (3.5m stripe, 4.0m gap)
                s_cur = s_solid_end + 3.0
                dash_idx = 0
                while s_cur + 3.5 < arm.arm_length_m - 1.0:
                    in_con_span = is_blocked_div and (s_cur < 46.0)
                    markings.append(
                        MarkingPolygon(
                            vertices_xy=_rect_arm_poly(arm, s_cur, s_cur + 3.5, lat - 0.08, lat + 0.08),
                            semantic_label=int(SemanticLabel.LANE_LINE),
                            rgb=WHITE,
                            phase="pre_construction" if in_con_span else "always",
                            tag=f"div_dash_a{arm.arm_index}_{direction}_{div}_{dash_idx}",
                            arm_index=arm.arm_index,
                        )
                    )
                    s_cur += 7.5
                    dash_idx += 1

        # 4. Inbound stop line (full width of inbound carriage)
        markings.append(
            MarkingPolygon(
                vertices_xy=_rect_arm_poly(
                    arm,
                    s_stop - 0.24,
                    s_stop + 0.24,
                    hm + 0.12,
                    hw - 0.12,
                ),
                semantic_label=int(SemanticLabel.STOP_LINE),
                rgb=WHITE,
                phase="always",
                tag=f"stop_a{arm.arm_index}",
                arm_index=arm.arm_index,
            )
        )

        # 5. Zebra crosswalk stripes spanning entire arm width
        stripe_w = 0.48
        stripe_gap = 0.56
        lat_cur = -hw + 0.55
        st_idx = 0
        while lat_cur + stripe_w <= hw - 0.35:
            markings.append(
                MarkingPolygon(
                    vertices_xy=_rect_arm_poly(
                        arm,
                        s_cw - 0.5 * cw_d,
                        s_cw + 0.5 * cw_d,
                        lat_cur,
                        lat_cur + stripe_w,
                    ),
                    semantic_label=int(SemanticLabel.CROSSWALK),
                    rgb=WHITE,
                    phase="always",
                    tag=f"cw_a{arm.arm_index}_{st_idx}",
                    arm_index=arm.arm_index,
                )
            )
            lat_cur += stripe_w + stripe_gap
            st_idx += 1

        # 6. Inbound directional road arrows
        if arm.lanes_per_dir == 3:
            lane_arrows = ["uturn", "through", "right"]
        elif arm.lanes_per_dir == 2:
            lane_arrows = ["left", "through"]
        else:
            lane_arrows = ["through"]
        for l_idx, a_type in enumerate(lane_arrows):
            lat_c = arm.lane_center_offset("inbound", l_idx)
            # Place primary directional arrow 4.4m behind stop bar (GB 5768 standard)
            # so it sits inside 25m-32m local intersection submaps alongside stop bar & crosswalk
            s_arr = s_stop + 4.4
            is_j3_blocked_arrow = (
                code == "J3" and arm.arm_index == blocked_arm and l_idx == blocked_lane
            )
            markings.append(
                MarkingPolygon(
                    vertices_xy=_arrow_poly(arm, s_arr, lat_c, arrow_type=a_type),
                    semantic_label=int(SemanticLabel.ROAD_MARKER),
                    rgb=WHITE,
                    phase="pre_construction" if is_j3_blocked_arrow else "always",
                    tag=f"arrow_a{arm.arm_index}_l{l_idx}_{a_type}",
                    arm_index=arm.arm_index,
                )
            )
            # Upstream repeat arrow for long arterial approaches
            if arm.arm_length_m > 58.0:
                markings.append(
                    MarkingPolygon(
                        vertices_xy=_arrow_poly(arm, s_stop + 28.0, lat_c, arrow_type=a_type),
                        semantic_label=int(SemanticLabel.ROAD_MARKER),
                        rgb=WHITE,
                        phase="pre_construction" if is_j3_blocked_arrow else "always",
                        tag=f"arrow2_a{arm.arm_index}_l{l_idx}_{a_type}",
                        arm_index=arm.arm_index,
                    )
                )

    # Dynamic construction zone (J3): 3D orange cones + yellow temporary diversion line
    cones: List[ConeObstacle] = []
    if code == "J3" and blocked_arm is not None and blocked_s_range is not None:
        arm_c = arms[blocked_arm]
        s_lo, s_hi = blocked_s_range
        # Smooth taper from s=48m into lane 0 bypass: temporary yellow edge ribbons
        # stay clearly separated (>0.75m) from obsolete lane divider (s_left=3.70m) across s=15..38m
        div_pts: List[Tuple[float, float]] = [
            (48.0, 3.60),
            (41.5, 2.75),
            (35.0, 1.85),
            (28.0, 1.75),
            (21.0, 1.75),
            (14.6, 1.85),
        ]
        # Temporary yellow solid diversion boundary ribbons framing open bypass lane 0
        for k in range(len(div_pts) - 1):
            s0, l0 = div_pts[k]
            s1, l1 = div_pts[k + 1]
            p0 = arm_c.arm_to_world(s0, l0 + 1.05)
            p1 = arm_c.arm_to_world(s1, l1 + 1.05)
            dvec = p1 - p0
            dn = dvec / max(float(np.linalg.norm(dvec)), 1e-6)
            perp = np.array([-dn[1], dn[0]]) * 0.14
            markings.append(
                MarkingPolygon(
                    vertices_xy=np.vstack([p0 - perp, p1 - perp, p1 + perp, p0 + perp]),
                    semantic_label=int(SemanticLabel.LANE_LINE),
                    rgb=TEMP_YELLOW,
                    phase="construction",
                    tag=f"temp_diversion_{k}",
                    arm_index=blocked_arm,
                )
            )
            # Second temporary yellow guide marking along inner lane edge
            q0 = arm_c.arm_to_world(s0, l0 - 1.55)
            q1 = arm_c.arm_to_world(s1, l1 - 1.55)
            markings.append(
                MarkingPolygon(
                    vertices_xy=np.vstack([q0 - perp, q1 - perp, q1 + perp, q0 + perp]),
                    semantic_label=int(SemanticLabel.LANE_LINE),
                    rgb=TEMP_YELLOW,
                    phase="construction",
                    tag=f"temp_guide_{k}",
                    arm_index=blocked_arm,
                )
            )
        # 12 orange 3D construction cones protecting the closed lane 1
        cone_coords = [
            (46.0, 6.2),
            (42.5, 5.2),
            (39.0, 4.3),
            (35.5, 3.85),
            (32.0, 3.65),
            (28.5, 3.65),
            (25.0, 3.65),
            (21.5, 3.65),
            (18.0, 3.65),
            (15.0, 3.85),
            (15.0, 5.5),
            (15.0, 6.8),
        ]
        for sc, lc in cone_coords:
            cones.append(ConeObstacle(position_xy=arm_c.arm_to_world(sc, lc), phase="construction"))

    # Procedural 3D buildings (urban canyon high-rises for J2; low-mid urban context for J1/J3)
    buildings: List[BuildingBox] = []
    rng_b = np.random.default_rng(1000 + seed.intersection_id)
    core_clear = max(a.stop_line_dist_m for a in arms) + 3.0
    if code == "J2" and canyon_pair is not None:
        # Extrude tall 20m-48m urban canyon towers along both sides of the 220m arterial corridor
        palettes = [
            ((194, 206, 220), (156, 173, 194)),
            ((206, 212, 218), (170, 180, 192)),
            ((184, 198, 214), (144, 162, 182)),
            ((214, 208, 198), (182, 174, 162)),
        ]
        for a_idx in canyon_pair:
            arm = arms[a_idx]
            yaw = float(np.deg2rad(arm.angle_deg))
            for side in (-1.0, 1.0):
                s_cur = 28.0
                while s_cur < canyon_half_len:
                    b_len = float(rng_b.uniform(14.0, 20.0))
                    b_wid = float(rng_b.uniform(11.0, 16.0))
                    b_h = float(rng_b.uniform(22.0, 48.0))
                    lat = side * (arm.half_road_width + arm.sidewalk_width_m + 0.5 * b_wid + 1.8)
                    c_xy = arm.arm_to_world(s_cur + 0.5 * b_len, lat)
                    if _point_clearance_to_roads(c_xy, arms, core_clear) > 0.5 * min(b_len, b_wid) - 1.5:
                        roof, facade = palettes[int(rng_b.integers(0, len(palettes)))]
                        buildings.append(
                            BuildingBox(
                                center_xy=c_xy,
                                size_lwh=(b_len, b_wid, b_h),
                                yaw_rad=yaw,
                                rgb=roof,
                                facade_rgb=facade,
                            )
                        )
                    s_cur += b_len + float(rng_b.uniform(3.5, 6.0))
    else:
        # Tasteful corner & mid-rise buildings framing J1 and J3 without blocking camera overview
        palettes = [
            ((214, 220, 226), (186, 195, 205)),
            ((220, 216, 208), (192, 186, 176)),
            ((202, 214, 224), (170, 184, 198)),
        ]
        for arm in arms:
            yaw = float(np.deg2rad(arm.angle_deg))
            for side in (-1.0, 1.0):
                for s_pos in (32.0, 52.0):
                    b_len = float(rng_b.uniform(11.0, 15.0))
                    b_wid = float(rng_b.uniform(9.5, 13.0))
                    b_h = float(rng_b.uniform(8.0, 16.5))
                    lat = side * (arm.half_road_width + arm.sidewalk_width_m + 0.5 * b_wid + 3.0)
                    c_xy = arm.arm_to_world(s_pos, lat)
                    if _point_clearance_to_roads(c_xy, arms, core_clear) > 0.5 * max(b_len, b_wid) - 1.0:
                        roof, facade = palettes[int(rng_b.integers(0, len(palettes)))]
                        buildings.append(
                            BuildingBox(
                                center_xy=c_xy,
                                size_lwh=(b_len, b_wid, b_h),
                                yaw_rad=yaw,
                                rgb=roof,
                                facade_rgb=facade,
                            )
                        )

    return ProceduralScene3D(
        seed=seed,
        arms=arms,
        asphalt_polygons_xy=asphalt_polys,
        sidewalk_polygons_xy=sidewalk_polys,
        median_polygons_xy=median_polys,
        median_height_m=0.22,
        sidewalk_height_m=0.18,
        markings=markings,
        buildings=buildings,
        cones=cones,
        intersection_hull_xy=intersection_hull,
        canyon_zone_arm_pair=canyon_pair,
        canyon_half_length_m=canyon_half_len,
        construction_blocked_arm=blocked_arm,
        construction_blocked_lane=blocked_lane,
        construction_s_range=blocked_s_range,
        metadata={
            "scene_code": code,
            "intersection_id": seed.intersection_id,
            "crs": "EPSG:32649",
            "utm_origin_xy": [seed.utm_x, seed.utm_y],
            "median_height_m": 0.22,
            "sidewalk_height_m": 0.18,
            "lane_width_m": lane_w,
        },
    )
