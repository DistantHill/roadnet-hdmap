"""Non-tautological Ackermann kinematic bicycle trajectory generator.

Vehicles do NOT follow pre-baked Bezier/centerline rails: every trajectory is
integrated step-by-step via a closed-loop kinematic bicycle model with:
- Wheelbase ``L = 2.8 m``, steering cap ``max_steer_deg = 33.0 deg``
  (absolute ``R_min = 4.31 m``; comfort U-turn curvature capped around ``R ≈ 4.8 m``)
- Smooth human lateral tracking variance (``sigma_lat ≈ 0.18 m``, Ornstein-Uhlenbeck)
- Minimum-turning-radius **bulb U-turn geometry** emerging naturally around the
  raised central median island nose in J1
- Dynamic obstacle avoidance around 3D construction cones after trip ``k=21`` in J3
- Configurable illegal lane-cutting ratio & dynamic lead-vehicle 3D occlusion boxes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from crowdsourced_map.data_types import Trajectory
from crowdsourced_map.sd3d_benchmark.procedural_scene import (
    ProceduralScene3D,
    RoadArmSpec,
    VehicleBox,
)


@dataclass(frozen=True)
class AckermannConfig:
    """Kinematic bicycle parameters for passenger vehicles."""

    wheelbase_m: float = 2.8
    max_steer_deg: float = 33.0  # Physical max steer: R_min_abs = 2.8 / tan(33°) = 4.31 m
    comfort_steer_deg: float = 30.25  # Comfort steady turn: R_min_comfort ≈ 4.80 m
    dt_s: float = 0.1
    cruise_speed_mps: float = 8.5
    turn_speed_mps: float = 5.2
    uturn_speed_mps: float = 3.6
    human_lateral_sigma_m: float = 0.18
    lookahead_m: float = 4.2
    max_steps: int = 420

    @property
    def min_turning_radius_abs_m(self) -> float:
        return self.wheelbase_m / float(np.tan(np.deg2rad(self.max_steer_deg)))

    @property
    def max_curvature_inv_m(self) -> float:
        return float(np.tan(np.deg2rad(self.max_steer_deg))) / self.wheelbase_m


@dataclass
class SimulatedTrip:
    """Single vehicle passage with Ackermann pose history & dynamic traffic boxes."""

    trip_index: int
    track_id: str
    phase: str  # "normal" | "construction"
    entry_arm: int
    exit_arm: int
    entry_lane: int
    exit_lane: int
    maneuver: str  # "through" | "left" | "right" | "uturn" | "illegal" | "detour"
    is_illegal: bool
    age_days: float
    poses_xyyaw: np.ndarray  # (T, 3) rear-axle SE(2) poses
    timestamps_s: np.ndarray  # (T,)
    steer_rad: np.ndarray  # (T,)
    curvature_inv_m: np.ndarray  # (T,)
    lead_vehicles: List[VehicleBox] = field(default_factory=list)
    frame_lead_vehicles: List[List[VehicleBox]] = field(default_factory=list)

    def to_trajectory(self, label_hint: str = "") -> Trajectory:
        pts3 = np.column_stack([self.poses_xyyaw[:, :2], np.zeros(len(self.poses_xyyaw))])
        return Trajectory(
            track_id=self.track_id,
            points=pts3,
            timestamps=self.timestamps_s.copy(),
            source="ego",
            label_hint=label_hint or f"A{self.entry_arm}->A{self.exit_arm}:{self.maneuver}",
            is_outlier=self.is_illegal,
            age_days=self.age_days,
        )

    @property
    def max_abs_curvature_inv_m(self) -> float:
        return float(np.max(np.abs(self.curvature_inv_m))) if len(self.curvature_inv_m) else 0.0

    @property
    def min_radius_m(self) -> float:
        k = self.max_abs_curvature_inv_m
        return float(1.0 / k) if k > 1e-6 else float("inf")


def _wrap_angle(ang: float) -> float:
    return float((ang + np.pi) % (2.0 * np.pi) - np.pi)


def _step_pure_pursuit_ackermann(
    start_xy: np.ndarray,
    start_yaw: float,
    guide_waypoints: np.ndarray,
    cfg: AckermannConfig,
    speed_mps: float,
    ou_sigma_m: float,
    rng: np.random.Generator,
    steer_cap_deg: Optional[float] = None,
    clearance_obstacles: Optional[List[Tuple[np.ndarray, float]]] = None,
    lookahead_override_m: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate a kinematic bicycle vehicle tracking rough sparse goals with human weave."""
    x, y, yaw = float(start_xy[0]), float(start_xy[1]), float(start_yaw)
    steer_lim = np.deg2rad(steer_cap_deg if steer_cap_deg is not None else cfg.max_steer_deg)
    lookahead = cfg.lookahead_m if lookahead_override_m is None else lookahead_override_m
    dt = cfg.dt_s
    L = cfg.wheelbase_m

    poses = [[x, y, yaw]]
    steers = [0.0]
    curvs = [0.0]
    lat_noise = 0.0
    rho = 0.90  # Smooth Ornstein-Uhlenbeck human weave autocorrelation
    innov_std = ou_sigma_m * float(np.sqrt(max(1.0 - rho * rho, 1e-6)))
    wp_idx = 0
    goal = guide_waypoints[-1]

    for step in range(cfg.max_steps):
        # Advance sparse guide waypoint index monotonically
        while wp_idx < len(guide_waypoints) - 1:
            if float(np.linalg.norm(guide_waypoints[wp_idx] - np.array([x, y]))) < max(2.6, 0.72 * lookahead):
                wp_idx += 1
            else:
                break

        # Choose target along sparse segment ahead by lookahead
        target = guide_waypoints[wp_idx].copy()
        for k in range(wp_idx, len(guide_waypoints)):
            d = float(np.linalg.norm(guide_waypoints[k] - np.array([x, y])))
            if d >= lookahead:
                target = guide_waypoints[k].copy()
                break
            target = guide_waypoints[k].copy()

        # Apply smooth human lateral tracking variance perpendicular to heading
        lat_noise = rho * lat_noise + float(rng.normal(0.0, innov_std))
        heading_vec = np.array([np.cos(yaw), np.sin(yaw)])
        left_vec = np.array([-heading_vec[1], heading_vec[0]])
        t_noisy = target + lat_noise * left_vec

        # Repulsive clearance push away from median island nose / construction cones
        if clearance_obstacles:
            pos = np.array([x, y])
            for obs_xy, min_clr in clearance_obstacles:
                vec = pos - obs_xy
                dist = float(np.linalg.norm(vec))
                if 1e-4 < dist < min_clr + 1.4:
                    push = (min_clr + 1.4 - dist) / 1.4
                    t_noisy = t_noisy + (vec / dist) * (push * 1.8)

        # Pure pursuit curvature law -> Ackermann steering angle saturation
        dx = float(t_noisy[0] - x)
        dy = float(t_noisy[1] - y)
        alpha = _wrap_angle(float(np.arctan2(dy, dx)) - yaw)
        dist_t = max(float(np.hypot(dx, dy)), 0.8)
        kappa_cmd = 2.0 * float(np.sin(alpha)) / dist_t
        delta_cmd = float(np.arctan(L * kappa_cmd))
        delta = float(np.clip(delta_cmd, -steer_lim, steer_lim))
        kappa = float(np.tan(delta) / L)

        # Smooth front-wheel steering rate limit (180 deg/s)
        max_ddelta = np.deg2rad(180.0) * dt
        prev_delta = steers[-1]
        delta = float(np.clip(delta, prev_delta - max_ddelta, prev_delta + max_ddelta))
        kappa = float(np.tan(delta) / L)

        # Bicycle kinematic Euler-midpoint step
        yaw_mid = yaw + 0.5 * speed_mps * kappa * dt
        x += speed_mps * float(np.cos(yaw_mid)) * dt
        y += speed_mps * float(np.sin(yaw_mid)) * dt
        yaw = _wrap_angle(yaw + speed_mps * kappa * dt)

        poses.append([x, y, yaw])
        steers.append(delta)
        curvs.append(kappa)

        if wp_idx >= len(guide_waypoints) - 1 and float(np.linalg.norm(goal - np.array([x, y]))) < 2.2:
            break

    poses_arr = np.asarray(poses, dtype=np.float64)
    ts_arr = np.arange(len(poses_arr), dtype=np.float64) * dt
    return poses_arr, ts_arr, np.asarray(steers, dtype=np.float64), np.asarray(curvs, dtype=np.float64)


def _plan_sparse_goals_for_maneuver(
    scene: ProceduralScene3D,
    entry_arm: RoadArmSpec,
    exit_arm: RoadArmSpec,
    entry_lane: int,
    exit_lane: int,
    maneuver: str,
    phase: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, np.ndarray, List[Tuple[np.ndarray, float]], float]:
    """Produce sparse entry/via/exit poses (NO pre-baked curve) + obstacle clearance list."""
    s_start = min(entry_arm.arm_length_m - 6.0, 48.0 if scene.seed.code != "J2" else 52.0)
    s_end = min(exit_arm.arm_length_m - 6.0, 46.0 if scene.seed.code != "J2" else 52.0)
    lat_in = entry_arm.lane_center_offset("inbound", entry_lane)
    lat_out = exit_arm.lane_center_offset("outbound", exit_lane)

    p0 = entry_arm.arm_to_world(s_start, lat_in)
    yaw0 = _wrap_angle(float(np.deg2rad(entry_arm.angle_deg)) + np.pi)  # heading inbound (-u)
    p_stop = entry_arm.arm_to_world(entry_arm.stop_line_dist_m, lat_in)
    p_exit_cw = exit_arm.arm_to_world(exit_arm.crosswalk_dist_m + 3.0, lat_out)
    p_end = exit_arm.arm_to_world(s_end, lat_out)

    obstacles: List[Tuple[np.ndarray, float]] = []
    # Add median island nose clearance for U-turns / left turns near median
    for arm in scene.arms:
        if arm.has_median_island:
            nose_c = arm.arm_to_world(arm.median_start_dist_m + arm.half_median, 0.0)
            obstacles.append((nose_c, arm.half_median + 1.05))
            # Keep nose shaft protected too
            for s_m in np.linspace(arm.median_start_dist_m + 2.5, arm.arm_length_m - 4.0, 8):
                obstacles.append((arm.arm_to_world(float(s_m), 0.0), arm.half_median + 0.9))

    lookahead = 4.2
    if maneuver == "uturn":
        # True Bulb-shape U-turn: enter innermost inbound lane 0 (+2.65m), exit innermost outbound lane 0 (-2.65m).
        # Chord span = 5.3m -> naive semicircle radius = 2.65m << R_min = 4.31m (physically infeasible!),
        # so the Ackermann controller swings rightward first and bulges outward around the median nose!
        s_swing = entry_arm.stop_line_dist_m - rng.uniform(5.8, 7.0)
        p_pre = entry_arm.arm_to_world(entry_arm.stop_line_dist_m + 1.5, lat_in + rng.uniform(0.5, 1.0))
        p_bulb_out = entry_arm.arm_to_world(entry_arm.stop_line_dist_m - 2.2, lat_in + rng.uniform(2.6, 3.6))
        p_apex_1 = entry_arm.arm_to_world(s_swing, lat_in + rng.uniform(0.4, 1.2))
        p_apex_2 = entry_arm.arm_to_world(s_swing - 0.8, lat_out - rng.uniform(1.8, 2.7))
        p_rejoin = entry_arm.arm_to_world(entry_arm.stop_line_dist_m + 3.5, lat_out - rng.uniform(0.2, 0.7))
        p_out_mid = entry_arm.arm_to_world(entry_arm.stop_line_dist_m + 18.0, lat_out)
        goals = np.vstack([
            p0,
            entry_arm.arm_to_world(s_start * 0.56, lat_in),
            p_pre,
            p_bulb_out,
            p_apex_1,
            p_apex_2,
            p_rejoin,
            p_out_mid,
            p_end,
        ])
        lookahead = 3.0
    elif maneuver == "detour" and scene.seed.code == "J3" and phase == "construction":
        # Driver starts upstream in outer lane 1 (s=58m), sees 3D cone taper starting at s=46m,
        # and merges smoothly into open lane 0 with strong obstacle clearance!
        p0 = entry_arm.arm_to_world(min(entry_arm.arm_length_m - 4.0, 58.0), lat_in)
        lat_open = entry_arm.lane_center_offset("inbound", 0)
        for cone in scene.active_cones(phase="construction"):
            obstacles.append((cone.position_xy, cone.radius_m + 1.55))
        goals = np.vstack([
            p0,
            entry_arm.arm_to_world(52.5, lat_in - 0.6),
            entry_arm.arm_to_world(45.5, lat_open + 0.25),
            entry_arm.arm_to_world(36.0, lat_open - 0.35),
            entry_arm.arm_to_world(24.0, lat_open - 0.45),
            entry_arm.arm_to_world(entry_arm.stop_line_dist_m + 1.0, lat_open - 0.25),
            0.5 * (entry_arm.arm_to_world(entry_arm.crosswalk_dist_m, lat_open) + p_exit_cw),
            p_exit_cw,
            p_end,
        ])
        lookahead = 4.2
    elif maneuver == "illegal":
        # Illegal cut across junction core / wrong-lane entry-to-exit shortcut
        p_cut = 0.5 * (p_stop + p_exit_cw) + rng.normal(0.0, 1.5, size=2)
        goals = np.vstack([p0, p_stop, p_cut, p_exit_cw, p_end])
        # Illegal cutters ignore median clearance (so topology filters must reject them!)
        obstacles = []
        lookahead = 4.5
    elif maneuver == "through":
        goals = np.vstack([
            p0,
            entry_arm.arm_to_world(0.55 * s_start + 0.45 * entry_arm.stop_line_dist_m, lat_in),
            p_stop,
            0.5 * (p_stop + p_exit_cw),
            p_exit_cw,
            exit_arm.arm_to_world(0.55 * exit_arm.crosswalk_dist_m + 0.45 * s_end, lat_out),
            p_end,
        ])
    elif maneuver == "left":
        p_mid = 0.52 * p_stop + 0.48 * p_exit_cw
        # Slight wide-left apex
        p_mid = p_mid + rng.normal(0.0, 0.35, size=2)
        goals = np.vstack([p0, p_stop, p_mid, p_exit_cw, p_end])
        lookahead = 3.8
    else:  # right
        p_mid = 0.5 * (p_stop + p_exit_cw) + 0.35 * (
            entry_arm.arm_to_world(entry_arm.stop_line_dist_m - 4.0, lat_in + 2.0) - 0.5 * (p_stop + p_exit_cw)
        )
        goals = np.vstack([p0, p_stop, p_mid, p_exit_cw, p_end])
        lookahead = 3.5

    return p0, yaw0, goals, obstacles, lookahead


def generate_junction_trips(
    scene: ProceduralScene3D,
    num_trips: int = 80,
    illegal_ratio: float = 0.05,
    construction_start_trip: int = 21,
    config: AckermannConfig = AckermannConfig(),
    seed: int = 2026,
) -> List[SimulatedTrip]:
    """Generate realistic multi-vehicle Ackermann trips inside a ProceduralScene3D."""
    rng = np.random.default_rng(seed)
    code = scene.seed.code.upper()
    trips: List[SimulatedTrip] = []
    n_illegal = int(round(num_trips * max(0.0, min(illegal_ratio, 0.45))))
    illegal_indices = set(
        rng.choice(np.arange(num_trips), size=min(n_illegal, num_trips), replace=False).tolist()
    ) if n_illegal > 0 else set()

    car_colors = [
        (46, 88, 134),
        (168, 76, 48),
        (58, 118, 96),
        (96, 108, 124),
        (196, 146, 44),
        (114, 72, 118),
    ]

    main0, main1 = scene.seed.main_pair_indices
    br0, br1 = scene.seed.branch_pair_indices

    # Legal maneuver templates tailored per Fuping L1 SD junction
    if code == "J1":
        # Weighted ~6:2 arterial vs branch, plus generous bulb U-turns on arterial arm main0!
        templates = [
            (main0, main1, 1, 1, "through", 14),
            (main1, main0, 1, 1, "through", 14),
            (main0, main0, 0, 0, "uturn", 14),  # Emergent Ackermann Bulb U-turn (inner-to-inner 5.3m chord!)
            (main0, br0, 2, 0, "right", 9),
            (main1, br1, 2, 0, "right", 8),
            (br0, br1, 0, 0, "through", 6),
            (br1, br0, 0, 0, "through", 6),
            (br0, main1, 0, 2, "right", 5),
            (br1, main0, 0, 2, "right", 5),
        ]
    elif code == "J2":
        templates = [
            (main0, main1, 0, 0, "through", 16),
            (main1, main0, 1, 1, "through", 16),
            (main0, br1, 0, 0, "left", 9),
            (main1, br0, 0, 0, "left", 9),
            (br0, br1, 0, 0, "through", 9),
            (br1, br0, 1, 1, "through", 9),
            (main0, br0, 1, 1, "right", 6),
            (main1, br1, 1, 1, "right", 6),
        ]
    else:  # J3 construction zone
        blocked_arm = scene.construction_blocked_arm if scene.construction_blocked_arm is not None else 2
        opp_arm = (blocked_arm + 2) % 4
        side_a = (blocked_arm + 1) % 4
        side_b = (blocked_arm + 3) % 4
        templates = [
            (blocked_arm, opp_arm, 0, 0, "through", 18),
            (blocked_arm, opp_arm, 1, 1, "through", 16),  # Becomes "detour" after k=21!
            (opp_arm, blocked_arm, 0, 0, "through", 12),
            (opp_arm, side_a, 0, 0, "left", 10),
            (side_a, side_b, 0, 0, "through", 10),
            (side_b, side_a, 1, 1, "through", 8),
            (blocked_arm, side_b, 0, 0, "left", 6),
        ]

    # Expand weighted template list deterministically
    pool: List[Tuple[int, int, int, int, str]] = []
    for e_a, x_a, e_l, x_l, m_t, w in templates:
        pool.extend([(e_a, x_a, e_l, x_l, m_t)] * w)

    for idx in range(num_trips):
        trip_num = idx + 1
        phase = "construction" if (code == "J3" and trip_num >= construction_start_trip) else "normal"
        # In J3, trips 1..20 are aged (older pre-construction), trips 21..80 are recent (0..4 days)
        if code == "J3":
            age_days = float(rng.uniform(22.0, 48.0)) if phase == "normal" else float(rng.uniform(0.0, 4.0))
        else:
            age_days = float(rng.uniform(0.0, 5.0))

        is_illegal = idx in illegal_indices
        if is_illegal:
            # Sample across distinct forbidden/illegal lane-cutting movements (sporadic rare violations)
            if code == "J1":
                bad_opts = [(br0, main0, 0, 2), (br1, main1, 0, 2), (main1, main1, 0, 1), (br0, br0, 0, 0)]
                e_a, x_a, e_l, x_l = bad_opts[idx % len(bad_opts)]
            elif code == "J3":
                bad_opts = [
                    (blocked_arm, side_a, 1, 1),
                    (side_a, side_a, 0, 0),
                    (opp_arm, side_b, 1, 0),
                    (side_b, opp_arm, 0, 1),
                    (side_b, side_b, 0, 0),
                    (side_a, blocked_arm, 1, 0),
                    (opp_arm, opp_arm, 1, 1),
                ]
                e_a, x_a, e_l, x_l = bad_opts[(idx * 3) % len(bad_opts)]
            else:
                bad_opts = [(br0, main0, 1, 0), (br1, main1, 1, 0), (main0, main0, 0, 1), (br0, br0, 0, 0)]
                e_a, x_a, e_l, x_l = bad_opts[idx % len(bad_opts)]
            maneuver = "illegal"
            # Give illegal trips mix of recent/sporadic timestamps
            if code != "J3":
                age_days = float(rng.uniform(0.0, 6.0))
        else:
            tpl = pool[idx % len(pool)]
            e_a, x_a, e_l, x_l, maneuver = tpl
            # Ensure J3 pre-construction has valid lane-1 straight trips, post-construction detours around cones!
            if code == "J3" and e_a == scene.construction_blocked_arm and e_l == scene.construction_blocked_lane:
                if phase == "construction":
                    maneuver = "detour"
                    x_l = 0
                else:
                    maneuver = "through"

        entry_arm = scene.arms[e_a]
        exit_arm = scene.arms[x_a]
        p0, yaw0, goals, obstacles, lh = _plan_sparse_goals_for_maneuver(
            scene, entry_arm, exit_arm, e_l, x_l, maneuver, phase, rng
        )
        # Small realistic entry lateral/yaw perturbation (non-tautological!)
        p0_noisy = p0 + rng.normal(0.0, 0.14, size=2)
        yaw0_noisy = _wrap_angle(yaw0 + float(np.deg2rad(rng.normal(0.0, 1.8))))
        spd = (
            config.uturn_speed_mps
            if maneuver == "uturn"
            else (config.turn_speed_mps if maneuver in ("left", "right", "detour") else config.cruise_speed_mps)
        )
        steer_cap = config.comfort_steer_deg if maneuver == "uturn" else config.max_steer_deg

        poses, ts, steers, curvs = _step_pure_pursuit_ackermann(
            p0_noisy,
            yaw0_noisy,
            goals,
            config,
            speed_mps=spd,
            ou_sigma_m=config.human_lateral_sigma_m if not is_illegal else 0.32,
            rng=rng,
            steer_cap_deg=steer_cap,
            clearance_obstacles=obstacles,
            lookahead_override_m=lh,
        )

        # Spawn 1-2 dynamic lead / crossing traffic vehicles for realistic front-camera occlusion
        frame_leads: List[List[VehicleBox]] = []
        lead_offset_steps = int(rng.integers(10, 18))
        has_lead = (idx % 2 == 0)
        lead_color = car_colors[idx % len(car_colors)]
        cross_color = car_colors[(idx + 2) % len(car_colors)]
        lead_boxes_summary: List[VehicleBox] = []
        for t_i in range(len(poses)):
            boxes: List[VehicleBox] = []
            if has_lead and t_i + lead_offset_steps < len(poses):
                lp = poses[t_i + lead_offset_steps]
                vb = VehicleBox(
                    position_xy=lp[:2].copy(),
                    yaw_rad=float(lp[2]),
                    body_rgb=lead_color,
                    vehicle_id=f"lead_{trip_num}",
                )
                boxes.append(vb)
                if t_i == 0:
                    lead_boxes_summary.append(vb)
            # Optional parked/crossing vehicle visible near junction edge
            if t_i % 1 == 0 and idx % 3 == 0:
                ca = scene.arms[(e_a + 1) % 4]
                s_cross = max(ca.stop_line_dist_m + 3.5, 16.0)
                lat_cross = ca.lane_center_offset("inbound", 0)
                cb = VehicleBox(
                    position_xy=ca.arm_to_world(s_cross, lat_cross),
                    yaw_rad=float(np.deg2rad(ca.angle_deg) + np.pi),
                    body_rgb=cross_color,
                    vehicle_id=f"cross_{trip_num}",
                )
                boxes.append(cb)
                if t_i == 0:
                    lead_boxes_summary.append(cb)
            frame_leads.append(boxes)

        trips.append(
            SimulatedTrip(
                trip_index=trip_num,
                track_id=f"{code}_T{trip_num:03d}",
                phase=phase,
                entry_arm=e_a,
                exit_arm=x_a,
                entry_lane=e_l,
                exit_lane=x_l,
                maneuver=maneuver,
                is_illegal=is_illegal,
                age_days=age_days,
                poses_xyyaw=poses,
                timestamps_s=ts,
                steer_rad=steers,
                curvature_inv_m=curvs,
                lead_vehicles=lead_boxes_summary,
                frame_lead_vehicles=frame_leads,
            )
        )
    return trips


def simulate_canyon_corridor_trip(
    scene: ProceduralScene3D,
    config: AckermannConfig = AckermannConfig(),
    seed: int = 2027,
) -> SimulatedTrip:
    """Simulate a 220m full-corridor drive through the J2 oblique urban canyon."""
    assert scene.canyon_zone_arm_pair is not None, "Scene must have canyon_zone_arm_pair"
    rng = np.random.default_rng(seed)
    a_in, a_out = scene.canyon_zone_arm_pair[1], scene.canyon_zone_arm_pair[0]
    arm_in, arm_out = scene.arms[a_in], scene.arms[a_out]
    lat_in = arm_in.lane_center_offset("inbound", 0)
    lat_out = arm_out.lane_center_offset("outbound", 0)

    s_len = scene.canyon_half_length_m - 2.0
    p0 = arm_in.arm_to_world(s_len, lat_in)
    yaw0 = _wrap_angle(float(np.deg2rad(arm_in.angle_deg)) + np.pi)
    goals = np.vstack([
        p0,
        arm_in.arm_to_world(68.0, lat_in),
        arm_in.arm_to_world(28.0, lat_in),
        arm_in.arm_to_world(arm_in.stop_line_dist_m, lat_in),
        0.5 * (
            arm_in.arm_to_world(arm_in.crosswalk_dist_m, lat_in)
            + arm_out.arm_to_world(arm_out.crosswalk_dist_m, lat_out)
        ),
        arm_out.arm_to_world(arm_out.stop_line_dist_m, lat_out),
        arm_out.arm_to_world(42.0, lat_out),
        arm_out.arm_to_world(80.0, lat_out),
        arm_out.arm_to_world(s_len, lat_out),
    ])
    corridor_cfg = AckermannConfig(
        wheelbase_m=config.wheelbase_m,
        max_steer_deg=config.max_steer_deg,
        dt_s=0.12,
        cruise_speed_mps=9.0,
        human_lateral_sigma_m=0.16,
        lookahead_m=5.0,
        max_steps=380,
    )
    poses, ts, steers, curvs = _step_pure_pursuit_ackermann(
        p0, yaw0, goals, corridor_cfg, speed_mps=9.0, ou_sigma_m=0.16, rng=rng, lookahead_override_m=5.0
    )
    # Place 2 lead/oncoming vehicles inside the canyon for realism
    frame_leads: List[List[VehicleBox]] = []
    for t_i in range(len(poses)):
        boxes: List[VehicleBox] = []
        if t_i + 15 < len(poses):
            lp = poses[t_i + 15]
            boxes.append(
                VehicleBox(position_xy=lp[:2].copy(), yaw_rad=float(lp[2]), body_rgb=(54, 96, 146), vehicle_id="canyon_lead")
            )
        # Oncoming vehicle in opposite lane
        s_opp = -80.0 + (t_i * 0.9) % 160.0
        opp_arm = arm_out if s_opp >= 0 else arm_in
        opp_lat = opp_arm.lane_center_offset("inbound", 1)
        opp_yaw = _wrap_angle(float(np.deg2rad(opp_arm.angle_deg)) + np.pi)
        boxes.append(
            VehicleBox(
                position_xy=opp_arm.arm_to_world(abs(s_opp), opp_lat),
                yaw_rad=opp_yaw,
                body_rgb=(176, 82, 52),
                vehicle_id="canyon_oncoming",
            )
        )
        frame_leads.append(boxes)

    return SimulatedTrip(
        trip_index=1,
        track_id="J2_CANYON_EGO",
        phase="normal",
        entry_arm=a_in,
        exit_arm=a_out,
        entry_lane=0,
        exit_lane=0,
        maneuver="through",
        is_illegal=False,
        age_days=0.0,
        poses_xyyaw=poses,
        timestamps_s=ts,
        steer_rad=steers,
        curvature_inv_m=curvs,
        lead_vehicles=frame_leads[0] if frame_leads else [],
        frame_lead_vehicles=frame_leads,
    )
