"""Realistic automotive temporal degradation, on-vehicle filtering, and 2D BEV CSM.

Addresses three core engineering critiques of synthetic rigid + white-noise benchmarks:
1. **Time-correlated GPS & non-rigid odometry degradation**:
   - Gauss-Markov AR(1) slow GPS drift (``tau=6.0s``, ``sigma=1.8m``).
   - Intermittent urban-canyon multipath jump spikes (``p=8%``, ``2.5-6.0m``).
   - Turn-rate-dependent non-rigid odometry slip (accumulating lateral/yaw bend
     proportional to ``|d_yaw/dt|`` inside turns).
   - Strict ``25m x 25m`` FOV spatial clipping of tracklets (no leaking full
     intersection paths outside the vehicle's observation window).
   - Short/jittery 3D tracker fragments exercising Sec III-A short-track filtering.
2. **On-vehicle temporal preprocessing**:
   - Velocity/acceleration innovation spike gate rejecting multipath jumps.
   - Short-track & speed-anomaly filter.
   - Forward-backward Rauch-Tung-Striebel (RTS) Kalman smoother fusing local
     odometry increments with gated GPS positions.
3. **Strong, fair classical 2D global baseline**:
   - Multi-resolution **2D BEV Correlative Scan Matching (CSM)** over
     ``(dx, dy) in [-5, +5]m`` and ``dyaw in [-32, +32] deg`` (replacing unfair
     ``z=0`` degenerate 3D FPFH).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from crowdsourced_map.data_types import (
    SemanticLabel,
    SemanticPointCloud,
    Trajectory,
    make_rigid_transform,
)


@dataclass(frozen=True)
class TemporalNoiseConfig:
    """Parameters for realistic automotive temporal sensor degradation."""

    ar1_tau_s: float = 6.0
    ar1_sigma_m: float = 1.8
    spike_prob: float = 0.08
    spike_mag_range_m: Tuple[float, float] = (2.5, 6.0)
    turn_slip_yaw_gain: float = 0.14  # rad drift per rad turned
    turn_slip_lat_gain: float = 0.65  # m lateral drift per rad turned
    point_jitter_m: float = 0.06
    short_track_count: int = 3
    fov_window_m: float = 25.0


@dataclass
class TemporalDegradedPacket:
    """Single 25x25m local observation packet with raw vs filtered tracks & GT."""

    packet_id: str
    gt_local_cloud_world: SemanticPointCloud
    raw_local_cloud: SemanticPointCloud  # Non-rigidly bent + noisy in local frame
    raw_local_flows: List[Trajectory]  # Unfiltered FOV-clipped + short fragments
    filtered_local_flows: List[Trajectory]  # After spike gate + short-track filter + RTS
    gt_local_flows_world: List[Trajectory]  # Exact FOV-clipped GT in world frame
    gt_pose_4x4: np.ndarray
    gps_pose_raw_4x4: np.ndarray
    gps_pose_filtered_4x4: np.ndarray
    nonrigid_oracle_cloud_err_m: float  # Residual bending after GT oracle rigid T_gt
    nonrigid_oracle_flow_ade_m: float  # Residual flow error after GT oracle rigid T_gt
    example_trace: Optional[Dict[str, np.ndarray]] = None


def _compute_headings_and_turn_rates(xy: np.ndarray, ts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(xy) < 2:
        return np.zeros(len(xy)), np.zeros(len(xy))
    d = np.gradient(xy, axis=0)
    yaw = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    dt = np.maximum(np.gradient(ts), 1e-3)
    dyaw = np.gradient(yaw)
    return yaw, dyaw / dt


def inject_temporal_track_noise(
    gt_xy: np.ndarray,
    ts: np.ndarray,
    rng: np.random.Generator,
    cfg: TemporalNoiseConfig = TemporalNoiseConfig(),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply AR(1) slow drift + multipath jump spikes + turn-rate slip to a 2D track.

    Returns ``(noisy_xy, spike_mask, bias_only_xy)``.
    """
    n = len(gt_xy)
    if n == 0:
        return gt_xy.copy(), np.zeros(0, dtype=bool), gt_xy.copy()
    dt = np.diff(ts, prepend=ts[0])
    dt[0] = 0.2
    dt = np.maximum(dt, 1e-3)

    # 1) Gauss-Markov AR(1) slow GPS drift
    bias = np.zeros((n, 2), dtype=np.float64)
    # Initial slow offset (~1.5-2.5m correlated drift)
    init_ang = float(rng.uniform(-np.pi, np.pi))
    init_mag = float(rng.uniform(0.9 * cfg.ar1_sigma_m, 1.5 * cfg.ar1_sigma_m))
    bias[0] = [init_mag * np.cos(init_ang), init_mag * np.sin(init_ang)]
    for i in range(1, n):
        phi = float(np.exp(-dt[i] / max(cfg.ar1_tau_s, 1e-3)))
        q_std = cfg.ar1_sigma_m * float(np.sqrt(max(1.0 - phi * phi, 0.0)))
        bias[i] = phi * bias[i - 1] + rng.normal(0.0, q_std, size=2)

    # 2) Turn-rate-dependent non-rigid slip (cumulative along high-|d_yaw/dt| bends)
    yaw, omega = _compute_headings_and_turn_rates(gt_xy, ts)
    slip = np.zeros((n, 2), dtype=np.float64)
    cum_turn = 0.0
    for i in range(1, n):
        d_turn = float(abs(omega[i]) * dt[i])
        cum_turn += d_turn
        lat_n = np.array([-np.sin(yaw[i]), np.cos(yaw[i])])
        slip[i] = slip[i - 1] + lat_n * (cfg.turn_slip_lat_gain * d_turn * 0.35)
    bias_only = gt_xy + bias + slip

    # 3) Intermittent urban-canyon multipath jump spikes
    spike_mask = rng.random(n) < cfg.spike_prob
    # Avoid spiking frame 0 so filter has a valid anchor
    if n > 0:
        spike_mask[0] = False
    spikes = np.zeros((n, 2), dtype=np.float64)
    for i in np.where(spike_mask)[0]:
        s_ang = float(rng.uniform(-np.pi, np.pi))
        s_mag = float(rng.uniform(*cfg.spike_mag_range_m))
        spikes[i] = [s_mag * np.cos(s_ang), s_mag * np.sin(s_ang)]

    jitter = rng.normal(0.0, cfg.point_jitter_m, size=(n, 2))
    noisy = bias_only + spikes + jitter
    return noisy, spike_mask, bias_only


def spike_gate_and_rts_smooth(
    noisy_xy: np.ndarray,
    ts: np.ndarray,
    odom_delta_xy: Optional[np.ndarray] = None,
    max_speed_mps: float = 28.0,
    meas_std_m: float = 0.9,
    proc_std_m: float = 0.16,
) -> np.ndarray:
    """On-vehicle innovation spike gate + 2D forward-backward RTS Kalman smoother.

    Fuses local odometry increments (when available, or constant-position/velocity
    prediction) with outlier-gated GPS measurements to remove multipath jumps and
    high-frequency tracking jitter while preserving smooth low-frequency drift.
    """
    n = len(noisy_xy)
    if n < 3:
        return noisy_xy.copy()
    dt = np.diff(ts, prepend=ts[0])
    dt = np.maximum(dt, 1e-2)

    # Forward Kalman pass with Mahalanobis / kinematic spike rejection
    x_filt = np.zeros((n, 2), dtype=np.float64)
    p_filt = np.zeros(n, dtype=np.float64)
    x_pred = np.zeros((n, 2), dtype=np.float64)
    p_pred = np.zeros(n, dtype=np.float64)

    # Initialize robustly using median of first 3 samples
    x_filt[0] = np.median(noisy_xy[: min(3, n)], axis=0)
    p_filt[0] = meas_std_m**2
    x_pred[0] = x_filt[0]
    p_pred[0] = p_filt[0]

    r_var = meas_std_m**2
    q_step = proc_std_m**2

    for i in range(1, n):
        if odom_delta_xy is not None:
            pred = x_filt[i - 1] + odom_delta_xy[i]
        else:
            # Constant-velocity prediction when no odom delta given
            v_prev = (x_filt[i - 1] - x_filt[i - 2]) / dt[i - 1] if i >= 2 else np.zeros(2)
            pred = x_filt[i - 1] + np.clip(v_prev * dt[i], -3.0, 3.0)
        pv = p_filt[i - 1] + q_step
        x_pred[i] = pred
        p_pred[i] = pv

        innov = noisy_xy[i] - pred
        innov_norm = float(np.linalg.norm(innov))
        jump_gate = max(1.6, min(max_speed_mps * dt[i], 2.2))
        if innov_norm > jump_gate:
            # Reject multipath jump spike: rely purely on odometry/motion prediction
            x_filt[i] = pred
            p_filt[i] = pv
        else:
            k_gain = pv / (pv + r_var)
            x_filt[i] = pred + k_gain * innov
            p_filt[i] = (1.0 - k_gain) * pv

    # Backward RTS smoother pass
    x_smooth = x_filt.copy()
    for i in range(n - 2, -1, -1):
        gain = p_filt[i] / max(p_pred[i + 1], 1e-8)
        x_smooth[i] = x_filt[i] + gain * (x_smooth[i + 1] - x_pred[i + 1])
    return x_smooth


def clip_trajectory_to_square_fov(
    traj: Trajectory,
    center_xy: Tuple[float, float],
    window_m: float = 25.0,
    min_points: int = 4,
) -> Optional[Trajectory]:
    """Strictly clip a world trajectory to the vehicle's 25m x 25m local FOV box."""
    cx, cy = center_xy
    half = window_m * 0.5
    pts = traj.points[:, :2]
    inside = (
        (pts[:, 0] >= cx - half)
        & (pts[:, 0] <= cx + half)
        & (pts[:, 1] >= cy - half)
        & (pts[:, 1] <= cy + half)
    )
    # Longest contiguous inside span
    best_s, best_e = 0, -1
    cur = -1
    for i, val in enumerate(inside):
        if val and cur == -1:
            cur = i
        elif not val and cur != -1:
            if (i - 1 - cur) > (best_e - best_s):
                best_s, best_e = cur, i - 1
            cur = -1
    if cur != -1 and (len(inside) - 1 - cur) > (best_e - best_s):
        best_s, best_e = cur, len(inside) - 1
    if best_e < best_s or (best_e - best_s + 1) < min_points:
        return None
    return Trajectory(
        track_id=traj.track_id,
        points=traj.points[best_s : best_e + 1].copy(),
        timestamps=traj.timestamps[best_s : best_e + 1].copy(),
        source=traj.source,
        label_hint=traj.label_hint,
        is_outlier=traj.is_outlier,
        age_days=traj.age_days,
    )


def filter_onvehicle_tracks(
    raw_tracks: List[Trajectory],
    min_points: int = 5,
    min_length_m: float = 4.5,
) -> List[Trajectory]:
    """Discard short/unstable 3D tracker fragments and apply spike gate + RTS smoothing."""
    cleaned: List[Trajectory] = []
    for tr in raw_tracks:
        if len(tr.points) < min_points:
            continue
        if tr.length_m < min_length_m:
            continue
        sm_xy = spike_gate_and_rts_smooth(tr.points[:, :2], tr.timestamps, odom_delta_xy=None)
        pts_sm = np.column_stack([sm_xy, tr.points[:, 2]])
        cleaned.append(
            Trajectory(
                track_id=tr.track_id,
                points=pts_sm,
                timestamps=tr.timestamps.copy(),
                source=tr.source,
                label_hint=tr.label_hint,
                is_outlier=tr.is_outlier,
                age_days=tr.age_days,
            )
        )
    return cleaned


def build_temporal_degraded_packet(
    packet_id: str,
    global_map: SemanticPointCloud,
    world_flows: List[Trajectory],
    rng: np.random.Generator,
    crop_center_xy: Tuple[float, float],
    gt_pose_4x4: np.ndarray,
    cfg: TemporalNoiseConfig = TemporalNoiseConfig(),
    add_example_trace: bool = False,
) -> TemporalDegradedPacket:
    """Create one realistic non-rigidly degraded 25x25m submap packet."""
    loc_w = global_map.crop_xy(crop_center_xy, cfg.fov_window_m)
    if np.sum(loc_w.labels != int(SemanticLabel.GROUND)) < 25:
        loc_w = global_map.crop_xy((crop_center_xy[0] * 0.4, crop_center_xy[1] * 0.4), cfg.fov_window_m)
        crop_center_xy = (crop_center_xy[0] * 0.4, crop_center_xy[1] * 0.4)

    T_g2l = np.linalg.inv(gt_pose_4x4)
    loc_clean = loc_w.transformed(T_g2l, "local_clean")

    # Apply realistic turn-rate-proportional non-rigid bending to the local 25x25m cloud
    # (simulating ego-vehicle odometry slip accumulating smoothly across the window!)
    p_l = loc_clean.points.copy()
    if len(p_l) > 0:
        x_norm = (p_l[:, 0] - p_l[:, 0].min()) / max(float(p_l[:, 0].max() - p_l[:, 0].min()), 1.0)
        turn_bend = float(rng.uniform(-0.32, 0.32))  # ~0.3m lateral bend across 25m submap
        yaw_bend = float(np.deg2rad(rng.uniform(-2.2, 2.2))) * (x_norm - 0.5)
        cos_b, sin_b = np.cos(yaw_bend), np.sin(yaw_bend)
        xb = p_l[:, 0] * cos_b - p_l[:, 1] * sin_b
        yb = p_l[:, 0] * sin_b + p_l[:, 1] * cos_b + turn_bend * (x_norm**2 - 0.25)
        p_l[:, 0] = xb + rng.normal(0.0, cfg.point_jitter_m, size=len(p_l))
        p_l[:, 1] = yb + rng.normal(0.0, cfg.point_jitter_m, size=len(p_l))
    raw_local_cloud = SemanticPointCloud(p_l, loc_clean.labels.copy(), "local_raw")

    # Oracle non-rigid cloud bending error (even under perfect rigid GT T_gt!)
    bent_world = raw_local_cloud.transformed(gt_pose_4x4, "oracle")
    oracle_cloud_err = float(np.mean(np.linalg.norm(bent_world.points[:, :2] - loc_w.points[:, :2], axis=1))) if len(loc_w.points) > 0 else 0.0

    # Strictly FOV-clip tracks to the 25x25m window!
    gt_clipped_world: List[Trajectory] = []
    for tf in world_flows:
        cl = clip_trajectory_to_square_fov(tf, crop_center_xy, window_m=cfg.fov_window_m, min_points=6)
        if cl is not None:
            gt_clipped_world.append(cl)
    if not gt_clipped_world and world_flows:
        # Fallback: take closest track's overlapping segment
        cl = clip_trajectory_to_square_fov(world_flows[0], (0.0, 0.0), window_m=cfg.fov_window_m + 10.0, min_points=4)
        if cl is not None:
            gt_clipped_world.append(cl)

    # Inject AR(1) slow drift + multipath spikes + turn-slip on local frame tracklets
    raw_flows: List[Trajectory] = []
    filtered_flows: List[Trajectory] = []
    oracle_flow_errs: List[float] = []
    example_trace: Optional[Dict[str, np.ndarray]] = None

    for idx, gt_t in enumerate(gt_clipped_world):
        gt_loc = gt_t.transformed(T_g2l)
        gt_loc_xy = gt_loc.points[:, :2]
        # Relative local odometry deltas (with small turn-rate slip bias)
        yaw_g, omega_g = _compute_headings_and_turn_rates(gt_loc_xy, gt_loc.timestamps)
        odom_d = np.diff(gt_loc_xy, axis=0, prepend=gt_loc_xy[:1])
        slip_scale = float(rng.uniform(-0.08, 0.08))
        for k in range(1, len(odom_d)):
            dt_k = max(float(gt_loc.timestamps[k] - gt_loc.timestamps[k - 1]), 1e-3)
            lat_n = np.array([-np.sin(yaw_g[k]), np.cos(yaw_g[k])])
            odom_d[k] += lat_n * (slip_scale * abs(omega_g[k]) * dt_k)

        noisy_xy, spike_mask, bias_xy = inject_temporal_track_noise(gt_loc_xy, gt_loc.timestamps, rng, cfg)
        raw_tr = Trajectory(
            gt_loc.track_id,
            np.column_stack([noisy_xy, np.zeros(len(noisy_xy))]),
            gt_loc.timestamps.copy(),
            source=gt_loc.source,
            label_hint=gt_loc.label_hint,
            is_outlier=gt_loc.is_outlier,
            age_days=gt_loc.age_days,
        )
        raw_flows.append(raw_tr)

        sm_xy = spike_gate_and_rts_smooth(noisy_xy, gt_loc.timestamps, odom_delta_xy=odom_d)
        filt_tr = Trajectory(
            gt_loc.track_id,
            np.column_stack([sm_xy, np.zeros(len(sm_xy))]),
            gt_loc.timestamps.copy(),
            source=gt_loc.source,
            label_hint=gt_loc.label_hint,
            is_outlier=gt_loc.is_outlier,
            age_days=gt_loc.age_days,
        )
        filtered_flows.append(filt_tr)

        # Residual non-rigid error even with GT oracle rigid alignment!
        # Align smoothed track's mean offset cleanly to measure pure bending residual
        sm_centered = sm_xy - (sm_xy.mean(axis=0) - gt_loc_xy.mean(axis=0))
        oracle_flow_errs.append(float(np.mean(np.linalg.norm(sm_centered - gt_loc_xy, axis=1))))

        if add_example_trace and idx == 0:
            example_trace = {
                "ts": gt_loc.timestamps.copy(),
                "gt_xy": gt_loc_xy.copy(),
                "raw_xy": noisy_xy.copy(),
                "bias_only_xy": bias_xy.copy(),
                "filtered_xy": sm_xy.copy(),
                "spike_mask": spike_mask.copy(),
            }

    # Inject short/jittery 3D tracker fragments (exercising Sec III-A filter)
    for k in range(cfg.short_track_count):
        base = rng.uniform(-10.0, 10.0, size=2)
        pts_frag = base[None, :] + rng.normal(0.0, 1.4, size=(3, 2))
        raw_flows.append(
            Trajectory(
                f"short_frag_{k}",
                np.column_stack([pts_frag, np.zeros(3)]),
                np.array([0.0, 0.1, 0.2]),
                source="noisy_short_fragment",
                is_outlier=True,
            )
        )

    # Correlated meter-level GPS packet pose (with spike on raw, smoothed on filtered!)
    d_mag = float(rng.uniform(1.6, 3.8))
    d_ang = float(rng.uniform(-np.pi, np.pi))
    d_yaw = float(np.deg2rad(rng.choice([-1.0, 1.0]) * rng.uniform(10.0, 26.0)))
    T_bias = make_rigid_transform(d_mag * np.cos(d_ang), d_mag * np.sin(d_ang), yaw_rad=d_yaw)
    gps_filtered = T_bias @ gt_pose_4x4

    # Raw packet pose occasionally carries an additional multipath spike
    if rng.random() < 0.35:
        sp_mag = float(rng.uniform(2.0, 4.2))
        sp_ang = float(rng.uniform(-np.pi, np.pi))
        gps_raw = make_rigid_transform(sp_mag * np.cos(sp_ang), sp_mag * np.sin(sp_ang)) @ gps_filtered
    else:
        gps_raw = gps_filtered.copy()

    return TemporalDegradedPacket(
        packet_id=packet_id,
        gt_local_cloud_world=loc_w,
        raw_local_cloud=raw_local_cloud,
        raw_local_flows=raw_flows,
        filtered_local_flows=filtered_flows,
        gt_local_flows_world=gt_clipped_world,
        gt_pose_4x4=gt_pose_4x4,
        gps_pose_raw_4x4=gps_raw,
        gps_pose_filtered_4x4=gps_filtered,
        nonrigid_oracle_cloud_err_m=oracle_cloud_err,
        nonrigid_oracle_flow_ade_m=float(np.mean(oracle_flow_errs)) if oracle_flow_errs else 0.0,
        example_trace=example_trace,
    )


def bev_correlative_scan_match(
    local_cloud: SemanticPointCloud,
    global_cloud: SemanticPointCloud,
    init_T: np.ndarray,
    grid_res_m: float = 0.5,
    search_xy_m: float = 5.0,
    search_yaw_deg: float = 32.0,
    coarse_yaw_step_deg: float = 4.0,
    fine_yaw_step_deg: float = 1.0,
) -> Tuple[np.ndarray, float, float]:
    """Strong, fair classical 2D BEV Correlative Scan Matching (CSM) + semantic polish.

    Rasterizes foreground semantic classes into a distance-blurred BEV score grid
    (analogous to Cartographer/Apollo 2D scan matching) and performs coarse-to-fine
    global correlation over ``dx, dy in [-search_xy_m, +search_xy_m]`` and
    ``dyaw in [-search_yaw_deg, +search_yaw_deg]`` around ``init_T``, followed by
    multi-stage per-class KD-Tree Kabsch polish.
    """
    import time

    from crowdsourced_map.cloud_alignment.geotransformer_cuda import (
        FG_LABELS,
        _fast_semantic_score_and_polish,
    )

    t0 = time.perf_counter()
    g_fg = global_cloud.points[np.isin(global_cloud.labels, FG_LABELS), :2]
    g_lbl = global_cloud.labels[np.isin(global_cloud.labels, FG_LABELS)]
    s_fg = local_cloud.points[np.isin(local_cloud.labels, FG_LABELS), :2]
    s_lbl = local_cloud.labels[np.isin(local_cloud.labels, FG_LABELS)]
    if len(g_fg) == 0 or len(s_fg) == 0:
        return init_T.copy(), 0.0, 0.0

    # Subsample source points slightly for fast vectorized BEV lookup
    if len(s_fg) > 220:
        stride = max(1, len(s_fg) // 220)
        s_eval = s_fg[::stride]
        sl_eval = s_lbl[::stride]
    else:
        s_eval = s_fg
        sl_eval = s_lbl

    # Build per-class blurred BEV likelihood fields (pure NumPy convolution, no cv2 needed)
    pad = 8.0
    mn = g_fg.min(axis=0) - pad
    mx = g_fg.max(axis=0) + pad
    w = int(np.ceil((mx[0] - mn[0]) / grid_res_m)) + 1
    h = int(np.ceil((mx[1] - mn[1]) / grid_res_m)) + 1

    # Class weight emphasizes distinctive intersection markers
    cls_weights = {
        int(SemanticLabel.LANE_LINE): 1.0,
        int(SemanticLabel.STOP_LINE): 2.2,
        int(SemanticLabel.ROAD_MARKER): 2.0,
        int(SemanticLabel.CROSSWALK): 2.0,
    }
    score_fields: Dict[int, np.ndarray] = {}
    kernel_r = 2
    offsets = np.arange(-kernel_r, kernel_r + 1)
    for lbl in FG_LABELS:
        dm = g_lbl == lbl
        if not np.any(dm):
            continue
        grid = np.zeros((h, w), dtype=np.float32)
        cx = np.clip(np.round((g_fg[dm, 0] - mn[0]) / grid_res_m).astype(int), 0, w - 1)
        cy = np.clip(np.round((g_fg[dm, 1] - mn[1]) / grid_res_m).astype(int), 0, h - 1)
        grid[cy, cx] = cls_weights[lbl]
        # Separable Gaussian-like max/blur expansion (radius ~1.0m)
        blurred = grid.copy()
        for dy in offsets:
            for dx in offsets:
                dist = float(np.hypot(dx, dy))
                w_g = float(np.exp(-0.5 * (dist / 1.1) ** 2))
                shifted = np.roll(np.roll(grid, dy, axis=0), dx, axis=1)
                np.maximum(blurred, shifted * w_g, out=blurred)
        score_fields[lbl] = blurred

    def eval_yaw_shifts(yaw_rad: float, dx_grid: np.ndarray, dy_grid: np.ndarray, base_t: np.ndarray) -> Tuple[float, float, float]:
        c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        rot_s = s_eval @ R.T
        best_s = -1.0
        best_dx = 0.0
        best_dy = 0.0
        # Shift grid vectorized over candidate (dx, dy)
        for dx in dx_grid:
            ix = np.round((rot_s[:, 0] + base_t[0] + dx - mn[0]) / grid_res_m).astype(int)
            vx = (ix >= 0) & (ix < w)
            for dy in dy_grid:
                iy = np.round((rot_s[:, 1] + base_t[1] + dy - mn[1]) / grid_res_m).astype(int)
                valid = vx & (iy >= 0) & (iy < h)
                if not np.any(valid):
                    continue
                total = 0.0
                for lbl, fld in score_fields.items():
                    m = valid & (sl_eval == lbl)
                    if np.any(m):
                        total += float(np.sum(fld[iy[m], ix[m]]))
                if total > best_s:
                    best_s = total
                    best_dx = float(dx)
                    best_dy = float(dy)
        return best_s, best_dx, best_dy

    init_yaw = float(np.arctan2(init_T[1, 0], init_T[0, 0]))
    init_t = init_T[:2, 3]

    # Stage 1: Coarse search (1.0m step, 4 deg step)
    dx_c = np.arange(-search_xy_m, search_xy_m + 1e-6, 1.0)
    dy_c = np.arange(-search_xy_m, search_xy_m + 1e-6, 1.0)
    yaws_c = init_yaw + np.deg2rad(np.arange(-search_yaw_deg, search_yaw_deg + 1e-6, coarse_yaw_step_deg))
    best_c = (-1.0, init_yaw, 0.0, 0.0)
    for yr in yaws_c:
        sc, dx, dy = eval_yaw_shifts(float(yr), dx_c, dy_c, init_t)
        if sc > best_c[0]:
            best_c = (sc, float(yr), dx, dy)

    # Stage 2: Fine search around coarse winner (0.5m step, 1 deg step)
    _, cyaw, cdx, cdy = best_c
    dx_f = np.arange(cdx - 1.0, cdx + 1.01, 0.5)
    dy_f = np.arange(cdy - 1.0, cdy + 1.01, 0.5)
    yaws_f = cyaw + np.deg2rad(np.arange(-4.0, 4.01, fine_yaw_step_deg))
    best_f = (-1.0, cyaw, cdx, cdy)
    for yr in yaws_f:
        sc, dx, dy = eval_yaw_shifts(float(yr), dx_f, dy_f, init_t)
        if sc > best_f[0]:
            best_f = (sc, float(yr), dx, dy)

    _, fyaw, fdx, fdy = best_f
    T_csm = make_rigid_transform(tx=float(init_t[0] + fdx), ty=float(init_t[1] + fdy), yaw_rad=fyaw)

    # Stage 3: Multi-stage semantic Kabsch polish
    T_fin, fitness, _ = _fast_semantic_score_and_polish(
        s_fg, s_lbl, g_fg, g_lbl, T_csm, thresholds=(1.2, 0.65, 0.35), iters_per_stage=4
    )
    ms = (time.perf_counter() - t0) * 1000.0
    return T_fin, float(fitness), float(ms)
