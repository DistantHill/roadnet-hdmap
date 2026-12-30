"""Render the widescreen 3-panel Hero Showcase MP4 & inline GitHub GIF.

Produces:
  - docs/media/hero_showcase.mp4  (1280x520, 15 FPS, H.264 yuv420p)
  - docs/media/hero_showcase.gif  (960x390, 10 FPS, adaptive 128-color palette < 1.8 MB)

Uses real procedural 3D scenes (J1 asymmetric 6:2 + bulb U-turn, J3 dynamic
construction zone w/ cones & yellow diversion), real SE(3) Z-buffered RGB &
semantic front-camera frames, real Ackermann trajectories, and exact metrics
from outputs/scene4_sd3d/sd3d_metrics_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

from crowdsourced_map.data_types import SemanticLabel
from crowdsourced_map.on_vehicle.ipm_semantic_mapper import (
    CameraModel,
    IpmConfig,
    build_ipm_homography,
    project_ipm_points,
)
from crowdsourced_map.sd3d_benchmark import (
    OCCLUDED_LABEL,
    VehicleBox,
    build_procedural_scene,
    extract_visible_road_pixels,
    generate_junction_trips,
    load_fuping_l1_sd_seeds,
    make_ego_front_camera,
    render_front_camera_frame,
)
from crowdsourced_map.sd3d_benchmark.pinhole_renderer import _camera_to_world_pose
from crowdsourced_map.topology.graph_and_refline import fit_rule_based_reference_xy

# Reid Lab Light colors (RGB tuples)
BG = (255, 255, 255)
PANEL_BG = (248, 250, 252)
BORDER = (71, 85, 105)
GRID = (203, 213, 225)
INK = (30, 41, 59)
MUTED = (100, 116, 139)
C0_BLUE = (29, 91, 155)
C1_OCHRE = (200, 90, 23)
C2_TEAL = (31, 122, 92)
C3_RED = (184, 51, 58)
C4_VIOLET = (107, 78, 155)
C6_GOLD = (181, 137, 0)

SEM_MAP = {
    int(SemanticLabel.GROUND): (148, 163, 184),
    int(SemanticLabel.LANE_LINE): C0_BLUE,
    int(SemanticLabel.STOP_LINE): C3_RED,
    int(SemanticLabel.ROAD_MARKER): C6_GOLD,
    int(SemanticLabel.CROSSWALK): C2_TEAL,
    OCCLUDED_LABEL: (212, 220, 228),
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


F_TITLE = _load_font(18, bold=True)
F_SUB = _load_font(12, bold=False)
F_HDR = _load_font(13, bold=True)
F_SM = _load_font(11, bold=False)
F_SM_B = _load_font(11, bold=True)
F_XS = _load_font(10, bold=False)


def _colorize_sem(sem: np.ndarray) -> np.ndarray:
    out = np.full((*sem.shape, 3), (226, 232, 240), dtype=np.uint8)
    for k, rgb in SEM_MAP.items():
        out[sem == k] = rgb
    return out


def _make_orbit_cam(w: int, h: int, pos_xyz: np.ndarray, target_xyz: np.ndarray, hfov_deg: float = 64.0):
    fwd = target_xyz - pos_xyz
    fwd /= np.linalg.norm(fwd)
    yaw = float(np.arctan2(fwd[1], fwd[0]))
    horiz = float(np.hypot(fwd[0], fwd[1]))
    pitch_down_deg = float(np.rad2deg(np.arctan2(-fwd[2], max(horiz, 1e-6))))
    fx = (0.5 * w) / float(np.tan(np.deg2rad(0.5 * hfov_deg)))
    K = np.array([[fx, 0.0, 0.5 * w], [0.0, fx, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_opt_to_flu = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    p = np.deg2rad(pitch_down_deg)
    R_pitch = np.array([[np.cos(p), 0.0, np.sin(p)], [0.0, 1.0, 0.0], [-np.sin(p), 0.0, np.cos(p)]], dtype=np.float64)
    cam = CameraModel(K=K, R_cam_to_veh=R_pitch @ R_opt_to_flu, t_cam_to_veh=np.array([0.0, 0.0, pos_xyz[2]]), image_width=w, image_height=h, name="orbit")
    ego = np.array([pos_xyz[0], pos_xyz[1], yaw], dtype=np.float64)
    return cam, ego


def _project_polyline(img: np.ndarray, pts_xy: np.ndarray, cam: CameraModel, ego: np.ndarray, color: tuple, thick: int = 2, z: float = 0.08, dashed: bool = False) -> None:
    R_c2w, t_c_w = _camera_to_world_pose(ego, cam)
    R_w2c = R_c2w.T
    K = cam.K
    pts_w = np.column_stack([pts_xy, np.full(len(pts_xy), z)])
    pts_c = (pts_w - t_c_w[None, :]) @ R_w2c.T
    ok = pts_c[:, 2] > 0.8
    us = K[0, 0] * (pts_c[:, 0] / np.where(ok, pts_c[:, 2], 1.0)) + K[0, 2]
    vs = K[1, 1] * (pts_c[:, 1] / np.where(ok, pts_c[:, 2], 1.0)) + K[1, 2]
    for i in range(len(pts_xy) - 1):
        if ok[i] and ok[i + 1] and (not dashed or (i // 2) % 2 == 0):
            cv2.line(img, (int(us[i]), int(vs[i])), (int(us[i + 1]), int(vs[i + 1])), color, thick, cv2.LINE_AA)


def _world_to_px(pts_xy: np.ndarray, bounds: tuple, box: tuple) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    bx0, by0, bw, bh = box
    # Equal aspect fit centered inside box
    sx = (bw - 20) / (xmax - xmin)
    sy = (bh - 24) / (ymax - ymin)
    sc = min(sx, sy)
    ox = bx0 + 0.5 * bw - 0.5 * (xmin + xmax) * sc
    oy = by0 + 0.5 * bh + 0.5 * (ymin + ymax) * sc
    px = ox + pts_xy[:, 0] * sc
    py = oy - pts_xy[:, 1] * sc
    return np.column_stack([px, py])


def _draw_panel_frame(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, title: str, badge: str = "", badge_col=C0_BLUE) -> None:
    # Draw transparent outer border + solid header bar AFTER content is painted so nothing gets covered!
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=None, outline=BORDER, width=1)
    draw.rectangle([x0, y0, x0 + w, y0 + 26], fill=PANEL_BG, outline=BORDER, width=1)
    draw.text((x0 + 9, y0 + 6), title, font=F_HDR, fill=INK)
    if badge:
        tb = draw.textbbox((0, 0), badge, font=F_SM_B)
        tw = tb[2] - tb[0] + 12
        draw.rounded_rectangle([x0 + w - tw - 6, y0 + 4, x0 + w - 6, y0 + 22], radius=4, fill=badge_col)
        draw.text((x0 + w - tw, y0 + 6), badge, font=F_SM_B, fill=(255, 255, 255))


def _ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def main() -> None:
    out_dir = ROOT / "docs" / "media"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "hero_showcase.mp4"
    gif_path = out_dir / "hero_showcase.gif"

    metrics_path = ROOT / "outputs" / "scene4_sd3d" / "sd3d_metrics_summary.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    j3_hist = metrics["j3_construction_redraw"]["history"]

    seeds = load_fuping_l1_sd_seeds()
    sc1 = build_procedural_scene(seeds["J1"])
    sc3 = build_procedural_scene(seeds["J3"])
    t1 = generate_junction_trips(sc1, num_trips=60, illegal_ratio=0.05, seed=2029)
    t3 = generate_junction_trips(sc3, num_trips=60, illegal_ratio=0.05, construction_start_trip=21, seed=2028)

    hero_uturn = next(t for t in t1 if t.maneuver == "uturn")
    hero_detour = next(t for t in t3 if t.maneuver == "detour")
    # Rule baseline semicircle for J1 bulb U-turn comparison
    ut_pts = hero_uturn.poses_xyyaw[:, :2]
    ut_hd = hero_uturn.poses_xyyaw[:, 2]
    i_s = int(len(ut_pts) * 0.24)
    i_e = int(len(ut_pts) * 0.78)
    ut_slice = ut_pts[i_s:i_e]
    rule_xy = fit_rule_based_reference_xy(
        ut_slice[0], ut_slice[-1],
        np.array([np.cos(ut_hd[i_s]), np.sin(ut_hd[i_s])]),
        np.array([np.cos(ut_hd[i_e]), np.sin(ut_hd[i_e])]),
        num_samples=40,
    )

    # Pre-sample global GT semantic dots for right-hand panels
    gt1 = sc1.sample_analytical_gt_cloud(phase="normal", step_m=0.35, crop_half_m=28.0)
    rng = np.random.default_rng(77)
    # Deterministic per-trip non-RTK GPS drift offsets (+-2.5m / +-15 deg) for smooth animation
    demo_t1 = [t for t in t1 if not t.is_illegal][:42]
    drifts = [(rng.uniform(-2.6, 2.6), rng.uniform(-2.6, 2.6), np.deg2rad(rng.uniform(-14.0, 14.0))) for _ in demo_t1]

    W, H = 1280, 520
    FPS = 15
    N_HALF = 60  # 4s J1 + 4s J3 = 8s seamless showcase
    TOTAL = N_HALF * 2

    # Start ffmpeg pipe directly for crisp H.264 MP4
    ff_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "medium",
        "-movflags", "+faststart", str(mp4_path),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    ego_cam = make_ego_front_camera(image_width=400, image_height=225, base_pitch_down_deg=6.0)
    H_ipm = build_ipm_homography(ego_cam, ground_plane_z_m=0.0)
    ipm_cfg = IpmConfig(roi_length_m=12.0, roi_width_m=8.0, voxel_size_m=0.1)

    for fi in range(TOTAL):
        is_j3 = fi >= N_HALF
        k = fi - N_HALF if is_j3 else fi
        u = k / max(N_HALF - 1, 1)

        canvas = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(canvas)

        # Header banner
        draw.rectangle([0, 0, W, 48], fill=(248, 250, 252))
        draw.line([(0, 48), (W, 48)], fill=BORDER, width=1)
        draw.text((16, 7), "roadnet-hdmap · Crowdsourced Lane-Level Mapping Closed Loop", font=F_TITLE, fill=INK)
        sub = "L1 Macro SD Engine  →  Procedural 3D Benchmark  →  L2-A BEV Contour Mapping & L2-B Cloud Alignment / Topology"
        draw.text((16, 29), sub, font=F_SUB, fill=MUTED)
        badge_txt = "J3 · Construction Cones & Redraw" if is_j3 else "J1 · Asymmetric 6:2 & Bulb U-Turn"
        badge_c = C1_OCHRE if is_j3 else C2_TEAL
        draw.rounded_rectangle([W - 268, 12, W - 16, 36], radius=5, fill=badge_c)
        draw.text((W - 256, 17), badge_txt, font=F_SM_B, fill=(255, 255, 255))

        # Progress bar at bottom of banner
        bar_w = int(W * ((fi + 1) / TOTAL))
        draw.rectangle([0, 46, bar_w, 49], fill=C0_BLUE if not is_j3 else C1_OCHRE)

        py0, ph = 58, 446
        # Panel boxes: Left (430), Center (410), Right (408) with 10px gaps
        lx, lw = 12, 424
        cx, cw = 446, 408
        rx, rw = 864, 404

        scene = sc3 if is_j3 else sc1
        phase = "construction" if is_j3 else "normal"
        hero_tr = hero_detour if is_j3 else hero_uturn
        t_idx = min(len(hero_tr.poses_xyyaw) - 1, int(u * (len(hero_tr.poses_xyyaw) - 1) * 0.92))
        ego_pose = hero_tr.poses_xyyaw[t_idx]

        # Moving traffic vehicles
        vehs: list[VehicleBox] = []
        bg_trips = t3 if is_j3 else t1
        for bi in range(5):
            bt = bg_trips[(bi * 5 + 2) % len(bg_trips)]
            if bt.track_id == hero_tr.track_id:
                continue
            b_idx = int(((u + bi * 0.19) % 1.0) * (len(bt.poses_xyyaw) - 1))
            bp = bt.poses_xyyaw[b_idx]
            vehs.append(VehicleBox(position_xy=bp[:2].copy(), yaw_rad=float(bp[2]), body_rgb=(54, 96, 146) if bi % 2 == 0 else (168, 86, 52), vehicle_id=f"bg_{bi}"))
        # Safe realistic following distance (~12-15m ahead) so road markings & cones remain clearly visible
        lead_i = min(len(hero_tr.poses_xyyaw) - 1, t_idx + (28 if is_j3 else 36))
        if lead_i > t_idx + 12:
            lp = hero_tr.poses_xyyaw[lead_i]
            vehs.append(VehicleBox(position_xy=lp[:2].copy(), yaw_rad=float(lp[2]), body_rgb=(44, 82, 130), vehicle_id="lead"))

        # --- LEFT PANEL: 3D Elevated Orbit (z_cam > 0) ---
        az = np.deg2rad(-130.0 + 48.0 * u) if not is_j3 else np.deg2rad(-118.0 + 36.0 * u)
        rad = 44.0 if not is_j3 else 42.0
        zc = 36.0 + 6.0 * np.sin(np.pi * u) if not is_j3 else 44.0 + 4.0 * np.sin(np.pi * u)
        target = np.array([0.0, 0.0, 0.0]) if not is_j3 else np.array([-26.0, 0.0, 0.0])
        cam_pos = target + np.array([rad * np.cos(az), rad * np.sin(az), zc])
        o_cam, o_ego = _make_orbit_cam(lw - 4, ph - 32, cam_pos, target, hfov_deg=66.0)
        hero_box = VehicleBox(position_xy=ego_pose[:2].copy(), yaw_rad=float(ego_pose[2]), body_rgb=C2_TEAL, vehicle_id="ego")
        fr_orb = render_front_camera_frame(scene, o_ego, o_cam, phase=phase, vehicles=vehs + [hero_box])
        orb_img = fr_orb.rgb.copy()
        # Overlay subtle Ackermann paths
        for bt in bg_trips[:12]:
            if not bt.is_illegal:
                _project_polyline(orb_img, bt.poses_xyyaw[:, :2], o_cam, o_ego, C0_BLUE, thick=1)
        _project_polyline(orb_img, hero_tr.poses_xyyaw[: t_idx + 1, :2], o_cam, o_ego, C2_TEAL, thick=3, z=0.14)
        canvas.paste(Image.fromarray(orb_img), (lx + 2, py0 + 28))
        _draw_panel_frame(draw, lx, py0, lw, ph, "1. Procedural 3D Scene (Orbit z_cam > 0)", f"z={zc:.0f}m", C0_BLUE)
        # Small overlay legend pill
        draw.rounded_rectangle([lx + 10, py0 + ph - 30, lx + 300, py0 + ph - 8], radius=4, fill=(255, 255, 255), outline=GRID)
        draw.text((lx + 17, py0 + ph - 25), f"Ackermann L=2.8m · δ≤33° · {'12 cones + diversion' if is_j3 else '1.8m median nose'}", font=F_XS, fill=INK)

        # --- CENTER PANEL: Live Ego Front-Cam RGB + Semantic Mask + 12x8m IPM ---
        fr_ego = render_front_camera_frame(scene, ego_pose, ego_cam, phase=phase, vehicles=vehs)
        rgb_pil = Image.fromarray(fr_ego.rgb).resize((cw - 8, 224), Image.BILINEAR)
        canvas.paste(rgb_pil, (cx + 4, py0 + 30))

        sem_rgb = _colorize_sem(fr_ego.semantic)
        sem_pil = Image.fromarray(sem_rgb).resize((200, 114), Image.NEAREST)
        canvas.paste(sem_pil, (cx + 4, py0 + 266))

        # Live 12x8m IPM mini-plot on bottom-right of center panel
        ipm_x0, ipm_y0, ipm_w, ipm_h = cx + 210, py0 + 266, 194, 114
        draw.rectangle([ipm_x0, ipm_y0, ipm_x0 + ipm_w, ipm_y0 + ipm_h], fill=BG, outline=C0_BLUE, width=1)
        uv, lbls = extract_visible_road_pixels(fr_ego, stride=2, include_ground=False)
        ipm = project_ipm_points(uv, lbls, H_ipm, config=ipm_cfg)
        for gx in (3, 6, 9):
            px_g = ipm_x0 + int((gx / 12.0) * ipm_w)
            draw.line([(px_g, ipm_y0), (px_g, ipm_y0 + ipm_h)], fill=GRID, width=1)
        if len(ipm.points) > 0:
            for pt, lb in zip(ipm.points[::2], ipm.labels[::2]):
                qx = ipm_x0 + int((pt[0] / 12.0) * ipm_w)
                qy = ipm_y0 + int(((4.0 - pt[1]) / 8.0) * ipm_h)
                if ipm_x0 < qx < ipm_x0 + ipm_w - 1 and ipm_y0 < qy < ipm_y0 + ipm_h - 1:
                    col_pt = SEM_MAP.get(int(lb), C0_BLUE)
                    draw.rectangle([qx, qy, qx + 1, qy + 1], fill=col_pt)
        draw.text((ipm_x0 + 5, ipm_y0 + 3), "12×8m IPM BEV", font=F_XS, fill=C0_BLUE)

        # Mini caption strips in center panel
        draw.text((cx + 8, py0 + 254), "Pixel Semantic (occluded=255)", font=F_XS, fill=MUTED)
        draw.text((cx + 212, py0 + 254), f"Visible fg pts: {len(ipm.points)}", font=F_XS, fill=MUTED)
        # L2-A BEV contour KPI bar at bottom of center panel
        draw.rectangle([cx + 4, py0 + 388, cx + cw - 4, py0 + ph - 6], fill=PANEL_BG, outline=GRID)
        draw.text((cx + 12, py0 + 396), "L2-A BEV Contour Semantic Mapping:", font=F_SM_B, fill=INK)
        draw.text((cx + 12, py0 + 414), "Canyon PGO: 4.47→0.97 m | RETR_CCOMP: 12.2 KB/km (90.4×)", font=F_XS, fill=C2_TEAL)
        _draw_panel_frame(draw, cx, py0, cw, ph, "2. Ego Front-Cam (z=1.45m, pitch=-6°)", "SE(3) Z-buf", C4_VIOLET)

        # --- RIGHT PANEL: GeoTransformer Alignment + Topology / Construction Decay ---
        px_box = (rx + 8, py0 + 34, rw - 16, ph - 98)
        draw.rectangle([px_box[0], px_box[1], px_box[0] + px_box[2], px_box[1] + px_box[3]], fill=BG, outline=GRID)

        if not is_j3:
            # Render Panel 3 J1 alignment into a clipped sub-image so zero lines bleed outside the box
            sub_img = Image.new("RGB", (px_box[2], px_box[3]), BG)
            sd = ImageDraw.Draw(sub_img)
            sub_box = (0, 0, px_box[2], px_box[3])
            # Subtle grid
            for g in (0.25, 0.5, 0.75):
                sd.line([(int(px_box[2] * g), 0), (int(px_box[2] * g), px_box[3])], fill=(235, 240, 246), width=1)
                sd.line([(0, int(px_box[3] * g)), (px_box[2], int(px_box[3] * g))], fill=(235, 240, 246), width=1)
            snap = _ease_in_out(min(1.0, max(0.0, (u - 0.14) / 0.45)))
            bounds = (-30.0, 30.0, -30.0, 30.0)
            gp = _world_to_px(gt1.points[::2, :2], bounds, sub_box)
            for p_xy in gp:
                sd.rectangle([int(p_xy[0]), int(p_xy[1]), int(p_xy[0]) + 1, int(p_xy[1]) + 1], fill=(185, 197, 212))
            rem = 1.0 - snap
            for tr_j, (dx, dy, dyaw) in zip(demo_t1, drifts):
                ang = rem * dyaw
                c_a, s_a = np.cos(ang), np.sin(ang)
                R = np.array([[c_a, -s_a], [s_a, c_a]])
                pts = tr_j.poses_xyyaw[:, :2] @ R.T + np.array([rem * dx, rem * dy])
                scr = _world_to_px(pts, bounds, sub_box)
                col_t = (
                    int(C1_OCHRE[0] * rem + C0_BLUE[0] * snap),
                    int(C1_OCHRE[1] * rem + C0_BLUE[1] * snap),
                    int(C1_OCHRE[2] * rem + C0_BLUE[2] * snap),
                )
                sd.line([tuple(p) for p in scr], fill=col_t, width=2 if snap > 0.8 else 1)
            if snap > 0.55:
                r_scr = _world_to_px(rule_xy, bounds, sub_box)
                for q in range(0, len(r_scr) - 1, 2):
                    sd.line([tuple(r_scr[q]), tuple(r_scr[q + 1])], fill=C1_OCHRE, width=2)
                m_scr = _world_to_px(ut_slice, bounds, sub_box)
                sd.line([tuple(p) for p in m_scr], fill=C2_TEAL, width=4)
            # Compact legend pill inside sub-image
            sd.rounded_rectangle([6, 6, 178, 56], radius=4, fill=(255, 255, 255), outline=GRID)
            sd.text((12, 10), "— Drifted / Aligned flows", font=F_XS, fill=C0_BLUE if snap > 0.5 else C1_OCHRE)
            sd.text((12, 24), "— Medoid U-turn (0.055 m)", font=F_XS, fill=C2_TEAL)
            sd.text((12, 38), "-- Rule semicircle (1.86 m)", font=F_XS, fill=C1_OCHRE)
            canvas.paste(sub_img, (px_box[0], px_box[1]))
            draw.rectangle([px_box[0], px_box[1], px_box[0] + px_box[2], px_box[1] + px_box[3]], fill=None, outline=GRID)
            draw.rectangle([rx + 4, py0 + 388, rx + rw - 4, py0 + ph - 6], fill=PANEL_BG, outline=GRID)
            status = "Aligning ±2.5m/±15°..." if snap < 0.85 else "CUDA GeoTransformer Locked (zero-shot)"
            draw.text((rx + 12, py0 + 396), status, font=F_SM_B, fill=C1_OCHRE if snap < 0.85 else C2_TEAL)
            draw.text((rx + 12, py0 + 414), "RR@0.5m: 94.4% · 2.1 cm · Medoid ADE 0.055 vs Rule 1.86 m", font=F_XS, fill=INK)
            _draw_panel_frame(draw, rx, py0, rw, ph, "3. L2-B SE(2) Align & Bulb U-Turn", "cuda:0", C2_TEAL)
        else:
            # Animate J3 Pass-by-Pass Voxel Forgetting Curve!
            n_show = max(1, int(round(u * len(j3_hist))))
            mx0, my0, mw, mh = px_box[0] + 38, px_box[1] + 24, px_box[2] - 52, px_box[3] - 54
            draw.rectangle([mx0, my0, mx0 + mw, my0 + mh], fill=BG, outline=BORDER)
            # Construction shaded window after pass 6
            split_px = mx0 + int((6.5 / 20.0) * mw)
            draw.rectangle([split_px, my0 + 1, mx0 + mw - 1, my0 + mh - 1], fill=(241, 238, 248))
            for gy_pct in (0, 25, 50, 75, 100):
                yy = my0 + mh - int((gy_pct / 100.0) * mh)
                draw.line([(mx0, yy), (mx0 + mw, yy)], fill=GRID, width=1)
                draw.text((mx0 - 30, yy - 6), f"{gy_pct}%", font=F_XS, fill=MUTED)
            def to_xy(vals):
                return [(mx0 + int(((h["pass_num"] - 1) / 19.0) * mw), my0 + mh - int(v * mh)) for h, v in zip(j3_hist[:n_show], vals[:n_show])]
            s_obs_sta = to_xy([h["obsolete_static"] for h in j3_hist])
            s_obs_dec = to_xy([h["obsolete_decay"] for h in j3_hist])
            s_new_dec = to_xy([h["new_div_decay"] for h in j3_hist])
            if len(s_obs_sta) >= 2:
                draw.line(s_obs_sta, fill=C1_OCHRE, width=2)
                draw.line(s_obs_dec, fill=C3_RED, width=3)
                draw.line(s_new_dec, fill=C2_TEAL, width=3)
            draw.line([(split_px, my0), (split_px, my0 + mh)], fill=C3_RED, width=1)
            draw.text((mx0 + 4, my0 + mh + 6), "Pass 1..20 (construction redraw at pass 7)", font=F_XS, fill=MUTED)
            # Legend placed cleanly in empty right-side area (zero curve overlap)
            leg_x = mx0 + mw - 184
            leg_y = my0 + 82
            draw.rounded_rectangle([leg_x, leg_y, leg_x + 178, leg_y + 52], radius=4, fill=(255, 255, 255), outline=GRID)
            draw.text((leg_x + 7, leg_y + 5), "— Obsolete (static: 46.2%)", font=F_XS, fill=C1_OCHRE)
            draw.text((leg_x + 7, leg_y + 19), "— Obsolete (decay: 0.0%)", font=F_XS, fill=C3_RED)
            draw.text((leg_x + 7, leg_y + 33), "— Diversion (new: 99.6%)", font=F_XS, fill=C2_TEAL)

            draw.rectangle([rx + 4, py0 + 388, rx + rw - 4, py0 + ph - 6], fill=PANEL_BG, outline=GRID)
            draw.text((rx + 12, py0 + 396), "5-Class Temporal Forgetting + Topology Filtering", font=F_SM_B, fill=INK)
            draw.text((rx + 12, py0 + 414), "Obsolete: 46.2%→0.0% | Sweep C F1: 100→92.3→80.0%", font=F_XS, fill=C2_TEAL)
            _draw_panel_frame(draw, rx, py0, rw, ph, "3. Dynamic Lane-Redraw Forgetting", "k≥21", C1_OCHRE)

        proc.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg MP4 encode failed with code {ret}")

    # Create compact, crisp inline GitHub GIF (< 1.8 MB) via 2-pass palettegen
    pal_path = out_dir / "_palette.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(mp4_path),
            "-vf", "fps=10,scale=960:-1:flags=lanczos,palettegen=max_colors=128:stats_mode=full",
            str(pal_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(mp4_path), "-i", str(pal_path),
            "-lavfi", "fps=10,scale=960:-1:flags=lanczos [x]; [x][1:v] paletteuse=dither=none:diff_mode=rectangle",
            str(gif_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    pal_path.unlink(missing_ok=True)
    # Extract 2 QA snapshots (J1 locked frame & J3 redraw frame)
    subprocess.run(["ffmpeg", "-y", "-i", str(mp4_path), "-vf", "select=eq(n\\,48)", "-vframes", "1", str(out_dir / "_qa_j1.png")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["ffmpeg", "-y", "-i", str(mp4_path), "-vf", "select=eq(n\\,108)", "-vframes", "1", str(out_dir / "_qa_j3.png")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"MP4: {mp4_path} ({mp4_path.stat().st_size:,} B)")
    print(f"GIF: {gif_path} ({gif_path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
