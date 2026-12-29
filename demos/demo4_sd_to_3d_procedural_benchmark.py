"""Demo 4 (Scheme A): Real L1 SD -> Procedural 3D Roamable Benchmark -> L2 Closed Loop.

Generates:
1. Binary glTF 2.0 3D scene meshes (j1_asymmetric_uturn.glb, j2_oblique_canyon.glb,
   j3_construction_zone.glb)
2. Offline zero-CDN interactive 3D WebGL viewer (sd3d_roam_viewer.html)
3. Full L2 metrics JSON (sd3d_metrics_summary.json) running L2-A BEV contour
   mapping & localization, L2-B CUDA SemanticGeoTransformer registration, and
   trajectory topology extraction plus 3 controllable degradation knob sweeps
4. Four publication-grade 220 DPI Reid Lab Light figures (fig_p2_1..4.png)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon as MplPolygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from crowdsourced_map.data_types import SemanticLabel
from crowdsourced_map.on_vehicle.ipm_semantic_mapper import (
    IpmConfig,
    build_ipm_homography,
    project_ipm_points,
)
from crowdsourced_map.sd3d_benchmark.ackermann_traffic import (
    generate_junction_trips,
)
from crowdsourced_map.sd3d_benchmark.closed_loop_eval import (
    run_benchmark_knob_sweeps,
    run_j1_geotrans_topology,
    run_j2_canyon_roadmap,
    run_j3_construction_redraw,
)
from crowdsourced_map.sd3d_benchmark.gltf_and_viewer import (
    export_offline_roam_viewer_html,
    export_scene_glb,
    validate_glb_bytes,
)
from crowdsourced_map.sd3d_benchmark.pinhole_renderer import (
    OCCLUDED_LABEL,
    RenderedFrame,
    extract_visible_road_pixels,
    make_ego_front_camera,
    render_front_camera_frame,
)
from crowdsourced_map.sd3d_benchmark.procedural_scene import (
    ProceduralScene3D,
    VehicleBox,
    build_procedural_scene,
    load_fuping_l1_sd_seeds,
)

# Reid Lab Light unified scientific palette (portable across Windows & Linux)
PALETTE = {
    "C0": "#1D5B9B",  # Deep Steel Blue (primary / nominal)
    "C1": "#C85A17",  # Burnt Ochre (Before / baseline)
    "C2": "#1F7A5C",  # Deep Teal-Green (After / fixed / ours)
    "C3": "#B8333A",  # Muted Crimson (fault / illegal / hard limit)
    "C4": "#6B4E9B",  # Slate Violet (tertiary / shaded window)
    "C5": "#2B8A9E",  # Muted Cyan-Teal (secondary reference)
    "C6": "#B58900",  # Ochre Gold (WARN / marker / diversion)
    "C7": "#64748B",  # Neutral Slate
}


def apply_reid_lab_light() -> None:
    """Apply unified pure-white Reid Lab Light style verbatim (Windows & Linux safe)."""
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "figure.edgecolor": "#FFFFFF",
        "figure.titlesize": 12.2,
        "figure.titleweight": "bold",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "#FFFFFF",
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.85,
        "axes.labelcolor": "#1E293B",
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.titlepad": 6.0,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.6,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "text.color": "#1E293B",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Microsoft YaHei", "Noto Sans CJK SC"],
        "font.size": 8.5,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.2,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.94,
        "legend.fontsize": 7.4,
        "legend.borderpad": 0.4,
        "axes.unicode_minus": False,
    })


def _semantic_to_rgb(sem: np.ndarray) -> np.ndarray:
    """Colorize 5-class semantic mask + occluded objects in cohesive Reid Lab Light tones."""
    h, w = sem.shape
    out = np.full((h, w, 3), [226, 232, 240], dtype=np.uint8)  # sky / occluded bg
    out[sem == int(SemanticLabel.GROUND)] = [148, 163, 184]
    out[sem == int(SemanticLabel.LANE_LINE)] = [29, 91, 155]
    out[sem == int(SemanticLabel.STOP_LINE)] = [184, 51, 58]
    out[sem == int(SemanticLabel.ROAD_MARKER)] = [181, 137, 0]
    out[sem == int(SemanticLabel.CROSSWALK)] = [31, 122, 92]
    out[sem == OCCLUDED_LABEL] = [212, 220, 228]
    return out


def _add_extruded_poly_3d(ax, poly_xy: np.ndarray, z0: float, z1: float, top_col, side_col, alpha: float = 1.0) -> None:
    top = [np.column_stack([poly_xy, np.full(len(poly_xy), z1)])]
    ax.add_collection3d(Poly3DCollection(top, facecolors=top_col, edgecolors="none", alpha=alpha, zorder=2))
    walls = []
    n = len(poly_xy)
    for i in range(n):
        a, b = poly_xy[i], poly_xy[(i + 1) % n]
        walls.append(np.array([[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], [a[0], a[1], z1]]))
    ax.add_collection3d(Poly3DCollection(walls, facecolors=side_col, edgecolors="none", alpha=alpha, zorder=2))


def _add_box_3d(ax, cx: float, cy: float, l: float, w: float, z0: float, z1: float, yaw: float, top_col, side_col, alpha: float = 0.92) -> None:
    hl, hw = 0.5 * l, 0.5 * w
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = np.array([c, s]), np.array([-s, c])
    ctr = np.array([cx, cy])
    poly = np.vstack([ctr - hl * u - hw * v, ctr + hl * u - hw * v, ctr + hl * u + hw * v, ctr - hl * u + hw * v])
    _add_extruded_poly_3d(ax, poly, z0, z1, top_col, side_col, alpha=alpha)


def _draw_scene_3d_elevated(ax, scene: ProceduralScene3D, trips, hero_phase: str = "normal", range_m: float = 48.0) -> None:
    """Render elevated Z-up 3D bird's-eye view (camera strictly above ground z_cam > 0)."""
    # Light ground pad
    gp = np.array([[-range_m, -range_m], [range_m, -range_m], [range_m, range_m], [-range_m, range_m]])
    ax.add_collection3d(Poly3DCollection([np.column_stack([gp, np.full(4, -0.08)])], facecolors="#E8ECE7", edgecolors="#CBD5E1", linewidths=0.4))

    for poly in scene.asphalt_polygons_xy:
        p = np.clip(poly, -range_m, range_m)
        ax.add_collection3d(Poly3DCollection([np.column_stack([p, np.zeros(len(p))])], facecolors="#525A64", edgecolors="none"))
    for poly in scene.sidewalk_polygons_xy:
        p = np.clip(poly, -range_m, range_m)
        _add_extruded_poly_3d(ax, p, 0.0, 0.35, "#D2D7DF", "#AEB6C2", alpha=0.96)
    for poly in scene.median_polygons_xy:
        p = np.clip(poly, -range_m, range_m)
        _add_extruded_poly_3d(ax, p, 0.0, 0.72, "#7BA076", "#9AA3B0", alpha=1.0)
    for mk in scene.active_markings(phase=hero_phase):
        if np.max(np.abs(mk.vertices_xy)) > range_m + 4:
            continue
        p = np.clip(mk.vertices_xy, -range_m, range_m)
        col = tuple(c / 255.0 for c in mk.rgb)
        ax.add_collection3d(Poly3DCollection([np.column_stack([p, np.full(len(p), 0.14)])], facecolors=[col], edgecolors="none"))
    for b in scene.buildings:
        if np.linalg.norm(b.center_xy) > range_m - 2:
            continue
        _add_box_3d(ax, b.center_xy[0], b.center_xy[1], b.size_lwh[0], b.size_lwh[1], 0.0, min(b.size_lwh[2], 14.0), b.yaw_rad,
                    tuple(c / 255.0 for c in b.rgb), tuple(c / 255.0 for c in b.facade_rgb), alpha=0.68)
    for cn in scene.active_cones(phase=hero_phase):
        _add_box_3d(ax, cn.position_xy[0], cn.position_xy[1], 0.9, 0.9, 0.0, 1.4, 0.0, "#EC6216", "#D95312", alpha=1.0)

    # Sample Ackermann trajectories
    uturn_drawn = False
    for tr in trips[:28]:
        pts = tr.poses_xyyaw[:, :2]
        m = (np.abs(pts[:, 0]) <= range_m) & (np.abs(pts[:, 1]) <= range_m)
        if np.sum(m) < 4:
            continue
        if tr.is_illegal:
            ax.plot(pts[m, 0], pts[m, 1], np.full(np.sum(m), 0.45), color=PALETTE["C3"], lw=1.3, ls="--", alpha=0.9)
        elif tr.maneuver == "uturn":
            ax.plot(pts[m, 0], pts[m, 1], np.full(np.sum(m), 0.55), color=PALETTE["C2"], lw=1.8 if not uturn_drawn else 0.9, alpha=0.95 if not uturn_drawn else 0.45)
            uturn_drawn = True
        else:
            ax.plot(pts[m, 0], pts[m, 1], np.full(np.sum(m), 0.35), color=PALETTE["C0"], lw=0.75, alpha=0.45)

    ax.set_xlim(-range_m, range_m)
    ax.set_ylim(-range_m, range_m)
    ax.set_zlim(0.0, 22.0)
    ax.set_box_aspect((1.0, 1.0, 0.32))
    # Camera strictly above ground (elev=40 deg > 0, Z-up!)
    ax.view_init(elev=40, azim=-118)
    ax.set_xlabel("X (m)", labelpad=1, fontsize=7.5)
    ax.set_ylabel("Y (m)", labelpad=1, fontsize=7.5)
    ax.set_zlabel("Z (m)", labelpad=-1, fontsize=7.5)
    ax.tick_params(labelsize=6.8, pad=0)
    ax.xaxis.pane.set_facecolor((0.97, 0.98, 0.99, 0.9))
    ax.yaxis.pane.set_facecolor((0.95, 0.97, 0.98, 0.9))
    ax.zaxis.pane.set_facecolor((0.99, 0.99, 1.0, 0.95))
    ax.grid(True, color="#CBD5E1", alpha=0.45, linewidth=0.4)


def _render_elevated_3d_birdseye_zbuf(
    scene: ProceduralScene3D,
    trips,
    hero_phase: str = "normal",
    width: int = 760,
    height: int = 560,
) -> np.ndarray:
    """Render crisp elevated bird's-eye 3D view (z_cam=56m > 0) via exact SE(3) Z-buffer + overlaid Ackermann tracks."""
    import cv2
    from crowdsourced_map.sd3d_benchmark.pinhole_renderer import _camera_to_world_pose
    from crowdsourced_map.on_vehicle.ipm_semantic_mapper import CameraModel

    # Elevated perspective camera strictly above ground: pos=(-36, -34, 48), looking down toward (0, 0, 0)
    cam_pos = np.array([-34.0, -32.0, 46.0], dtype=np.float64)
    target = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    yaw = float(np.arctan2(fwd[1], fwd[0]))
    horiz = float(np.hypot(fwd[0], fwd[1]))
    pitch_down_deg = float(np.rad2deg(np.arctan2(-fwd[2], horiz)))

    fx = (0.5 * width) / float(np.tan(np.deg2rad(34.0)))
    K = np.array([[fx, 0.0, 0.5 * width], [0.0, fx, 0.5 * height], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_opt_to_flu = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    p = np.deg2rad(pitch_down_deg)
    R_pitch = np.array([[np.cos(p), 0.0, np.sin(p)], [0.0, 1.0, 0.0], [-np.sin(p), 0.0, np.cos(p)]], dtype=np.float64)
    cam = CameraModel(K=K, R_cam_to_veh=R_pitch @ R_opt_to_flu, t_cam_to_veh=np.array([0.0, 0.0, cam_pos[2]]),
                      image_width=width, image_height=height, name="birdseye_3d")
    ego_pose = np.array([cam_pos[0], cam_pos[1], yaw], dtype=np.float64)
    # Include a couple of traffic vehicles driving through the junction for 3D richness!
    vehs = []
    for tr in trips[:6]:
        idx = min(len(tr.poses_xyyaw) - 1, int(len(tr.poses_xyyaw) * 0.45))
        vp = tr.poses_xyyaw[idx]
        vehs.append(VehicleBox(position_xy=vp[:2].copy(), yaw_rad=float(vp[2]), body_rgb=(48, 88, 138), vehicle_id=tr.track_id))
    fr = render_front_camera_frame(scene, ego_pose, cam, phase=hero_phase, vehicles=vehs)
    img = fr.rgb.copy()

    # Project Ackermann trajectories through exact same SE(3) Z-buffered camera (BGR conversion for cv2)
    R_c2w, t_c_w = _camera_to_world_pose(ego_pose, cam)
    R_w2c = R_c2w.T

    def draw_track(pts_xy: np.ndarray, rgb_col: Tuple[int, int, int], thick: int, dashed: bool = False) -> None:
        pts_w = np.column_stack([pts_xy, np.full(len(pts_xy), 0.08)])
        pts_c = (pts_w - t_c_w[None, :]) @ R_w2c.T
        ok = pts_c[:, 2] > 1.0
        if np.sum(ok) < 2:
            return
        us = (K[0, 0] * (pts_c[:, 0] / np.where(ok, pts_c[:, 2], 1.0)) + K[0, 2])
        vs = (K[1, 1] * (pts_c[:, 1] / np.where(ok, pts_c[:, 2], 1.0)) + K[1, 2])
        for k in range(len(pts_xy) - 1):
            if not (ok[k] and ok[k + 1]):
                continue
            if dashed and (k // 2) % 2 == 1:
                continue
            cv2.line(img, (int(round(us[k])), int(round(vs[k]))), (int(round(us[k + 1])), int(round(vs[k + 1]))),
                     rgb_col, thickness=thick, lineType=cv2.LINE_AA)

    for tr in trips[:26]:
        if tr.is_illegal:
            continue
        col = (31, 122, 92) if tr.maneuver == "uturn" else (29, 91, 155)
        draw_track(tr.poses_xyyaw[:, :2], col, thick=3 if tr.maneuver == "uturn" else 2)
    for tr in trips:
        if tr.is_illegal:
            draw_track(tr.poses_xyyaw[:, :2], (184, 51, 58), thick=3, dashed=True)
            break
    return img


def plot_fig_p2_1(
    scene_j1: ProceduralScene3D,
    scene_j3: ProceduralScene3D,
    j1_trips,
    j3_frame: RenderedFrame,
    out_path: Path,
) -> None:
    """fig_p2_1_sd_to_3d_procedural_roam.png (18.4 x 5.6 in, 4 panels)."""
    apply_reid_lab_light()
    fig = plt.figure(figsize=(18.4, 5.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1.25, 1.15, 1.15], wspace=0.22)

    # Panel (a): Real Fuping L1 SD Skeleton Seed (IID 599) + Turn-Evidence Rays + Rule Card
    ax_a = fig.add_subplot(gs[0, 0])
    seed = scene_j1.seed
    for r in seed.turn_evidence_rays_local:
        bxy = r["before_xy"]
        mxy = r["mid_xy"]
        axy = r["after_xy"]
        ax_a.plot([bxy[0], mxy[0], axy[0]], [bxy[1], mxy[1], axy[1]], color=PALETTE["C7"], alpha=0.28, lw=0.7)
    for arm in scene_j1.arms:
        u = arm.unit_along
        col = PALETTE["C0"] if arm.road_class == "arterial" else PALETTE["C1"]
        lw = 3.2 if arm.road_class == "arterial" else 2.0
        ax_a.annotate("", xy=(u[0] * 54, u[1] * 54), xytext=(0, 0),
                      arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, mutation_scale=11))
        a_info = seed.arms[arm.arm_index]
        ax_a.text(u[0] * 59, u[1] * 59, f"A{arm.arm_index} {arm.angle_deg:.0f}°\n({a_info['vehicle_count']}v)",
                  ha="center", va="center", fontsize=6.4, color=col, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=col, lw=0.7, alpha=0.94))
    ax_a.scatter([0], [0], s=65, color=PALETTE["C3"], zorder=6, edgecolor="#FFFFFF", lw=1.0)
    rule_txt = (
        f"artifacts/44 IID {seed.intersection_id}\n"
        f"UTM ({seed.utm_x:.0f}, {seed.utm_y:.0f})\n"
        f"Ratio: {seed.main_vehicle_count}:{seed.branch_vehicle_count} ({seed.main_branch_vehicle_ratio:.2f}×)\n"
        f"6-lane (1.8m med) / 2-lane"
    )
    ax_a.text(0.03, 0.97, rule_txt, transform=ax_a.transAxes, fontsize=6.1,
              va="top", ha="left", bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec="#94A3B8", lw=0.75))
    ax_a.set_xlim(-74, 74)
    ax_a.set_ylim(-74, 74)
    ax_a.set_aspect("equal")
    ax_a.set_xlabel("Local East dX (m)")
    ax_a.set_ylabel("Local North dY (m)")
    ax_a.set_title("(a) Real Fuping L1 SD Seed & Rule Card")

    # Panel (b): Elevated 3D Bird's-Eye Z-Buffered Render (z_cam = 46m > 0, zero painter artifact!)
    ax_b = fig.add_subplot(gs[0, 1])
    bird_rgb = _render_elevated_3d_birdseye_zbuf(scene_j1, j1_trips, hero_phase="normal")
    ax_b.imshow(bird_rgb)
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    for sp in ax_b.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(1.0)
    ax_b.set_title("(b) Procedural 3D J1 (z_cam=46m > 0, +Z Up)")
    leg_b = [
        Line2D([0], [0], color=PALETTE["C0"], lw=1.6, label="Ackermann legal"),
        Line2D([0], [0], color=PALETTE["C2"], lw=2.2, label="Bulb U-turn"),
        Line2D([0], [0], color=PALETTE["C3"], lw=1.5, ls="--", label="Illegal cut"),
        Patch(facecolor="#8EA886", label="Median (0.22m)"),
    ]
    ax_b.legend(handles=leg_b, loc="lower left", fontsize=6.1, ncol=2, frameon=True)

    # Panel (c): Simulated Ego Front-Camera 3D RGB Frame (J3 detour w/ lead vehicle + orange cones!)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.imshow(j3_frame.rgb)
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    for sp in ax_c.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(1.0)
    ax_c.text(0.02, 0.03, "Camera Sensor Viewport (640×360, z=1.45m, pitch=-6°)\nJ3 Construction: 3D Cones + Lead Vehicle + Yellow Diversion",
              transform=ax_c.transAxes, fontsize=6.0, color="#1E293B",
              bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#64748B", alpha=0.90, lw=0.7))
    ax_c.set_title("(c) Ego Front-Cam 3D RGB Frame")

    # Panel (d): Pixel Semantic Segmentation + Inset 12x8m IPM Projection Check
    ax_d = fig.add_subplot(gs[0, 3])
    sem_rgb = _semantic_to_rgb(j3_frame.semantic)
    ax_d.imshow(sem_rgb)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    for sp in ax_d.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(1.0)
    leg_d = [
        Patch(facecolor="#1D5B9B", label="lane_line"),
        Patch(facecolor="#B8333A", label="stop_line"),
        Patch(facecolor="#B58900", label="arrow"),
        Patch(facecolor="#1F7A5C", label="crosswalk"),
        Patch(facecolor="#D4DCE4", edgecolor="#94A3B8", label="occluded (255)"),
    ]
    ax_d.legend(handles=leg_d, loc="upper right", fontsize=5.8, ncol=2, frameon=True)

    # Compact inset positioned cleanly in top-left sky area so road semantics stay unobstructed!
    inset = ax_d.inset_axes([0.02, 0.56, 0.36, 0.39])
    H_nom = build_ipm_homography(j3_frame.camera, ground_plane_z_m=0.0)
    uv, lbls = extract_visible_road_pixels(j3_frame, stride=2, include_ground=False)
    ipm = project_ipm_points(uv, lbls, H_nom, config=IpmConfig(roi_length_m=12.0, roi_width_m=8.0))
    inset.set_facecolor("#FFFFFF")
    cmap_lbl = {1: PALETTE["C0"], 2: PALETTE["C3"], 3: PALETTE["C6"], 4: PALETTE["C2"]}
    if len(ipm.points) > 0:
        cols = [cmap_lbl.get(int(l), PALETTE["C7"]) for l in ipm.labels]
        inset.scatter(ipm.points[:, 0], ipm.points[:, 1], c=cols, s=1.4, alpha=0.88)
    inset.set_xlim(0, 12)
    inset.set_ylim(-4, 4)
    inset.set_title("12×8m IPM BEV", fontsize=5.8, pad=2, fontweight="bold")
    inset.tick_params(labelsize=5.0, pad=1)
    for sp in inset.spines.values():
        sp.set_edgecolor("#1D5B9B")
        sp.set_linewidth(0.85)
    ax_d.set_title("(d) Semantic Mask & 12×8m IPM Check")

    fig.suptitle("Scheme A: Real L1 SD Seeds → Procedural 3D Urban Intersections → Consistent 3D Front-Camera Sensor", y=1.01, fontsize=11.6, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig_p2_2(
    j2_res: Dict[str, object],
    j3_res: Dict[str, object],
    out_path: Path,
) -> None:
    """fig_p2_2_roadmap_3d_cam_closed_loop.png (18.4 x 5.6 in, 4 panels)."""
    apply_reid_lab_light()
    fig, axes = plt.subplots(1, 4, figsize=(18.4, 5.6))
    fig.subplots_adjust(wspace=0.28)

    m2 = j2_res["metrics"]
    a2 = j2_res["artifacts"]
    m3 = j3_res["metrics"]
    a3 = j3_res["artifacts"]

    # Panel (a): 3D Front-Cam Semantic IPM Observation Frame (J2 oblique canyon hero)
    ax = axes[0]
    hero_fr: RenderedFrame = a2["hero_frame"]
    H_nom = build_ipm_homography(hero_fr.camera, ground_plane_z_m=0.0)
    uv, lbls = extract_visible_road_pixels(hero_fr, stride=2, include_ground=False)
    ipm = project_ipm_points(uv, lbls, H_nom, config=IpmConfig(roi_length_m=12.0, roi_width_m=8.0))
    cmap_lbl = {1: PALETTE["C0"], 2: PALETTE["C3"], 3: PALETTE["C6"], 4: PALETTE["C2"]}
    if len(ipm.points) > 0:
        ax.scatter(ipm.points[:, 0], ipm.points[:, 1], c=[cmap_lbl.get(int(l), PALETTE["C7"]) for l in ipm.labels], s=5.0, alpha=0.82)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-4.2, 4.2)
    ax.set_aspect("equal")
    ax.set_xlabel("Ego Forward X (m)")
    ax.set_ylabel("Ego Lateral Y (m)")
    ax.set_title("(a) 3D-Cam 12×8m IPM Frame (J2)")
    leg_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["C0"], markersize=5, label="lane_line"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["C2"], markersize=5, label="crosswalk"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["C3"], markersize=5, label="stop_line"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["C6"], markersize=5, label="arrow"),
    ]
    ax.legend(handles=leg_a, loc="upper right", fontsize=6.6)
    ax.text(0.03, 0.04, f"Visible fg pts: {len(ipm.points)}\nPitch jitter: 0.0° | Occluded: masked",
            transform=ax.transAxes, fontsize=6.6, bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))

    # Panel (b): 220m Urban Canyon PGO Trajectory & Error Reduction
    ax = axes[1]
    gt_p = a2["gt_poses"]
    od_p = a2["odom_poses"]
    pg_p = a2["pgo_poses"]
    c_mask = a2["canyon_mask"]
    if np.any(c_mask):
        cm_pts = gt_p[c_mask, :2]
        ax.scatter(cm_pts[:, 0], cm_pts[:, 1], s=58, color=PALETTE["C4"], alpha=0.14, label="GNSS-blocked canyon")
    ax.plot(gt_p[:, 0], gt_p[:, 1], color=PALETTE["C7"], lw=2.2, ls="-", label="3D GT trajectory")
    ax.plot(od_p[:, 0], od_p[:, 1], color=PALETTE["C1"], lw=1.6, ls="--", label=f"Odom ({m2['pgo_rmse_odom_canyon_m']:.2f} m)")
    ax.plot(pg_p[:, 0], pg_p[:, 1], color=PALETTE["C2"], lw=1.7, label=f"PGO ({m2['pgo_rmse_opt_canyon_m']:.2f} m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("World East X (m)")
    ax.set_ylabel("World North Y (m)")
    ax.set_title("(b) 220m Oblique Canyon PGO (J2)")
    ax.legend(loc="best", fontsize=6.5)

    # Panel (c): 0.1m Voxel & RETR_CCOMP Decompressed Map vs Analytical 3D GT
    ax = axes[2]
    gt_sw = a2["gt_swath"]
    dec = a2["decomp_cloud"]
    ax.scatter(gt_sw.points[::3, 0], gt_sw.points[::3, 1], s=2.2, color=PALETTE["C7"], alpha=0.32, label="3D Analytical GT")
    dec_fg = dec.points[dec.labels != int(SemanticLabel.GROUND)]
    dec_l = dec.labels[dec.labels != int(SemanticLabel.GROUND)]
    if len(dec_fg) > 0:
        ax.scatter(dec_fg[::2, 0], dec_fg[::2, 1], s=2.5, c=[cmap_lbl.get(int(l), PALETTE["C0"]) for l in dec_l[::2]], alpha=0.88, label="RETR_CCOMP decoded")
    ax.set_xlim(-28, 28)
    ax.set_ylim(-28, 28)
    ax.set_aspect("equal")
    ax.set_xlabel("World East X (m)")
    ax.set_ylabel("World North Y (m)")
    ax.set_title("(c) 0.1m Voxel → RETR_CCOMP Map")
    stat_c = (
        f"Rate: {m2['kb_per_km']:.1f} KB/km ({m2['compression_ratio_vs_f32']:.1f}×)\n"
        f"Contours: {m2['contour_count']} (holes: {m2['hole_contour_count']})\n"
        f"IoU (0.2m): {m2['voxel_iou_decompressed']:.3f} | F1: {m2['voxel_f1_decompressed']:.3f}\n"
        f"EKF Lat Err: {m2['loc_icp_ekf']['mean_y_m']:.3f} m"
    )
    ax.text(0.03, 0.03, stat_c, transform=ax.transAxes, fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#94A3B8", alpha=0.93))
    ax.legend(loc="upper right", fontsize=6.4, markerscale=2.0)

    # Panel (d): Dynamic Construction Lane-Redraw Pass-by-Pass Voxel Forgetting (J3)
    ax = axes[3]
    hist = m3["history"]
    xs = [h["pass_num"] for h in hist]
    obs_dec = [h["obsolete_decay"] * 100.0 for h in hist]
    obs_sta = [h["obsolete_static"] * 100.0 for h in hist]
    new_dec = [h["new_div_decay"] * 100.0 for h in hist]
    split_x = m3["pre_construction_passes"] + 0.5
    ax.axvspan(split_x, max(xs) + 0.5, color=PALETTE["C4"], alpha=0.12, label="Cones & yellow redraw")
    ax.axvline(split_x, color=PALETTE["C3"], ls="--", lw=1.1)
    ax.plot(xs, obs_sta, color=PALETTE["C1"], ls="--", marker="s", ms=3.2, label="Obsolete line (no decay)")
    ax.plot(xs, obs_dec, color=PALETTE["C3"], marker="o", ms=3.4, label="Obsolete line (decay 0.45)")
    ax.plot(xs, new_dec, color=PALETTE["C2"], marker="^", ms=3.6, label="New diversion (decay 0.45)")
    ax.set_ylim(-4, 108)
    ax.set_xlabel("Vehicle Pass Index")
    ax.set_ylabel("Line Recall vs Phase GT (%)")
    ax.set_title("(d) J3 Construction Voxel Forgetting")
    ax.text(0.03, 0.04,
            f"Final obsolete: {m3['obsolete_final_static']*100:.0f}% → {m3['obsolete_final_decay']*100:.0f}%\n"
            f"EKF Lat Err: {m3['ekf_mean_lat_err_static_m']:.3f} → {m3['ekf_mean_lat_err_decay_m']:.3f} m",
            transform=ax.transAxes, fontsize=6.4, bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#94A3B8", alpha=0.93))
    ax.legend(loc="center left", fontsize=6.2, bbox_to_anchor=(0.01, 0.54))

    fig.suptitle("L2-A BEV Contour Semantic Mapping & Localization on Procedural 3D Front-Camera Streams (J2 Canyon & J3 Redraw)", y=1.01, fontsize=11.4, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig_p2_3(
    j1_res: Dict[str, object],
    out_path: Path,
) -> None:
    """fig_p2_3_geotrans_ackermann_topology.png (18.4 x 5.6 in, 4 panels)."""
    apply_reid_lab_light()
    fig, axes = plt.subplots(1, 4, figsize=(18.4, 5.6))
    fig.subplots_adjust(wspace=0.28)

    m1 = j1_res["metrics"]
    a1 = j1_res["artifacts"]
    global_map = a1["global_map"]
    g_fg = global_map.points[global_map.labels != int(SemanticLabel.GROUND)]

    # Panel (a): Drifted multi-vehicle 3D-camera submaps (raw GPS +-2.5m / +-15 deg)
    ax = axes[0]
    ax.scatter(g_fg[::2, 0], g_fg[::2, 1], s=1.4, color=PALETTE["C7"], alpha=0.25, label="Global 50×50m ref")
    for fl in a1["aligned_flows"]["raw_gps"][:28]:
        ax.plot(fl.points[:, 0], fl.points[:, 1], color=PALETTE["C1"], alpha=0.45, lw=0.9)
    gps_s = m1["alignment"]["raw_gps"]
    ax.text(0.03, 0.03, f"Drift: ±2.5m / ±15°\nMedian t_err: {gps_s['median_trans_err_m']:.2f} m\nRR@1m/10°: {gps_s['rr_10m_10deg']*100:.1f}%\nTopo F1: {gps_s['topo_enhanced_f1']:.3f}",
            transform=ax.transAxes, fontsize=6.5, bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#94A3B8", alpha=0.93))
    ax.set_xlim(-34, 34)
    ax.set_ylim(-34, 34)
    ax.set_aspect("equal")
    ax.set_xlabel("World East X (m)")
    ax.set_ylabel("World North Y (m)")
    ax.set_title("(a) Raw Drifted 3D-Cam Flows (J1)")

    # Panel (b): CUDA GeoTransformer Aligned Static Markings + Pulled Flows
    ax = axes[1]
    best_key = "geotransformer" if "geotransformer" in a1["aligned_flows"] else "semantic_icp"
    best_lbl = "CUDA GeoTransformer" if best_key == "geotransformer" else "Semantic ICP"
    ax.scatter(g_fg[::2, 0], g_fg[::2, 1], s=1.4, color=PALETTE["C7"], alpha=0.28, label="Global ref")
    # Overlay aligned static semantic submap clouds
    al_pts = np.vstack([c.points for c in a1["aligned_clouds"][best_key][:10] if len(c.points) > 0])
    ax.scatter(al_pts[::4, 0], al_pts[::4, 1], s=1.6, color=PALETTE["C0"], alpha=0.45, label="Aligned 3D-cam pts")
    for fl in a1["aligned_flows"][best_key][:32]:
        ax.plot(fl.points[:, 0], fl.points[:, 1], color=PALETTE["C2"], alpha=0.48, lw=0.85)
    bs = m1["alignment"][best_key]
    dev_str = m1["geo_device"] if best_key == "geotransformer" else "cpu"
    ax.text(0.03, 0.03, f"{best_lbl} ({dev_str})\nMedian t_err: {bs['median_trans_err_m']:.2f} m | r: {bs['median_rot_err_deg']:.2f}°\nRR@1m/10°: {bs['rr_10m_10deg']*100:.1f}%\nLat: {bs['mean_latency_ms']:.1f} ms | VRAM: {bs['peak_vram_mib']:.1f} MiB",
            transform=ax.transAxes, fontsize=6.2, bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#94A3B8", alpha=0.93))
    ax.set_xlim(-34, 34)
    ax.set_ylim(-34, 34)
    ax.set_aspect("equal")
    ax.set_xlabel("World East X (m)")
    ax.set_ylabel("World North Y (m)")
    ax.set_title(f"(b) {best_lbl} Aligned")
    ax.legend(loc="upper right", fontsize=6.2, markerscale=2.5)

    # Panel (c): Heading MeanShift + Support/Time-Decay Topology Graph (A_mn)
    ax = axes[2]
    topo_info = a1["topo_by_method"][best_key]
    poly = topo_info["polygon"]
    graph = topo_info["graph"]
    ax.scatter(g_fg[::3, 0], g_fg[::3, 1], s=1.0, color="#CBD5E1", alpha=0.55)
    pv = np.vstack([poly.vertices_xy, poly.vertices_xy[0]])
    ax.plot(pv[:, 0], pv[:, 1], color=PALETTE["C4"], lw=1.6, ls="--", label="Intersection Polygon")
    for e_i, edge in enumerate(graph.edges):
        med_t = graph.medoid_trajectories[edge]
        ax.plot(med_t.points[:, 0], med_t.points[:, 1], color=PALETTE["C0"], lw=1.5, alpha=0.9, label="Active A_mn edge" if e_i == 0 else None)
    if len(graph.start_nodes_xy) > 0:
        ax.scatter(graph.start_nodes_xy[:, 0], graph.start_nodes_xy[:, 1], s=36, marker="o", color=PALETTE["C2"], edgecolor="#FFFFFF", lw=0.6, zorder=6, label="Start node S")
    if len(graph.end_nodes_xy) > 0:
        ax.scatter(graph.end_nodes_xy[:, 0], graph.end_nodes_xy[:, 1], s=38, marker="s", color=PALETTE["C1"], edgecolor="#FFFFFF", lw=0.6, zorder=6, label="End node E")
    ax.text(0.03, 0.03, f"Edges: {topo_info['num_edges']} (S={topo_info['num_start_nodes']}, E={topo_info['num_end_nodes']})\nPrecision: {bs['topo_enhanced_precision']:.3f}\nRecall: {bs['topo_enhanced_recall']:.3f} | F1: {bs['topo_enhanced_f1']:.3f}",
            transform=ax.transAxes, fontsize=6.4, bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#94A3B8", alpha=0.93))
    ax.set_xlim(-28, 28)
    ax.set_ylim(-28, 28)
    ax.set_aspect("equal")
    ax.set_xlabel("World East X (m)")
    ax.set_ylabel("World North Y (m)")
    ax.set_title("(c) Heading MeanShift Topology (A_mn)")
    ax.legend(loc="upper right", fontsize=6.0)

    # Panel (d): Emergent Ackermann Bulb U-Turn Medoid vs Rigid Rule Semicircle
    ax = axes[3]
    uturn_clip = a1["uturn_clip"]
    med_t = a1["medoid_aligned"]
    gt_med = a1["gt_kinematic_median"]
    rule_xy = a1["rule_xy"]
    for ut in uturn_clip:
        ax.plot(ut.points[:, 0], ut.points[:, 1], color=PALETTE["C7"], lw=0.8, alpha=0.38)
    ax.plot(gt_med.points[:, 0], gt_med.points[:, 1], color="#1E293B", lw=2.2, ls=":", label="Kinematic median GT")
    ax.plot(med_t.points[:, 0], med_t.points[:, 1], color=PALETTE["C2"], lw=2.4, label=f"Medoid (ADE {m1['bulb_uturn']['medoid_ade_m']:.2f} m)")
    ax.plot(rule_xy[:, 0], rule_xy[:, 1], color=PALETTE["C1"], lw=2.0, ls="--", label=f"Rule spline (ADE {m1['bulb_uturn']['rule_ade_m']:.2f} m)")
    all_u = np.vstack([med_t.points[:, :2], rule_xy, gt_med.points[:, :2]])
    pad = 4.5
    ax.set_xlim(all_u[:, 0].min() - pad, all_u[:, 0].max() + pad)
    ax.set_ylim(all_u[:, 1].min() - pad, all_u[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("World East X (m)")
    ax.set_ylabel("World North Y (m)")
    ax.set_title("(d) Emergent Ackermann Bulb U-Turn")
    ack = m1["ackermann_check"]
    ax.text(0.03, 0.03,
            f"L={ack['wheelbase_m']}m, δ≤{ack['max_steer_deg']:.0f}°, R_min={ack['observed_min_radius_m']:.2f}m\n"
            f"Bulb swing: Medoid {m1['bulb_uturn']['medoid_bulge_m']:.2f}m vs Rule {m1['bulb_uturn']['rule_bulge_m']:.2f}m",
            transform=ax.transAxes, fontsize=6.2, bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#94A3B8", alpha=0.93))
    ax.legend(loc="upper right", fontsize=6.2)

    fig.suptitle("L2-B Cloud SE(2) Submap Registration & Multi-Trip Intersection Topology on 3D-Camera Submaps (J1)", y=1.01, fontsize=11.4, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig_p2_4(
    sweeps: Dict[str, object],
    out_path: Path,
) -> None:
    """fig_p2_4_custom_benchmark_knob_sweeps.png (18.0 x 5.2 in, 3 panels)."""
    apply_reid_lab_light()
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Sweep A — Camera Pitch Jitter x Paint Wear -> L2-A Voxel IoU & Lat Error
    ax = axes[0]
    sa = sweeps["sweep_a_pitch_wear"]
    wear_vals = sorted({r["paint_wear"] for r in sa})
    colors_w = [PALETTE["C0"], PALETTE["C6"], PALETTE["C3"]]
    ax_r = ax.twinx()
    ax_r.grid(False)
    for idx, w in enumerate(wear_vals):
        sub = sorted([r for r in sa if r["paint_wear"] == w], key=lambda r: r["pitch_jitter_deg"])
        xs = [r["pitch_jitter_deg"] for r in sub]
        ious = [r["voxel_iou"] for r in sub]
        lats = [r["mean_lat_err_m"] for r in sub]
        ax.plot(xs, ious, color=colors_w[idx], marker="o", lw=1.9, label=f"IoU (wear {int(w*100)}%)")
        ax_r.plot(xs, lats, color=colors_w[idx], marker="^", ls="--", lw=1.2, alpha=0.75, label=f"Lat err (wear {int(w*100)}%)")
    ax.set_xlabel("Camera Pitch Jitter σ_pitch (deg)")
    ax.set_ylabel("BEV Contour 0.2m Voxel IoU (solid)", color=PALETTE["C0"])
    ax_r.set_ylabel("ICP+EKF Mean Lateral Error (m, dashed)", color=PALETTE["C7"])
    ax.set_ylim(0.0, 1.02)
    ax_r.set_ylim(0.0, max(0.35, max(r["mean_lat_err_m"] for r in sa) * 1.25))
    ax.set_title("(a) Sweep A: Pitch Jitter × Paint Wear")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1[:3] + [Line2D([0], [0], color="#475569", lw=1.5, label="Solid: IoU"),
                        Line2D([0], [0], color="#475569", ls="--", lw=1.2, label="Dashed: Lat err")],
              l1[:3] + ["Solid: IoU", "Dashed: Lat err"], loc="lower left", fontsize=6.5, ncol=2)

    # Panel (b): Sweep B — Non-RTK GPS Drift -> RR@1m/10° & Downstream Topology F1
    ax = axes[1]
    sb = sweeps["sweep_b_gps_drift"]
    xs = [r["gps_drift_m"] for r in sb]
    has_geo = "geotransformer_rr_1m" in sb[0]
    ax.plot(xs, [r["raw_gps_rr_1m"] * 100 for r in sb], color=PALETTE["C7"], marker="s", ls=":", lw=1.7, label="Raw GPS RR@1m/10°")
    ax.plot(xs, [r["semantic_icp_rr_1m"] * 100 for r in sb], color=PALETTE["C1"], marker="^", ls="--", lw=1.8, label="Semantic ICP RR@1m/10°")
    if has_geo:
        ax.plot(xs, [r["geotransformer_rr_1m"] * 100 for r in sb], color=PALETTE["C2"], marker="o", lw=2.2, label="CUDA GeoTrans RR@1m/10°")
        ax.plot(xs, [r["geotransformer_topo_f1"] * 100 for r in sb], color=PALETTE["C0"], marker="D", ls="-.", lw=1.7, label="CUDA GeoTrans Topo F1")
    ax.plot(xs, [r["semantic_icp_topo_f1"] * 100 for r in sb], color=PALETTE["C6"], marker="v", ls="-.", lw=1.4, label="ICP Topo F1")
    ax.set_xlabel("Non-RTK GPS Translation Drift ±Δt (m)")
    ax.set_ylabel("Registration Recall / Topology F1 (%)")
    ax.set_ylim(-3, 112)
    ax.set_title("(b) Sweep B: GPS Drift Robustness (J1)")
    ax.legend(loc="center right", fontsize=6.1, bbox_to_anchor=(0.99, 0.56))

    # Panel (c): Sweep C — Illegal Trip Ratio + Construction Redraw -> Vanilla vs Ours
    ax = axes[2]
    sc = sweeps["sweep_c_illegal_construction"]
    xs = [r["illegal_ratio"] * 100 for r in sc]
    ax.plot(xs, [r["vanilla_precision"] * 100 for r in sc], color=PALETTE["C1"], marker="s", ls="--", lw=1.8, label="Position-Only Baseline Precision")
    ax.plot(xs, [r["vanilla_f1"] * 100 for r in sc], color=PALETTE["C3"], marker="^", ls="--", lw=1.6, label="Position-Only Baseline F1")
    ax.plot(xs, [r["ours_precision"] * 100 for r in sc], color=PALETTE["C2"], marker="o", lw=2.2, label="Ours (Heading+Sup+Decay) Precision")
    ax.plot(xs, [r["ours_f1"] * 100 for r in sc], color=PALETTE["C0"], marker="D", lw=2.0, label="Ours (Heading+Sup+Decay) F1")
    ax.set_xlabel("Illegal Lane-Cutting Trip Ratio (%)")
    ax.set_ylabel("Active-Phase Topology Score (%)")
    ax.set_ylim(25, 108)
    ax.set_title("(c) Sweep C: Illegal Trips + Redraw (J3)")
    ax.legend(loc="lower left", fontsize=6.4)

    fig.suptitle("Controlled 3D Benchmark Degradation Knob Sweeps Across BEV Contour Map, SE(2) Alignment & Topology Modules", y=1.01, fontsize=11.3, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scheme A SD-to-3D Procedural Benchmark & L2 Closed Loop")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/scene4_sd3d"))
    parser.add_argument("--fig-dir", type=Path, default=Path("outputs/scene4_sd3d/figures"))
    parser.add_argument("--ckpt", type=Path, default=Path("outputs/scene2/semantic_geotransformer_gtx1650.pt"))
    parser.add_argument("--prefer-cuda", action="store_true", default=True)
    parser.add_argument("--cpu-only", action="store_true", default=False)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    fig_dir: Path = args.fig_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    prefer_cuda = (not args.cpu_only) and args.prefer_cuda

    print("[1/5] Loading real Fuping L1 SD seeds & building procedural 3D scenes...", flush=True)
    seeds = load_fuping_l1_sd_seeds()
    scene_j1 = build_procedural_scene(seeds["J1"])
    scene_j2 = build_procedural_scene(seeds["J2"])
    scene_j3 = build_procedural_scene(seeds["J3"])

    j1_trips = generate_junction_trips(scene_j1, num_trips=80, illegal_ratio=0.05, seed=2029)
    j2_trips = generate_junction_trips(scene_j2, num_trips=40, illegal_ratio=0.05, seed=2027)
    j3_trips = generate_junction_trips(scene_j3, num_trips=80, illegal_ratio=0.05, construction_start_trip=21, seed=2028)

    # Export binary GLB 2.0 assets + offline zero-CDN interactive WebGL viewer
    print("[2/5] Exporting .glb meshes & offline zero-CDN WebGL viewer...", flush=True)
    glb_info = {
        "J1": export_scene_glb(scene_j1, out_dir / "j1_asymmetric_uturn.glb", phase="normal", vehicles=j1_trips[0].lead_vehicles),
        "J2": export_scene_glb(scene_j2, out_dir / "j2_oblique_canyon.glb", phase="normal", vehicles=j2_trips[0].lead_vehicles),
        "J3": export_scene_glb(scene_j3, out_dir / "j3_construction_zone.glb", phase="construction", vehicles=j3_trips[25].lead_vehicles),
    }
    for k, info in glb_info.items():
        validate_glb_bytes(Path(info["path"]).read_bytes())
    viewer_info = export_offline_roam_viewer_html(
        [
            (scene_j1, j1_trips, "normal"),
            (scene_j2, j2_trips, "normal"),
            (scene_j3, j3_trips, "construction"),
        ],
        out_dir / "sd3d_roam_viewer.html",
    )

    print("[3/5] Running L2-A BEV contour closed loop (J2 220m canyon + J3 construction redraw)...", flush=True)
    j2_res = run_j2_canyon_roadmap(scene_j2, seed=2027)
    print(f"      J2 done: canyon PGO {j2_res['metrics']['pgo_rmse_odom_canyon_m']}->{j2_res['metrics']['pgo_rmse_opt_canyon_m']} m, {j2_res['metrics']['kb_per_km']} KB/km", flush=True)
    j3_res = run_j3_construction_redraw(scene_j3, seed=2028)
    print(f"      J3 done: obsolete {j3_res['metrics']['obsolete_final_static']}->{j3_res['metrics']['obsolete_final_decay']}", flush=True)

    print("[4/5] Running Traffic Flow + GeoTransformer closed loop (J1) & 3 degradation knob sweeps...", flush=True)
    j1_res = run_j1_geotrans_topology(scene_j1, ckpt_path=args.ckpt, prefer_cuda=prefer_cuda, seed=2029)
    print(f"      J1 done: device={j1_res['metrics']['geo_device']}, packets={j1_res['metrics']['num_packets']}", flush=True)
    sweeps = run_benchmark_knob_sweeps(scene_j1, scene_j2, scene_j3, j2_res["artifacts"], ckpt_path=args.ckpt, prefer_cuda=prefer_cuda)
    print("      Sweeps A/B/C done.", flush=True)

    # Save structured metrics JSON
    summary = {
        "scheme": "Scheme A — Procedural L1-SD-to-3D Roamable Benchmark + L2 Closed Loop",
        "source_artifact": "fuping_l1_sd_seeds_v1 (RoadNet Macro SD extract, EPSG:32649)",
        "seeds": {
            k: {
                "intersection_id": s.intersection_id,
                "utm_x": s.utm_x,
                "utm_y": s.utm_y,
                "support_vehicles": s.support_vehicles,
                "support_subtracks": s.support_subtracks,
                "main_branch_vehicle_ratio": s.main_branch_vehicle_ratio,
                "min_arm_skew_deg": s.min_arm_skew_deg,
                "arm_angles_deg": [a["angle_deg"] for a in s.arms],
            }
            for k, s in seeds.items()
        },
        "glb_assets": glb_info,
        "viewer": viewer_info,
        "j2_roadmap_canyon": j2_res["metrics"],
        "j3_construction_redraw": j3_res["metrics"],
        "j1_geotrans_topology": j1_res["metrics"],
        "knob_sweeps": sweeps,
    }
    metrics_path = out_dir / "sd3d_metrics_summary.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render crisp J3 hero front-camera frame showing cones + lead vehicle + yellow diversion clearly!
    print("[5/5] Rendering 4 publication-grade 220 DPI Reid Lab Light figures...")
    arm_c = scene_j3.arms[scene_j3.construction_blocked_arm]
    cam_pose_j3 = np.array([*arm_c.arm_to_world(50.5, arm_c.lane_center_offset("inbound", 0) + 1.0),
                            float(np.deg2rad(arm_c.angle_deg) + np.pi)], dtype=np.float64)
    lead_j3 = VehicleBox(
        position_xy=arm_c.arm_to_world(26.5, arm_c.lane_center_offset("inbound", 0) - 0.1),
        yaw_rad=float(np.deg2rad(arm_c.angle_deg) + np.pi),
        body_rgb=(46, 88, 134),
        vehicle_id="j3_hero_lead",
    )
    hero_j3_frame = render_front_camera_frame(
        scene_j3, cam_pose_j3, make_ego_front_camera(), phase="construction", vehicles=[lead_j3]
    )

    plot_fig_p2_1(scene_j1, scene_j3, j1_res["artifacts"]["trips"], hero_j3_frame, fig_dir / "fig_p2_1_sd_to_3d_procedural_roam.png")
    plot_fig_p2_2(j2_res, j3_res, fig_dir / "fig_p2_2_roadmap_3d_cam_closed_loop.png")
    plot_fig_p2_3(j1_res, fig_dir / "fig_p2_3_geotrans_ackermann_topology.png")
    plot_fig_p2_4(sweeps, fig_dir / "fig_p2_4_custom_benchmark_knob_sweeps.png")

    print(f"DONE -> metrics={metrics_path} | viewer={viewer_info['path']} | figs={fig_dir}")
    print(json.dumps({
        "j2_pgo_canyon_m": [j2_res["metrics"]["pgo_rmse_odom_canyon_m"], j2_res["metrics"]["pgo_rmse_opt_canyon_m"]],
        "j2_kb_per_km": j2_res["metrics"]["kb_per_km"],
        "j2_iou_decomp": j2_res["metrics"]["voxel_iou_decompressed"],
        "j3_obsolete": [j3_res["metrics"]["obsolete_final_static"], j3_res["metrics"]["obsolete_final_decay"]],
        "j1_geo_device": j1_res["metrics"]["geo_device"],
        "j1_bulb_ade": [j1_res["metrics"]["bulb_uturn"]["medoid_ade_m"], j1_res["metrics"]["bulb_uturn"]["rule_ade_m"]],
    }, indent=2))


if __name__ == "__main__":
    main()
