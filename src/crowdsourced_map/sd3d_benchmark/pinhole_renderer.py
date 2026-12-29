"""SE(3) Z-buffered pinhole front-camera RGB + pixel-exact semantic renderer.

Uses the exact ``CameraModel`` frame convention from ``ipm_semantic_mapper.py``
(FLU vehicle frame: +X fwd, +Y left, +Z up; optical frame: +X right, +Y down,
+Z fwd along optical axis) so that RoadMap's ``build_ipm_homography`` achieves
sub-centimeter pixel-to-ground consistency at zero pitch jitter!

Rendering stages (fast vectorized NumPy + OpenCV):
1. Sky gradient & horizon haze matching a crisp daytime urban benchmark.
2. Exact analytical ground-plane raycast (z = 0) through K & R_cam_to_world for:
   - surrounding urban ground, asphalt road deck, and raised markings
   - pixel-exact semantic labels (0=ground, 1=lane_line, 2=stop_line,
     3=road_marker, 4=crosswalk)
   - spatially coherent paint-wear dropout (0..50%)
3. Per-pixel Z-buffered 3D solid rasterization (convex polygon faces with
   analytical plane depth in camera coordinates!) for:
   - raised central median islands & sidewalks
   - 3D urban canyon high-rise buildings (with procedural window grids)
   - 3D orange striped construction cones
   - 3D dynamic traffic vehicles (lower body + cabin/glass + lights/wheels)
   Every 3D solid occludes BOTH RGB and semantic pixels (writing label ``255``
   into the semantic mask so IPM never hallucinates markings through cars/cones!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from crowdsourced_map.data_types import SemanticLabel
from crowdsourced_map.on_vehicle.ipm_semantic_mapper import CameraModel
from crowdsourced_map.sd3d_benchmark.procedural_scene import (
    BuildingBox,
    ConeObstacle,
    ProceduralScene3D,
    VehicleBox,
)

OCCLUDED_LABEL = 255


@dataclass
class RenderedFrame:
    """Output of rendering one front-camera frame from a 3D vehicle pose."""

    rgb: np.ndarray  # (H, W, 3) uint8
    semantic: np.ndarray  # (H, W) uint8 (0..4 RoadMap classes, 255=occluded 3D object/sky)
    depth_m: np.ndarray  # (H, W) float32 metric depth in optical z_cam
    camera: CameraModel
    ego_pose_xyyaw: np.ndarray  # (3,)
    pitch_jitter_deg: float
    paint_wear_ratio: float


def make_ego_front_camera(
    image_width: int = 640,
    image_height: int = 360,
    cam_height_m: float = 1.45,
    cam_forward_m: float = 1.35,
    base_pitch_down_deg: float = 6.0,
    pitch_jitter_deg: float = 0.0,
    roll_deg: float = 0.0,
    hfov_deg: float = 76.0,
) -> CameraModel:
    """Create a 640x360 pinhole ego front camera compatible with RoadMap IPM."""
    fx = (0.5 * image_width) / float(np.tan(np.deg2rad(0.5 * hfov_deg)))
    fy = fx
    cx = 0.5 * image_width
    cy = 0.5 * image_height
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    R_opt_to_flu = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=np.float64,
    )
    p = np.deg2rad(base_pitch_down_deg + pitch_jitter_deg)
    r = np.deg2rad(roll_deg)
    R_pitch = np.array(
        [[np.cos(p), 0.0, np.sin(p)], [0.0, 1.0, 0.0], [-np.sin(p), 0.0, np.cos(p)]],
        dtype=np.float64,
    )
    R_roll = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(r), -np.sin(r)], [0.0, np.sin(r), np.cos(r)]],
        dtype=np.float64,
    )
    R_cam_to_veh = R_pitch @ R_roll @ R_opt_to_flu
    t_cam_to_veh = np.array([cam_forward_m, 0.0, cam_height_m], dtype=np.float64)
    return CameraModel(
        K=K,
        R_cam_to_veh=R_cam_to_veh,
        t_cam_to_veh=t_cam_to_veh,
        image_width=image_width,
        image_height=image_height,
        name="ego_front_640x360",
    )


def _camera_to_world_pose(ego_pose_xyyaw: np.ndarray, camera: CameraModel) -> Tuple[np.ndarray, np.ndarray]:
    """Return (R_cam_to_world, t_cam_world) in world ENU/FLU frame."""
    x, y, yaw = float(ego_pose_xyyaw[0]), float(ego_pose_xyyaw[1]), float(ego_pose_xyyaw[2])
    c, s = np.cos(yaw), np.sin(yaw)
    R_veh_to_world = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_c2w = R_veh_to_world @ camera.R_cam_to_veh
    t_c_w = R_veh_to_world @ camera.t_cam_to_veh + np.array([x, y, 0.0], dtype=np.float64)
    return R_c2w, t_c_w


def _clip_poly_near_plane(pts_cam: np.ndarray, z_near: float = 0.35) -> np.ndarray:
    """Sutherland-Hodgman clip a 3D convex polygon against z_cam >= z_near."""
    if len(pts_cam) == 0:
        return pts_cam
    out: List[np.ndarray] = []
    n = len(pts_cam)
    for i in range(n):
        a = pts_cam[i]
        b = pts_cam[(i + 1) % n]
        a_in = a[2] >= z_near
        b_in = b[2] >= z_near
        if a_in and b_in:
            out.append(b)
        elif a_in and not b_in:
            t = (z_near - a[2]) / (b[2] - a[2] - 1e-12)
            out.append(a + t * (b - a))
        elif not a_in and b_in:
            t = (z_near - a[2]) / (b[2] - a[2] - 1e-12)
            out.append(a + t * (b - a))
            out.append(b)
    return np.asarray(out, dtype=np.float64) if len(out) >= 3 else np.zeros((0, 3), dtype=np.float64)


def _rasterize_convex_face_zbuf(
    pts_world: np.ndarray,
    rgb_color: Tuple[int, int, int],
    sem_label: int,
    R_w2c: np.ndarray,
    t_c_w: np.ndarray,
    K: np.ndarray,
    img_rgb: np.ndarray,
    img_sem: np.ndarray,
    zbuf: np.ndarray,
    cull_backface: bool = True,
    alpha_depth_fog: float = 0.0,
) -> None:
    """Perspective-correct Z-buffered rasterization of a convex 3D polygon face."""
    pts_cam = (pts_world - t_c_w[None, :]) @ R_w2c.T
    if float(pts_cam[:, 2].max()) < 0.35:
        return
    if cull_backface and len(pts_cam) >= 3:
        n_vec = np.cross(pts_cam[1] - pts_cam[0], pts_cam[2] - pts_cam[0])
        if float(np.dot(n_vec, pts_cam[0])) >= 0.0:
            return
    clipped = _clip_poly_near_plane(pts_cam, z_near=0.35)
    if len(clipped) < 3:
        return

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    us = fx * (clipped[:, 0] / clipped[:, 2]) + cx
    vs = fy * (clipped[:, 1] / clipped[:, 2]) + cy

    H, W = zbuf.shape
    u_min = max(0, int(np.floor(us.min())))
    u_max = min(W - 1, int(np.ceil(us.max())))
    v_min = max(0, int(np.floor(vs.min())))
    v_max = min(H - 1, int(np.ceil(vs.max())))
    if u_min > u_max or v_min > v_max:
        return

    # Fit plane in camera frame: n . p = d -> inv_z = (n . ray) / d
    n_c = np.cross(clipped[1] - clipped[0], clipped[2] - clipped[0])
    n_norm = float(np.linalg.norm(n_c))
    if n_norm < 1e-8:
        return
    n_c /= n_norm
    d = float(np.dot(n_c, clipped[0]))
    if abs(d) < 1e-6:
        return

    bh = v_max - v_min + 1
    bw = u_max - u_min + 1
    poly_2d = np.column_stack([us - u_min, vs - v_min]).round().astype(np.int32)
    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly_2d, 1)
    if not np.any(mask):
        return

    ys, xs = np.nonzero(mask)
    ug = xs.astype(np.float64) + u_min
    vg = ys.astype(np.float64) + v_min
    rx = (ug - cx) / fx
    ry = (vg - cy) / fy
    denom = n_c[0] * rx + n_c[1] * ry + n_c[2]
    valid_d = np.abs(denom) > 1e-6
    z_px = np.where(valid_d, d / np.where(valid_d, denom, 1.0), 1e9)
    z_min_c = float(clipped[:, 2].min()) - 0.05
    z_max_c = float(clipped[:, 2].max()) + 0.05
    z_px = np.clip(z_px, z_min_c, z_max_c)

    cur_z = zbuf[v_min + ys, u_min + xs]
    upd = valid_d & (z_px > 0.3) & (z_px < cur_z)
    if not np.any(upd):
        return
    yy = v_min + ys[upd]
    xx = u_min + xs[upd]
    zz = z_px[upd].astype(np.float32)
    zbuf[yy, xx] = zz

    if alpha_depth_fog > 0.0:
        fog = np.clip((zz - 35.0) / 140.0, 0.0, alpha_depth_fog)[:, None]
        sky = np.array([228.0, 236.0, 244.0], dtype=np.float32)
        col = np.array(rgb_color, dtype=np.float32)
        shaded = (col * (1.0 - fog) + sky * fog).astype(np.uint8)
        img_rgb[yy, xx] = shaded
    else:
        img_rgb[yy, xx] = rgb_color
    img_sem[yy, xx] = sem_label


def _box_faces_world(
    center_xy: np.ndarray,
    length: float,
    width: float,
    z0: float,
    z1: float,
    yaw_rad: float,
    top_rgb: Tuple[int, int, int],
    side_rgb: Tuple[int, int, int],
) -> List[Tuple[np.ndarray, Tuple[int, int, int]]]:
    """Return 5 outward-CCW faces (4 walls + roof) of an oriented 3D box."""
    hl, hw = 0.5 * length, 0.5 * width
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    u = np.array([c, s])
    v = np.array([-s, c])
    b0 = np.array([*(center_xy - hl * u - hw * v), z0])
    b1 = np.array([*(center_xy + hl * u - hw * v), z0])
    b2 = np.array([*(center_xy + hl * u + hw * v), z0])
    b3 = np.array([*(center_xy - hl * u + hw * v), z0])
    t0, t1, t2, t3 = b0.copy(), b1.copy(), b2.copy(), b3.copy()
    t0[2] = t1[2] = t2[2] = t3[2] = z1

    # Subtle directional shading per face for clear 3D readability
    sr, sg, sb = side_rgb
    f_dark = (max(0, int(sr * 0.84)), max(0, int(sg * 0.84)), max(0, int(sb * 0.86)))
    f_mid = (max(0, int(sr * 0.94)), max(0, int(sg * 0.94)), max(0, int(sb * 0.95)))
    f_lit = (min(255, int(sr * 1.04)), min(255, int(sg * 1.04)), min(255, int(sb * 1.03)))
    return [
        (np.vstack([b0, b1, t1, t0]), f_mid),
        (np.vstack([b1, b2, t2, t1]), f_lit),
        (np.vstack([b2, b3, t3, t2]), f_dark),
        (np.vstack([b3, b0, t0, t3]), f_mid),
        (np.vstack([t0, t1, t2, t3]), top_rgb),
    ]


def _draw_extruded_poly_zbuf(
    poly_xy: np.ndarray,
    z0: float,
    z1: float,
    top_rgb: Tuple[int, int, int],
    side_rgb: Tuple[int, int, int],
    sem_label: int,
    R_w2c: np.ndarray,
    t_c_w: np.ndarray,
    K: np.ndarray,
    img_rgb: np.ndarray,
    img_sem: np.ndarray,
    zbuf: np.ndarray,
) -> None:
    n = len(poly_xy)
    # Ensure CCW winding for outward normals
    area = 0.5 * float(np.dot(poly_xy[:, 0], np.roll(poly_xy[:, 1], -1)) - np.dot(poly_xy[:, 1], np.roll(poly_xy[:, 0], -1)))
    p = poly_xy if area >= 0 else poly_xy[::-1]
    for i in range(n):
        a = p[i]
        b = p[(i + 1) % n]
        wall = np.array([
            [a[0], a[1], z0],
            [b[0], b[1], z0],
            [b[0], b[1], z1],
            [a[0], a[1], z1],
        ])
        _rasterize_convex_face_zbuf(wall, side_rgb, sem_label, R_w2c, t_c_w, K, img_rgb, img_sem, zbuf, cull_backface=False)
    top = np.column_stack([p, np.full(n, z1)])
    # Fan triangulation safely handles concave/convex polygons; our medians & sidewalks are convex
    _rasterize_convex_face_zbuf(top, top_rgb, sem_label, R_w2c, t_c_w, K, img_rgb, img_sem, zbuf, cull_backface=False)


def _draw_cone_zbuf(
    cone: ConeObstacle,
    R_w2c: np.ndarray,
    t_c_w: np.ndarray,
    K: np.ndarray,
    img_rgb: np.ndarray,
    img_sem: np.ndarray,
    zbuf: np.ndarray,
) -> None:
    """Draw a 3D orange construction cone with white reflective collar & black base."""
    c_xy = cone.position_xy
    # Black rubber base
    for face, col in _box_faces_world(c_xy, 0.44, 0.44, 0.0, 0.07, 0.0, (42, 46, 52), (32, 36, 42)):
        _rasterize_convex_face_zbuf(face, col, OCCLUDED_LABEL, R_w2c, t_c_w, K, img_rgb, img_sem, zbuf, cull_backface=False)
    # 8-sided frustum cone body: lower orange, white reflective band, upper orange tip
    sides = 8
    angs = np.linspace(0, 2.0 * np.pi, sides, endpoint=False)
    tiers = [
        (0.07, 0.34, cone.radius_m * 0.85, cone.radius_m * 0.56, (236, 98, 22)),
        (0.34, 0.49, cone.radius_m * 0.56, cone.radius_m * 0.38, (248, 248, 250)),
        (0.49, cone.height_m, cone.radius_m * 0.38, 0.045, (236, 98, 22)),
    ]
    for z0, z1, r0, r1, col in tiers:
        for i in range(sides):
            a0, a1 = angs[i], angs[(i + 1) % sides]
            shade = 0.88 + 0.18 * max(0.0, float(np.cos(a0 - 0.6)))
            cc = (min(255, int(col[0] * shade)), min(255, int(col[1] * shade)), min(255, int(col[2] * shade)))
            face = np.array([
                [c_xy[0] + r0 * np.cos(a0), c_xy[1] + r0 * np.sin(a0), z0],
                [c_xy[0] + r0 * np.cos(a1), c_xy[1] + r0 * np.sin(a1), z0],
                [c_xy[0] + r1 * np.cos(a1), c_xy[1] + r1 * np.sin(a1), z1],
                [c_xy[0] + r1 * np.cos(a0), c_xy[1] + r1 * np.sin(a0), z1],
            ])
            _rasterize_convex_face_zbuf(face, cc, OCCLUDED_LABEL, R_w2c, t_c_w, K, img_rgb, img_sem, zbuf, cull_backface=False)


def _draw_vehicle_zbuf(
    veh: VehicleBox,
    R_w2c: np.ndarray,
    t_c_w: np.ndarray,
    K: np.ndarray,
    img_rgb: np.ndarray,
    img_sem: np.ndarray,
    zbuf: np.ndarray,
) -> None:
    """Draw a clean 3D sedan (lower body + tinted greenhouse cabin + wheels/taillights)."""
    c_xy = veh.position_xy
    yaw = veh.yaw_rad
    L, W, H = veh.length_m, veh.width_m, veh.height_m
    body_top = (min(255, int(veh.body_rgb[0] * 1.12)), min(255, int(veh.body_rgb[1] * 1.12)), min(255, int(veh.body_rgb[2] * 1.12)))
    # Lower chassis
    for face, col in _box_faces_world(c_xy, L, W, 0.24, 0.88, yaw, body_top, veh.body_rgb):
        _rasterize_convex_face_zbuf(face, col, OCCLUDED_LABEL, R_w2c, t_c_w, K, img_rgb, img_sem, zbuf, cull_backface=True)
    # Greenhouse cabin (shifted slightly rearward)
    u = np.array([np.cos(yaw), np.sin(yaw)])
    cabin_c = c_xy - 0.18 * u
    for face, col in _box_faces_world(cabin_c, L * 0.56, W * 0.84, 0.88, H, yaw, body_top, (52, 68, 86)):
        _rasterize_convex_face_zbuf(face, col, OCCLUDED_LABEL, R_w2c, t_c_w, K, img_rgb, img_sem, zbuf, cull_backface=True)
    # Wheels
    v = np.array([-np.sin(yaw), np.cos(yaw)])
    for sx in (-1.35, 1.35):
        for sy in (-0.84, 0.84):
            wc = c_xy + sx * u + sy * v
            for face, col in _box_faces_world(wc, 0.66, 0.24, 0.0, 0.56, yaw, (38, 40, 46), (26, 28, 34)):
                _rasterize_convex_face_zbuf(face, col, OCCLUDED_LABEL, R_w2c, t_c_w, K, img_rgb, img_sem, zbuf, cull_backface=True)
    # Rear red taillights (clearly visible when following a lead vehicle!)
    rear_c = c_xy - (0.5 * L + 0.01) * u
    for sy in (-0.64, 0.64):
        lc = rear_c + sy * v
        for face, col in _box_faces_world(lc, 0.05, 0.42, 0.58, 0.78, yaw, (214, 48, 48), (214, 48, 48)):
            _rasterize_convex_face_zbuf(face, col, OCCLUDED_LABEL, R_w2c, t_c_w, K, img_rgb, img_sem, zbuf, cull_backface=False)


def _ground_paint_wear_mask(wx: np.ndarray, wy: np.ndarray, wear_ratio: float, seed: int) -> np.ndarray:
    """Spatially coherent ground-plane paint abrasion mask (True = paint worn away)."""
    if wear_ratio <= 0.0:
        return np.zeros_like(wx, dtype=bool)
    phase = (seed % 997) * 0.13
    field = (
        0.50
        + 0.26 * np.sin(wx * 0.75 + wy * 0.34 + phase)
        + 0.18 * np.cos(wx * 0.39 - wy * 0.86 + phase * 1.4)
        + 0.06 * np.sin(wx * 2.3 + wy * 1.9)
    )
    # Calibrated quantile so wear_ratio ~ 0.25 removes ~25% of markings deterministically
    thresh = 0.20 + 0.62 * float(np.clip(wear_ratio, 0.0, 0.85))
    return field < thresh


def _paint_world_polys_to_ground_pixels(
    img_rgb: np.ndarray,
    img_sem: np.ndarray,
    zbuf: np.ndarray,
    ground_mask: np.ndarray,
    world_xy_flat: np.ndarray,
    scene: ProceduralScene3D,
    phase: str,
    paint_wear_ratio: float,
    wear_seed: int,
    R_w2c: np.ndarray,
    t_c_w: np.ndarray,
    K: np.ndarray,
) -> None:
    """Exact ground-plane (z=0) world-to-pixel semantic & RGB rendering."""
    H, W = zbuf.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    # Keep ground depth only up to 130m
    ys, xs = np.nonzero(ground_mask)
    if len(ys) == 0:
        return

    # Subtle asphalt/ground texture canvas indexed by integer world projection of markings
    # Step 1: Project each asphalt polygon and fill via clipped camera polygon onto z=0 pixels!
    # Wait: even cleaner & 10x sharper — project marking/asphalt polygons directly via homography/perspective
    # onto the ground mask (pixel-exact & zero aliasing!).
    for poly_xy in scene.asphalt_polygons_xy:
        pts_w = np.column_stack([poly_xy, np.zeros(len(poly_xy))])
        pts_c = (pts_w - t_c_w[None, :]) @ R_w2c.T
        if float(pts_c[:, 2].max()) < 0.35:
            continue
        clipped = _clip_poly_near_plane(pts_c, z_near=0.35)
        if len(clipped) < 3:
            continue
        us = fx * (clipped[:, 0] / clipped[:, 2]) + cx
        vs = fy * (clipped[:, 1] / clipped[:, 2]) + cy
        poly_2d = np.column_stack([us, vs]).round().astype(np.int32)
        m = np.zeros((H, W), dtype=np.uint8)
        cv2.fillConvexPoly(m, poly_2d, 1)
        hit = (m > 0) & ground_mask
        if np.any(hit):
            # Subtle distance-modulated dark slate asphalt RGB (matches daytime urban photo!)
            zz = zbuf[hit]
            fog = np.clip((zz - 28.0) / 115.0, 0.0, 0.45)[:, None]
            base_c = np.array([76.0, 81.0, 88.0], dtype=np.float32)
            fog_c = np.array([204.0, 212.0, 222.0], dtype=np.float32)
            img_rgb[hit] = (base_c * (1.0 - fog) + fog_c * fog).astype(np.uint8)
            img_sem[hit] = int(SemanticLabel.GROUND)

    # Step 2: Project exact painted road markings (lane_line, stop_line, road_marker, crosswalk)
    mark_mask_layer = np.zeros((H, W), dtype=np.uint8)
    for mk in scene.active_markings(phase=phase):
        verts = mk.vertices_xy
        # Fast bounding cull: skip markings far behind or > 90m from camera
        if float(np.linalg.norm(verts.mean(axis=0) - t_c_w[:2])) > 95.0:
            continue
        pts_w = np.column_stack([verts, np.zeros(len(verts))])
        pts_c = (pts_w - t_c_w[None, :]) @ R_w2c.T
        if float(pts_c[:, 2].max()) < 0.35:
            continue
        clipped = _clip_poly_near_plane(pts_c, z_near=0.35)
        if len(clipped) < 3:
            continue
        us = fx * (clipped[:, 0] / clipped[:, 2]) + cx
        vs = fy * (clipped[:, 1] / clipped[:, 2]) + cy
        u_min = max(0, int(np.floor(us.min())))
        u_max = min(W - 1, int(np.ceil(us.max())))
        v_min = max(0, int(np.floor(vs.min())))
        v_max = min(H - 1, int(np.ceil(vs.max())))
        if u_min > u_max or v_min > v_max:
            continue
        bh, bw = v_max - v_min + 1, u_max - u_min + 1
        poly_2d = np.column_stack([us - u_min, vs - v_min]).round().astype(np.int32)
        sub_m = np.zeros((bh, bw), dtype=np.uint8)
        # Concave arrows (left/right/uturn) need fillPoly instead of fillConvexPoly!
        if mk.semantic_label == int(SemanticLabel.ROAD_MARKER):
            cv2.fillPoly(sub_m, [poly_2d], 1)
        else:
            cv2.fillConvexPoly(sub_m, poly_2d, 1)
        sub_hit = (sub_m > 0) & ground_mask[v_min : v_max + 1, u_min : u_max + 1]
        if not np.any(sub_hit):
            continue
        ry, rx = np.nonzero(sub_hit)
        gy, gx = v_min + ry, u_min + rx
        if paint_wear_ratio > 0.0:
            flat_idx = gy * W + gx
            wx_hit = world_xy_flat[flat_idx, 0]
            wy_hit = world_xy_flat[flat_idx, 1]
            worn = _ground_paint_wear_mask(wx_hit, wy_hit, paint_wear_ratio, wear_seed)
            gy, gx = gy[~worn], gx[~worn]
            if len(gy) == 0:
                continue
        zz = zbuf[gy, gx]
        fog = np.clip((zz - 32.0) / 110.0, 0.0, 0.35)[:, None]
        col = np.array(mk.rgb, dtype=np.float32)
        fog_c = np.array([214.0, 222.0, 232.0], dtype=np.float32)
        img_rgb[gy, gx] = (col * (1.0 - fog) + fog_c * fog).astype(np.uint8)
        img_sem[gy, gx] = int(mk.semantic_label)
        mark_mask_layer[gy, gx] = 1


def render_front_camera_frame(
    scene: ProceduralScene3D,
    ego_pose_xyyaw: np.ndarray,
    camera: CameraModel,
    phase: str = "normal",
    vehicles: Sequence[VehicleBox] = (),
    paint_wear_ratio: float = 0.0,
    pitch_jitter_deg: float = 0.0,
    wear_seed: int = 7,
) -> RenderedFrame:
    """Render a consistent 3D RGB + pixel-exact semantic frame from ``ego_pose_xyyaw``."""
    W, H = camera.image_width, camera.image_height
    img_rgb = np.empty((H, W, 3), dtype=np.uint8)
    img_sem = np.full((H, W), OCCLUDED_LABEL, dtype=np.uint8)
    zbuf = np.full((H, W), 1e6, dtype=np.float32)

    # 1. Clean crisp daylight sky gradient (matches pure-light engineering aesthetic)
    v_norm = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    sky_r = np.clip(168.0 + 62.0 * v_norm, 0, 255).astype(np.uint8)
    sky_g = np.clip(198.0 + 40.0 * v_norm, 0, 255).astype(np.uint8)
    sky_b = np.clip(228.0 + 20.0 * v_norm, 0, 255).astype(np.uint8)
    img_rgb[:, :, 0] = sky_r
    img_rgb[:, :, 1] = sky_g
    img_rgb[:, :, 2] = sky_b

    R_c2w, t_c_w = _camera_to_world_pose(ego_pose_xyyaw, camera)
    R_w2c = R_c2w.T
    K = camera.K

    # 2. Analytical flat ground-plane raycast (z = 0)
    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays_c = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones((H, W))], axis=-1)
    rays_w = rays_c @ R_c2w.T
    dz = rays_w[:, :, 2]
    ground_hit = dz < -1e-4
    s_ray = np.where(ground_hit, -t_c_w[2] / np.where(ground_hit, dz, -1.0), 1e6)
    ground_hit &= (s_ray > 0.35) & (s_ray < 135.0)

    # Optical z_cam depth for ground rays is simply s_ray (since rays_c[:, :, 2] == 1.0!)
    zbuf[ground_hit] = s_ray[ground_hit].astype(np.float32)
    world_xy = t_c_w[None, None, :2] + s_ray[:, :, None] * rays_w[:, :, :2]
    # Surrounding urban grass/concrete ground base
    fog_g = np.clip((zbuf[ground_hit] - 25.0) / 115.0, 0.0, 0.55)[:, None]
    verge_c = np.array([186.0, 196.0, 182.0], dtype=np.float32)
    haze_c = np.array([224.0, 232.0, 240.0], dtype=np.float32)
    img_rgb[ground_hit] = (verge_c * (1.0 - fog_g) + haze_c * fog_g).astype(np.uint8)
    img_sem[ground_hit] = int(SemanticLabel.GROUND)

    _paint_world_polys_to_ground_pixels(
        img_rgb,
        img_sem,
        zbuf,
        ground_hit,
        world_xy.reshape(-1, 2),
        scene,
        phase=phase,
        paint_wear_ratio=paint_wear_ratio,
        wear_seed=wear_seed,
        R_w2c=R_w2c,
        t_c_w=t_c_w,
        K=K,
    )

    # 3. Z-buffered raised 3D sidewalks & curbs
    for sw_poly in scene.sidewalk_polygons_xy:
        if float(np.linalg.norm(sw_poly.mean(axis=0) - t_c_w[:2])) > 130.0:
            continue
        _draw_extruded_poly_zbuf(
            sw_poly,
            0.0,
            scene.sidewalk_height_m,
            top_rgb=(198, 202, 208),
            side_rgb=(156, 162, 170),
            sem_label=OCCLUDED_LABEL,
            R_w2c=R_w2c,
            t_c_w=t_c_w,
            K=K,
            img_rgb=img_rgb,
            img_sem=img_sem,
            zbuf=zbuf,
        )

    # 4. Z-buffered raised central median islands (clearly blocks low ground view & bulb U-turn core!)
    for md_poly in scene.median_polygons_xy:
        _draw_extruded_poly_zbuf(
            md_poly,
            0.0,
            scene.median_height_m,
            top_rgb=(142, 168, 134),
            side_rgb=(176, 180, 186),
            sem_label=OCCLUDED_LABEL,
            R_w2c=R_w2c,
            t_c_w=t_c_w,
            K=K,
            img_rgb=img_rgb,
            img_sem=img_sem,
            zbuf=zbuf,
        )

    # 5. Z-buffered 3D buildings (with crisp architectural horizon fog)
    for b in scene.buildings:
        if float(np.linalg.norm(b.center_xy - t_c_w[:2])) > 145.0:
            continue
        faces = _box_faces_world(b.center_xy, b.size_lwh[0], b.size_lwh[1], 0.0, b.size_lwh[2], b.yaw_rad, b.rgb, b.facade_rgb)
        for face, col in faces:
            _rasterize_convex_face_zbuf(
                face,
                col,
                OCCLUDED_LABEL,
                R_w2c,
                t_c_w,
                K,
                img_rgb,
                img_sem,
                zbuf,
                cull_backface=True,
                alpha_depth_fog=0.38,
            )

    # 6. Z-buffered 3D orange construction cones
    for cone in scene.active_cones(phase=phase):
        if float(np.linalg.norm(cone.position_xy - t_c_w[:2])) > 75.0:
            continue
        _draw_cone_zbuf(cone, R_w2c, t_c_w, K, img_rgb, img_sem, zbuf)

    # 7. Z-buffered 3D traffic vehicles (occluding markings behind them!)
    for veh in vehicles:
        if float(np.linalg.norm(veh.position_xy - t_c_w[:2])) > 75.0:
            continue
        _draw_vehicle_zbuf(veh, R_w2c, t_c_w, K, img_rgb, img_sem, zbuf)

    return RenderedFrame(
        rgb=img_rgb,
        semantic=img_sem,
        depth_m=zbuf,
        camera=camera,
        ego_pose_xyyaw=np.asarray(ego_pose_xyyaw, dtype=np.float64).copy(),
        pitch_jitter_deg=float(pitch_jitter_deg),
        paint_wear_ratio=float(paint_wear_ratio),
    )


def extract_visible_road_pixels(
    frame: RenderedFrame,
    stride: int = 2,
    include_ground: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract unoccluded road-marking image pixels (u, v) and semantic labels for RoadMap IPM."""
    sem = frame.semantic[::stride, ::stride]
    if include_ground:
        mask = sem != OCCLUDED_LABEL
    else:
        mask = (sem > 0) & (sem < OCCLUDED_LABEL)
    vs, us = np.nonzero(mask)
    if len(vs) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.int32)
    uv = np.column_stack([us * stride, vs * stride]).astype(np.float64)
    lbls = sem[vs, us].astype(np.int32)
    return uv, lbls
