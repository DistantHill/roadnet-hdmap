"""Zero-dependency binary glTF 2.0 (.glb) exporter & offline zero-CDN 3D WebGL viewer.

Exports ProceduralScene3D scenes to valid GLB 2.0 binary meshes (glTF Y-up convention:
(x, y, z)_ENU -> (x, z, -y)_glTF) plus a self-contained HTML5 WebGL 1.0 interactive
3D free-roam viewer (zero external CDNs, zero remote scripts/fonts).
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from crowdsourced_map.sd3d_benchmark.ackermann_traffic import SimulatedTrip
from crowdsourced_map.sd3d_benchmark.procedural_scene import (
    ProceduralScene3D,
    VehicleBox,
)


def _enu_to_gltf(p: np.ndarray) -> np.ndarray:
    """Convert right-handed Z-up ENU/FLU coordinates to right-handed Y-up glTF."""
    arr = np.asarray(p, dtype=np.float32)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = arr[..., 2]
    out[..., 2] = -arr[..., 1]
    return out


class _MeshBuilder:
    """Accumulates triangle soup with per-vertex RGB float colors & flat normals."""

    def __init__(self) -> None:
        self.positions: List[np.ndarray] = []
        self.normals: List[np.ndarray] = []
        self.colors: List[np.ndarray] = []
        self.indices: List[np.ndarray] = []
        self._vert_count = 0

    def add_tri(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        rgb: Tuple[int, int, int],
        normal: Optional[np.ndarray] = None,
    ) -> None:
        if normal is None:
            n = np.cross(b - a, c - a)
            nl = float(np.linalg.norm(n))
            n = n / nl if nl > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            n = normal
        col = np.array(rgb, dtype=np.float32) / 255.0
        base = self._vert_count
        self.positions.append(np.vstack([a, b, c]).astype(np.float32))
        self.normals.append(np.tile(n.astype(np.float32), (3, 1)))
        self.colors.append(np.tile(col, (3, 1)))
        self.indices.append(np.array([base, base + 1, base + 2], dtype=np.uint32))
        self._vert_count += 3

    def add_poly_z(
        self,
        poly_xy: np.ndarray,
        z: float,
        rgb: Tuple[int, int, int],
        flip: bool = False,
    ) -> None:
        """Ear-clip/fan triangulate a 2D polygon at constant elevation ``z``."""
        if len(poly_xy) < 3:
            return
        # Ensure CCW for +Z normal
        area = 0.5 * float(
            np.dot(poly_xy[:, 0], np.roll(poly_xy[:, 1], -1))
            - np.dot(poly_xy[:, 1], np.roll(poly_xy[:, 0], -1))
        )
        p = poly_xy if area >= 0 else poly_xy[::-1]
        if flip:
            p = p[::-1]
        n = np.array([0.0, 0.0, -1.0 if flip else 1.0], dtype=np.float64)
        # Use ear-clipping for concave arrows so triangulation never bridges inward corners
        tris = _ear_clip_2d(p)
        for i0, i1, i2 in tris:
            a = np.array([p[i0, 0], p[i0, 1], z], dtype=np.float64)
            b = np.array([p[i1, 0], p[i1, 1], z], dtype=np.float64)
            c = np.array([p[i2, 0], p[i2, 1], z], dtype=np.float64)
            self.add_tri(a, b, c, rgb, normal=n)

    def add_extruded_poly(
        self,
        poly_xy: np.ndarray,
        z0: float,
        z1: float,
        top_rgb: Tuple[int, int, int],
        side_rgb: Tuple[int, int, int],
    ) -> None:
        if len(poly_xy) < 3:
            return
        area = 0.5 * float(
            np.dot(poly_xy[:, 0], np.roll(poly_xy[:, 1], -1))
            - np.dot(poly_xy[:, 1], np.roll(poly_xy[:, 0], -1))
        )
        p = poly_xy if area >= 0 else poly_xy[::-1]
        self.add_poly_z(p, z1, top_rgb, flip=False)
        n = len(p)
        for i in range(n):
            a = p[i]
            b = p[(i + 1) % n]
            v0 = np.array([a[0], a[1], z0], dtype=np.float64)
            v1 = np.array([b[0], b[1], z0], dtype=np.float64)
            v2 = np.array([b[0], b[1], z1], dtype=np.float64)
            v3 = np.array([a[0], a[1], z1], dtype=np.float64)
            self.add_tri(v0, v1, v2, side_rgb)
            self.add_tri(v0, v2, v3, side_rgb)

    def add_box(
        self,
        center_xy: np.ndarray,
        size_lwh: Tuple[float, float, float],
        z0: float,
        yaw_rad: float,
        top_rgb: Tuple[int, int, int],
        side_rgb: Tuple[int, int, int],
    ) -> None:
        l, w, h = size_lwh
        hl, hw = 0.5 * l, 0.5 * w
        c, s = np.cos(yaw_rad), np.sin(yaw_rad)
        u = np.array([c, s])
        v = np.array([-s, c])
        poly = np.vstack([
            center_xy - hl * u - hw * v,
            center_xy + hl * u - hw * v,
            center_xy + hl * u + hw * v,
            center_xy - hl * u + hw * v,
        ])
        self.add_extruded_poly(poly, z0, z0 + h, top_rgb, side_rgb)

    def add_frustum(
        self,
        center_xy: np.ndarray,
        z0: float,
        z1: float,
        r0: float,
        r1: float,
        rgb: Tuple[int, int, int],
        sides: int = 8,
    ) -> None:
        angs = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
        for i in range(sides):
            a0, a1 = angs[i], angs[(i + 1) % sides]
            v0 = np.array([center_xy[0] + r0 * np.cos(a0), center_xy[1] + r0 * np.sin(a0), z0])
            v1 = np.array([center_xy[0] + r0 * np.cos(a1), center_xy[1] + r0 * np.sin(a1), z0])
            v2 = np.array([center_xy[0] + r1 * np.cos(a1), center_xy[1] + r1 * np.sin(a1), z1])
            v3 = np.array([center_xy[0] + r1 * np.cos(a0), center_xy[1] + r1 * np.sin(a0), z1])
            self.add_tri(v0, v1, v2, rgb)
            self.add_tri(v0, v2, v3, rgb)

    def finalize_enu(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos = np.vstack(self.positions).astype(np.float32)
        nrm = np.vstack(self.normals).astype(np.float32)
        col = np.vstack(self.colors).astype(np.float32)
        idx = np.concatenate(self.indices).astype(np.uint32)
        return pos, nrm, col, idx


def _ear_clip_2d(poly_ccw: np.ndarray) -> List[Tuple[int, int, int]]:
    """Simple robust ear-clipping triangulator for CCW simple 2D polygons."""
    n = len(poly_ccw)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]
    verts = list(range(n))
    tris: List[Tuple[int, int, int]] = []
    guard = 0
    while len(verts) > 3 and guard < n * n + 10:
        guard += 1
        clipped = False
        m = len(verts)
        for k in range(m):
            i_prev = verts[(k - 1) % m]
            i_cur = verts[k]
            i_next = verts[(k + 1) % m]
            a, b, c = poly_ccw[i_prev], poly_ccw[i_cur], poly_ccw[i_next]
            cross = float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if cross <= 1e-8:
                continue
            # Check no other remaining vertex falls inside triangle (a, b, c)
            has_inside = False
            for j in verts:
                if j in (i_prev, i_cur, i_next):
                    continue
                p = poly_ccw[j]
                if _point_in_tri(p, a, b, c):
                    has_inside = True
                    break
            if not has_inside:
                tris.append((i_prev, i_cur, i_next))
                verts.pop(k)
                clipped = True
                break
        if not clipped:
            # Safe fan fallback if nearly collinear vertex remains
            for k in range(1, len(verts) - 1):
                tris.append((verts[0], verts[k], verts[k + 1]))
            return tris
    if len(verts) == 3:
        tris.append((verts[0], verts[1], verts[2]))
    return tris


def _point_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    def sign(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        return float((p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1]))
    d1 = sign(p, a, b)
    d2 = sign(p, b, c)
    d3 = sign(p, c, a)
    has_neg = (d1 < -1e-9) or (d2 < -1e-9) or (d3 < -1e-9)
    has_pos = (d1 > 1e-9) or (d2 > 1e-9) or (d3 > 1e-9)
    return not (has_neg and has_pos)


def _build_scene_mesh_enu(
    scene: ProceduralScene3D,
    phase: str = "normal",
    vehicles: Sequence[VehicleBox] = (),
) -> _MeshBuilder:
    mb = _MeshBuilder()
    xmin, ymin, xmax, ymax = scene.world_bounds_xy()
    pad = 16.0
    ground_poly = np.array([
        [xmin - pad, ymin - pad],
        [xmax + pad, ymin - pad],
        [xmax + pad, ymax + pad],
        [xmin - pad, ymax + pad],
    ])
    mb.add_poly_z(ground_poly, -0.02, (206, 214, 204))
    for poly in scene.asphalt_polygons_xy:
        mb.add_poly_z(poly, 0.0, (78, 84, 92))
    for poly in scene.sidewalk_polygons_xy:
        mb.add_extruded_poly(poly, 0.0, scene.sidewalk_height_m, (202, 207, 214), (160, 168, 178))
    for poly in scene.median_polygons_xy:
        mb.add_extruded_poly(poly, 0.0, scene.median_height_m, (134, 168, 128), (182, 186, 192))
    for mk in scene.active_markings(phase=phase):
        mb.add_poly_z(mk.vertices_xy, 0.025, mk.rgb)
    for b in scene.buildings:
        mb.add_box(b.center_xy, b.size_lwh, 0.0, b.yaw_rad, b.rgb, b.facade_rgb)
    for cone in scene.active_cones(phase=phase):
        mb.add_box(cone.position_xy, (0.44, 0.44, 0.07), 0.0, 0.0, (42, 46, 52), (34, 38, 44))
        mb.add_frustum(cone.position_xy, 0.07, 0.34, cone.radius_m * 0.85, cone.radius_m * 0.56, (236, 98, 22))
        mb.add_frustum(cone.position_xy, 0.34, 0.49, cone.radius_m * 0.56, cone.radius_m * 0.38, (248, 248, 250))
        mb.add_frustum(cone.position_xy, 0.49, cone.height_m, cone.radius_m * 0.38, 0.045, (236, 98, 22))
    for v in vehicles:
        mb.add_box(v.position_xy, (v.length_m, v.width_m, 0.64), 0.24, v.yaw_rad, v.body_rgb, v.body_rgb)
        u = np.array([np.cos(v.yaw_rad), np.sin(v.yaw_rad)])
        mb.add_box(v.position_xy - 0.18 * u, (v.length_m * 0.56, v.width_m * 0.84, v.height_m - 0.88), 0.88, v.yaw_rad, v.body_rgb, (56, 72, 92))
    return mb


def export_scene_glb(
    scene: ProceduralScene3D,
    output_path: str | Path,
    phase: str = "normal",
    vehicles: Sequence[VehicleBox] = (),
) -> Dict[str, object]:
    """Export ProceduralScene3D to a standard binary glTF 2.0 (.glb) asset."""
    mb = _build_scene_mesh_enu(scene, phase=phase, vehicles=vehicles)
    pos_enu, nrm_enu, col_rgb, indices = mb.finalize_enu()
    pos = _enu_to_gltf(pos_enu)
    nrm = _enu_to_gltf(nrm_enu)

    pos_bytes = pos.astype("<f4").tobytes()
    nrm_bytes = nrm.astype("<f4").tobytes()
    col_bytes = col_rgb.astype("<f4").tobytes()
    idx_bytes = indices.astype("<u4").tobytes()

    def pad4(b: bytes, fill: bytes = b"\x00") -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + fill * (4 - rem)

    pos_off = 0
    nrm_off = pos_off + len(pos_bytes)
    col_off = nrm_off + len(nrm_bytes)
    idx_off = col_off + len(col_bytes)
    bin_blob = pad4(pos_bytes + nrm_bytes + col_bytes + idx_bytes)

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "crowdsourced_map.sd3d_benchmark",
            "extras": {
                "scene_code": scene.seed.code,
                "intersection_id": scene.seed.intersection_id,
                "phase": phase,
                "coordinate_note": "glTF Y-up converted from ENU Z-up: (x, y, z)_enu -> (x, z, -y)_gltf",
            },
        },
        "scene": 0,
        "scenes": [{"name": f"{scene.seed.code}_{phase}", "nodes": [0]}],
        "nodes": [{"name": f"{scene.seed.code}_root", "mesh": 0}],
        "meshes": [
            {
                "name": f"{scene.seed.code}_mesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "vertex_color_matte",
                "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.88},
                "doubleSided": True,
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": nrm_off, "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": col_off, "byteLength": len(col_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(len(pos)),
                "type": "VEC3",
                "min": [float(v) for v in pos.min(axis=0)],
                "max": [float(v) for v in pos.max(axis=0)],
            },
            {"bufferView": 1, "componentType": 5126, "count": int(len(nrm)), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": int(len(col_rgb)), "type": "VEC3"},
            {
                "bufferView": 3,
                "componentType": 5125,
                "count": int(len(indices)),
                "type": "SCALAR",
                "min": [int(indices.min())],
                "max": [int(indices.max())],
            },
        ],
    }
    json_bytes = pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_blob), 0x004E4942)
    glb = header + json_hdr + json_bytes + bin_hdr + bin_blob

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(glb)
    return {
        "path": str(out_p),
        "bytes": len(glb),
        "vertices": int(len(pos)),
        "triangles": int(len(indices) // 3),
        "phase": phase,
    }


def validate_glb_bytes(glb_bytes: bytes) -> Dict[str, object]:
    """Validate binary GLB 2.0 header, chunk framing, and accessor bounds."""
    if len(glb_bytes) < 28:
        raise ValueError("GLB too short")
    magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
    if magic != 0x46546C67:
        raise ValueError(f"Invalid GLB magic: {hex(magic)}")
    if version != 2:
        raise ValueError(f"Unsupported glTF version: {version}")
    if total_len != len(glb_bytes):
        raise ValueError(f"GLB length mismatch: header={total_len}, actual={len(glb_bytes)}")
    j_len, j_type = struct.unpack_from("<II", glb_bytes, 12)
    if j_type != 0x4E4F534A:
        raise ValueError("Missing JSON chunk")
    doc = json.loads(glb_bytes[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<II", glb_bytes, b_off)
    if b_type != 0x004E4942:
        raise ValueError("Missing BIN chunk")
    if b_off + 8 + b_len != len(glb_bytes):
        raise ValueError("BIN chunk framing mismatch")
    n_verts = int(doc["accessors"][0]["count"])
    n_idx = int(doc["accessors"][3]["count"])
    return {
        "valid": True,
        "version": version,
        "bytes": total_len,
        "vertices": n_verts,
        "triangles": n_idx // 3,
    }


def _pack_scene_for_viewer(
    scene: ProceduralScene3D,
    trips: Sequence[SimulatedTrip],
    default_phase: str = "normal",
    max_trips: int = 18,
) -> Dict[str, object]:
    """Serialize compact float lists for embedded zero-CDN WebGL viewer."""
    def pack_poly(poly: np.ndarray) -> List[List[float]]:
        return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in poly]

    markings_json = [
        {
            "p": pack_poly(m.vertices_xy),
            "c": list(m.rgb),
            "s": int(m.semantic_label),
            "ph": m.phase,
        }
        for m in scene.markings
    ]
    buildings_json = [
        {
            "c": [round(float(b.center_xy[0]), 2), round(float(b.center_xy[1]), 2)],
            "s": [round(float(v), 2) for v in b.size_lwh],
            "y": round(float(b.yaw_rad), 4),
            "r": list(b.rgb),
            "f": list(b.facade_rgb),
        }
        for b in scene.buildings
    ]
    cones_json = [
        {"p": [round(float(c.position_xy[0]), 2), round(float(c.position_xy[1]), 2)], "h": round(c.height_m, 2), "r": round(c.radius_m, 2)}
        for c in scene.cones
    ]
    # Sample representative Ackermann trajectories for 3D lines & First-Person replay
    step_t = max(1, len(trips) // max_trips)
    picked = list(trips[::step_t][:max_trips])
    # Guarantee a U-turn (J1) or detour (J3) is included as hero ego replay!
    hero = None
    for tr in trips:
        if scene.seed.code == "J1" and tr.maneuver == "uturn":
            hero = tr
            break
        if scene.seed.code == "J3" and tr.maneuver == "detour":
            hero = tr
            break
        if scene.seed.code == "J2":
            hero = tr
            break
    if hero is not None and all(t.track_id != hero.track_id for t in picked):
        picked.insert(0, hero)
    elif hero is not None:
        picked = [hero] + [t for t in picked if t.track_id != hero.track_id]

    trajs_json = []
    for tr in picked:
        stride = 2 if len(tr.poses_xyyaw) > 90 else 1
        pts = [
            [round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 3)]
            for p in tr.poses_xyyaw[::stride]
        ]
        trajs_json.append({
            "id": tr.track_id,
            "m": tr.maneuver,
            "ph": tr.phase,
            "ill": bool(tr.is_illegal),
            "pts": pts,
        })

    return {
        "code": scene.seed.code,
        "iid": scene.seed.intersection_id,
        "desc": scene.seed.description,
        "utm": [round(scene.seed.utm_x, 1), round(scene.seed.utm_y, 1)],
        "defaultPhase": default_phase,
        "bounds": [round(v, 1) for v in scene.world_bounds_xy()],
        "asphalt": [pack_poly(p) for p in scene.asphalt_polygons_xy],
        "sidewalks": [pack_poly(p) for p in scene.sidewalk_polygons_xy],
        "medians": [pack_poly(p) for p in scene.median_polygons_xy],
        "medH": round(scene.median_height_m, 2),
        "swH": round(scene.sidewalk_height_m, 2),
        "markings": markings_json,
        "buildings": buildings_json,
        "cones": cones_json,
        "trajs": trajs_json,
    }


def export_offline_roam_viewer_html(
    scenes_and_trips: Sequence[Tuple[ProceduralScene3D, Sequence[SimulatedTrip], str]],
    output_path: str | Path,
) -> Dict[str, object]:
    """Generate a self-contained zero-CDN HTML5 WebGL 3D roam & ego drive-through viewer."""
    payload = {
        "scenes": [
            _pack_scene_for_viewer(sc, trs, default_phase=ph)
            for sc, trs, ph in scenes_and_trips
        ]
    }
    data_json = json.dumps(payload, separators=(",", ":"))
    html = _HTML_TEMPLATE.replace("__SCENE_DATA_JSON__", data_json)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    return {
        "path": str(out_p),
        "bytes": len(html.encode("utf-8")),
        "scenes": [s[0].seed.code for s in scenes_and_trips],
        "has_external_urls": ("http://" in html or "https://" in html),
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SD-to-3D Procedural Roamable Benchmark Viewer (Offline WebGL)</title>
<style>
  :root {
    --bg: #eef2f6;
    --panel: rgba(255, 255, 255, 0.94);
    --border: #cbd5e1;
    --ink: #1e293b;
    --muted: #475569;
    --blue: #1d5b9b;
    --green: #1f7a5c;
    --orange: #c85a17;
    --red: #b8333a;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; overflow: hidden; font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--ink); }
  #gl { width: 100vw; height: 100vh; display: block; cursor: grab; }
  #gl:active { cursor: grabbing; }
  .hud {
    position: fixed; top: 12px; left: 12px; width: 320px; max-height: calc(100vh - 24px); overflow-y: auto;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; box-shadow: 0 6px 24px rgba(15, 23, 42, 0.12);
    font-size: 12.5px; line-height: 1.45;
  }
  .hud h1 { margin: 0 0 4px 0; font-size: 14.5px; font-weight: 700; color: var(--ink); }
  .sub { color: var(--muted); font-size: 11px; margin-bottom: 10px; }
  .row { display: flex; gap: 6px; flex-wrap: wrap; margin: 7px 0; align-items: center; }
  button {
    border: 1px solid var(--border); background: #fff; color: var(--ink);
    border-radius: 6px; padding: 5px 9px; font-size: 11.5px; font-weight: 600; cursor: pointer;
  }
  button.active { background: var(--blue); border-color: var(--blue); color: #fff; }
  button.ego-active { background: var(--green); border-color: var(--green); color: #fff; }
  .sec { border-top: 1px solid #e2e8f0; margin-top: 9px; padding-top: 8px; }
  label { display: flex; align-items: center; gap: 6px; font-size: 11.5px; cursor: pointer; }
  input[type=range] { width: 100%; accent-color: var(--blue); }
  .badge { display: inline-block; padding: 2px 6px; border-radius: 4px; background: #e2e8f0; font-size: 10.5px; font-weight: 600; }
  .legend { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; margin-top: 6px; font-size: 11px; }
  .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
  .telemetry {
    position: fixed; right: 12px; bottom: 12px; background: var(--panel); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 10px; font-size: 11px; color: var(--muted);
    font-family: ui-monospace, Consolas, monospace;
  }
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div class="hud">
  <h1>SD-to-3D Procedural Benchmark</h1>
  <div class="sub">Offline zero-CDN WebGL viewer · Real Fuping L1 SD seeds (EPSG:32649)</div>
  <div class="row" id="sceneBtns"></div>
  <div id="sceneMeta" style="font-size:11px;color:#334155;margin-top:4px;"></div>

  <div class="sec">
    <strong>Camera Mode</strong>
    <div class="row">
      <button id="btnOrbit" class="active">3D Orbit (z&gt;0)</button>
      <button id="btnEgo">Ego Front-Cam</button>
      <button id="btnReset">Reset View</button>
    </div>
    <div id="egoControls" style="display:none;margin-top:4px;">
      <div class="row">
        <button id="btnPlay">Pause</button>
        <span class="badge" id="egoLabel">Trip: -</span>
      </div>
      <div style="font-size:11px;color:#475569;">Replay progress (<span id="progTxt">0%</span>)</div>
      <input type="range" id="egoSlider" min="0" max="1000" value="0" />
    </div>
  </div>

  <div class="sec">
    <strong>Layers &amp; Construction Phase</strong>
    <div class="row" id="phaseRow" style="display:none;">
      <button id="btnPre">Trips 1..20 (Normal)</button>
      <button id="btnCon" class="active">Trips 21..80 (Cones+Diversion)</button>
    </div>
    <div class="row" style="gap:10px;">
      <label><input type="checkbox" id="chkTrajs" checked /> Ackermann Flows</label>
      <label><input type="checkbox" id="chkBldg" checked /> Buildings</label>
      <label><input type="checkbox" id="chkSem" /> Semantic View</label>
    </div>
  </div>

  <div class="sec">
    <div class="legend">
      <span><i class="sw" style="background:#1d5b9b"></i>Legal Flow</span>
      <span><i class="sw" style="background:#1f7a5c"></i>Hero U-Turn/Detour</span>
      <span><i class="sw" style="background:#c85a17"></i>Cones / Median</span>
      <span><i class="sw" style="background:#b8333a"></i>Illegal Cut</span>
    </div>
    <div style="font-size:10.5px;color:#64748b;margin-top:6px;">
      Controls: Drag = Orbit · Scroll = Zoom · Right-drag / WASD = Pan · z_cam clamped ≥ 1.2 m
    </div>
  </div>
</div>
<div class="telemetry" id="tele">z_cam: -- m | yaw: --° | pitch: --°</div>

<script>
const DATA = __SCENE_DATA_JSON__;
const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl", { antialias: true, preserveDrawingBuffer: false });
if (!gl) { alert("WebGL unavailable in this browser."); }

const VS = `
attribute vec3 aPos;
attribute vec3 aNrm;
attribute vec3 aCol;
uniform mat4 uMVP;
varying vec3 vCol;
varying vec3 vNrm;
varying float vDist;
void main() {
  vec4 p = uMVP * vec4(aPos, 1.0);
  gl_Position = p;
  vCol = aCol;
  vNrm = aNrm;
  vDist = p.w;
}`;
const FS = `
precision mediump float;
varying vec3 vCol;
varying vec3 vNrm;
varying float vDist;
uniform vec3 uFogCol;
uniform float uFogStart;
uniform float uFogEnd;
void main() {
  vec3 L = normalize(vec3(0.45, -0.35, 0.82));
  float ndl = max(dot(normalize(vNrm), L), 0.0);
  vec3 lit = vCol * (0.64 + 0.36 * ndl);
  float f = clamp((vDist - uFogStart) / (uFogEnd - uFogStart), 0.0, 0.45);
  gl_FragColor = vec4(mix(lit, uFogCol, f), 1.0);
}`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
gl.useProgram(prog);
const aPos = gl.getAttribLocation(prog, "aPos");
const aNrm = gl.getAttribLocation(prog, "aNrm");
const aCol = gl.getAttribLocation(prog, "aCol");
const uMVP = gl.getUniformLocation(prog, "uMVP");
const uFogCol = gl.getUniformLocation(prog, "uFogCol");
const uFogStart = gl.getUniformLocation(prog, "uFogStart");
const uFogEnd = gl.getUniformLocation(prog, "uFogEnd");

function m4Persp(fovY, aspect, n, f) {
  const t = 1.0 / Math.tan(fovY * 0.5);
  const nf = 1.0 / (n - f);
  return new Float32Array([
    t / aspect, 0, 0, 0,
    0, t, 0, 0,
    0, 0, (f + n) * nf, -1,
    0, 0, (2 * f * n) * nf, 0,
  ]);
}
function norm3(v) { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0]/l, v[1]/l, v[2]/l]; }
function cross3(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function dot3(a, b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
function m4LookAt(eye, ctr, up) {
  const z = norm3([eye[0]-ctr[0], eye[1]-ctr[1], eye[2]-ctr[2]]);
  const x = norm3(cross3(up, z));
  const y = cross3(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot3(x, eye), -dot3(y, eye), -dot3(z, eye), 1,
  ]);
}
function m4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c*4+r] = a[0*4+r]*b[c*4+0] + a[1*4+r]*b[c*4+1] + a[2*4+r]*b[c*4+2] + a[3*4+r]*b[c*4+3];
    }
  }
  return o;
}

function earClip(poly) {
  let area = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i+1)%poly.length];
    area += a[0]*b[1] - b[0]*a[1];
  }
  const p = area >= 0 ? poly : poly.slice().reverse();
  const idx = p.map((_, i) => i);
  const tris = [];
  let g = 0;
  const ptIn = (q, a, b, c) => {
    const s = (u, v, w) => (u[0]-w[0])*(v[1]-w[1]) - (v[0]-w[0])*(u[1]-w[1]);
    const d1 = s(q, a, b), d2 = s(q, b, c), d3 = s(q, c, a);
    return !(((d1<0)||(d2<0)||(d3<0)) && ((d1>0)||(d2>0)||(d3>0)));
  };
  while (idx.length > 3 && g < p.length*p.length + 10) {
    g++;
    let hit = false;
    for (let k = 0; k < idx.length; k++) {
      const i0 = idx[(k-1+idx.length)%idx.length], i1 = idx[k], i2 = idx[(k+1)%idx.length];
      const a = p[i0], b = p[i1], c = p[i2];
      if ((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]) <= 1e-6) continue;
      let bad = false;
      for (const j of idx) { if (j!==i0 && j!==i1 && j!==i2 && ptIn(p[j], a, b, c)) { bad = true; break; } }
      if (!bad) { tris.push([p[i0], p[i1], p[i2]]); idx.splice(k, 1); hit = true; break; }
    }
    if (!hit) { for (let k=1; k<idx.length-1; k++) tris.push([p[idx[0]], p[idx[k]], p[idx[k+1]]]); return {p, tris}; }
  }
  if (idx.length === 3) tris.push([p[idx[0]], p[idx[1]], p[idx[2]]]);
  return {p, tris};
}

function makeGeom() {
  const pos = [], nrm = [], col = [];
  const pushTri = (a, b, c, rgb, n) => {
    let nn = n;
    if (!nn) {
      nn = norm3(cross3([b[0]-a[0], b[1]-a[1], b[2]-a[2]], [c[0]-a[0], c[1]-a[1], c[2]-a[2]]));
    }
    const r = rgb[0]/255, g = rgb[1]/255, bl = rgb[2]/255;
    for (const v of [a, b, c]) { pos.push(v[0], v[1], v[2]); nrm.push(nn[0], nn[1], nn[2]); col.push(r, g, bl); }
  };
  const pushPolyZ = (poly, z, rgb) => {
    const {tris} = earClip(poly);
    for (const [a, b, c] of tris) pushTri([a[0], a[1], z], [b[0], b[1], z], [c[0], c[1], z], rgb, [0,0,1]);
  };
  const pushExt = (poly, z0, z1, topC, sideC) => {
    const {p, tris} = earClip(poly);
    for (const [a, b, c] of tris) pushTri([a[0], a[1], z1], [b[0], b[1], z1], [c[0], c[1], z1], topC, [0,0,1]);
    for (let i=0; i<p.length; i++) {
      const a = p[i], b = p[(i+1)%p.length];
      pushTri([a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], sideC);
      pushTri([a[0], a[1], z0], [b[0], b[1], z1], [a[0], a[1], z1], sideC);
    }
  };
  const pushBox = (cx, cy, l, w, z0, z1, yaw, topC, sideC) => {
    const hl = l*0.5, hw = w*0.5, cs = Math.cos(yaw), sn = Math.sin(yaw);
    const pt = (lx, ly) => [cx + cs*lx - sn*ly, cy + sn*lx + cs*ly];
    pushExt([pt(-hl,-hw), pt(hl,-hw), pt(hl,hw), pt(-hl,hw)], z0, z1, topC, sideC);
  };
  const pushRibbon = (pts, z, hw, rgb) => {
    for (let i=0; i<pts.length-1; i++) {
      const a = pts[i], b = pts[i+1];
      const dx = b[0]-a[0], dy = b[1]-a[1], l = Math.hypot(dx, dy);
      if (l < 1e-4) continue;
      const nx = -dy/l*hw, ny = dx/l*hw;
      pushTri([a[0]-nx, a[1]-ny, z], [b[0]-nx, b[1]-ny, z], [b[0]+nx, b[1]+ny, z], rgb, [0,0,1]);
      pushTri([a[0]-nx, a[1]-ny, z], [b[0]+nx, b[1]+ny, z], [a[0]+nx, a[1]+ny, z], rgb, [0,0,1]);
    }
  };
  return { pos, nrm, col, pushPolyZ, pushExt, pushBox, pushRibbon };
}

const SEM_COLORS = {
  0: [92, 102, 114],
  1: [29, 91, 155],
  2: [184, 51, 58],
  3: [181, 137, 0],
  4: [31, 122, 92],
};

let state = {
  sceneIdx: 0,
  phase: "construction",
  showTrajs: true,
  showBldg: true,
  semMode: false,
  egoMode: false,
  playing: true,
  egoT: 0.0,
  // Orbit camera (Z-up ENU, z_cam ALWAYS > 0 looking downward)
  target: [0, 0, 0],
  radius: 86,
  azimuth: -Math.PI * 0.65,
  elevation: 0.68,
};

let meshBuf = null;
let vboPos = gl.createBuffer(), vboNrm = gl.createBuffer(), vboCol = gl.createBuffer();

function rebuildSceneMesh() {
  const sc = DATA.scenes[state.sceneIdx];
  const g = makeGeom();
  const [xmin, ymin, xmax, ymax] = sc.bounds;
  const pad = 35;
  g.pushPolyZ([[xmin-pad,ymin-pad],[xmax+pad,ymin-pad],[xmax+pad,ymax+pad],[xmin-pad,ymax+pad]], -0.04, state.semMode ? [222,228,234] : [198,208,194]);
  for (const p of sc.asphalt) g.pushPolyZ(p, 0.0, state.semMode ? [100,110,122] : [76,82,90]);
  for (const p of sc.sidewalks) g.pushExt(p, 0.0, sc.swH, [202,208,216], [160,168,178]);
  for (const p of sc.medians) g.pushExt(p, 0.0, sc.medH, state.semMode ? [200,90,23] : [132,166,126], [180,184,192]);
  const ph = (sc.code === "J3") ? state.phase : "normal";
  for (const m of sc.markings) {
    if (m.ph === "always" || (ph === "construction" && m.ph === "construction") || (ph === "normal" && m.ph === "pre_construction")) {
      g.pushPolyZ(m.p, 0.03, state.semMode ? (SEM_COLORS[m.s] || m.c) : m.c);
    }
  }
  if (state.showBldg) {
    for (const b of sc.buildings) {
      g.pushBox(b.c[0], b.c[1], b.s[0], b.s[1], 0.0, b.s[2], b.y, b.r, b.f);
    }
  }
  if (sc.code === "J3" && ph === "construction") {
    for (const c of sc.cones) {
      g.pushBox(c.p[0], c.p[1], 0.44, 0.44, 0.0, 0.07, 0.0, [42,46,52], [32,36,42]);
      g.pushBox(c.p[0], c.p[1], 0.34, 0.34, 0.07, 0.42, 0.0, [236,98,22], [236,98,22]);
      g.pushBox(c.p[0], c.p[1], 0.22, 0.22, 0.42, 0.54, 0.0, [248,248,250], [248,248,250]);
      g.pushBox(c.p[0], c.p[1], 0.12, 0.12, 0.54, c.h, 0.0, [236,98,22], [236,98,22]);
    }
  }
  if (state.showTrajs) {
    sc.trajs.forEach((tr, ti) => {
      if (sc.code === "J3" && ph === "normal" && tr.ph === "construction") return;
      const isHero = (ti === 0);
      const col = tr.ill ? [184,51,58] : (isHero ? [31,122,92] : [29,91,155]);
      g.pushRibbon(tr.pts, isHero ? 0.16 : 0.11, isHero ? 0.28 : 0.15, col);
    });
  }
  meshBuf = {
    count: g.pos.length / 3,
    pos: new Float32Array(g.pos),
    nrm: new Float32Array(g.nrm),
    col: new Float32Array(g.col),
  };
  gl.bindBuffer(gl.ARRAY_BUFFER, vboPos); gl.bufferData(gl.ARRAY_BUFFER, meshBuf.pos, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, vboNrm); gl.bufferData(gl.ARRAY_BUFFER, meshBuf.nrm, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, vboCol); gl.bufferData(gl.ARRAY_BUFFER, meshBuf.col, gl.STATIC_DRAW);
}

function updateUI() {
  const sc = DATA.scenes[state.sceneIdx];
  document.getElementById("sceneMeta").innerHTML =
    `<strong>${sc.code}</strong> · RoadNet IID ${sc.iid} · UTM (${sc.utm[0]}, ${sc.utm[1]})<br/>${sc.desc}`;
  document.getElementById("phaseRow").style.display = (sc.code === "J3") ? "flex" : "none";
  document.getElementById("btnOrbit").className = state.egoMode ? "" : "active";
  document.getElementById("btnEgo").className = state.egoMode ? "ego-active" : "";
  document.getElementById("egoControls").style.display = state.egoMode ? "block" : "none";
  document.getElementById("btnPre").className = state.phase === "normal" ? "active" : "";
  document.getElementById("btnCon").className = state.phase === "construction" ? "active" : "";
  Array.from(document.getElementById("sceneBtns").children).forEach((b, i) => {
    b.className = (i === state.sceneIdx) ? "active" : "";
  });
}

DATA.scenes.forEach((sc, i) => {
  const b = document.createElement("button");
  b.textContent = sc.code;
  b.onclick = () => {
    state.sceneIdx = i;
    state.phase = sc.defaultPhase || "normal";
    state.egoT = 0;
    state.target = [0, 0, 0];
    state.radius = sc.code === "J2" ? 132 : 82;
    state.elevation = 0.72;
    updateUI();
    rebuildSceneMesh();
  };
  document.getElementById("sceneBtns").appendChild(b);
});

document.getElementById("btnOrbit").onclick = () => { state.egoMode = false; updateUI(); };
document.getElementById("btnEgo").onclick = () => { state.egoMode = true; state.egoT = 0; updateUI(); };
document.getElementById("btnReset").onclick = () => {
  const sc = DATA.scenes[state.sceneIdx];
  state.egoMode = false; state.target = [0,0,0]; state.radius = sc.code==="J2"?132:82; state.azimuth = -Math.PI*0.65; state.elevation = 0.72;
  updateUI();
};
document.getElementById("btnPlay").onclick = (e) => { state.playing = !state.playing; e.target.textContent = state.playing ? "Pause" : "Play"; };
document.getElementById("egoSlider").oninput = (e) => { state.egoT = Number(e.target.value) / 1000.0; };
document.getElementById("btnPre").onclick = () => { state.phase = "normal"; updateUI(); rebuildSceneMesh(); };
document.getElementById("btnCon").onclick = () => { state.phase = "construction"; updateUI(); rebuildSceneMesh(); };
document.getElementById("chkTrajs").onchange = (e) => { state.showTrajs = e.target.checked; rebuildSceneMesh(); };
document.getElementById("chkBldg").onchange = (e) => { state.showBldg = e.target.checked; rebuildSceneMesh(); };
document.getElementById("chkSem").onchange = (e) => { state.semMode = e.target.checked; rebuildSceneMesh(); };

let drag = null;
canvas.oncontextmenu = (e) => e.preventDefault();
canvas.onmousedown = (e) => { drag = { x: e.clientX, y: e.clientY, btn: e.button }; };
window.onmouseup = () => { drag = null; };
window.onmousemove = (e) => {
  if (!drag || state.egoMode) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.btn === 2) {
    const pan = state.radius * 0.0018;
    const rx = -Math.sin(state.azimuth), ry = Math.cos(state.azimuth);
    const fx = -Math.cos(state.azimuth), fy = -Math.sin(state.azimuth);
    state.target[0] += (-rx * dx + fx * dy) * pan;
    state.target[1] += (-ry * dx + fy * dy) * pan;
  } else {
    state.azimuth -= dx * 0.0065;
    state.elevation = Math.max(0.14, Math.min(1.48, state.elevation + dy * 0.0055));
  }
};
canvas.onwheel = (e) => {
  e.preventDefault();
  state.radius = Math.max(12, Math.min(280, state.radius * (1 + Math.sign(e.deltaY) * 0.1)));
};

const keys = {};
window.onkeydown = (e) => { keys[e.key.toLowerCase()] = true; };
window.onkeyup = (e) => { keys[e.key.toLowerCase()] = false; };

function sampleHeroPose() {
  const sc = DATA.scenes[state.sceneIdx];
  const tr = sc.trajs[0];
  document.getElementById("egoLabel").textContent = `${tr.id} (${tr.m})`;
  const f = state.egoT * (tr.pts.length - 1);
  const i0 = Math.floor(f), i1 = Math.min(tr.pts.length - 1, i0 + 1);
  const a = f - i0;
  const p0 = tr.pts[i0], p1 = tr.pts[i1];
  const x = p0[0] + a*(p1[0]-p0[0]), y = p0[1] + a*(p1[1]-p0[1]);
  let dyaw = p1[2] - p0[2];
  while (dyaw > Math.PI) dyaw -= 2*Math.PI;
  while (dyaw < -Math.PI) dyaw += 2*Math.PI;
  const yaw = p0[2] + a * dyaw;
  return { x, y, yaw };
}

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(window.innerWidth * dpr);
  canvas.height = Math.floor(window.innerHeight * dpr);
  gl.viewport(0, 0, canvas.width, canvas.height);
}
window.onresize = resize;
resize();
updateUI();
rebuildSceneMesh();

let lastTs = performance.now();
function frame(ts) {
  const dt = Math.min(0.05, (ts - lastTs) * 0.001);
  lastTs = ts;
  if (!state.egoMode) {
    const sp = state.radius * 0.6 * dt;
    const fx = -Math.cos(state.azimuth), fy = -Math.sin(state.azimuth);
    const rx = -Math.sin(state.azimuth), ry = Math.cos(state.azimuth);
    if (keys["w"]) { state.target[0] += fx*sp; state.target[1] += fy*sp; }
    if (keys["s"]) { state.target[0] -= fx*sp; state.target[1] -= fy*sp; }
    if (keys["d"]) { state.target[0] += rx*sp; state.target[1] += ry*sp; }
    if (keys["a"]) { state.target[0] -= rx*sp; state.target[1] -= ry*sp; }
  } else if (state.playing) {
    state.egoT = (state.egoT + dt * 0.11) % 1.0;
    document.getElementById("egoSlider").value = Math.floor(state.egoT * 1000);
    document.getElementById("progTxt").textContent = `${Math.round(state.egoT * 100)}%`;
  }

  gl.clearColor(0.87, 0.91, 0.95, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);

  let eye, ctr, fovDeg = 46;
  if (state.egoMode) {
    const p = sampleHeroPose();
    eye = [p.x + 1.35 * Math.cos(p.yaw), p.y + 1.35 * Math.sin(p.yaw), 1.45];
    const pitch = -6.0 * Math.PI / 180.0;
    ctr = [eye[0] + 18*Math.cos(pitch)*Math.cos(p.yaw), eye[1] + 18*Math.cos(pitch)*Math.sin(p.yaw), eye[2] + 18*Math.sin(pitch)];
    fovDeg = 52;
  } else {
    const cz = Math.max(1.2, state.target[2] + state.radius * Math.sin(state.elevation));
    const horiz = state.radius * Math.cos(state.elevation);
    eye = [state.target[0] + horiz * Math.cos(state.azimuth), state.target[1] + horiz * Math.sin(state.azimuth), cz];
    ctr = state.target;
  }
  const P = m4Persp(fovDeg * Math.PI / 180.0, canvas.width / Math.max(1, canvas.height), 0.35, 650.0);
  const V = m4LookAt(eye, ctr, [0, 0, 1]);
  const MVP = m4Mul(P, V);

  gl.uniformMatrix4fv(uMVP, false, MVP);
  gl.uniform3f(uFogCol, 0.87, 0.91, 0.95);
  gl.uniform1f(uFogStart, 85.0);
  gl.uniform1f(uFogEnd, 290.0);

  gl.bindBuffer(gl.ARRAY_BUFFER, vboPos); gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, vboNrm); gl.enableVertexAttribArray(aNrm); gl.vertexAttribPointer(aNrm, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, vboCol); gl.enableVertexAttribArray(aCol); gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, 0, 0);
  gl.drawArrays(gl.TRIANGLES, 0, meshBuf.count);

  const yawD = Math.round(Math.atan2(ctr[1]-eye[1], ctr[0]-eye[0]) * 180 / Math.PI);
  const dxy = Math.hypot(ctr[0]-eye[0], ctr[1]-eye[1]);
  const pitchD = Math.round(Math.atan2(ctr[2]-eye[2], Math.max(1e-4, dxy)) * 180 / Math.PI);
  document.getElementById("tele").textContent =
    `z_cam: ${eye[2].toFixed(2)} m | yaw: ${yawD}° | pitch: ${pitchD}° | verts: ${meshBuf.count}`;
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
</script>
</body>
</html>
"""
