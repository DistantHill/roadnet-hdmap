"""Paper 1 (RoadMap, ICRA 2021, arXiv:2106.02527) on-vehicle mapping & compression.

Full Scene 3 implementation covering:
1. Calibrated front camera intrinsics/extrinsics -> flat-ground (z = 0) Inverse
   Perspective Mapping (IPM, Eq. 1) clipped to the 12m x 8m ROI.
2. 0.1 x 0.1 x 0.1 m semantic voxel voting across 5 classes
   (ground, lane_line, stop_line, road_marker, crosswalk) with temporal decay
   for multi-pass dynamic map updating (Sec IV-D & V-A, Fig. 9).
3. BEV contour extraction compression (cv2.findContours RETR_CCOMP + delta-int16
   + zlib binary serialization, Sec V-B, target ~36 KB/km & ~21.2x) and
   round-trip decompression via cv2.drawContours (Sec VI-A, Fig. 6a-c).
4. Voxel-level map recovery evaluation (Precision / Recall / F1 / IoU / Chamfer).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import struct
from typing import Dict, List, Optional, Tuple
import zlib

import numpy as np

from crowdsourced_map.data_types import SemanticLabel, SemanticPointCloud


_PAYLOAD_MAGIC = b"RMAP"
_PAYLOAD_VERSION = 1


@dataclass(frozen=True)
class IpmConfig:
    """Inverse Perspective Mapping ROI parameters from RoadMap (ICRA 2021)."""

    roi_length_m: float = 12.0  # Forward longitudinal range [0, 12m]
    roi_width_m: float = 8.0  # Lateral range [-4m, +4m]
    ground_plane_z_m: float = 0.0
    voxel_size_m: float = 0.1


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera model with extrinsics mapping camera frame -> vehicle frame.

    Vehicle frame convention (FLU): x forward, y left, z up, flat road at z = 0.
    Optical camera frame convention: x right, y down, z forward along optical axis.
    """

    K: np.ndarray  # (3, 3) intrinsic matrix
    R_cam_to_veh: np.ndarray  # (3, 3) rotation from camera optical frame to vehicle frame
    t_cam_to_veh: np.ndarray  # (3,) camera optical center in vehicle frame (meters)
    image_width: int = 1280
    image_height: int = 720
    name: str = "front_camera"

    def __post_init__(self) -> None:
        object.__setattr__(self, "K", np.asarray(self.K, dtype=np.float64).reshape(3, 3))
        object.__setattr__(
            self, "R_cam_to_veh", np.asarray(self.R_cam_to_veh, dtype=np.float64).reshape(3, 3)
        )
        object.__setattr__(
            self, "t_cam_to_veh", np.asarray(self.t_cam_to_veh, dtype=np.float64).reshape(3)
        )

    @classmethod
    def default_front_camera(
        cls,
        fx: float = 720.0,
        fy: float = 720.0,
        cx: float = 640.0,
        cy: float = 360.0,
        cam_height_m: float = 1.5,
        cam_forward_m: float = 1.2,
        pitch_down_deg: float = 11.0,
        image_width: int = 1280,
        image_height: int = 720,
    ) -> "CameraModel":
        """Build a typical autonomous-driving front-center monocular camera."""
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Base transform: optical (x right, y down, z forward) -> FLU (x fwd, y left, z up)
        R_opt_to_flu = np.array(
            [
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        # Positive pitch around FLU y-axis tilts the forward +x axis downward toward -z.
        p = np.deg2rad(pitch_down_deg)
        R_pitch = np.array(
            [
                [np.cos(p), 0.0, np.sin(p)],
                [0.0, 1.0, 0.0],
                [-np.sin(p), 0.0, np.cos(p)],
            ],
            dtype=np.float64,
        )
        R_cam_to_veh = R_pitch @ R_opt_to_flu
        t_cam_to_veh = np.array([cam_forward_m, 0.0, cam_height_m], dtype=np.float64)
        return cls(
            K=K,
            R_cam_to_veh=R_cam_to_veh,
            t_cam_to_veh=t_cam_to_veh,
            image_width=image_width,
            image_height=image_height,
            name="default_front_camera",
        )


def build_ipm_homography(
    camera: CameraModel,
    ground_plane_z_m: float = 0.0,
) -> np.ndarray:
    """Compute exact 3x3 image-to-ground homography H_{img->ground} (RoadMap Eq. 1).

    Maps homogeneous image pixels [u, v, 1]^T to homogeneous ground plane
    coordinates [x_v, y_v, 1]^T at z = ground_plane_z_m in the vehicle frame.
    """
    R_v2c = camera.R_cam_to_veh.T
    t_v2c = -R_v2c @ camera.t_cam_to_veh
    # Ground plane point p_v = [x, y, z0]^T maps to K * (r1*x + r2*y + (r3*z0 + t_v2c)).
    H_g2i = camera.K @ np.column_stack(
        [R_v2c[:, 0], R_v2c[:, 1], R_v2c[:, 2] * ground_plane_z_m + t_v2c]
    )
    return np.linalg.inv(H_g2i)


def project_ground_to_image(
    points_xyz_veh: np.ndarray,
    camera: CameraModel,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project vehicle-frame 3D points into camera image coordinates (u, v).

    Returns (uv, valid_mask) where valid_mask checks positive depth and image bounds.
    """
    pts = np.asarray(points_xyz_veh, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=bool)
    p_cam = (pts - camera.t_cam_to_veh) @ camera.R_cam_to_veh
    depth = p_cam[:, 2]
    valid = depth > 0.2
    safe_z = np.where(valid, depth, 1.0)
    proj = (p_cam / safe_z[:, None]) @ camera.K.T
    uv = proj[:, :2]
    valid &= (
        (uv[:, 0] >= 0.0)
        & (uv[:, 0] < float(camera.image_width))
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < float(camera.image_height))
    )
    return uv, valid


def project_ipm_from_camera(
    uv_pixels: np.ndarray,
    pixel_labels: np.ndarray,
    camera: CameraModel,
    config: IpmConfig = IpmConfig(),
) -> SemanticPointCloud:
    """Explicit ray-plane intersection IPM using camera intrinsics/extrinsics (Eq. 1)."""
    uv = np.asarray(uv_pixels, dtype=np.float64).reshape(-1, 2)
    labels = np.asarray(pixel_labels, dtype=np.int32).reshape(-1)
    if len(uv) == 0:
        return SemanticPointCloud(np.zeros((0, 3)), np.zeros((0,), dtype=np.int32), frame_id="ego")

    K_inv = np.linalg.inv(camera.K)
    ones = np.ones((len(uv), 1), dtype=np.float64)
    rays_cam = np.hstack([uv, ones]) @ K_inv.T
    rays_veh = rays_cam @ camera.R_cam_to_veh.T

    # Intersect ray p(s) = t_cam + s * rays_veh with z = ground_plane_z_m.
    dz = rays_veh[:, 2]
    forward_down = dz < -1e-6
    if not np.any(forward_down):
        return SemanticPointCloud(np.zeros((0, 3)), np.zeros((0,), dtype=np.int32), frame_id="ego")

    rays_valid = rays_veh[forward_down]
    labels_valid = labels[forward_down]
    s = (config.ground_plane_z_m - camera.t_cam_to_veh[2]) / rays_valid[:, 2]
    pts = camera.t_cam_to_veh[None, :] + s[:, None] * rays_valid

    half_w = config.roi_width_m * 0.5
    mask = (
        (s > 0.0)
        & (pts[:, 0] >= 0.0)
        & (pts[:, 0] <= config.roi_length_m)
        & (pts[:, 1] >= -half_w)
        & (pts[:, 1] <= half_w)
    )
    pts_roi = pts[mask].copy()
    pts_roi[:, 2] = config.ground_plane_z_m
    return SemanticPointCloud(
        points=pts_roi,
        labels=labels_valid[mask],
        frame_id="ego",
        metadata={
            "ipm_roi_m": (config.roi_length_m, config.roi_width_m),
            "camera_name": camera.name,
        },
    )


@dataclass(frozen=True)
class PoseGraphFactor:
    """Factor representation representing odometry or GPS constraints in RoadMap PGO."""

    factor_type: str  # "odometry" | "gps"
    from_node: int
    to_node: int
    measurement_4x4: np.ndarray
    information_weight: float = 1.0


@dataclass
class CompressionMetrics:
    """Detailed quantitative metrics for BEV contour compression & decompression."""

    backend: str
    road_length_m: float
    raw_fg_voxels: int
    raw_total_voxels: int
    raw_cloud_f32_bytes: int
    raw_cloud_f64_bytes: int
    raw_bev_grid_bytes: int
    raw_contour_vertex_bytes: int
    compressed_payload_bytes: int
    kb_per_km: float
    raw_cloud_mb: float
    raw_bev_grid_mb: float
    compressed_kb: float
    ratio_vs_raw_cloud_f32: float
    ratio_vs_bev_grid: float
    contour_count: int
    vertex_count: int
    hole_contour_count: int
    voxel_precision: float = 0.0
    voxel_recall: float = 0.0
    voxel_f1: float = 0.0
    voxel_iou: float = 0.0
    mean_chamfer_m: float = 0.0
    per_class_iou: Dict[str, float] = field(default_factory=dict)


def project_ipm_points(
    uv_pixels: np.ndarray,
    pixel_labels: np.ndarray,
    homography_img_to_ground: np.ndarray,
    config: IpmConfig = IpmConfig(),
) -> SemanticPointCloud:
    """Project segmented image pixels onto the flat z=0 ground plane and clip to 12m x 8m ROI."""
    uv = np.asarray(uv_pixels, dtype=np.float64).reshape(-1, 2)
    labels = np.asarray(pixel_labels, dtype=np.int32).reshape(-1)
    H = np.asarray(homography_img_to_ground, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError(f"Expected 3x3 homography matrix, got {H.shape}")
    if len(uv) == 0:
        return SemanticPointCloud(np.zeros((0, 3)), np.zeros((0,), dtype=np.int32), frame_id="ego")

    ones = np.ones((len(uv), 1), dtype=np.float64)
    homo = np.hstack([uv, ones]) @ H.T
    w = np.where(np.abs(homo[:, 2:3]) < 1e-9, 1e-9, homo[:, 2:3])
    xy = homo[:, :2] / w

    half_w = config.roi_width_m * 0.5
    mask = (
        (xy[:, 0] >= 0.0)
        & (xy[:, 0] <= config.roi_length_m)
        & (xy[:, 1] >= -half_w)
        & (xy[:, 1] <= half_w)
    )
    xy_roi = xy[mask]
    z_roi = np.full((len(xy_roi), 1), config.ground_plane_z_m, dtype=np.float64)
    return SemanticPointCloud(
        points=np.hstack([xy_roi, z_roi]),
        labels=labels[mask],
        frame_id="ego",
        metadata={"ipm_roi_m": (config.roi_length_m, config.roi_width_m)},
    )


class SemanticVoxelMap:
    """0.1 x 0.1 x 0.1 m semantic voxel voting map (RoadMap ICRA 2021, Sec IV-D & V-A).

    Supports multi-frame majority voting to suppress ~15% per-frame semantic label
    noise as well as exponential temporal decay for dynamic map updating when lane
    markings are repainted or modified across passes (Paper 1 Fig. 9).
    """

    def __init__(
        self,
        voxel_size_m: float = 0.1,
        min_vote_count: float = 1.0,
        num_classes: int = 5,
    ) -> None:
        self.voxel_size_m = float(voxel_size_m)
        self.min_vote_count = float(min_vote_count)
        self.num_classes = int(num_classes)
        # Map voxel key (ix, iy, iz) -> np.ndarray shape (num_classes,) of float votes
        self._votes: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.num_frames_integrated: int = 0

    @property
    def voxel_count(self) -> int:
        return len(self._votes)

    def clear(self) -> None:
        self._votes.clear()
        self.num_frames_integrated = 0

    def apply_temporal_decay(
        self,
        decay_factor: float = 0.85,
        prune_threshold: float = 0.1,
        region_xy: Optional[Tuple[float, float, float, float]] = None,
    ) -> int:
        """Apply multiplicative forgetting to voxel votes (for dynamic redraw updating).

        Args:
            decay_factor: Factor in (0, 1] applied to existing vote weights.
            prune_threshold: Drop voxels whose total remaining vote falls below this.
            region_xy: Optional (xmin, ymin, xmax, ymax) bounds; when given, only
                decay voxels inside this region (modeling localized re-observation).

        Returns:
            Number of pruned voxels.
        """
        if not (0.0 < decay_factor <= 1.0):
            raise ValueError(f"decay_factor must be in (0, 1], got {decay_factor}")
        vs = self.voxel_size_m
        to_delete: List[Tuple[int, int, int]] = []
        if region_xy is not None:
            xmin, ymin, xmax, ymax = region_xy
            ix_min = int(np.floor(xmin / vs))
            ix_max = int(np.ceil(xmax / vs))
            iy_min = int(np.floor(ymin / vs))
            iy_max = int(np.ceil(ymax / vs))
            for key, hist in self._votes.items():
                if ix_min <= key[0] <= ix_max and iy_min <= key[1] <= iy_max:
                    hist *= decay_factor
                    if float(hist.sum()) < prune_threshold:
                        to_delete.append(key)
        else:
            for key, hist in self._votes.items():
                hist *= decay_factor
                if float(hist.sum()) < prune_threshold:
                    to_delete.append(key)
        for key in to_delete:
            del self._votes[key]
        return len(to_delete)

    def integrate(
        self,
        cloud: SemanticPointCloud,
        weight: float = 1.0,
        local_decay_factor: Optional[float] = None,
        decay_prune_threshold: float = 0.15,
    ) -> None:
        """Accumulate semantic label votes from a single frame or submap.

        When ``local_decay_factor`` is set (e.g. 0.72), previously accumulated votes
        inside the observed XY bounding box are decayed once before adding the new
        frame's evidence, allowing newly redrawn markings to overwrite obsolete ones.
        """
        if len(cloud.points) == 0:
            return
        if local_decay_factor is not None:
            pmin = cloud.points[:, :2].min(axis=0)
            pmax = cloud.points[:, :2].max(axis=0)
            self.apply_temporal_decay(
                decay_factor=local_decay_factor,
                prune_threshold=decay_prune_threshold,
                region_xy=(float(pmin[0]), float(pmin[1]), float(pmax[0]), float(pmax[1])),
            )

        idx = np.floor(cloud.points / self.voxel_size_m).astype(np.int64)
        lbls = cloud.labels.astype(np.int64)
        # Group duplicate (ix, iy, iz, label) within the frame for fast integration
        valid = (lbls >= 0) & (lbls < self.num_classes)
        idx = idx[valid]
        lbls = lbls[valid]
        if len(lbls) == 0:
            return

        keys_mat = np.column_stack([idx, lbls])
        uniq, counts = np.unique(keys_mat, axis=0, return_counts=True)
        w = float(weight)
        nc = self.num_classes
        votes = self._votes
        for (ix, iy, iz, lbl), cnt in zip(uniq.tolist(), counts.tolist()):
            key = (ix, iy, iz)
            bucket = votes.get(key)
            if bucket is None:
                bucket = np.zeros(nc, dtype=np.float64)
                votes[key] = bucket
            bucket[lbl] += cnt * w
        self.num_frames_integrated += 1

    def export_point_cloud(
        self,
        frame_id: str = "world",
        exclude_ground: bool = False,
        min_confidence: float = 0.0,
    ) -> SemanticPointCloud:
        """Resolve each voxel by majority semantic vote."""
        pts: List[Tuple[float, float, float]] = []
        lbls: List[int] = []
        confs: List[float] = []
        vs = self.voxel_size_m
        min_votes = self.min_vote_count
        for (ix, iy, iz), hist in self._votes.items():
            best_label = int(np.argmax(hist))
            best_count = float(hist[best_label])
            if best_count < min_votes:
                continue
            if exclude_ground and best_label == int(SemanticLabel.GROUND):
                continue
            total = float(hist.sum())
            conf = best_count / total if total > 0.0 else 0.0
            if conf < min_confidence:
                continue
            pts.append(((ix + 0.5) * vs, (iy + 0.5) * vs, (iz + 0.5) * vs))
            lbls.append(best_label)
            confs.append(conf)
        if not pts:
            return SemanticPointCloud(
                np.zeros((0, 3)), np.zeros((0,), dtype=np.int32), frame_id=frame_id
            )
        return SemanticPointCloud(
            points=np.asarray(pts, dtype=np.float64),
            labels=np.asarray(lbls, dtype=np.int32),
            frame_id=frame_id,
            metadata={
                "voxel_size_m": vs,
                "num_frames": self.num_frames_integrated,
                "mean_confidence": float(np.mean(confs)),
            },
        )

    def export_foreground_with_confidence(
        self,
        region_xy: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (points_xyz, labels, confidence) for foreground voxels (optional crop)."""
        pts: List[Tuple[float, float, float]] = []
        lbls: List[int] = []
        confs: List[float] = []
        vs = self.voxel_size_m
        min_votes = self.min_vote_count
        for (ix, iy, iz), hist in self._votes.items():
            x = (ix + 0.5) * vs
            y = (iy + 0.5) * vs
            if region_xy is not None:
                xmin, ymin, xmax, ymax = region_xy
                if not (xmin <= x <= xmax and ymin <= y <= ymax):
                    continue
            best_label = int(np.argmax(hist))
            best_count = float(hist[best_label])
            if best_label == int(SemanticLabel.GROUND) or best_count < min_votes:
                continue
            total = float(hist.sum())
            # Also exclude foreground voxels outvoted by ground unless min_vote_count met
            pts.append((x, y, (iz + 0.5) * vs))
            lbls.append(best_label)
            confs.append(best_count / total if total > 0.0 else 0.0)
        if not pts:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.float64),
            )
        return (
            np.asarray(pts, dtype=np.float64),
            np.asarray(lbls, dtype=np.int32),
            np.asarray(confs, dtype=np.float64),
        )


def _rasterize_bev_grid(
    cloud: SemanticPointCloud,
    voxel_size_m: float = 0.1,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Rasterize non-ground semantic points into a 2D BEV label grid (1 px = 1 voxel)."""
    fg_mask = cloud.labels != int(SemanticLabel.GROUND)
    pts = cloud.points[fg_mask]
    lbls = cloud.labels[fg_mask]
    if len(pts) == 0:
        return np.zeros((1, 1), dtype=np.uint8), (0.0, 0.0)
    min_xy = np.floor(pts[:, :2].min(axis=0) / voxel_size_m) * voxel_size_m
    max_xy = np.floor(pts[:, :2].max(axis=0) / voxel_size_m) * voxel_size_m
    width = int(round((max_xy[0] - min_xy[0]) / voxel_size_m)) + 1
    height = int(round((max_xy[1] - min_xy[1]) / voxel_size_m)) + 1
    grid = np.zeros((height, width), dtype=np.uint8)
    cols = np.clip(np.floor((pts[:, 0] - min_xy[0]) / voxel_size_m).astype(int), 0, width - 1)
    rows = np.clip(np.floor((pts[:, 1] - min_xy[1]) / voxel_size_m).astype(int), 0, height - 1)
    grid[rows, cols] = lbls.astype(np.uint8)
    return grid, (float(min_xy[0]), float(min_xy[1]))


def serialize_contour_payload(
    origin_xy: Tuple[float, float],
    voxel_size_m: float,
    grid_shape: Tuple[int, int],
    contour_records: List[Tuple[int, int, np.ndarray]],
) -> bytes:
    """Pack semantic contours into a compact zlib-compressed binary payload.

    Each record is ``(semantic_label, is_hole_flag, vertices_int32_Nx2)``.
    The first vertex of each contour is stored as int32 ``(x0, y0)`` and all
    subsequent vertices as delta-encoded int16 ``(dx, dy)`` (with safe clamping/
    overflow fallback via magic step), then compressed with ``zlib`` level 9.
    """
    buf = bytearray()
    # Header: magic(4s) version(B) origin_x(d) origin_y(d) vs(f) h(I) w(I) n_rec(I)
    buf.extend(
        struct.pack(
            "<4sBddfIII",
            _PAYLOAD_MAGIC,
            _PAYLOAD_VERSION,
            float(origin_xy[0]),
            float(origin_xy[1]),
            float(voxel_size_m),
            int(grid_shape[0]),
            int(grid_shape[1]),
            int(len(contour_records)),
        )
    )
    for lbl, is_hole, verts in contour_records:
        arr = np.asarray(verts, dtype=np.int32).reshape(-1, 2)
        n = len(arr)
        if n == 0:
            continue
        x0, y0 = int(arr[0, 0]), int(arr[0, 1])
        if n > 1:
            deltas = np.diff(arr, axis=0)
            fits_i16 = int(np.max(np.abs(deltas))) <= 32767
        else:
            deltas = np.zeros((0, 2), dtype=np.int32)
            fits_i16 = True
        flags = (1 if is_hole else 0) | (0 if fits_i16 else 2)
        buf.extend(struct.pack("<BBHii", int(lbl), flags, int(n), x0, y0))
        if n > 1:
            if fits_i16:
                buf.extend(deltas.astype("<i2", copy=False).tobytes())
            else:
                buf.extend(deltas.astype("<i4", copy=False).tobytes())
    return zlib.compress(bytes(buf), level=9)


def deserialize_contour_payload(payload: bytes) -> Dict[str, object]:
    """Decode a zlib-compressed RoadMap binary contour payload."""
    raw = zlib.decompress(payload)
    hdr_fmt = "<4sBddfIII"
    hdr_size = struct.calcsize(hdr_fmt)
    magic, version, ox, oy, vs, h, w, n_rec = struct.unpack_from(hdr_fmt, raw, 0)
    if magic != _PAYLOAD_MAGIC or version != _PAYLOAD_VERSION:
        raise ValueError(f"Invalid RoadMap payload header: magic={magic!r}, version={version}")
    offset = hdr_size
    contours_by_class: Dict[int, List[np.ndarray]] = {}
    holes_by_class: Dict[int, List[bool]] = {}
    rec_fmt = "<BBHii"
    rec_size = struct.calcsize(rec_fmt)
    for _ in range(n_rec):
        lbl, flags, n, x0, y0 = struct.unpack_from(rec_fmt, raw, offset)
        offset += rec_size
        is_hole = bool(flags & 1)
        is_i32 = bool(flags & 2)
        verts = np.empty((n, 2), dtype=np.int32)
        verts[0] = (x0, y0)
        if n > 1:
            if is_i32:
                nbytes = (n - 1) * 8
                deltas = np.frombuffer(raw, dtype="<i4", count=(n - 1) * 2, offset=offset).reshape(
                    n - 1, 2
                )
            else:
                nbytes = (n - 1) * 4
                deltas = (
                    np.frombuffer(raw, dtype="<i2", count=(n - 1) * 2, offset=offset)
                    .reshape(n - 1, 2)
                    .astype(np.int32)
                )
            offset += nbytes
            verts[1:] = np.cumsum(deltas, axis=0) + verts[0]
        contours_by_class.setdefault(int(lbl), []).append(verts)
        holes_by_class.setdefault(int(lbl), []).append(is_hole)
    return {
        "origin_xy": (float(ox), float(oy)),
        "voxel_size_m": float(vs),
        "grid_shape": (int(h), int(w)),
        "contours_by_class": contours_by_class,
        "holes_by_class": holes_by_class,
    }


def compress_bev_contours(
    cloud: SemanticPointCloud,
    voxel_size_m: float = 0.1,
    approx_epsilon_px: float = 0.8,
    retrieval_mode: str = "ccomp",
    min_contour_area_px: float = 0.0,
    morph_close_px: int = 0,
    use_zlib: bool = True,
) -> Dict[str, object]:
    """Compress a 0.1m semantic voxel map via BEV contour extraction (RoadMap Sec V-B).

    Uses ``cv2.findContours`` (``RETR_CCOMP`` by default to preserve holes inside
    closed markings such as arrows/crosswalk frames, or ``RETR_EXTERNAL``) followed
    by polygon approximation (``approxPolyDP``), delta-int16 encoding, and zlib
    compression. Keeps full backward compatibility with the smoke-test packet keys.
    """
    grid, origin_xy = _rasterize_bev_grid(cloud, voxel_size_m=voxel_size_m)
    fg_mask = cloud.labels != int(SemanticLabel.GROUND)
    raw_fg_voxels = int(np.count_nonzero(fg_mask))
    raw_cloud_f32_bytes = raw_fg_voxels * 13  # float32 xyz (12B) + uint8 label (1B)
    raw_cloud_f64_bytes = raw_fg_voxels * 28  # float64 xyz (24B) + int32 label (4B)
    raw_bev_grid_bytes = int(grid.nbytes)

    contours_by_class: Dict[int, List[np.ndarray]] = {}
    holes_by_class: Dict[int, List[bool]] = {}
    contour_records: List[Tuple[int, int, np.ndarray]] = []
    vertex_bytes = 0
    contour_count = 0
    hole_contour_count = 0
    vertex_count = 0
    backend = "numpy_boundary_fallback"

    try:
        import cv2  # type: ignore

        backend = "opencv_contours"
        mode = cv2.RETR_CCOMP if retrieval_mode.lower() == "ccomp" else cv2.RETR_EXTERNAL
        kernel = (
            cv2.getStructuringElement(cv2.MORPH_RECT, (morph_close_px, morph_close_px))
            if morph_close_px > 1
            else None
        )
        for lbl in sorted(int(v) for v in np.unique(grid) if v > 0):
            mask = (grid == lbl).astype(np.uint8) * 255
            if kernel is not None:
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, hierarchy = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            hier = hierarchy[0] if hierarchy is not None else None
            cls_cnts: List[np.ndarray] = []
            cls_holes: List[bool] = []
            for idx, cnt in enumerate(contours):
                if min_contour_area_px > 0.0 and cv2.contourArea(cnt) < min_contour_area_px:
                    continue
                is_hole = bool(hier is not None and mode == cv2.RETR_CCOMP and hier[idx][3] != -1)
                if approx_epsilon_px > 0.0:
                    approx = cv2.approxPolyDP(cnt, epsilon=approx_epsilon_px, closed=True)
                else:
                    approx = cnt
                arr = approx.reshape(-1, 2).astype(np.int32)
                if len(arr) == 0:
                    continue
                cls_cnts.append(arr.astype(np.int32))
                cls_holes.append(is_hole)
                contour_records.append((lbl, 1 if is_hole else 0, arr))
                vertex_bytes += len(arr) * 4  # int16 x,y
                vertex_count += len(arr)
                contour_count += 1
                if is_hole:
                    hole_contour_count += 1
            if cls_cnts:
                contours_by_class[lbl] = cls_cnts
                holes_by_class[lbl] = cls_holes
    except ImportError:
        for lbl in sorted(int(v) for v in np.unique(grid) if v > 0):
            mask = grid == lbl
            padded = np.pad(mask, 1, mode="constant", constant_values=False)
            interior = (
                mask
                & padded[:-2, 1:-1]
                & padded[2:, 1:-1]
                & padded[1:-1, :-2]
                & padded[1:-1, 2:]
            )
            boundary = mask & (~interior)
            rr, cc = np.where(boundary)
            arr = np.column_stack([cc, rr]).astype(np.int32)
            if len(arr) > 0:
                contours_by_class[lbl] = [arr]
                holes_by_class[lbl] = [False]
                contour_records.append((lbl, 0, arr))
                contour_count += 1
                vertex_count += len(arr)
            vertex_bytes += int(max(len(arr), 1) * 2)

    payload = (
        serialize_contour_payload(origin_xy, voxel_size_m, tuple(grid.shape), contour_records)
        if use_zlib and backend == "opencv_contours"
        else b""
    )
    encoded_bytes = int(len(payload)) if payload else int(vertex_bytes)

    return {
        "backend": backend,
        "origin_xy": origin_xy,
        "voxel_size_m": float(voxel_size_m),
        "grid_shape": tuple(grid.shape),
        "contours_by_class": contours_by_class,
        "holes_by_class": holes_by_class,
        "encoded_bytes": encoded_bytes,
        "payload_bytes": int(len(payload)) if payload else encoded_bytes,
        "raw_contour_vertex_bytes": int(vertex_bytes),
        "zlib_payload": payload,
        "raw_fg_voxels": raw_fg_voxels,
        "raw_total_voxels": int(len(cloud.points)),
        "raw_cloud_f32_bytes": raw_cloud_f32_bytes,
        "raw_cloud_f64_bytes": raw_cloud_f64_bytes,
        "raw_bev_grid_bytes": raw_bev_grid_bytes,
        "compression_ratio_vs_raw_cloud": (
            float(raw_cloud_f32_bytes / encoded_bytes) if encoded_bytes > 0 else 0.0
        ),
        "compression_ratio_vs_bev_grid": (
            float(raw_bev_grid_bytes / encoded_bytes) if encoded_bytes > 0 else 0.0
        ),
        "contour_count": contour_count,
        "hole_contour_count": hole_contour_count,
        "vertex_count": vertex_count,
        "retrieval_mode": retrieval_mode,
        "approx_epsilon_px": float(approx_epsilon_px),
    }


def decompress_bev_contours(
    packet: Dict[str, object],
    frame_id: str = "world",
    from_payload: bool = True,
) -> SemanticPointCloud:
    """Reconstruct semantic 0.1m point cloud from a compressed BEV contour packet.

    When ``from_payload=True`` and ``zlib_payload`` is present, decodes strictly
    from the serialized binary bytes to verify true end-to-end cloud-to-vehicle
    compression/decompression.
    """
    payload = packet.get("zlib_payload")
    if from_payload and isinstance(payload, (bytes, bytearray)) and len(payload) > 0:
        decoded = deserialize_contour_payload(bytes(payload))
        origin_x, origin_y = decoded["origin_xy"]  # type: ignore[misc]
        vs = float(decoded["voxel_size_m"])  # type: ignore[arg-type]
        height, width = decoded["grid_shape"]  # type: ignore[misc]
        contours_by_class: Dict[int, List[np.ndarray]] = decoded["contours_by_class"]  # type: ignore[assignment]
        holes_by_class: Dict[int, List[bool]] = decoded["holes_by_class"]  # type: ignore[assignment]
    else:
        origin_x, origin_y = packet["origin_xy"]  # type: ignore[misc]
        vs = float(packet["voxel_size_m"])  # type: ignore[arg-type]
        height, width = packet["grid_shape"]  # type: ignore[misc]
        contours_by_class = packet["contours_by_class"]  # type: ignore[assignment]
        holes_by_class = packet.get("holes_by_class", {})  # type: ignore[assignment]

    grid = np.zeros((height, width), dtype=np.uint8)

    if packet.get("backend") == "opencv_contours":
        import cv2  # type: ignore

        for lbl, contours in contours_by_class.items():
            if not contours:
                continue
            holes = holes_by_class.get(lbl, [False] * len(contours))
            outer = [c.reshape(-1, 1, 2).astype(np.int32) for c, h in zip(contours, holes) if not h]
            inner = [c.reshape(-1, 1, 2).astype(np.int32) for c, h in zip(contours, holes) if h]
            if outer:
                # Draw into a per-class mask first so holes only cut out the same class
                cls_mask = np.zeros((height, width), dtype=np.uint8)
                cv2.drawContours(cls_mask, outer, contourIdx=-1, color=1, thickness=-1)
                if inner:
                    cv2.drawContours(cls_mask, inner, contourIdx=-1, color=0, thickness=-1)
                grid[cls_mask > 0] = int(lbl)
    else:
        for lbl, contours in contours_by_class.items():
            for arr in contours:
                if len(arr) == 0:
                    continue
                cols = np.clip(arr[:, 0], 0, width - 1)
                rows = np.clip(arr[:, 1], 0, height - 1)
                grid[rows, cols] = int(lbl)

    rr, cc = np.where(grid > 0)
    if len(rr) == 0:
        return SemanticPointCloud(np.zeros((0, 3)), np.zeros((0,), dtype=np.int32), frame_id=frame_id)
    pts = np.column_stack(
        [origin_x + (cc + 0.5) * vs, origin_y + (rr + 0.5) * vs, np.zeros(len(rr), dtype=np.float64)]
    )
    lbls = grid[rr, cc].astype(np.int32)
    return SemanticPointCloud(points=pts, labels=lbls, frame_id=frame_id)


def compute_map_recovery_metrics(
    raw_cloud: SemanticPointCloud,
    recon_cloud: SemanticPointCloud,
    voxel_size_m: float = 0.1,
) -> Dict[str, object]:
    """Compare original vs decompressed foreground 0.1m semantic voxel maps."""
    from scipy.spatial import cKDTree

    raw_fg_mask = raw_cloud.labels != int(SemanticLabel.GROUND)
    rec_fg_mask = recon_cloud.labels != int(SemanticLabel.GROUND)
    raw_pts = raw_cloud.points[raw_fg_mask]
    raw_lbl = raw_cloud.labels[raw_fg_mask]
    rec_pts = recon_cloud.points[rec_fg_mask]
    rec_lbl = recon_cloud.labels[rec_fg_mask]

    def _to_key_set(pts: np.ndarray, lbl: np.ndarray) -> set:
        if len(pts) == 0:
            return set()
        ix = np.floor(pts[:, 0] / voxel_size_m).astype(np.int64)
        iy = np.floor(pts[:, 1] / voxel_size_m).astype(np.int64)
        return set(zip(ix.tolist(), iy.tolist(), lbl.tolist()))

    raw_set = _to_key_set(raw_pts, raw_lbl)
    rec_set = _to_key_set(rec_pts, rec_lbl)
    tp = len(raw_set & rec_set)
    union = len(raw_set | rec_set)
    precision = tp / len(rec_set) if rec_set else 0.0
    recall = tp / len(raw_set) if raw_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    iou = tp / union if union > 0 else 0.0

    per_class_iou: Dict[str, float] = {}
    for cls_id in (
        int(SemanticLabel.LANE_LINE),
        int(SemanticLabel.STOP_LINE),
        int(SemanticLabel.ROAD_MARKER),
        int(SemanticLabel.CROSSWALK),
    ):
        rs = {k for k in raw_set if k[2] == cls_id}
        cs = {k for k in rec_set if k[2] == cls_id}
        if not rs and not cs:
            continue
        inter = len(rs & cs)
        uni = len(rs | cs)
        per_class_iou[SemanticLabel(cls_id).name.lower()] = float(inter / uni) if uni > 0 else 0.0

    if len(raw_pts) > 0 and len(rec_pts) > 0:
        # Subsample symmetrically if huge to keep metric evaluation snappy
        max_pts = 40000
        rng = np.random.default_rng(0)
        rp = raw_pts[:, :2] if len(raw_pts) <= max_pts else raw_pts[rng.choice(len(raw_pts), max_pts, replace=False), :2]
        cp = rec_pts[:, :2] if len(rec_pts) <= max_pts else rec_pts[rng.choice(len(rec_pts), max_pts, replace=False), :2]
        d1, _ = cKDTree(cp).query(rp)
        d2, _ = cKDTree(rp).query(cp)
        chamfer_m = float(0.5 * (np.mean(d1) + np.mean(d2)))
    else:
        chamfer_m = 0.0

    return {
        "raw_fg_voxels": len(raw_set),
        "recon_fg_voxels": len(rec_set),
        "voxel_precision": float(precision),
        "voxel_recall": float(recall),
        "voxel_f1": float(f1),
        "voxel_iou": float(iou),
        "mean_chamfer_m": chamfer_m,
        "per_class_iou": per_class_iou,
    }


def summarize_compression_metrics(
    packet: Dict[str, object],
    road_length_m: float,
    recovery_metrics: Optional[Dict[str, object]] = None,
) -> CompressionMetrics:
    """Package compression and optional recovery statistics into a structured record."""
    encoded_bytes = int(packet["encoded_bytes"])
    raw_f32 = int(packet.get("raw_cloud_f32_bytes", 0))
    raw_f64 = int(packet.get("raw_cloud_f64_bytes", 0))
    raw_grid = int(packet.get("raw_bev_grid_bytes", 0))
    kb = encoded_bytes / 1024.0
    km = road_length_m / 1000.0
    rec = recovery_metrics or {}
    return CompressionMetrics(
        backend=str(packet["backend"]),
        road_length_m=float(road_length_m),
        raw_fg_voxels=int(packet.get("raw_fg_voxels", 0)),
        raw_total_voxels=int(packet.get("raw_total_voxels", 0)),
        raw_cloud_f32_bytes=raw_f32,
        raw_cloud_f64_bytes=raw_f64,
        raw_bev_grid_bytes=raw_grid,
        raw_contour_vertex_bytes=int(packet.get("raw_contour_vertex_bytes", encoded_bytes)),
        compressed_payload_bytes=encoded_bytes,
        kb_per_km=float(kb / km) if km > 0 else 0.0,
        raw_cloud_mb=float(raw_f32 / (1024.0 * 1024.0)),
        raw_bev_grid_mb=float(raw_grid / (1024.0 * 1024.0)),
        compressed_kb=float(kb),
        ratio_vs_raw_cloud_f32=float(raw_f32 / encoded_bytes) if encoded_bytes > 0 else 0.0,
        ratio_vs_bev_grid=float(raw_grid / encoded_bytes) if encoded_bytes > 0 else 0.0,
        contour_count=int(packet.get("contour_count", 0)),
        vertex_count=int(packet.get("vertex_count", 0)),
        hole_contour_count=int(packet.get("hole_contour_count", 0)),
        voxel_precision=float(rec.get("voxel_precision", 0.0)),
        voxel_recall=float(rec.get("voxel_recall", 0.0)),
        voxel_f1=float(rec.get("voxel_f1", 0.0)),
        voxel_iou=float(rec.get("voxel_iou", 0.0)),
        mean_chamfer_m=float(rec.get("mean_chamfer_m", 0.0)),
        per_class_iou=dict(rec.get("per_class_iou", {})),
    )
