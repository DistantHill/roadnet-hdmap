"""Paper 2 Sec III-C (1): Intersection Polygon extraction (pure geometry).

Around the SD-map rough seed point:
1. Run DBSCAN on ``crosswalk`` semantic points (convex polygon fit).
2. Run DBSCAN on ``stop_line`` semantic points (PCA line-segment fit).
3. Take the overall ``ConvexHull`` over all valid crosswalk & stop-line clusters
   (with optional padding) to form the ``IntersectionPolygon``.

Also provides exact segment-polygon boundary clipping utilities for Sec III-C (2).
Uses ``scikit-learn`` DBSCAN, ``scipy.spatial.ConvexHull``, and ``shapely`` when
installed, with clean pure-NumPy fallbacks so smoke tests remain dependency-light.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from crowdsourced_map.data_types import (
    IntersectionPolygon,
    SemanticLabel,
    SemanticPointCloud,
)


@dataclass(frozen=True)
class PolygonExtractionConfig:
    """Clustering and bounding parameters around an SD-map intersection seed."""

    search_window_m: float = 50.0  # 50m x 50m BEV semantic map around seed
    crosswalk_dbscan_eps_m: float = 1.2
    crosswalk_dbscan_min_samples: int = 5
    stop_line_dbscan_eps_m: float = 1.0
    stop_line_dbscan_min_samples: int = 4
    polygon_padding_m: float = 1.0


def _dbscan_labels(points_xy: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Cluster 2D points using sklearn.cluster.DBSCAN or pure-NumPy BFS fallback."""
    if len(points_xy) == 0:
        return np.zeros((0,), dtype=int)
    try:
        from sklearn.cluster import DBSCAN  # type: ignore

        return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points_xy)
    except ImportError:
        pass

    n = len(points_xy)
    diff = points_xy[:, None, :] - points_xy[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    neighbors = [np.where(dist[i] <= eps)[0] for i in range(n)]
    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nbrs = neighbors[i]
        if len(nbrs) < min_samples:
            continue
        labels[i] = cluster_id
        queue = [int(x) for x in nbrs if x != i]
        while queue:
            j = queue.pop(0)
            if not visited[j]:
                visited[j] = True
                nbrs_j = neighbors[j]
                if len(nbrs_j) >= min_samples:
                    queue.extend(int(x) for x in nbrs_j if not visited[x])
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1
    return labels


def _convex_hull_ccw(points_xy: np.ndarray) -> np.ndarray:
    """Compute 2D convex hull vertices ordered counter-clockwise."""
    pts = np.unique(np.asarray(points_xy, dtype=np.float64), axis=0)
    if len(pts) < 3:
        return pts
    try:
        from scipy.spatial import ConvexHull  # type: ignore

        hull = ConvexHull(pts)
        return pts[hull.vertices]
    except ImportError:
        pass

    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: List[np.ndarray] = []
    for p in sorted_pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: List[np.ndarray] = []
    for p in sorted_pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _fit_line_endpoints(points_xy: np.ndarray) -> np.ndarray:
    """PCA line-segment fit returning the two extreme projected endpoints of a stop line."""
    mean = points_xy.mean(axis=0)
    centered = points_xy - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    proj = centered @ direction
    p_min = mean + proj.min() * direction
    p_max = mean + proj.max() * direction
    return np.vstack([p_min, p_max])


def _pad_polygon_radially(vertices_xy: np.ndarray, padding_m: float) -> np.ndarray:
    """Expand a convex polygon outward from its centroid by ``padding_m``."""
    if padding_m <= 0.0 or len(vertices_xy) < 3:
        return vertices_xy
    centroid = vertices_xy.mean(axis=0)
    vecs = vertices_xy - centroid
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return vertices_xy + (vecs / norms) * padding_m


def polygon_area_m2(vertices_xy: np.ndarray) -> float:
    """Compute signed area magnitude of a 2D simple polygon (shoelace formula)."""
    poly = np.asarray(vertices_xy, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def extract_intersection_polygon(
    semantic_map: SemanticPointCloud,
    seed_xy: Tuple[float, float] = (0.0, 0.0),
    config: PolygonExtractionConfig = PolygonExtractionConfig(),
) -> IntersectionPolygon:
    """Extract the Intersection Polygon from BEV crosswalk and stop-line semantics."""
    local_cloud = semantic_map.crop_xy(seed_xy, config.search_window_m)
    cw_pts = local_cloud.filter_by_label(SemanticLabel.CROSSWALK)[:, :2]
    sl_pts = local_cloud.filter_by_label(SemanticLabel.STOP_LINE)[:, :2]

    cw_clusters: List[np.ndarray] = []
    if len(cw_pts) > 0:
        cw_lbls = _dbscan_labels(
            cw_pts, config.crosswalk_dbscan_eps_m, config.crosswalk_dbscan_min_samples
        )
        for cid in sorted(int(c) for c in np.unique(cw_lbls) if c >= 0):
            hull = _convex_hull_ccw(cw_pts[cw_lbls == cid])
            if len(hull) >= 3:
                cw_clusters.append(hull)

    sl_clusters: List[np.ndarray] = []
    if len(sl_pts) > 0:
        sl_lbls = _dbscan_labels(
            sl_pts, config.stop_line_dbscan_eps_m, config.stop_line_dbscan_min_samples
        )
        for cid in sorted(int(c) for c in np.unique(sl_lbls) if c >= 0):
            pts_c = sl_pts[sl_lbls == cid]
            if len(pts_c) >= 2:
                sl_clusters.append(_fit_line_endpoints(pts_c))

    all_boundary_pts: List[np.ndarray] = []
    all_boundary_pts.extend(cw_clusters)
    all_boundary_pts.extend(sl_clusters)
    if not all_boundary_pts:
        raise ValueError("No valid crosswalk or stop-line clusters found around seed_xy.")

    combined = np.vstack(all_boundary_pts)
    hull_vertices = _convex_hull_ccw(combined)
    hull_vertices = _pad_polygon_radially(hull_vertices, config.polygon_padding_m)
    return IntersectionPolygon(
        vertices_xy=hull_vertices,
        seed_xy=seed_xy,
        crosswalk_clusters=cw_clusters,
        stop_line_clusters=sl_clusters,
    )


def points_in_polygon(points_xy: np.ndarray, polygon_xy: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test returning boolean mask (N,)."""
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(polygon_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0 or len(poly) < 3:
        return np.zeros((len(pts),), dtype=bool)

    x = pts[:, 0]
    y = pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i, 0], poly[i, 1]
        xj, yj = poly[j, 0], poly[j, 1]
        intersect = ((yi > y) != (yj > y)) & (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        inside ^= intersect
        j = i
    return inside


def _segment_intersection_t(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> Optional[float]:
    """Return parameter t in [0, 1] where segment p0->p1 crosses segment q0->q1."""
    r = p1 - p0
    s = q1 - q0
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) < 1e-12:
        return None
    qp = q0 - p0
    t = float((qp[0] * s[1] - qp[1] * s[0]) / denom)
    u = float((qp[0] * r[1] - qp[1] * r[0]) / denom)
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return t
    return None


def segment_polygon_entry_exit(
    p_out: np.ndarray,
    p_in: np.ndarray,
    polygon_xy: np.ndarray,
) -> Optional[np.ndarray]:
    """Compute the exact intersection point where segment p_out->p_in crosses polygon boundary."""
    poly = np.asarray(polygon_xy, dtype=np.float64).reshape(-1, 2)
    n = len(poly)
    if n < 3:
        return None
    best_t: Optional[float] = None
    for i in range(n):
        t = _segment_intersection_t(p_out, p_in, poly[i], poly[(i + 1) % n])
        if t is not None and (best_t is None or t < best_t):
            best_t = t
    if best_t is None:
        return None
    return p_out + best_t * (p_in - p_out)


def clip_polyline_to_polygon(
    points_xy: np.ndarray,
    polygon_xy: np.ndarray,
    use_shapely: bool = True,
) -> Optional[np.ndarray]:
    """Clip a 2D polyline cleanly against a convex polygon boundary.

    Returns the clipped polyline starting on the polygon entry edge and ending
    on the exit edge (or ``None`` if no intersection exists).
    """
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(polygon_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2 or len(poly) < 3:
        return None

    if use_shapely:
        try:
            from shapely.geometry import LineString, Polygon  # type: ignore

            line = LineString(pts)
            shp_poly = Polygon(poly)
            inter = line.intersection(shp_poly)
            if inter.is_empty:
                return None
            if inter.geom_type == "LineString":
                coords = np.asarray(inter.coords, dtype=np.float64)
                return coords if len(coords) >= 2 else None
            if inter.geom_type == "MultiLineString":
                best = max(inter.geoms, key=lambda g: g.length)
                coords = np.asarray(best.coords, dtype=np.float64)
                return coords if len(coords) >= 2 else None
            return None
        except ImportError:
            pass

    mask = points_in_polygon(pts, poly)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None
    i0 = int(idx[0])
    i1 = int(idx[-1])
    clipped = list(pts[i0 : i1 + 1])
    if i0 > 0:
        entry = segment_polygon_entry_exit(pts[i0 - 1], pts[i0], poly)
        if entry is not None and np.linalg.norm(entry - clipped[0]) > 1e-6:
            clipped.insert(0, entry)
    if i1 + 1 < len(pts):
        exit_pt = segment_polygon_entry_exit(pts[i1 + 1], pts[i1], poly)
        if exit_pt is not None and np.linalg.norm(exit_pt - clipped[-1]) > 1e-6:
            clipped.append(exit_pt)
    if len(clipped) < 2:
        return None
    return np.asarray(clipped, dtype=np.float64)
