"""Paper 1 (RoadMap, ICRA 2021) Pose Graph Optimization + Semantic ICP + EKF.

Implements:
1. SE(2) Pose Graph Optimization (Sec IV-C, Eqs. 2-3) via sparse
   ``scipy.optimize.least_squares`` fusing wheel/IMU odometry factors ``r_o``
   across a GNSS-blocked urban canyon with RTK-GNSS factors ``r_g`` in open areas.
2. Per-class KD-Tree Semantic ICP (Sec VI-B, Eq. 5) matching live 12m x 8m IPM
   observations against the decompressed lightweight semantic map using weighted
   Gauss-Newton planar SE(2) optimization and Huber/distance gating.
3. Extended Kalman Filter (EKF) fusing noisy consumer odometry with Semantic ICP
   pose measurements + adaptive covariance & Mahalanobis innovation gating.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

from crowdsourced_map.data_types import SemanticLabel, SemanticPointCloud


def wrap_angle(angle_rad: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians to [-pi, pi]."""
    return (angle_rad + np.pi) % (2.0 * np.pi) - np.pi


def se2_compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compose SE(2) poses [x, y, yaw]."""
    ca, sa = np.cos(a[2]), np.sin(a[2])
    x = a[0] + ca * b[0] - sa * b[1]
    y = a[1] + sa * b[0] + ca * b[1]
    yaw = float(wrap_angle(a[2] + b[2]))
    return np.array([x, y, yaw], dtype=np.float64)


def se2_relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Relative SE(2) transform from pose ``a`` to pose ``b`` in frame ``a``."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    ca, sa = np.cos(a[2]), np.sin(a[2])
    lx = ca * dx + sa * dy
    ly = -sa * dx + ca * dy
    dyaw = float(wrap_angle(b[2] - a[2]))
    return np.array([lx, ly, dyaw], dtype=np.float64)


@dataclass(frozen=True)
class PgoConfig:
    """Noise sigmas and solver settings for RoadMap SE(2) Pose Graph Optimization."""

    odom_sigma_xy_m: float = 0.08
    odom_sigma_yaw_rad: float = np.deg2rad(0.45)
    gnss_sigma_xy_m: float = 0.05
    gnss_sigma_yaw_rad: float = np.deg2rad(1.0)
    huber_f_scale: float = 3.0
    max_nfev: int = 120


@dataclass
class PgoResult:
    """Result of SE(2) pose graph optimization."""

    optimized_poses: np.ndarray  # (N, 3) [x, y, yaw]
    initial_poses: np.ndarray  # (N, 3)
    initial_cost: float
    final_cost: float
    iterations: int
    success: bool
    rmse_odom_all_m: float = 0.0
    rmse_pgo_all_m: float = 0.0
    rmse_odom_canyon_m: float = 0.0
    rmse_pgo_canyon_m: float = 0.0
    max_odom_canyon_m: float = 0.0
    max_pgo_canyon_m: float = 0.0
    yaw_rmse_odom_deg: float = 0.0
    yaw_rmse_pgo_deg: float = 0.0


def optimize_pose_graph_se2(
    init_poses_xyyaw: np.ndarray,
    odom_edges: Sequence[Tuple[int, int, np.ndarray]],
    gnss_factors: Sequence[Tuple[int, np.ndarray]],
    config: PgoConfig = PgoConfig(),
    gt_poses_xyyaw: Optional[np.ndarray] = None,
    canyon_mask: Optional[np.ndarray] = None,
    gnss_sigmas_xy: Optional[Sequence[float]] = None,
    use_gnss_yaw: bool = False,
) -> PgoResult:
    """Optimize 2D trajectory poses fusing odometry factors ``r_o`` and GNSS factors ``r_g``.

    Paper 1 Sec IV-C (Eqs. 2-3):
        min_X  sum ||r_o(x_k, x_{k+1})||^2 + sum ||r_g(x_k)||^2
    where ``r_o`` enforces wheel/IMU relative motion in body frame and ``r_g`` anchors
    poses in open-sky areas where RTK-GNSS is valid.
    """
    init = np.asarray(init_poses_xyyaw, dtype=np.float64).reshape(-1, 3)
    n_poses = len(init)
    if n_poses < 2:
        return PgoResult(
            optimized_poses=init.copy(),
            initial_poses=init.copy(),
            initial_cost=0.0,
            final_cost=0.0,
            iterations=0,
            success=True,
        )

    odom_i = np.array([e[0] for e in odom_edges], dtype=np.int64)
    odom_j = np.array([e[1] for e in odom_edges], dtype=np.int64)
    odom_z = np.asarray([e[2] for e in odom_edges], dtype=np.float64).reshape(-1, 3)
    n_odom = len(odom_i)

    gnss_k = np.array([g[0] for g in gnss_factors], dtype=np.int64)
    gnss_z = np.asarray([g[1] for g in gnss_factors], dtype=np.float64).reshape(len(gnss_factors), -1)
    n_gnss = len(gnss_k)
    if gnss_sigmas_xy is None:
        g_sig_xy = np.full(n_gnss, config.gnss_sigma_xy_m, dtype=np.float64)
    else:
        g_sig_xy = np.asarray(gnss_sigmas_xy, dtype=np.float64)
    has_yaw = use_gnss_yaw and gnss_z.shape[1] >= 3

    inv_o_xy = 1.0 / max(config.odom_sigma_xy_m, 1e-6)
    inv_o_yaw = 1.0 / max(config.odom_sigma_yaw_rad, 1e-6)
    inv_g_xy = 1.0 / np.maximum(g_sig_xy, 1e-6)
    inv_g_yaw = 1.0 / max(config.gnss_sigma_yaw_rad, 1e-6)

    n_res = n_odom * 3 + n_gnss * (3 if has_yaw else 2)
    n_vars = n_poses * 3

    # Build sparse Jacobian pattern so TRF handles 1000+ nodes in < 0.3s
    sparsity = lil_matrix((n_res, n_vars), dtype=np.int8)
    for idx in range(n_odom):
        r0 = idx * 3
        ci = odom_i[idx] * 3
        cj = odom_j[idx] * 3
        sparsity[r0 : r0 + 3, ci : ci + 3] = 1
        sparsity[r0 : r0 + 3, cj : cj + 3] = 1
    g_off = n_odom * 3
    for idx in range(n_gnss):
        ck = gnss_k[idx] * 3
        if has_yaw:
            r0 = g_off + idx * 3
            sparsity[r0 : r0 + 3, ck : ck + 3] = 1
        else:
            r0 = g_off + idx * 2
            sparsity[r0 : r0 + 2, ck : ck + 2] = 1
    jac_sparsity = sparsity.tocsc()

    def residual_fn(x_vec: np.ndarray) -> np.ndarray:
        poses = x_vec.reshape(n_poses, 3)
        res = np.empty(n_res, dtype=np.float64)

        if n_odom > 0:
            pi = poses[odom_i]
            pj = poses[odom_j]
            dx = pj[:, 0] - pi[:, 0]
            dy = pj[:, 1] - pi[:, 1]
            c = np.cos(pi[:, 2])
            s = np.sin(pi[:, 2])
            rel_x = c * dx + s * dy
            rel_y = -s * dx + c * dy
            rel_yaw = wrap_angle(pj[:, 2] - pi[:, 2])
            res[0 : n_odom * 3 : 3] = (rel_x - odom_z[:, 0]) * inv_o_xy
            res[1 : n_odom * 3 : 3] = (rel_y - odom_z[:, 1]) * inv_o_xy
            res[2 : n_odom * 3 : 3] = wrap_angle(rel_yaw - odom_z[:, 2]) * inv_o_yaw

        if n_gnss > 0:
            pk = poses[gnss_k]
            if has_yaw:
                res[g_off : g_off + n_gnss * 3 : 3] = (pk[:, 0] - gnss_z[:, 0]) * inv_g_xy
                res[g_off + 1 : g_off + n_gnss * 3 : 3] = (pk[:, 1] - gnss_z[:, 1]) * inv_g_xy
                res[g_off + 2 : g_off + n_gnss * 3 : 3] = (
                    wrap_angle(pk[:, 2] - gnss_z[:, 2]) * inv_g_yaw
                )
            else:
                res[g_off : g_off + n_gnss * 2 : 2] = (pk[:, 0] - gnss_z[:, 0]) * inv_g_xy
                res[g_off + 1 : g_off + n_gnss * 2 : 2] = (pk[:, 1] - gnss_z[:, 1]) * inv_g_xy
        return res

    def jacobian_fn(x_vec: np.ndarray):
        from scipy.sparse import csc_matrix

        poses = x_vec.reshape(n_poses, 3)
        rows: List[np.ndarray] = []
        cols: List[np.ndarray] = []
        vals: List[np.ndarray] = []

        if n_odom > 0:
            pi = poses[odom_i]
            pj = poses[odom_j]
            dx = pj[:, 0] - pi[:, 0]
            dy = pj[:, 1] - pi[:, 1]
            c = np.cos(pi[:, 2])
            s = np.sin(pi[:, 2])
            r0 = np.arange(n_odom, dtype=np.int64) * 3
            ci = odom_i * 3
            cj = odom_j * 3
            # d(rel_x)/d(xi, yi, th_i, xj, yj)
            rows.extend([r0, r0, r0, r0, r0])
            cols.extend([ci, ci + 1, ci + 2, cj, cj + 1])
            vals.extend(
                [
                    -c * inv_o_xy,
                    -s * inv_o_xy,
                    (-s * dx + c * dy) * inv_o_xy,
                    c * inv_o_xy,
                    s * inv_o_xy,
                ]
            )
            # d(rel_y)/d(xi, yi, th_i, xj, yj)
            rows.extend([r0 + 1, r0 + 1, r0 + 1, r0 + 1, r0 + 1])
            cols.extend([ci, ci + 1, ci + 2, cj, cj + 1])
            vals.extend(
                [
                    s * inv_o_xy,
                    -c * inv_o_xy,
                    (-c * dx - s * dy) * inv_o_xy,
                    -s * inv_o_xy,
                    c * inv_o_xy,
                ]
            )
            # d(rel_yaw)/d(th_i, th_j)
            ones_y = np.full(n_odom, inv_o_yaw, dtype=np.float64)
            rows.extend([r0 + 2, r0 + 2])
            cols.extend([ci + 2, cj + 2])
            vals.extend([-ones_y, ones_y])

        if n_gnss > 0:
            ck = gnss_k * 3
            if has_yaw:
                rg = g_off + np.arange(n_gnss, dtype=np.int64) * 3
                rows.extend([rg, rg + 1, rg + 2])
                cols.extend([ck, ck + 1, ck + 2])
                vals.extend([inv_g_xy, inv_g_xy, np.full(n_gnss, inv_g_yaw, dtype=np.float64)])
            else:
                rg = g_off + np.arange(n_gnss, dtype=np.int64) * 2
                rows.extend([rg, rg + 1])
                cols.extend([ck, ck + 1])
                vals.extend([inv_g_xy, inv_g_xy])

        return csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_res, n_vars),
        )

    del jac_sparsity
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    def _cost(r_vec: np.ndarray, use_huber: bool) -> float:
        if not use_huber:
            return float(0.5 * np.dot(r_vec, r_vec))
        a = np.abs(r_vec)
        d = config.huber_f_scale
        return float(np.sum(np.where(a <= d, 0.5 * a * a, d * (a - 0.5 * d))))

    def _solve_lm(x_start: np.ndarray, use_huber: bool, max_iters: int) -> Tuple[np.ndarray, float, int, bool]:
        x = x_start.copy()
        r = residual_fn(x)
        cost = _cost(r, use_huber)
        lam = 1e-3
        converged = False
        iters = 0
        for it in range(max_iters):
            iters = it + 1
            J = jacobian_fn(x)
            if use_huber:
                a = np.abs(r)
                d = config.huber_f_scale
                w = np.where(a <= d, 1.0, d / np.maximum(a, 1e-12))
                Jw = diags(w) @ J
                H = (Jw.T @ J).tocsc()
                g = Jw.T @ r
            else:
                H = (J.T @ J).tocsc()
                g = J.T @ r
            diag_h = np.maximum(H.diagonal(), 1.0)
            accepted = False
            for _ in range(10):
                H_lm = H + diags(lam * diag_h, format="csc")
                try:
                    step = -spsolve(H_lm, g)
                except Exception:
                    lam *= 10.0
                    continue
                if not np.all(np.isfinite(step)):
                    lam *= 10.0
                    continue
                x_new = x + step
                # Keep angles wrapped only on the final pose output so updates stay smooth.
                r_new = residual_fn(x_new)
                cost_new = _cost(r_new, use_huber)
                if cost_new < cost:
                    rel_drop = (cost - cost_new) / max(cost, 1e-12)
                    x, r, cost = x_new, r_new, cost_new
                    lam = max(lam * 0.25, 1e-9)
                    accepted = True
                    step_norm = float(np.max(np.abs(step)))
                    if step_norm < 1e-6 or rel_drop < 1e-8:
                        converged = True
                    break
                lam *= 5.0
            if converged or not accepted:
                if not accepted and float(np.linalg.norm(g, ord=np.inf)) < 1e-3:
                    converged = True
                break
        return x, cost, iters, converged

    x0 = init.ravel()
    # Unwrap initial yaw sequence smoothly to avoid +/-pi jumps during Gauss-Newton updates
    init_unwrapped = init.copy()
    init_unwrapped[:, 2] = np.unwrap(init_unwrapped[:, 2])
    x0 = init_unwrapped.ravel()
    init_cost = _cost(residual_fn(x0), False)

    # Stage 1: Exact sparse LM (linear least squares) pulls large canyon drift onto GNSS.
    x_lin, _, it1, ok1 = _solve_lm(x0, use_huber=False, max_iters=max(50, config.max_nfev))
    # Stage 2: Mild Huber IRLS polish guards against any outlier GNSS measurements.
    x_opt, final_cost, it2, ok2 = _solve_lm(x_lin, use_huber=True, max_iters=30)

    opt = x_opt.reshape(n_poses, 3).copy()
    opt[:, 2] = wrap_angle(opt[:, 2])

    out = PgoResult(
        optimized_poses=opt,
        initial_poses=init.copy(),
        initial_cost=init_cost,
        final_cost=float(final_cost),
        iterations=int(it1 + it2),
        success=bool(ok1 or ok2 or final_cost < init_cost * 0.2),
    )
    if gt_poses_xyyaw is not None:
        gt = np.asarray(gt_poses_xyyaw, dtype=np.float64).reshape(n_poses, 3)
        err_odom = np.linalg.norm(init[:, :2] - gt[:, :2], axis=1)
        err_opt = np.linalg.norm(opt[:, :2] - gt[:, :2], axis=1)
        out.rmse_odom_all_m = float(np.sqrt(np.mean(err_odom**2)))
        out.rmse_pgo_all_m = float(np.sqrt(np.mean(err_opt**2)))
        dyaw_odom = np.rad2deg(wrap_angle(init[:, 2] - gt[:, 2]))
        dyaw_opt = np.rad2deg(wrap_angle(opt[:, 2] - gt[:, 2]))
        out.yaw_rmse_odom_deg = float(np.sqrt(np.mean(dyaw_odom**2)))
        out.yaw_rmse_pgo_deg = float(np.sqrt(np.mean(dyaw_opt**2)))
        if canyon_mask is not None and np.any(canyon_mask):
            cm = np.asarray(canyon_mask, dtype=bool)
            out.rmse_odom_canyon_m = float(np.sqrt(np.mean(err_odom[cm] ** 2)))
            out.rmse_pgo_canyon_m = float(np.sqrt(np.mean(err_opt[cm] ** 2)))
            out.max_odom_canyon_m = float(np.max(err_odom[cm]))
            out.max_pgo_canyon_m = float(np.max(err_opt[cm]))
    return out


@dataclass(frozen=True)
class SemanticIcpConfig:
    """Parameters for RoadMap per-class KD-Tree Semantic ICP (Sec VI-B, Eq. 5)."""

    max_iterations: int = 12
    max_correspondence_m: float = 1.6
    huber_delta_m: float = 0.25
    convergence_eps: float = 1e-4
    min_correspondences: int = 12
    # Higher weight on stop lines, road markers, and crosswalks sharpens longitudinal lock.
    class_weights: Tuple[Tuple[int, float], ...] = (
        (int(SemanticLabel.LANE_LINE), 1.0),
        (int(SemanticLabel.STOP_LINE), 3.0),
        (int(SemanticLabel.ROAD_MARKER), 2.5),
        (int(SemanticLabel.CROSSWALK), 2.2),
    )


@dataclass
class SemanticIcpResult:
    """Aligned pose and diagnostic quality metrics from Semantic ICP."""

    pose_xyyaw: np.ndarray  # (3,) optimized [x, y, yaw]
    cov_3x3: np.ndarray  # (3, 3) approximate pose measurement covariance
    inlier_count: int
    total_obs: int
    inlier_ratio: float
    mean_residual_m: float
    iterations: int
    converged: bool


class SemanticMapMatcher:
    """Per-class KD-Tree Semantic ICP matcher against a decompressed RoadMap."""

    def __init__(
        self,
        map_cloud: SemanticPointCloud,
        config: SemanticIcpConfig = SemanticIcpConfig(),
    ) -> None:
        self.config = config
        self.class_weight_map: Dict[int, float] = dict(config.class_weights)
        self._trees: Dict[int, cKDTree] = {}
        self._class_pts: Dict[int, np.ndarray] = {}
        for cls_id in self.class_weight_map:
            pts = map_cloud.filter_by_label(cls_id)
            if len(pts) >= 3:
                xy = pts[:, :2].astype(np.float64)
                self._trees[cls_id] = cKDTree(xy)
                self._class_pts[cls_id] = xy

    def match(
        self,
        obs_cloud_ego: SemanticPointCloud,
        init_pose_xyyaw: np.ndarray,
    ) -> SemanticIcpResult:
        """Align ego-frame IPM semantic points to the global decompressed map (Eq. 5)."""
        pose = np.asarray(init_pose_xyyaw, dtype=np.float64).reshape(3).copy()
        fg_mask = obs_cloud_ego.labels != int(SemanticLabel.GROUND)
        obs_pts_all = obs_cloud_ego.points[fg_mask, :2]
        obs_lbl_all = obs_cloud_ego.labels[fg_mask]
        total_obs = int(len(obs_pts_all))

        # Keep only classes present in the map KD-trees
        obs_by_cls: Dict[int, np.ndarray] = {}
        for cls_id in self._trees:
            m = obs_lbl_all == cls_id
            if np.any(m):
                obs_by_cls[cls_id] = obs_pts_all[m]

        fallback_cov = np.diag([4.0, 4.0, np.deg2rad(8.0) ** 2])
        if not obs_by_cls:
            return SemanticIcpResult(pose, fallback_cov, 0, total_obs, 0.0, 9.9, 0, False)

        # Precompute ego-frame centroid-independent Jacobian pieces; refine [x, y, yaw]
        max_d = self.config.max_correspondence_m
        huber = self.config.huber_delta_m
        converged = False
        iters = 0
        last_inliers = 0
        last_residual = 9.9
        final_H = np.eye(3, dtype=np.float64) * 1e-2

        for it in range(self.config.max_iterations):
            iters = it + 1
            c = np.cos(pose[2])
            s = np.sin(pose[2])
            H = np.zeros((3, 3), dtype=np.float64)
            b = np.zeros(3, dtype=np.float64)
            sq_res_sum = 0.0
            abs_res_sum = 0.0
            n_inliers = 0

            for cls_id, ego_xy in obs_by_cls.items():
                tree = self._trees[cls_id]
                map_xy = self._class_pts[cls_id]
                cw = self.class_weight_map[cls_id]

                rx = c * ego_xy[:, 0] - s * ego_xy[:, 1]
                ry = s * ego_xy[:, 0] + c * ego_xy[:, 1]
                wx = rx + pose[0]
                wy = ry + pose[1]
                w_pts = np.column_stack([wx, wy])
                dists, nn_idx = tree.query(w_pts, distance_upper_bound=max_d)
                valid = np.isfinite(dists) & (dists <= max_d)
                if not np.any(valid):
                    continue

                err_x = wx[valid] - map_xy[nn_idx[valid], 0]
                err_y = wy[valid] - map_xy[nn_idx[valid], 1]
                d = dists[valid]
                rx_v = rx[valid]
                ry_v = ry[valid]

                # Huber IRLS weight per correspondence
                w = cw * np.where(d <= huber, 1.0, huber / np.maximum(d, 1e-6))

                # Planar residual e = [wx - mx, wy - my]; de/d(x, y, yaw) = [[1, 0, -ry], [0, 1, rx]]
                w_sum = float(np.sum(w))
                H[0, 0] += w_sum
                H[1, 1] += w_sum
                H[0, 2] -= float(np.sum(w * ry_v))
                H[1, 2] += float(np.sum(w * rx_v))
                H[2, 2] += float(np.sum(w * (rx_v * rx_v + ry_v * ry_v)))

                b[0] += float(np.sum(w * err_x))
                b[1] += float(np.sum(w * err_y))
                b[2] += float(np.sum(w * (-ry_v * err_x + rx_v * err_y)))

                sq_res_sum += float(np.sum(d * d))
                abs_res_sum += float(np.sum(d))
                n_inliers += int(len(d))

            if n_inliers < self.config.min_correspondences:
                break

            H[2, 0] = H[0, 2]
            H[2, 1] = H[1, 2]
            # Mild Levenberg-Marquardt damping prevents blow-up on weakly observable straight segments
            H_damped = H + np.diag([1e-1, 1e-1, 1.5])
            try:
                step = -np.linalg.solve(H_damped, b)
            except np.linalg.LinAlgError:
                break
            # Clamp per-iteration step for stability
            step_xy_norm = float(np.hypot(step[0], step[1]))
            if step_xy_norm > 0.8:
                scale = 0.8 / step_xy_norm
                step[0] *= scale
                step[1] *= scale
            step[2] = float(np.clip(step[2], -np.deg2rad(6.0), np.deg2rad(6.0)))

            pose[0] += step[0]
            pose[1] += step[1]
            pose[2] = float(wrap_angle(pose[2] + step[2]))
            last_inliers = n_inliers
            last_residual = abs_res_sum / n_inliers
            final_H = H + np.diag([1e-2, 1e-2, 0.2])

            if float(np.linalg.norm(step)) < self.config.convergence_eps:
                converged = True
                break

        inlier_ratio = float(last_inliers / total_obs) if total_obs > 0 else 0.0
        if last_inliers >= self.config.min_correspondences:
            # Approximate covariance from Gauss-Newton Hessian inverse scaled by residual variance
            # Add a small regularization floor tuned to 0.1m voxel quantization.
            sigma2 = max(last_residual**2, 0.03**2)
            try:
                cov_world = np.linalg.inv(final_H) * (sigma2 * 3.0)
            except np.linalg.LinAlgError:
                cov_world = fallback_cov
            # Inflate weakly-observed modes safely
            eigvals, eigvecs = np.linalg.eigh(0.5 * (cov_world + cov_world.T))
            eigvals = np.clip(eigvals, [0.02**2, 0.02**2, np.deg2rad(0.15) ** 2], [2.0**2, 2.0**2, np.deg2rad(6.0) ** 2])
            cov_3x3 = (eigvecs * eigvals) @ eigvecs.T
            if inlier_ratio < 0.35:
                cov_3x3 *= 4.0
        else:
            cov_3x3 = fallback_cov

        return SemanticIcpResult(
            pose_xyyaw=pose,
            cov_3x3=cov_3x3,
            inlier_count=last_inliers,
            total_obs=total_obs,
            inlier_ratio=inlier_ratio,
            mean_residual_m=float(last_residual),
            iterations=iters,
            converged=converged,
        )


@dataclass(frozen=True)
class EkfConfig:
    """Process noise & gating parameters for RoadMap EKF localization."""

    init_std_xy_m: float = 0.25
    init_std_yaw_rad: float = np.deg2rad(1.5)
    odom_std_trans_ratio: float = 0.08  # Accounts for consumer wheel-scale drift
    odom_std_trans_floor_m: float = 0.04
    odom_std_yaw_rad: float = np.deg2rad(0.45)
    mahalanobis_gate_chi2: float = 36.0  # Robust gating against outlier jumps without lockout
    min_inlier_ratio: float = 0.15


class RoadMapEkf:
    """3-DoF SE(2) EKF fusing noisy consumer odometry with Semantic ICP measurements."""

    def __init__(self, init_pose_xyyaw: np.ndarray, config: EkfConfig = EkfConfig()) -> None:
        self.config = config
        self.state = np.asarray(init_pose_xyyaw, dtype=np.float64).reshape(3).copy()
        self.P = np.diag(
            [
                config.init_std_xy_m**2,
                config.init_std_xy_m**2,
                config.init_std_yaw_rad**2,
            ]
        )

    def predict(self, rel_odom_xyyaw: np.ndarray) -> np.ndarray:
        """Propagate state and covariance using a body-frame odometry delta [dx, dy, dyaw]."""
        dx, dy, dyaw = float(rel_odom_xyyaw[0]), float(rel_odom_xyyaw[1]), float(rel_odom_xyyaw[2])
        yaw = self.state[2]
        c, s = np.cos(yaw), np.sin(yaw)

        self.state[0] += c * dx - s * dy
        self.state[1] += s * dx + c * dy
        self.state[2] = float(wrap_angle(yaw + dyaw))

        F = np.array(
            [
                [1.0, 0.0, -s * dx - c * dy],
                [0.0, 1.0, c * dx - s * dy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist = float(np.hypot(dx, dy))
        q_lon = max(dist * self.config.odom_std_trans_ratio, self.config.odom_std_trans_floor_m) ** 2
        q_lat = max(dist * self.config.odom_std_trans_ratio * 0.6, self.config.odom_std_trans_floor_m * 0.7) ** 2
        q_yaw = (self.config.odom_std_yaw_rad * (1.0 + 0.5 * dist)) ** 2
        R_rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        Q = R_rot @ np.diag([q_lon, q_lat, q_yaw]) @ R_rot.T
        self.P = F @ self.P @ F.T + Q
        return self.state.copy()

    def update_icp(
        self,
        meas_xyyaw: np.ndarray,
        meas_cov_3x3: np.ndarray,
        inlier_ratio: float,
    ) -> bool:
        """Update state with a Semantic ICP pose measurement using Mahalanobis gating."""
        if inlier_ratio < self.config.min_inlier_ratio:
            return False
        y = np.asarray(meas_xyyaw, dtype=np.float64).reshape(3) - self.state
        y[2] = float(wrap_angle(y[2]))
        S = self.P + meas_cov_3x3
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False
        maha2 = float(y.T @ S_inv @ y)
        if maha2 > self.config.mahalanobis_gate_chi2:
            return False
        K = self.P @ S_inv
        self.state = self.state + K @ y
        self.state[2] = float(wrap_angle(self.state[2]))
        I_K = np.eye(3, dtype=np.float64) - K
        # Joseph form keeps covariance symmetric PSD
        self.P = I_K @ self.P @ I_K.T + K @ meas_cov_3x3 @ K.T
        return True


@dataclass
class LocalizationEval:
    """Ego-frame x (longitudinal), y (lateral), and yaw errors (Paper 1 Table I & Fig. 10)."""

    method: str
    poses: np.ndarray  # (T, 3)
    abs_err_x_m: np.ndarray  # longitudinal absolute error
    abs_err_y_m: np.ndarray  # lateral absolute error
    abs_err_yaw_deg: np.ndarray  # heading absolute error (deg)
    mean_x_m: float
    p90_x_m: float
    mean_y_m: float
    p90_y_m: float
    mean_yaw_deg: float
    p90_yaw_deg: float
    rmse_xy_m: float
    max_xy_m: float
    update_accept_rate: float = 1.0

    def to_summary_dict(self) -> Dict[str, float]:
        return {
            "mean_x_m": round(self.mean_x_m, 4),
            "p90_x_m": round(self.p90_x_m, 4),
            "mean_y_m": round(self.mean_y_m, 4),
            "p90_y_m": round(self.p90_y_m, 4),
            "mean_yaw_deg": round(self.mean_yaw_deg, 4),
            "p90_yaw_deg": round(self.p90_yaw_deg, 4),
            "rmse_xy_m": round(self.rmse_xy_m, 4),
            "max_xy_m": round(self.max_xy_m, 4),
            "update_accept_rate": round(self.update_accept_rate, 4),
        }


def evaluate_ego_frame_errors(
    method: str,
    est_poses: np.ndarray,
    gt_poses: np.ndarray,
    update_accept_rate: float = 1.0,
) -> LocalizationEval:
    """Compute ego-frame longitudinal (x), lateral (y), and yaw errors."""
    est = np.asarray(est_poses, dtype=np.float64).reshape(-1, 3)
    gt = np.asarray(gt_poses, dtype=np.float64).reshape(-1, 3)
    dx = est[:, 0] - gt[:, 0]
    dy = est[:, 1] - gt[:, 1]
    c = np.cos(gt[:, 2])
    s = np.sin(gt[:, 2])
    # Project world position error into ground-truth vehicle body frame (x fwd, y left)
    lon = np.abs(c * dx + s * dy)
    lat = np.abs(-s * dx + c * dy)
    yaw_deg = np.abs(np.rad2deg(wrap_angle(est[:, 2] - gt[:, 2])))
    xy_err = np.hypot(dx, dy)
    return LocalizationEval(
        method=method,
        poses=est,
        abs_err_x_m=lon,
        abs_err_y_m=lat,
        abs_err_yaw_deg=yaw_deg,
        mean_x_m=float(np.mean(lon)),
        p90_x_m=float(np.percentile(lon, 90)),
        mean_y_m=float(np.mean(lat)),
        p90_y_m=float(np.percentile(lat, 90)),
        mean_yaw_deg=float(np.mean(yaw_deg)),
        p90_yaw_deg=float(np.percentile(yaw_deg, 90)),
        rmse_xy_m=float(np.sqrt(np.mean(xy_err**2))),
        max_xy_m=float(np.max(xy_err)),
        update_accept_rate=float(update_accept_rate),
    )


def run_localization_sequence(
    map_cloud: SemanticPointCloud,
    obs_frames_ego: Sequence[SemanticPointCloud],
    odom_deltas_xyyaw: Sequence[np.ndarray],
    gt_poses_xyyaw: np.ndarray,
    init_pose_xyyaw: Optional[np.ndarray] = None,
    icp_config: SemanticIcpConfig = SemanticIcpConfig(),
    ekf_config: EkfConfig = EkfConfig(),
) -> Dict[str, LocalizationEval]:
    """Run Raw Odometry, ICP-only, and Semantic ICP+EKF over a driving sequence."""
    gt = np.asarray(gt_poses_xyyaw, dtype=np.float64).reshape(-1, 3)
    n = len(gt)
    p0 = gt[0].copy() if init_pose_xyyaw is None else np.asarray(init_pose_xyyaw, dtype=np.float64).copy()

    # 1. Raw Odometry integration
    odom_poses = np.zeros((n, 3), dtype=np.float64)
    odom_poses[0] = p0
    for i in range(1, n):
        odom_poses[i] = se2_compose(odom_poses[i - 1], odom_deltas_xyyaw[i - 1])

    matcher = SemanticMapMatcher(map_cloud, config=icp_config)

    # 2. ICP-only (initialized from previous ICP pose + odometry delta)
    icp_poses = np.zeros((n, 3), dtype=np.float64)
    icp_poses[0] = p0
    icp_accepted = 0
    for i in range(1, n):
        pred = se2_compose(icp_poses[i - 1], odom_deltas_xyyaw[i - 1])
        res = matcher.match(obs_frames_ego[i], pred)
        if res.inlier_count >= icp_config.min_correspondences:
            icp_poses[i] = res.pose_xyyaw
            icp_accepted += 1
        else:
            icp_poses[i] = pred

    # 3. Full RoadMap Semantic ICP + EKF fusion
    ekf = RoadMapEkf(p0, config=ekf_config)
    ekf_poses = np.zeros((n, 3), dtype=np.float64)
    ekf_poses[0] = p0
    ekf_accepted = 0
    for i in range(1, n):
        pred = ekf.predict(odom_deltas_xyyaw[i - 1])
        res = matcher.match(obs_frames_ego[i], pred)
        accepted = ekf.update_icp(res.pose_xyyaw, res.cov_3x3, res.inlier_ratio)
        if accepted:
            ekf_accepted += 1
        ekf_poses[i] = ekf.state.copy()

    denom = max(n - 1, 1)
    return {
        "raw_odometry": evaluate_ego_frame_errors("raw_odometry", odom_poses, gt, 1.0),
        "icp_only": evaluate_ego_frame_errors("icp_only", icp_poses, gt, icp_accepted / denom),
        "icp_ekf": evaluate_ego_frame_errors("icp_ekf", ekf_poses, gt, ekf_accepted / denom),
    }
