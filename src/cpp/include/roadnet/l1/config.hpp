#pragma once

#include <cstdint>

namespace roadnet::l1 {

/// Stage 1 (Refine): Kinematic trajectory cleaning, gap/speed subtrack splitting,
/// stationary episode compression, and optional orthogonal corner synthesis.
struct RefineConfig {
  double max_gap_s = 180.0;
  double max_speed_mps = 55.0;
  double stop_radius_m = 15.0;
  double stop_min_duration_s = 180.0;
  bool compress_stops = false;

  bool enable_orthogonal_insert = false;
  double orthogonal_heading_min_deg = 80.0;
  double orthogonal_heading_max_deg = 100.0;
  double orthogonal_max_extension_m = 80.0;
  double orthogonal_max_gap_s = 120.0;
  bool require_observed_heading = true;
};

/// Stage 2 (Detect): Hybrid turn-anchor + directional-AABB segment-crossing engine
/// with O(1) multi-day directional saturation, turning-chord purification,
/// corridor turn-peak splitting (Rule 1), and equal-arm Huber recentering (Rule 2).
struct DetectConfig {
  // Sliding-window turn-anchor extraction
  std::int64_t turn_window_each_side = 2;
  double turn_threshold_deg = 30.0;
  double minimum_direction_baseline_m = 10.0;

  // Decoupled angle thresholds:
  // - `minimum_crossing_angle_deg` validates observed TurnAnchor branch transitions (e.g., 15 deg).
  // - `crossing_pair_min_angle_deg` gates raw pairwise segment intersections (e.g., 60 deg in v4.2)
  //   to suppress parallel-lane GPS lateral drift without discarding skewed Y/T-junction turns.
  double minimum_crossing_angle_deg = 15.0;
  double crossing_pair_min_angle_deg = 60.0;

  // Upstream 30s turning-chord purification (v4.2):
  // - `max_crossing_turn_deg`: 3-point local deflection gate excluding segments adjacent to
  //   sharp turning vertices from pairwise crossing while preserving their TurnAnchors.
  // - `exclude_turn_adjacent_chords`: excludes segments directly incident to TurnAnchor vertices.
  // - `max_crossing_segment_length_m`: optional hard chord length cap (0 = disabled).
  double max_crossing_turn_deg = 20.0;
  bool exclude_turn_adjacent_chords = true;
  double max_crossing_segment_length_m = 0.0;

  // O(D) -> O(1) directional spatial saturation valve (10m x 12-dir, K = 12 distinct vehicles)
  double saturation_cell_m = 10.0;
  std::int64_t saturation_dir_bins = 12;
  std::int64_t saturation_max_vehicles = 12;

  // Superpoint-accelerated weighted DBSCAN + recursive hub splitting
  double cluster_eps_m = 15.0;
  std::int64_t cluster_min_samples = 6;
  std::int64_t min_support_vehicles = 2;
  double superpoint_grid_m = 2.0;
  double max_candidate_radius_m = 75.0;

  // White-box structural rules:
  // - Rule 1: PCA 1D turn-density peak splitting along elongated (>160m) corridor clusters.
  // - Rule 2: Equal-arm Huber IRLS recentering invariant to main/branch traffic imbalance.
  // - Sub-peak consolidation: Euclidean merge (<55m) of staggered dual-carriageway turn pockets.
  bool enable_corridor_turn_split = true;
  bool enable_arm_line_recenter = true;
  double subpeak_merge_distance_m = 55.0;

  // Parallelism for AABB crossing scan (1 = deterministic single-thread, >1 = parallel chunks)
  std::int64_t threads = 4;
};

/// Stage 3 (Clip): AOI polygon clipping and transition-gated intersection trajectory splitting.
struct ClipConfig {
  double intersection_capture_radius_m = 30.0;
  double min_fragment_length_m = 20.0;
  std::int64_t min_fragment_points = 2;
  double auto_aoi_halo_m = 50.0;  // Margin used when no explicit AOI polygon is supplied.
};

/// Stage 4 (Fit): Corridor grouping, equal-vehicle-weight Huber IRLS, and constrained smoothing.
struct FitConfig {
  double route_group_distance_m = 20.0;
  double resample_step_m = 5.0;
  std::int64_t min_support_vehicles = 3;
  double huber_delta_m = 5.0;
  double smoothing_lambda = 1.0;
};

/// Stage 5 (Network): Topological node/edge graph assembly with strict connectivity gating.
struct NetworkConfig {
  bool directed = false;
  double endpoint_snap_radius_m = 10.0;
  bool allow_parallel_edges = true;
  bool allow_supported_self_loops = true;
};

/// Unified 5-stage configuration for the L1 Macro SD Road-Network Geometric Engine.
struct PipelineConfig {
  RefineConfig refine{};
  DetectConfig detect{};
  ClipConfig clip{};
  FitConfig fit{};
  NetworkConfig network{};

  /// Recommended production preset (`v4.2`):
  /// - `10m x 12-dir (K=12)` directional saturation ($O(1)$ steady-state time & memory);
  /// - `a = 60 deg` crossing-pair angle gate decoupled from `15 deg` turn-anchor validation;
  /// - `t = 20 deg` 3-point local deflection gate + `exclude_turn_adjacent_chords = true`;
  /// - `min_samples = 6` + `2m` superpoint weighted DBSCAN;
  /// - Rule-1 corridor peak splitting + `<55m` sub-peak merge + Rule-2 equal-arm Huber recentering.
  static PipelineConfig multi_day_purified_v42() noexcept {
    PipelineConfig cfg;
    cfg.detect.saturation_cell_m = 10.0;
    cfg.detect.saturation_dir_bins = 12;
    cfg.detect.saturation_max_vehicles = 12;
    cfg.detect.crossing_pair_min_angle_deg = 60.0;
    cfg.detect.max_crossing_turn_deg = 20.0;
    cfg.detect.exclude_turn_adjacent_chords = true;
    cfg.detect.cluster_min_samples = 6;
    cfg.detect.superpoint_grid_m = 2.0;
    cfg.detect.enable_corridor_turn_split = true;
    cfg.detect.enable_arm_line_recenter = true;
    cfg.detect.subpeak_merge_distance_m = 55.0;
    return cfg;
  }

  /// Baseline preset (`v4.1`) prior to upstream turning-chord and 60-degree drift purification:
  /// - Retains `10m x 12-dir (K=12)` saturation, `2m` superpoint DBSCAN, Rule-1 & Rule-2;
  /// - Disables upstream turning-chord rejection (`t = 0`, `exclude_turn_adjacent_chords = false`)
  ///   and uses `15 deg` pairwise crossing threshold compensated by `cluster_min_samples = 12`.
  static PipelineConfig sparse_single_day_v41() noexcept {
    PipelineConfig cfg = multi_day_purified_v42();
    cfg.detect.crossing_pair_min_angle_deg = 0.0;
    cfg.detect.max_crossing_turn_deg = 0.0;
    cfg.detect.exclude_turn_adjacent_chords = false;
    cfg.detect.cluster_min_samples = 12;
    return cfg;
  }

  // PascalCase factory aliases matching external documentation & presets.
  static PipelineConfig MultiDayPurifiedV42() noexcept { return multi_day_purified_v42(); }
  static PipelineConfig SparseSingleDayV41() noexcept { return sparse_single_day_v41(); }
};

}  // namespace roadnet::l1
