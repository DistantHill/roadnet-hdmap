#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace roadnet::l1 {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kTwoPi = 2.0 * kPi;
inline constexpr double kDegToRad = kPi / 180.0;
inline constexpr double kRadToDeg = 180.0 / kPi;

/// Planar metric 2D point (e.g., projected UTM / local ENU coordinates in metres).
struct Point2D {
  double x = 0.0;
  double y = 0.0;

  constexpr bool is_finite() const noexcept {
    return std::isfinite(x) && std::isfinite(y);
  }
};

using Polyline2D = std::vector<Point2D>;

/// Axis-aligned 2D bounding box in planar metres.
struct BoundingBox2D {
  double min_x = std::numeric_limits<double>::infinity();
  double min_y = std::numeric_limits<double>::infinity();
  double max_x = -std::numeric_limits<double>::infinity();
  double max_y = -std::numeric_limits<double>::infinity();

  constexpr bool is_valid() const noexcept {
    return min_x <= max_x && min_y <= max_y;
  }

  void expand(Point2D p) noexcept {
    min_x = std::min(min_x, p.x);
    min_y = std::min(min_y, p.y);
    max_x = std::max(max_x, p.x);
    max_y = std::max(max_y, p.y);
  }

  void expand(const BoundingBox2D& other) noexcept {
    if (!other.is_valid()) {
      return;
    }
    min_x = std::min(min_x, other.min_x);
    min_y = std::min(min_y, other.min_y);
    max_x = std::max(max_x, other.max_x);
    max_y = std::max(max_y, other.max_y);
  }

  BoundingBox2D padded(double margin_m) const noexcept {
    if (!is_valid()) {
      return *this;
    }
    return {min_x - margin_m, min_y - margin_m, max_x + margin_m, max_y + margin_m};
  }

  constexpr bool overlaps(const BoundingBox2D& other) const noexcept {
    return min_x <= other.max_x && other.min_x <= max_x &&
           min_y <= other.max_y && other.min_y <= max_y;
  }

  constexpr bool contains(Point2D p, double halo_m = 0.0) const noexcept {
    return p.x >= min_x - halo_m && p.x <= max_x + halo_m &&
           p.y >= min_y - halo_m && p.y <= max_y + halo_m;
  }

  static BoundingBox2D from_segment(Point2D a, Point2D b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x), std::max(a.y, b.y)};
  }
};

/// Planar polygon area-of-interest (AOI) with optional interior hole rings.
struct Polygon2D {
  Polyline2D exterior{};
  std::vector<Polyline2D> holes{};

  bool empty() const noexcept { return exterior.size() < 3; }

  BoundingBox2D bounds() const noexcept {
    BoundingBox2D box;
    for (const auto& pt : exterior) {
      box.expand(pt);
    }
    return box;
  }

  static Polygon2D from_box(const BoundingBox2D& box) {
    Polygon2D poly;
    if (box.is_valid()) {
      poly.exterior = {
          {box.min_x, box.min_y},
          {box.max_x, box.min_y},
          {box.max_x, box.max_y},
          {box.min_x, box.max_y},
      };
    }
    return poly;
  }
};

/// Topological classification of corridor and edge endpoints.
enum class EndpointKind : std::int32_t {
  kUnknown = 0,
  kIntersection = 1,
  kTerminal = 2,
  kAoiBoundary = 3,
};

/// Bitmask flags annotating trajectory point provenance and kinematics.
enum QualityFlag : std::uint32_t {
  kFlagNone = 0,
  kFlagDuplicateTimestamp = 1u << 0,
  kFlagSampledStay = 1u << 1,
  kFlagSpeedJumpSplit = 1u << 4,
  kFlagTimeGapSplit = 1u << 5,
  kFlagSyntheticCorner = 1u << 6,
  kFlagEstimatedHeading = 1u << 7,
  kFlagUnprovedIntersection = 1u << 8,
  kFlagAoiBoundaryCut = 1u << 9,
};

/// Raw planar GPS observation entering Stage 1 (Refine).
struct RawGpsPoint {
  std::int64_t point_id = 0;
  std::int64_t vehicle_id = 0;
  double timestamp_s = 0.0;
  double x = 0.0;
  double y = 0.0;
  std::optional<double> speed_mps{};
  std::optional<double> heading_rad{};
  double quality = 1.0;
};

/// Deduplicated, subtrack-partitioned observation produced by Stage 1 (Refine).
struct RefinedPoint {
  std::int64_t point_id = 0;
  std::int64_t vehicle_id = 0;
  std::int64_t subtrack_id = 0;
  std::int64_t sequence_in_subtrack = 0;
  double timestamp_s = 0.0;
  Point2D position{};
  std::optional<double> speed_mps{};
  std::optional<double> heading_rad{};
  double quality = 1.0;
  std::uint32_t quality_flags = kFlagNone;
  bool is_synthetic = false;
};

/// Directed trajectory chord linking consecutive refined points within a subtrack.
struct TrackSegment {
  std::int64_t segment_id = 0;
  std::int64_t vehicle_id = 0;
  std::int64_t subtrack_id = 0;
  std::int64_t from_point_id = 0;
  std::int64_t to_point_id = 0;
  Point2D from{};
  Point2D to{};
  BoundingBox2D bbox{};
  double length_m = 0.0;
  double heading_rad = 0.0;  // Counterclockwise from +X in [0, 2*pi).
  std::uint32_t quality_flags = kFlagNone;
};

/// Observed turning transition anchoring topological branch connectivity in Stage 2.
struct TurnAnchor {
  std::int64_t candidate_id = 0;
  std::int64_t intersection_id = 0;  // 0 if noise or unassigned.
  std::int64_t vehicle_id = 0;
  std::int64_t subtrack_id = 0;
  std::int64_t before_point_id = 0;
  std::int64_t vertex_point_id = 0;
  std::int64_t after_point_id = 0;
  std::int64_t incoming_segment_id = 0;
  std::int64_t outgoing_segment_id = 0;
  Point2D before{};
  Point2D vertex{};
  Point2D after{};
  bool confirmed_connection = false;
};

/// Clustered intersection candidate emitted by Stage 2 (Detect).
/// `connectivity_status == 1` indicates branch-transition-proved planar connectivity;
/// `connectivity_status == 0` indicates an unproved / grade-separated crossing (e.g., overpass).
struct IntersectionNode {
  std::int64_t intersection_id = 0;
  Point2D center{};
  std::int64_t support_vehicles = 0;
  std::int64_t support_subtracks = 0;
  std::int64_t member_candidates = 0;
  double p95_radius_m = 0.0;
  double quality_score = 0.0;
  int connectivity_status = 0;
};

/// AOI-clipped and intersection-split trajectory fragment emitted by Stage 3 (Clip).
struct CorridorFragment {
  std::int64_t fragment_id = 0;
  std::int64_t vehicle_id = 0;
  std::int64_t subtrack_id = 0;
  Polyline2D geometry{};
  double length_m = 0.0;
  double heading_rad = 0.0;
  EndpointKind from_kind = EndpointKind::kTerminal;
  EndpointKind to_kind = EndpointKind::kTerminal;
  std::optional<std::int64_t> from_intersection_id{};
  std::optional<std::int64_t> to_intersection_id{};
  std::uint32_t quality_flags = kFlagNone;
};

/// Multi-vehicle Huber-IRLS and Laplacian-smoothed centerline emitted by Stage 4 (Fit).
struct RoadCenterline {
  std::int64_t centerline_id = 0;
  Polyline2D geometry{};
  double length_m = 0.0;
  double heading_rad = 0.0;
  EndpointKind from_kind = EndpointKind::kTerminal;
  EndpointKind to_kind = EndpointKind::kTerminal;
  std::optional<std::int64_t> from_intersection_id{};
  std::optional<std::int64_t> to_intersection_id{};
  std::int64_t support_vehicles = 0;
  double residual_p50_m = 0.0;
  double residual_p95_m = 0.0;
  std::vector<std::pair<std::int64_t, std::int64_t>> support_tracks{};
  std::uint32_t quality_flags = kFlagNone;
};

/// Topological vertex in the assembled Stage 5 macro SD road network.
struct NetworkNode {
  std::int64_t node_id = 0;
  Point2D position{};
  EndpointKind kind = EndpointKind::kUnknown;
  int connectivity_status = 0;
  std::optional<std::int64_t> intersection_id{};
  std::int64_t support_vehicles = 0;
  double quality_score = 1.0;
};

/// Topological edge connecting two NetworkNodes in the Stage 5 macro SD road network.
struct NetworkEdge {
  std::int64_t edge_id = 0;
  std::int64_t centerline_id = 0;
  std::int64_t from_node_id = 0;
  std::int64_t to_node_id = 0;
  EndpointKind from_kind = EndpointKind::kUnknown;
  EndpointKind to_kind = EndpointKind::kUnknown;
  Polyline2D geometry{};
  double length_m = 0.0;
  std::int64_t support_vehicles = 0;
  double confidence_score = 1.0;
  std::uint32_t quality_flags = kFlagNone;
};

/// Complete macro SD road-network graph assembled by Stage 5 (Network).
struct RoadNetwork {
  std::vector<NetworkNode> nodes{};
  std::vector<NetworkEdge> edges{};
  std::vector<IntersectionNode> confirmed_intersections{};
};

/// End-to-end white-box telemetry across all 5 L1 geometric pipeline stages.
struct StageMetrics {
  // Stage 1: Refine
  std::int64_t input_points = 0;
  std::int64_t refined_points = 0;
  std::int64_t track_segments = 0;
  std::int64_t subtrack_count = 0;
  std::int64_t duplicate_timestamps = 0;
  std::int64_t gap_splits = 0;
  std::int64_t speed_jump_splits = 0;
  std::int64_t compressed_stop_points = 0;
  std::int64_t orthogonal_inserted_points = 0;
  double refine_ms = 0.0;

  // Stage 2: Detect
  std::int64_t turn_candidates = 0;
  std::int64_t admitted_crossing_segments = 0;
  std::int64_t skipped_saturated_segments = 0;
  std::int64_t skipped_turning_chord_segments = 0;
  std::int64_t skipped_long_crossing_segments = 0;
  std::int64_t aabb_node_visits = 0;
  std::int64_t bbox_candidate_pairs = 0;
  std::int64_t angle_compatible_pairs = 0;
  std::int64_t raw_crossings_in_scope = 0;
  std::int64_t crossing_candidates = 0;
  std::int64_t collapsed_repeated_support_pairs = 0;
  std::int64_t superpoint_count = 0;
  std::int64_t recursive_split_events = 0;
  std::int64_t consolidated_subclusters = 0;
  std::int64_t corridor_turn_splits = 0;
  std::int64_t arm_recentered_clusters = 0;
  std::int64_t near_peak_merges = 0;
  std::int64_t detected_intersections = 0;
  std::int64_t connected_intersections = 0;
  std::int64_t ambiguous_intersections = 0;
  double detect_ms = 0.0;

  // Stage 3: Clip
  std::int64_t clipped_aoi_pieces = 0;
  std::int64_t corridor_fragments = 0;
  std::int64_t rejected_short_fragments = 0;
  double clip_ms = 0.0;

  // Stage 4: Fit
  std::int64_t route_groups = 0;
  std::int64_t fitted_centerlines = 0;
  std::int64_t rejected_route_groups = 0;
  double fit_ms = 0.0;

  // Stage 5: Network
  std::int64_t network_nodes = 0;
  std::int64_t network_edges = 0;
  std::int64_t confirmed_intersections = 0;
  std::int64_t rejected_edges = 0;
  double network_ms = 0.0;

  double total_wall_ms = 0.0;
};

// ---------------------------------------------------------------------------
// Inline 2D metric geometric primitives
// ---------------------------------------------------------------------------

inline double distance_squared(Point2D a, Point2D b) noexcept {
  const double dx = a.x - b.x;
  const double dy = a.y - b.y;
  return dx * dx + dy * dy;
}

inline double distance(Point2D a, Point2D b) noexcept {
  return std::hypot(a.x - b.x, a.y - b.y);
}

inline Point2D lerp(Point2D a, Point2D b, double t) noexcept {
  return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t};
}

inline double polyline_length(const Polyline2D& line) noexcept {
  double total = 0.0;
  for (std::size_t i = 1; i < line.size(); ++i) {
    total += distance(line[i - 1], line[i]);
  }
  return total;
}

inline std::pair<Point2D, double> project_to_segment(Point2D p, Point2D a, Point2D b) noexcept {
  const double dx = b.x - a.x;
  const double dy = b.y - a.y;
  const double len2 = dx * dx + dy * dy;
  const double t = (len2 > 0.0)
                       ? std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / len2, 0.0, 1.0)
                       : 0.0;
  return {lerp(a, b, t), t};
}

inline double distance_to_polyline(Point2D p, const Polyline2D& line) noexcept {
  if (line.empty()) {
    return std::numeric_limits<double>::infinity();
  }
  double best = distance(p, line.front());
  for (std::size_t i = 1; i < line.size(); ++i) {
    best = std::min(best, distance(p, project_to_segment(p, line[i - 1], line[i]).first));
  }
  return best;
}

inline double normalize_angle_2pi(double rad) noexcept {
  double wrapped = std::fmod(rad, kTwoPi);
  if (wrapped < 0.0) {
    wrapped += kTwoPi;
  }
  return wrapped;
}

/// Undirected acute/right crossing angle between two headings in [0, pi/2].
inline double crossing_angle_rad(double heading_a, double heading_b) noexcept {
  const double diff = std::abs(std::remainder(heading_a - heading_b, kPi));
  return std::min(diff, kPi - diff);
}

inline long double orient2d(Point2D a, Point2D b, Point2D c) noexcept {
  return (static_cast<long double>(b.x) - a.x) * (static_cast<long double>(c.y) - a.y) -
         (static_cast<long double>(b.y) - a.y) * (static_cast<long double>(c.x) - a.x);
}

inline bool segment_contains_point(Point2D a, Point2D b, Point2D p) noexcept {
  const long double scale = std::max<long double>({
      1.0L,
      std::abs(static_cast<long double>(b.x) - a.x),
      std::abs(static_cast<long double>(b.y) - a.y),
  });
  return std::abs(orient2d(a, b, p)) <= 1e-12L * scale &&
         p.x >= std::min(a.x, b.x) - 1e-10 && p.x <= std::max(a.x, b.x) + 1e-10 &&
         p.y >= std::min(a.y, b.y) - 1e-10 && p.y <= std::max(a.y, b.y) + 1e-10;
}

inline bool segments_intersect(Point2D a, Point2D b, Point2D c, Point2D d) noexcept {
  if (std::max(a.x, b.x) < std::min(c.x, d.x) - 1e-10 ||
      std::max(c.x, d.x) < std::min(a.x, b.x) - 1e-10 ||
      std::max(a.y, b.y) < std::min(c.y, d.y) - 1e-10 ||
      std::max(c.y, d.y) < std::min(a.y, b.y) - 1e-10) {
    return false;
  }
  const auto o1 = orient2d(a, b, c);
  const auto o2 = orient2d(a, b, d);
  const auto o3 = orient2d(c, d, a);
  const auto o4 = orient2d(c, d, b);
  if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) &&
      ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) {
    return true;
  }
  return segment_contains_point(a, b, c) || segment_contains_point(a, b, d) ||
         segment_contains_point(c, d, a) || segment_contains_point(c, d, b);
}

inline bool is_simple_polyline(const Polyline2D& line) noexcept {
  if (line.size() < 2) {
    return false;
  }
  const bool closed = distance(line.front(), line.back()) <= 1e-10;
  for (std::size_t i = 1; i < line.size(); ++i) {
    if (distance(line[i - 1], line[i]) <= 1e-12) {
      return false;
    }
    for (std::size_t j = i + 2; j < line.size(); ++j) {
      if (closed && i == 1 && j + 1 == line.size()) {
        continue;
      }
      if (segments_intersect(line[i - 1], line[i], line[j - 1], line[j])) {
        return false;
      }
    }
  }
  return true;
}

inline Polyline2D resample_polyline_by_count(const Polyline2D& line, std::size_t sample_count) {
  if (line.size() < 2 || sample_count < 2) {
    throw std::invalid_argument("resample_polyline_by_count requires >= 2 vertices and samples");
  }
  Polyline2D out;
  out.reserve(sample_count);
  out.push_back(line.front());
  const double total = polyline_length(line);
  std::size_t edge = 1;
  double accumulated = 0.0;
  for (std::size_t i = 1; i + 1 < sample_count; ++i) {
    const double target = total * static_cast<double>(i) / static_cast<double>(sample_count - 1);
    while (edge + 1 < line.size() &&
           accumulated + distance(line[edge - 1], line[edge]) < target) {
      accumulated += distance(line[edge - 1], line[edge]);
      ++edge;
    }
    const double step = distance(line[edge - 1], line[edge]);
    const double ratio = (step > 0.0) ? std::clamp((target - accumulated) / step, 0.0, 1.0) : 0.0;
    out.push_back(lerp(line[edge - 1], line[edge], ratio));
  }
  out.push_back(line.back());
  return out;
}

}  // namespace roadnet::l1
