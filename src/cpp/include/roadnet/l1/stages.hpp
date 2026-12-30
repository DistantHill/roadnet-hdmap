#pragma once

#include "roadnet/l1/config.hpp"
#include "roadnet/l1/types.hpp"

#include <optional>
#include <span>
#include <vector>

namespace roadnet::l1 {

struct RefineOutput {
  std::vector<RefinedPoint> points{};
  std::vector<TrackSegment> segments{};
};

/// Stage 1: Sorts, deduplicates, partitions into kinematically valid subtracks,
/// optionally compresses stationary episodes, and emits directed TrackSegments.
class RefineStage {
 public:
  static RefineOutput run(std::span<const RawGpsPoint> raw_points, const RefineConfig& config,
                          StageMetrics* metrics = nullptr);
};

struct DetectOutput {
  std::vector<IntersectionNode> intersections{};
  std::vector<TurnAnchor> turn_anchors{};
};

/// Stage 2: Extracts sliding-window turn anchors, purifies 30s turning chords and <60-deg drift,
/// applies O(1) 10m x 12-dir saturation, runs 36-bucket FlatAabbTree crossing + superpoint DBSCAN,
/// splits corridor walls (Rule 1), verifies branch transitions, and recenters via arm Huber IRLS (Rule 2).
class DetectStage {
 public:
  static DetectOutput run(std::span<const RefinedPoint> points,
                          std::span<const TrackSegment> segments, const DetectConfig& config,
                          StageMetrics* metrics = nullptr,
                          std::optional<BoundingBox2D> active_bounds = std::nullopt,
                          double halo_m = 0.0);
};

/// Stage 3: Clips continuous subtrack segment chains to the AOI polygon and splits trajectories
/// exclusively at transition-proved intersections (`connectivity_status == 1`).
class ClipStage {
 public:
  static std::vector<CorridorFragment> run(std::span<const TrackSegment> segments,
                                           std::span<const IntersectionNode> intersections,
                                           std::span<const TurnAnchor> turn_anchors,
                                           const Polygon2D& aoi_polygon, const ClipConfig& config,
                                           StageMetrics* metrics = nullptr);
};

/// Stage 4: Groups semantically matching corridor fragments, fits equal-vehicle-weight Huber IRLS
/// stations, and solves constrained pentadiagonal Laplacian smoothing with fixed endpoints.
class FitStage {
 public:
  static std::vector<RoadCenterline> run(std::span<const CorridorFragment> fragments,
                                         const FitConfig& config, bool directed,
                                         StageMetrics* metrics = nullptr);
};

/// Stage 5: Assembles the macro SD road-network topology graph, joining routes strictly at
/// transition-confirmed intersections while snapping opposing open terminals/boundaries.
class NetworkStage {
 public:
  static RoadNetwork run(std::span<const RoadCenterline> centerlines,
                         std::span<const IntersectionNode> intersections,
                         std::span<const TurnAnchor> turn_anchors,
                         double clip_capture_radius_m, const NetworkConfig& config,
                         StageMetrics* metrics = nullptr);
};

}  // namespace roadnet::l1
