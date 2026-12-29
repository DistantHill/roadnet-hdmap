#pragma once

#include "roadnet/l1/config.hpp"
#include "roadnet/l1/stages.hpp"
#include "roadnet/l1/types.hpp"

#include <span>
#include <vector>

namespace roadnet::l1 {

/// Complete artifacts produced by a 5-stage `L1RoadNetPipeline` execution.
struct PipelineResult {
  std::vector<RefinedPoint> refined_points{};
  std::vector<TrackSegment> track_segments{};
  std::vector<TurnAnchor> turn_anchors{};
  std::vector<IntersectionNode> intersections{};
  std::vector<CorridorFragment> corridor_fragments{};
  std::vector<RoadCenterline> centerlines{};
  RoadNetwork network{};
  StageMetrics metrics{};
};

/// High-level facade orchestrating the 5-stage L1 Macro SD Road-Network Geometric Engine:
/// `Refine -> Detect -> Clip -> Fit -> Network`.
class L1RoadNetPipeline {
 public:
  explicit L1RoadNetPipeline(PipelineConfig config = PipelineConfig::MultiDayPurifiedV42())
      : config_(config) {}

  const PipelineConfig& config() const noexcept { return config_; }

  PipelineResult run(std::span<const RawGpsPoint> raw_points,
                     const Polygon2D& aoi_polygon = {}) const;

  // PascalCase alias for external callers.
  PipelineResult Run(std::span<const RawGpsPoint> raw_points,
                     const Polygon2D& aoi_polygon = {}) const {
    return run(raw_points, aoi_polygon);
  }

 private:
  PipelineConfig config_{};
};

}  // namespace roadnet::l1
