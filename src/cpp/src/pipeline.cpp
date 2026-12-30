#include "roadnet/l1/pipeline.hpp"

#include <chrono>

namespace roadnet::l1 {

PipelineResult L1RoadNetPipeline::run(std::span<const RawGpsPoint> raw_points,
                                      const Polygon2D& aoi_polygon) const {
  const auto total_start = std::chrono::steady_clock::now();
  PipelineResult result;

  // Stage 1: Kinematic cleaning & subtrack segmentation.
  auto refined = RefineStage::run(raw_points, config_.refine, &result.metrics);
  result.refined_points = std::move(refined.points);
  result.track_segments = std::move(refined.segments);

  // Stage 2: Hybrid turn-anchor + directional AABB crossing + structural rules.
  std::optional<BoundingBox2D> detect_bounds;
  if (!aoi_polygon.empty()) {
    detect_bounds = aoi_polygon.bounds();
  }
  auto detected = DetectStage::run(result.refined_points, result.track_segments, config_.detect,
                                   &result.metrics, detect_bounds, config_.clip.auto_aoi_halo_m);
  result.intersections = std::move(detected.intersections);
  result.turn_anchors = std::move(detected.turn_anchors);

  // Stage 3: AOI clipping & transition-gated intersection splitting (`connectivity_status == 1`).
  result.corridor_fragments =
      ClipStage::run(result.track_segments, result.intersections, result.turn_anchors, aoi_polygon,
                     config_.clip, &result.metrics);

  // Stage 4: Equal-vehicle-weight Huber IRLS & constrained Laplacian centerline fitting.
  result.centerlines =
      FitStage::run(result.corridor_fragments, config_.fit, config_.network.directed, &result.metrics);

  // Stage 5: Macro SD road-network topological assembly.
  result.network = NetworkStage::run(result.centerlines, result.intersections, result.turn_anchors,
                                     config_.clip.intersection_capture_radius_m, config_.network,
                                     &result.metrics);

  result.metrics.total_wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - total_start)
          .count();
  return result;
}

}  // namespace roadnet::l1
