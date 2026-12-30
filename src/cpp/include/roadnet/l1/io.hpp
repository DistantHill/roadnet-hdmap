#pragma once

#include "roadnet/l1/pipeline.hpp"
#include "roadnet/l1/types.hpp"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace roadnet::l1 {

/// Reads planar metric GPS trajectories (`vehicle_id, timestamp, x, y[, speed, heading, quality]`)
/// from an RFC-4180 compliant CSV file. Supports integer or string vehicle identifiers and
/// numeric Unix seconds or ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`) timestamps.
std::vector<RawGpsPoint> read_trajectories_csv(const std::filesystem::path& csv_path);

/// Writes planar metric GPS trajectories to an RFC-4180 CSV file.
void write_trajectories_csv(const std::filesystem::path& csv_path,
                            std::span<const RawGpsPoint> points);

/// Writes Stage 2 detected intersections (`connectivity_status` 1 and 0) as GeoJSON `FeatureCollection`.
void write_intersections_geojson(const std::filesystem::path& path,
                                 std::span<const IntersectionNode> intersections);

/// Writes Stage 3 clipped corridor fragments as GeoJSON `FeatureCollection`.
void write_fragments_geojson(const std::filesystem::path& path,
                             std::span<const CorridorFragment> fragments);

/// Writes Stage 4 fitted road centerlines as GeoJSON `FeatureCollection`.
void write_centerlines_geojson(const std::filesystem::path& path,
                               std::span<const RoadCenterline> centerlines);

/// Writes Stage 5 topological network edges and nodes as GeoJSON `FeatureCollection` files.
void write_network_edges_geojson(const std::filesystem::path& path,
                                 std::span<const NetworkEdge> edges);
void write_network_nodes_geojson(const std::filesystem::path& path,
                                 std::span<const NetworkNode> nodes);

/// Writes structured white-box stage metrics and runtime timings to JSON.
void write_stage_metrics_json(const std::filesystem::path& path, const StageMetrics& metrics,
                              std::string_view preset_name = "v42");

/// Exports all 5 GeoJSON layers (`intersections.geojson`, `corridor_fragments.geojson`,
/// `road_centerlines.geojson`, `network_edges.geojson`, `network_nodes.geojson`) plus
/// `stage_metrics.json` into `output_dir`.
void export_pipeline_artifacts(const std::filesystem::path& output_dir,
                               const PipelineResult& result,
                               std::string_view preset_name = "v42");

}  // namespace roadnet::l1
