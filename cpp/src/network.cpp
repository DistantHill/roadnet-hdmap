#include "roadnet/l1/stages.hpp"

#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace roadnet::l1 {

RoadNetwork NetworkStage::run(std::span<const RoadCenterline> centerlines,
                              std::span<const IntersectionNode> intersections,
                              std::span<const TurnAnchor> turn_anchors,
                              double clip_capture_radius_m, const NetworkConfig& config,
                              StageMetrics* metrics) {
  if (config.endpoint_snap_radius_m < 0.0 || clip_capture_radius_m <= 0.0) {
    throw std::invalid_argument("NetworkStage requires non-negative snap and positive capture radius");
  }

  const auto start_clock = std::chrono::steady_clock::now();
  RoadNetwork network;

  std::map<std::int64_t, const IntersectionNode*> detected;
  for (const auto& node : intersections) {
    detected[node.intersection_id] = &node;
  }

  std::set<std::int64_t> confirmed_ids;
  for (const auto& ta : turn_anchors) {
    if (ta.confirmed_connection && ta.intersection_id > 0 &&
        ta.incoming_segment_id != 0 && ta.outgoing_segment_id != 0) {
      const auto it = detected.find(ta.intersection_id);
      if (it != detected.end() && it->second->connectivity_status == 1) {
        confirmed_ids.insert(ta.intersection_id);
      }
    }
  }

  struct WorkingNode {
    std::int64_t id = 0;
    Point2D position{};
    EndpointKind kind = EndpointKind::kUnknown;
    int connectivity_status = 0;
    std::optional<std::int64_t> intersection_id{};
    Point2D away_dir{};
    std::set<std::pair<std::int64_t, std::int64_t>> support_tracks{};
  };

  std::vector<WorkingNode> graph;
  std::map<std::int64_t, std::int64_t> intersection_to_node;
  std::set<std::pair<std::int64_t, std::int64_t>> endpoint_pairs;
  std::set<std::int64_t> used_nodes;
  std::int64_t rejected_edges = 0;

  auto resolve_endpoint = [&](Point2D pt, Point2D away, EndpointKind kind,
                              std::optional<std::int64_t> intersection_id) -> std::int64_t {
    const double norm = std::hypot(away.x, away.y);
    if (norm > 0.0) {
      away.x /= norm;
      away.y /= norm;
    }
    int connectivity = 0;
    if (kind == EndpointKind::kIntersection) {
      if (intersection_id.has_value() && detected.count(*intersection_id) > 0) {
        const auto& cand = *detected.at(*intersection_id);
        connectivity = cand.connectivity_status;
        if (connectivity == 1 && confirmed_ids.count(*intersection_id) > 0 &&
            distance(pt, cand.center) <= std::max(1e-6, config.endpoint_snap_radius_m)) {
          const auto existing = intersection_to_node.find(*intersection_id);
          if (existing != intersection_to_node.end()) {
            return existing->second;
          }
          pt = cand.center;
        } else {
          // Unproved crossing cannot topologically join routes.
          kind = EndpointKind::kUnknown;
          connectivity = 0;
        }
      } else {
        kind = EndpointKind::kUnknown;
      }
    }

    if (kind == EndpointKind::kTerminal || kind == EndpointKind::kAoiBoundary) {
      for (const auto& node : graph) {
        if (node.kind == kind && distance(pt, node.position) <= config.endpoint_snap_radius_m &&
            (node.away_dir.x * away.x + node.away_dir.y * away.y) < -0.95) {
          return node.id;
        }
      }
    }

    const auto node_id = static_cast<std::int64_t>(graph.size()) + 1;
    graph.push_back(WorkingNode{
        .id = node_id,
        .position = pt,
        .kind = kind,
        .connectivity_status = connectivity,
        .intersection_id = intersection_id,
        .away_dir = away,
    });
    if (intersection_id.has_value() && connectivity == 1) {
      intersection_to_node[*intersection_id] = node_id;
    }
    return node_id;
  };

  for (const auto& cl : centerlines) {
    if (cl.geometry.size() < 2) {
      ++rejected_edges;
      continue;
    }
    Polyline2D line = cl.geometry;
    const bool is_loop = (distance(line.front(), line.back()) < 1e-7) &&
                         (cl.from_kind == cl.to_kind) &&
                         (cl.from_intersection_id == cl.to_intersection_id);
    if (is_loop && !config.allow_supported_self_loops) {
      ++rejected_edges;
      continue;
    }

    const std::int64_t from_id = resolve_endpoint(
        line.front(), {line[1].x - line.front().x, line[1].y - line.front().y}, cl.from_kind,
        cl.from_intersection_id);
    const std::int64_t to_id =
        is_loop ? from_id
                : resolve_endpoint(line.back(),
                                   {line[line.size() - 2].x - line.back().x,
                                    line[line.size() - 2].y - line.back().y},
                                   cl.to_kind, cl.to_intersection_id);

    auto pair = std::make_pair(from_id, to_id);
    if (!config.directed && pair.first > pair.second) {
      std::swap(pair.first, pair.second);
    }
    if (endpoint_pairs.count(pair) > 0 && !config.allow_parallel_edges) {
      ++rejected_edges;
      continue;
    }
    if (from_id == to_id && !is_loop) {
      ++rejected_edges;
      continue;
    }

    auto& first_node = graph[static_cast<std::size_t>(from_id - 1)];
    auto& last_node = graph[static_cast<std::size_t>(to_id - 1)];
    line.front() = first_node.position;
    line.back() = last_node.position;
    const double len = polyline_length(line);
    if (!is_simple_polyline(line) || len <= 0.0) {
      ++rejected_edges;
      continue;
    }

    endpoint_pairs.insert(pair);
    first_node.support_tracks.insert(cl.support_tracks.begin(), cl.support_tracks.end());
    last_node.support_tracks.insert(cl.support_tracks.begin(), cl.support_tracks.end());
    used_nodes.insert(from_id);
    used_nodes.insert(to_id);

    network.edges.push_back(NetworkEdge{
        .edge_id = static_cast<std::int64_t>(network.edges.size()) + 1,
        .centerline_id = cl.centerline_id,
        .from_node_id = from_id,
        .to_node_id = to_id,
        .from_kind = first_node.kind,
        .to_kind = last_node.kind,
        .geometry = std::move(line),
        .length_m = len,
        .support_vehicles = cl.support_vehicles,
        .confidence_score = 1.0 / (1.0 + cl.residual_p95_m),
        .quality_flags = cl.quality_flags,
    });
  }

  for (const auto& node : graph) {
    if (used_nodes.count(node.id) == 0) {
      continue;
    }
    std::set<std::int64_t> unique_vehicles;
    for (const auto& [veh, sub] : node.support_tracks) {
      unique_vehicles.insert(veh);
    }
    const double quality =
        (node.intersection_id.has_value() && detected.count(*node.intersection_id) > 0)
            ? detected.at(*node.intersection_id)->quality_score
            : 1.0;

    network.nodes.push_back(NetworkNode{
        .node_id = node.id,
        .position = node.position,
        .kind = node.kind,
        .connectivity_status = node.connectivity_status,
        .intersection_id = node.intersection_id,
        .support_vehicles = static_cast<std::int64_t>(unique_vehicles.size()),
        .quality_score = quality,
    });

    if (node.kind == EndpointKind::kIntersection && node.connectivity_status == 1 &&
        node.intersection_id.has_value()) {
      network.confirmed_intersections.push_back(IntersectionNode{
          .intersection_id = node.id,
          .center = node.position,
          .support_vehicles = static_cast<std::int64_t>(unique_vehicles.size()),
          .support_subtracks = static_cast<std::int64_t>(node.support_tracks.size()),
          .member_candidates = detected.at(*node.intersection_id)->member_candidates,
          .p95_radius_m = detected.at(*node.intersection_id)->p95_radius_m,
          .quality_score = quality,
          .connectivity_status = 1,
      });
    }
  }

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_clock)
          .count();
  if (metrics != nullptr) {
    metrics->network_nodes = static_cast<std::int64_t>(network.nodes.size());
    metrics->network_edges = static_cast<std::int64_t>(network.edges.size());
    metrics->confirmed_intersections =
        static_cast<std::int64_t>(network.confirmed_intersections.size());
    metrics->rejected_edges = rejected_edges;
    metrics->network_ms = elapsed_ms;
  }
  return network;
}

}  // namespace roadnet::l1
