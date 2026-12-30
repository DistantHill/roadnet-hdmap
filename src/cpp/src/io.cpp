#include "roadnet/l1/io.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace roadnet::l1 {
namespace {

std::string trim_whitespace(std::string_view sv) {
  std::size_t first = 0;
  while (first < sv.size() && std::isspace(static_cast<unsigned char>(sv[first]))) {
    ++first;
  }
  std::size_t last = sv.size();
  while (last > first && std::isspace(static_cast<unsigned char>(sv[last - 1]))) {
    --last;
  }
  return std::string(sv.substr(first, last - first));
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

/// Parses a single RFC-4180 CSV line (handles quoted fields and doubled `""` escapes).
std::vector<std::string> parse_csv_line(std::string_view line) {
  std::vector<std::string> fields;
  std::string current;
  bool in_quotes = false;
  for (std::size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (in_quotes) {
      if (c == '"') {
        if (i + 1 < line.size() && line[i + 1] == '"') {
          current.push_back('"');
          ++i;
        } else {
          in_quotes = false;
        }
      } else {
        current.push_back(c);
      }
    } else {
      if (c == '"') {
        in_quotes = true;
      } else if (c == ',') {
        fields.push_back(std::move(current));
        current.clear();
      } else if (c != '\r') {
        current.push_back(c);
      }
    }
  }
  fields.push_back(std::move(current));
  return fields;
}

double parse_double_strict(std::string_view raw, const char* field_name) {
  const std::string s = trim_whitespace(raw);
  if (s.empty()) {
    throw std::invalid_argument(std::string("empty numeric CSV field: ") + field_name);
  }
  double val = 0.0;
  const auto res = std::from_chars(s.data(), s.data() + s.size(), val);
  if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || !std::isfinite(val)) {
    throw std::invalid_argument(std::string("invalid numeric value in ") + field_name + ": " + s);
  }
  return val;
}

double parse_timestamp_seconds(std::string_view raw) {
  const std::string s = trim_whitespace(raw);
  if (s.empty()) {
    throw std::invalid_argument("empty timestamp field");
  }
  // Fast path: numeric Unix seconds.
  double numeric = 0.0;
  const auto res = std::from_chars(s.data(), s.data() + s.size(), numeric);
  if (res.ec == std::errc{} && res.ptr == s.data() + s.size() && std::isfinite(numeric)) {
    return numeric;
  }
  // Fallback: ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SS[.fff]Z`).
  if (s.size() >= 20 && s[4] == '-' && s[7] == '-' && s[10] == 'T' && s[13] == ':' && s[16] == ':') {
    std::tm tm_val{};
    std::istringstream iss(s.substr(0, 19));
    iss >> std::get_time(&tm_val, "%Y-%m-%dT%H:%M:%S");
    if (!iss.fail()) {
#if defined(_WIN32)
      const std::time_t secs = _mkgmtime(&tm_val);
#else
      const std::time_t secs = timegm(&tm_val);
#endif
      double frac = 0.0;
      if (s.size() > 19 && s[19] == '.') {
        std::size_t pos = 20;
        double scale = 0.1;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
          frac += static_cast<double>(s[pos] - '0') * scale;
          scale *= 0.1;
          ++pos;
        }
      }
      return static_cast<double>(secs) + frac;
    }
  }
  throw std::invalid_argument("unsupported timestamp format: " + s);
}

const char* endpoint_kind_name(EndpointKind kind) noexcept {
  switch (kind) {
    case EndpointKind::kIntersection:
      return "intersection";
    case EndpointKind::kTerminal:
      return "terminal";
    case EndpointKind::kAoiBoundary:
      return "aoi_boundary";
    default:
      return "unknown";
  }
}

void write_json_escaped(std::ostream& os, std::string_view text) {
  os << '"';
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      os << '\\' << c;
    } else if (c == '\n') {
      os << "\\n";
    } else {
      os << c;
    }
  }
  os << '"';
}

void write_optional_i64(std::ostream& os, const std::optional<std::int64_t>& value) {
  if (value.has_value()) {
    os << *value;
  } else {
    os << "null";
  }
}

void write_linestring_coords(std::ostream& os, const Polyline2D& line) {
  os << '[';
  for (std::size_t i = 0; i < line.size(); ++i) {
    if (i > 0) {
      os << ',';
    }
    os << '[' << line[i].x << ',' << line[i].y << ']';
  }
  os << ']';
}

std::ofstream open_output_file(const std::filesystem::path& path) {
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream os(path);
  if (!os) {
    throw std::runtime_error("cannot open output file for writing: " + path.string());
  }
  os << std::fixed << std::setprecision(4);
  return os;
}

}  // namespace

std::vector<RawGpsPoint> read_trajectories_csv(const std::filesystem::path& csv_path) {
  std::ifstream is(csv_path);
  if (!is) {
    throw std::runtime_error("cannot open CSV trajectory file: " + csv_path.string());
  }
  std::string header_line;
  if (!std::getline(is, header_line)) {
    return {};
  }
  // Strip optional UTF-8 BOM.
  if (header_line.size() >= 3 && static_cast<unsigned char>(header_line[0]) == 0xEF &&
      static_cast<unsigned char>(header_line[1]) == 0xBB &&
      static_cast<unsigned char>(header_line[2]) == 0xBF) {
    header_line.erase(0, 3);
  }
  const auto cols = parse_csv_line(header_line);
  std::unordered_map<std::string, std::size_t> col_idx;
  for (std::size_t i = 0; i < cols.size(); ++i) {
    col_idx[to_lower_ascii(trim_whitespace(cols[i]))] = i;
  }

  auto find_any = [&](std::initializer_list<const char*> names) -> std::optional<std::size_t> {
    for (const char* name : names) {
      const auto it = col_idx.find(name);
      if (it != col_idx.end()) {
        return it->second;
      }
    }
    return std::nullopt;
  };

  const auto veh_col = find_any({"vehicle_id", "veh_id", "track_id"});
  const auto ts_col = find_any({"timestamp", "timestamp_s", "time", "ts"});
  const auto x_col = find_any({"x", "east", "easting"});
  const auto y_col = find_any({"y", "north", "northing"});
  if (!veh_col || !ts_col || !x_col || !y_col) {
    throw std::invalid_argument(
        "CSV header must include vehicle_id, timestamp, x, and y columns");
  }
  const auto id_col = find_any({"point_id", "id"});
  const auto spd_col = find_any({"speed", "speed_mps"});
  const auto hdg_rad_col = find_any({"heading_rad"});
  const auto hdg_deg_col = find_any({"heading", "heading_deg"});
  const auto qual_col = find_any({"quality"});

  std::vector<RawGpsPoint> points;
  std::unordered_map<std::string, std::int64_t> string_veh_map;
  std::int64_t next_string_veh_id = 1;
  std::int64_t row_num = 0;

  std::string line;
  while (std::getline(is, line)) {
    if (trim_whitespace(line).empty()) {
      continue;
    }
    ++row_num;
    const auto fields = parse_csv_line(line);
    const std::size_t req_max = std::max({*veh_col, *ts_col, *x_col, *y_col});
    if (fields.size() <= req_max) {
      throw std::invalid_argument("malformed CSV row " + std::to_string(row_num));
    }

    RawGpsPoint pt;
    pt.point_id = row_num;
    if (id_col && *id_col < fields.size() && !trim_whitespace(fields[*id_col]).empty()) {
      const std::string s = trim_whitespace(fields[*id_col]);
      std::int64_t parsed_id = 0;
      const auto r = std::from_chars(s.data(), s.data() + s.size(), parsed_id);
      if (r.ec == std::errc{} && r.ptr == s.data() + s.size() && parsed_id > 0) {
        pt.point_id = parsed_id;
      }
    }

    const std::string raw_veh = trim_whitespace(fields[*veh_col]);
    std::int64_t veh_num = 0;
    const auto vr = std::from_chars(raw_veh.data(), raw_veh.data() + raw_veh.size(), veh_num);
    if (vr.ec == std::errc{} && vr.ptr == raw_veh.data() + raw_veh.size() && veh_num > 0) {
      pt.vehicle_id = veh_num;
    } else {
      const auto [it, inserted] = string_veh_map.emplace(raw_veh, next_string_veh_id);
      if (inserted) {
        ++next_string_veh_id;
      }
      pt.vehicle_id = it->second;
    }

    pt.timestamp_s = parse_timestamp_seconds(fields[*ts_col]);
    pt.x = parse_double_strict(fields[*x_col], "x");
    pt.y = parse_double_strict(fields[*y_col], "y");

    if (spd_col && *spd_col < fields.size() && !trim_whitespace(fields[*spd_col]).empty()) {
      pt.speed_mps = parse_double_strict(fields[*spd_col], "speed");
    }
    if (hdg_rad_col && *hdg_rad_col < fields.size() &&
        !trim_whitespace(fields[*hdg_rad_col]).empty()) {
      pt.heading_rad = parse_double_strict(fields[*hdg_rad_col], "heading_rad");
    } else if (hdg_deg_col && *hdg_deg_col < fields.size() &&
               !trim_whitespace(fields[*hdg_deg_col]).empty()) {
      pt.heading_rad = parse_double_strict(fields[*hdg_deg_col], "heading_deg") * kDegToRad;
    }
    if (qual_col && *qual_col < fields.size() && !trim_whitespace(fields[*qual_col]).empty()) {
      pt.quality = parse_double_strict(fields[*qual_col], "quality");
    }
    points.push_back(pt);
  }
  return points;
}

void write_trajectories_csv(const std::filesystem::path& csv_path,
                            std::span<const RawGpsPoint> points) {
  auto os = open_output_file(csv_path);
  os << "point_id,vehicle_id,timestamp,x,y,quality\n";
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto& p = points[i];
    const std::int64_t pid = (p.point_id > 0) ? p.point_id : static_cast<std::int64_t>(i + 1);
    os << pid << ',' << p.vehicle_id << ',' << p.timestamp_s << ',' << p.x << ',' << p.y << ','
       << p.quality << '\n';
  }
}

void write_intersections_geojson(const std::filesystem::path& path,
                                 std::span<const IntersectionNode> intersections) {
  auto os = open_output_file(path);
  os << "{\"type\":\"FeatureCollection\",\"features\":[\n";
  for (std::size_t i = 0; i < intersections.size(); ++i) {
    const auto& n = intersections[i];
    os << "  {\"type\":\"Feature\",\"geometry\":{\"type\":\"Point\",\"coordinates\":["
       << n.center.x << ',' << n.center.y << "]},\"properties\":{"
       << "\"intersection_id\":" << n.intersection_id
       << ",\"connectivity_status\":" << n.connectivity_status
       << ",\"is_connected\":" << (n.connectivity_status == 1 ? "true" : "false")
       << ",\"support_vehicles\":" << n.support_vehicles
       << ",\"support_subtracks\":" << n.support_subtracks
       << ",\"member_candidates\":" << n.member_candidates
       << ",\"p95_radius_m\":" << n.p95_radius_m
       << ",\"quality_score\":" << n.quality_score << "}}";
    os << (i + 1 < intersections.size() ? ",\n" : "\n");
  }
  os << "]}\n";
}

void write_fragments_geojson(const std::filesystem::path& path,
                             std::span<const CorridorFragment> fragments) {
  auto os = open_output_file(path);
  os << "{\"type\":\"FeatureCollection\",\"features\":[\n";
  for (std::size_t i = 0; i < fragments.size(); ++i) {
    const auto& f = fragments[i];
    os << "  {\"type\":\"Feature\",\"geometry\":{\"type\":\"LineString\",\"coordinates\":";
    write_linestring_coords(os, f.geometry);
    os << "},\"properties\":{\"fragment_id\":" << f.fragment_id
       << ",\"vehicle_id\":" << f.vehicle_id
       << ",\"subtrack_id\":" << f.subtrack_id
       << ",\"length_m\":" << f.length_m
       << ",\"from_kind\":\"" << endpoint_kind_name(f.from_kind) << '"'
       << ",\"to_kind\":\"" << endpoint_kind_name(f.to_kind) << '"'
       << ",\"from_intersection_id\":";
    write_optional_i64(os, f.from_intersection_id);
    os << ",\"to_intersection_id\":";
    write_optional_i64(os, f.to_intersection_id);
    os << "}}" << (i + 1 < fragments.size() ? ",\n" : "\n");
  }
  os << "]}\n";
}

void write_centerlines_geojson(const std::filesystem::path& path,
                               std::span<const RoadCenterline> centerlines) {
  auto os = open_output_file(path);
  os << "{\"type\":\"FeatureCollection\",\"features\":[\n";
  for (std::size_t i = 0; i < centerlines.size(); ++i) {
    const auto& cl = centerlines[i];
    os << "  {\"type\":\"Feature\",\"geometry\":{\"type\":\"LineString\",\"coordinates\":";
    write_linestring_coords(os, cl.geometry);
    os << "},\"properties\":{\"centerline_id\":" << cl.centerline_id
       << ",\"length_m\":" << cl.length_m
       << ",\"support_vehicles\":" << cl.support_vehicles
       << ",\"residual_p50_m\":" << cl.residual_p50_m
       << ",\"residual_p95_m\":" << cl.residual_p95_m
       << ",\"from_kind\":\"" << endpoint_kind_name(cl.from_kind) << '"'
       << ",\"to_kind\":\"" << endpoint_kind_name(cl.to_kind) << "\"}}"
       << (i + 1 < centerlines.size() ? ",\n" : "\n");
  }
  os << "]}\n";
}

void write_network_edges_geojson(const std::filesystem::path& path,
                                 std::span<const NetworkEdge> edges) {
  auto os = open_output_file(path);
  os << "{\"type\":\"FeatureCollection\",\"features\":[\n";
  for (std::size_t i = 0; i < edges.size(); ++i) {
    const auto& e = edges[i];
    os << "  {\"type\":\"Feature\",\"geometry\":{\"type\":\"LineString\",\"coordinates\":";
    write_linestring_coords(os, e.geometry);
    os << "},\"properties\":{\"edge_id\":" << e.edge_id
       << ",\"centerline_id\":" << e.centerline_id
       << ",\"from_node_id\":" << e.from_node_id
       << ",\"to_node_id\":" << e.to_node_id
       << ",\"from_kind\":\"" << endpoint_kind_name(e.from_kind) << '"'
       << ",\"to_kind\":\"" << endpoint_kind_name(e.to_kind) << '"'
       << ",\"length_m\":" << e.length_m
       << ",\"support_vehicles\":" << e.support_vehicles
       << ",\"confidence_score\":" << e.confidence_score << "}}"
       << (i + 1 < edges.size() ? ",\n" : "\n");
  }
  os << "]}\n";
}

void write_network_nodes_geojson(const std::filesystem::path& path,
                                 std::span<const NetworkNode> nodes) {
  auto os = open_output_file(path);
  os << "{\"type\":\"FeatureCollection\",\"features\":[\n";
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const auto& n = nodes[i];
    os << "  {\"type\":\"Feature\",\"geometry\":{\"type\":\"Point\",\"coordinates\":["
       << n.position.x << ',' << n.position.y << "]},\"properties\":{"
       << "\"node_id\":" << n.node_id
       << ",\"kind\":\"" << endpoint_kind_name(n.kind) << '"'
       << ",\"connectivity_status\":" << n.connectivity_status
       << ",\"intersection_id\":";
    write_optional_i64(os, n.intersection_id);
    os << ",\"support_vehicles\":" << n.support_vehicles
       << ",\"quality_score\":" << n.quality_score << "}}"
       << (i + 1 < nodes.size() ? ",\n" : "\n");
  }
  os << "]}\n";
}

void write_stage_metrics_json(const std::filesystem::path& path, const StageMetrics& m,
                              std::string_view preset_name) {
  auto os = open_output_file(path);
  os << "{\n  \"preset\": ";
  write_json_escaped(os, preset_name);
  os << ",\n  \"total_wall_ms\": " << m.total_wall_ms << ",\n"
     << "  \"refine\": {\n"
     << "    \"input_points\": " << m.input_points << ",\n"
     << "    \"refined_points\": " << m.refined_points << ",\n"
     << "    \"track_segments\": " << m.track_segments << ",\n"
     << "    \"subtrack_count\": " << m.subtrack_count << ",\n"
     << "    \"duplicate_timestamps\": " << m.duplicate_timestamps << ",\n"
     << "    \"gap_splits\": " << m.gap_splits << ",\n"
     << "    \"speed_jump_splits\": " << m.speed_jump_splits << ",\n"
     << "    \"wall_ms\": " << m.refine_ms << "\n  },\n"
     << "  \"detect\": {\n"
     << "    \"turn_candidates\": " << m.turn_candidates << ",\n"
     << "    \"admitted_crossing_segments\": " << m.admitted_crossing_segments << ",\n"
     << "    \"skipped_saturated_segments\": " << m.skipped_saturated_segments << ",\n"
     << "    \"skipped_turning_chord_segments\": " << m.skipped_turning_chord_segments << ",\n"
     << "    \"aabb_node_visits\": " << m.aabb_node_visits << ",\n"
     << "    \"raw_crossings_in_scope\": " << m.raw_crossings_in_scope << ",\n"
     << "    \"crossing_candidates\": " << m.crossing_candidates << ",\n"
     << "    \"superpoint_count\": " << m.superpoint_count << ",\n"
     << "    \"corridor_turn_splits\": " << m.corridor_turn_splits << ",\n"
     << "    \"arm_recentered_clusters\": " << m.arm_recentered_clusters << ",\n"
     << "    \"near_peak_merges\": " << m.near_peak_merges << ",\n"
     << "    \"detected_intersections\": " << m.detected_intersections << ",\n"
     << "    \"connected_intersections\": " << m.connected_intersections << ",\n"
     << "    \"ambiguous_intersections\": " << m.ambiguous_intersections << ",\n"
     << "    \"wall_ms\": " << m.detect_ms << "\n  },\n"
     << "  \"clip\": {\n"
     << "    \"clipped_aoi_pieces\": " << m.clipped_aoi_pieces << ",\n"
     << "    \"corridor_fragments\": " << m.corridor_fragments << ",\n"
     << "    \"rejected_short_fragments\": " << m.rejected_short_fragments << ",\n"
     << "    \"wall_ms\": " << m.clip_ms << "\n  },\n"
     << "  \"fit\": {\n"
     << "    \"route_groups\": " << m.route_groups << ",\n"
     << "    \"fitted_centerlines\": " << m.fitted_centerlines << ",\n"
     << "    \"rejected_route_groups\": " << m.rejected_route_groups << ",\n"
     << "    \"wall_ms\": " << m.fit_ms << "\n  },\n"
     << "  \"network\": {\n"
     << "    \"network_nodes\": " << m.network_nodes << ",\n"
     << "    \"network_edges\": " << m.network_edges << ",\n"
     << "    \"confirmed_intersections\": " << m.confirmed_intersections << ",\n"
     << "    \"rejected_edges\": " << m.rejected_edges << ",\n"
     << "    \"wall_ms\": " << m.network_ms << "\n  }\n}\n";
}

void export_pipeline_artifacts(const std::filesystem::path& output_dir,
                               const PipelineResult& result, std::string_view preset_name) {
  std::filesystem::create_directories(output_dir);
  write_intersections_geojson(output_dir / "intersections.geojson", result.intersections);
  write_fragments_geojson(output_dir / "corridor_fragments.geojson", result.corridor_fragments);
  write_centerlines_geojson(output_dir / "road_centerlines.geojson", result.centerlines);
  write_network_edges_geojson(output_dir / "network_edges.geojson", result.network.edges);
  write_network_nodes_geojson(output_dir / "network_nodes.geojson", result.network.nodes);
  write_stage_metrics_json(output_dir / "stage_metrics.json", result.metrics, preset_name);
}

}  // namespace roadnet::l1
