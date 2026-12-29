#include "roadnet/l1/config.hpp"
#include "roadnet/l1/io.hpp"
#include "roadnet/l1/pipeline.hpp"

#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace roadnet::l1;

void print_usage(const char* argv0) {
  std::cout << "Usage: " << argv0 << " [options]\n"
            << "  --input-csv <path>         Input planar GPS trajectory CSV (vehicle_id,timestamp,x,y)\n"
            << "  --output-dir <path>        Output directory for GeoJSON layers and stage_metrics.json\n"
            << "  --preset <v42|v41>         Pipeline preset (default: v42)\n"
            << "  --generate-demo-corridor   Generate synthetic multi-junction + overpass corridor and run\n"
            << "  --threads <N>              Override crossing scan worker threads\n"
            << "  -h, --help                 Show this help message\n";
}

struct DemoDataset {
  std::vector<RawGpsPoint> points{};
  Polygon2D aoi{};
};

/// Generates a deterministic multi-junction corridor demonstrating:
/// 1) Repeated arterial passes capped by 10m x 12-dir (K=12) saturation,
/// 2) 4-way signalized crossroad at (0, 0) with bi-directional turns,
/// 3) Grade-separated highway overpass at (400, 0) with zero turning transitions,
/// 4) Rural T-branch at (800, 0) with sparse turning vehicles.
DemoDataset generate_demo_corridor() {
  DemoDataset ds;
  ds.aoi = Polygon2D::from_box({-350.0, -260.0, 1150.0, 320.0});

  std::mt19937 rng(20261229);
  std::normal_distribution<double> gps_jitter(0.0, 1.1);
  std::int64_t next_vehicle = 1;
  std::int64_t next_pid = 1;

  auto emit_track = [&](const std::vector<Point2D>& path, double dt_s, double noise_scale) {
    const std::int64_t vid = next_vehicle++;
    double t = 1700000000.0 + static_cast<double>(vid) * 60.0;
    for (const auto& pt : path) {
      ds.points.push_back(RawGpsPoint{
          .point_id = next_pid++,
          .vehicle_id = vid,
          .timestamp_s = t,
          .x = pt.x + gps_jitter(rng) * noise_scale,
          .y = pt.y + gps_jitter(rng) * noise_scale,
          .quality = 1.0,
      });
      t += dt_s;
    }
  };

  auto line_points = [](Point2D a, Point2D b, double step_m) {
    std::vector<Point2D> pts;
    const double len = distance(a, b);
    const int n = std::max(1, static_cast<int>(std::round(len / step_m)));
    for (int i = 0; i <= n; ++i) {
      pts.push_back(lerp(a, b, static_cast<double>(i) / static_cast<double>(n)));
    }
    return pts;
  };

  // Main East-West arterial (-420..1220, y = 0): 30 vehicles triggering K=12 saturation.
  for (int rep = 0; rep < 30; ++rep) {
    const double lane_y = (rep % 2 == 0) ? -1.8 : 1.8;
    auto pts = (rep % 2 == 0) ? line_points({-420.0, lane_y}, {1220.0, lane_y}, 25.0)
                              : line_points({1220.0, lane_y}, {-420.0, lane_y}, 25.0);
    emit_track(pts, 2.5, 1.0);
  }

  // Crossroad 1 at (0, 0): North-South straight + turning vehicles proving conn == 1.
  for (int rep = 0; rep < 8; ++rep) {
    auto pts = (rep % 2 == 0) ? line_points({0.0, -240.0}, {0.0, 240.0}, 20.0)
                              : line_points({0.0, 240.0}, {0.0, -240.0}, 20.0);
    emit_track(pts, 2.5, 1.0);
  }
  for (int rep = 0; rep < 6; ++rep) {
    auto p1 = line_points({-240.0, 0.0}, {0.0, 0.0}, 20.0);
    auto p2 = line_points({0.0, 20.0}, {0.0, 240.0}, 20.0);
    p1.insert(p1.end(), p2.begin(), p2.end());
    emit_track(p1, 2.5, 1.0);

    auto q1 = line_points({0.0, -240.0}, {0.0, 0.0}, 20.0);
    auto q2 = line_points({20.0, 0.0}, {240.0, 0.0}, 20.0);
    q1.insert(q1.end(), q2.begin(), q2.end());
    emit_track(q1, 2.5, 1.0);
  }

  // Grade-separated overpass at (400, 0): straight North-South deck, ZERO turns (conn == 0).
  for (int rep = 0; rep < 10; ++rep) {
    auto pts = (rep % 2 == 0) ? line_points({400.0, -240.0}, {400.0, 240.0}, 20.0)
                              : line_points({400.0, 240.0}, {400.0, -240.0}, 20.0);
    emit_track(pts, 2.5, 0.8);
  }

  // Rural T-junction at (800, 0): sparse 5-vehicle North branch turning onto East-West arterial.
  for (int rep = 0; rep < 5; ++rep) {
    auto p1 = line_points({560.0, 0.0}, {800.0, 0.0}, 20.0);
    auto p2 = line_points({800.0, 20.0}, {800.0, 260.0}, 20.0);
    p1.insert(p1.end(), p2.begin(), p2.end());
    emit_track(p1, 2.5, 1.0);

    auto q1 = line_points({800.0, 260.0}, {800.0, 0.0}, 20.0);
    auto q2 = line_points({820.0, 0.0}, {1080.0, 0.0}, 20.0);
    q1.insert(q1.end(), q2.begin(), q2.end());
    emit_track(q1, 2.5, 1.0);
  }

  return ds;
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path input_csv;
  std::filesystem::path output_dir;
  std::string preset = "v42";
  bool demo_corridor = false;
  std::int64_t thread_override = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--input-csv" && i + 1 < argc) {
      input_csv = argv[++i];
    } else if (arg == "--output-dir" && i + 1 < argc) {
      output_dir = argv[++i];
    } else if (arg == "--preset" && i + 1 < argc) {
      preset = argv[++i];
    } else if (arg == "--generate-demo-corridor") {
      demo_corridor = true;
    } else if (arg == "--threads" && i + 1 < argc) {
      thread_override = std::stoll(argv[++i]);
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << "\n";
      print_usage(argv[0]);
      return 2;
    }
  }

  if (!demo_corridor && input_csv.empty()) {
    std::cerr << "Error: specify either --input-csv <path> or --generate-demo-corridor\n";
    print_usage(argv[0]);
    return 2;
  }
  if (output_dir.empty()) {
    output_dir = demo_corridor ? std::filesystem::path("l1_demo_output")
                               : std::filesystem::path("l1_output");
  }

  PipelineConfig config;
  if (preset == "v42") {
    config = PipelineConfig::MultiDayPurifiedV42();
  } else if (preset == "v41") {
    config = PipelineConfig::SparseSingleDayV41();
  } else {
    std::cerr << "Error: unsupported preset '" << preset << "' (expected v42 or v41)\n";
    return 2;
  }
  if (thread_override > 0) {
    config.detect.threads = thread_override;
  }

  try {
    std::vector<RawGpsPoint> raw_points;
    Polygon2D aoi;
    if (demo_corridor) {
      auto demo = generate_demo_corridor();
      raw_points = std::move(demo.points);
      aoi = std::move(demo.aoi);
      std::filesystem::create_directories(output_dir);
      write_trajectories_csv(output_dir / "demo_trajectories.csv", raw_points);
    } else {
      raw_points = read_trajectories_csv(input_csv);
    }

    L1RoadNetPipeline pipeline(config);
    const PipelineResult result = pipeline.Run(raw_points, aoi);
    export_pipeline_artifacts(output_dir, result, preset);

    const auto& m = result.metrics;
    std::cout << std::fixed << std::setprecision(2)
              << "L1 Road-Network Geometric Engine (" << preset << ") completed in "
              << m.total_wall_ms << " ms\n"
              << "  Refine  : " << m.refined_points << " points, " << m.track_segments
              << " segments (" << m.refine_ms << " ms)\n"
              << "  Detect  : " << m.connected_intersections << " connected + "
              << m.ambiguous_intersections << " unproved/overpass intersections"
              << " [saturated_skipped=" << m.skipped_saturated_segments
              << ", chord_skipped=" << m.skipped_turning_chord_segments
              << ", recentered=" << m.arm_recentered_clusters << "] (" << m.detect_ms << " ms)\n"
              << "  Clip    : " << m.corridor_fragments << " corridor fragments (" << m.clip_ms
              << " ms)\n"
              << "  Fit     : " << m.fitted_centerlines << " centerlines (" << m.fit_ms << " ms)\n"
              << "  Network : " << m.network_nodes << " nodes, " << m.network_edges << " edges, "
              << m.confirmed_intersections << " confirmed intersections (" << m.network_ms
              << " ms)\n"
              << "  Outputs : " << output_dir.string() << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Fatal error: " << ex.what() << "\n";
    return 1;
  }
}
