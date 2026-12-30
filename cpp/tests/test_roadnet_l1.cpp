#include "roadnet/l1/config.hpp"
#include "roadnet/l1/io.hpp"
#include "roadnet/l1/pipeline.hpp"
#include "roadnet/l1/spatial_index.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace roadnet::l1;

int g_failures = 0;

void check_impl(bool condition, const char* expr, const char* file, int line,
                const std::string& detail = {}) {
  if (!condition) {
    ++g_failures;
    std::cerr << "[FAIL] " << file << ":" << line << " assertion failed: " << expr;
    if (!detail.empty()) {
      std::cerr << " (" << detail << ")";
    }
    std::cerr << "\n";
  }
}

#define ROADNET_CHECK(cond, msg) check_impl((cond), #cond, __FILE__, __LINE__, (msg))

std::vector<Point2D> make_line(Point2D a, Point2D b, double step_m) {
  std::vector<Point2D> pts;
  const double len = distance(a, b);
  const int n = std::max(1, static_cast<int>(std::round(len / step_m)));
  for (int i = 0; i <= n; ++i) {
    pts.push_back(lerp(a, b, static_cast<double>(i) / static_cast<double>(n)));
  }
  return pts;
}

void append_vehicle_track(std::vector<RawGpsPoint>& out, std::int64_t vehicle_id,
                          const std::vector<Point2D>& path, double dt_s = 2.0,
                          double t0 = 1700000000.0) {
  for (std::size_t i = 0; i < path.size(); ++i) {
    out.push_back(RawGpsPoint{
        .point_id = static_cast<std::int64_t>(out.size()) + 1,
        .vehicle_id = vehicle_id,
        .timestamp_s = t0 + static_cast<double>(i) * dt_s,
        .x = path[i].x,
        .y = path[i].y,
        .quality = 1.0,
    });
  }
}

// ---------------------------------------------------------------------------
// Test 1: 10m x 12-dir (K=12) Directional Saturation Valve
// Verifies O(1) cap on 200x repeated highway passes while retaining 100% of 3-pass rural branches.
// ---------------------------------------------------------------------------
void test_directional_saturation_k12() {
  auto build_highway_and_rural = [](int highway_passes) {
    std::vector<RawGpsPoint> raw;
    std::int64_t vid = 1;
    // Repeated Eastbound highway passes inside a single 10m grid row (y in [2.5, 7.5], dir bin 0).
    for (int p = 0; p < highway_passes; ++p) {
      const double y = 3.0 + static_cast<double>(p % 5) * 0.9;
      append_vehicle_track(raw, vid++, make_line({-200.0, y}, {200.0, y}, 20.0));
    }
    // 3-pass rural Northbound branch (10m spacing) turning East at (0, 5).
    for (int r = 0; r < 3; ++r) {
      const double x = static_cast<double>(r - 1) * 0.6;
      auto branch = make_line({x, -160.0}, {x, 5.0}, 10.0);
      auto depart = make_line({10.0, 5.0 + static_cast<double>(r) * 0.3},
                              {160.0, 5.0 + static_cast<double>(r) * 0.3}, 10.0);
      branch.insert(branch.end(), depart.begin(), depart.end());
      append_vehicle_track(raw, 10000 + r, branch, 1.0);
    }
    return raw;
  };

  // Direct unit check on DirectionalSaturationGrid: 200 highway passes vs 3 rural branch passes.
  DirectionalSaturationGrid sat(10.0, 12, 12);
  int admitted_highway_segs = 0;
  int skipped_highway_segs = 0;
  for (int p = 0; p < 200; ++p) {
    const double y = 3.0 + static_cast<double>(p % 5) * 0.9;
    const auto pts = make_line({-200.0, y}, {200.0, y}, 20.0);
    for (std::size_t i = 1; i < pts.size(); ++i) {
      if (sat.try_admit_segment(pts[i - 1], pts[i], 0.0, p + 1)) {
        ++admitted_highway_segs;
      } else {
        ++skipped_highway_segs;
      }
    }
  }
  int admitted_rural_segs = 0;
  int total_rural_segs = 0;
  for (int r = 0; r < 3; ++r) {
    const auto pts = make_line({0.0, -160.0}, {0.0, 0.0}, 20.0);
    for (std::size_t i = 1; i < pts.size(); ++i) {
      ++total_rural_segs;
      if (sat.try_admit_segment(pts[i - 1], pts[i], 0.5 * kPi, 10000 + r)) {
        ++admitted_rural_segs;
      }
    }
  }
  ROADNET_CHECK(admitted_highway_segs == 12 * 20,
                "expected exact K=12*20=240 admitted highway segments, got " +
                    std::to_string(admitted_highway_segs));
  ROADNET_CHECK(skipped_highway_segs == 188 * 20,
                "expected 188*20=3760 saturated highway segments skipped");
  ROADNET_CHECK(admitted_rural_segs == total_rural_segs,
                "expected 100% of 3-pass rural branch segments retained");

  // Stage-level O(1) invariance check: 50 passes vs 200 passes admit identical segment budgets.
  auto cfg = PipelineConfig::MultiDayPurifiedV42();
  cfg.detect.threads = 1;

  StageMetrics m50{};
  const auto ref50 = RefineStage::run(build_highway_and_rural(50), cfg.refine, &m50);
  const auto det50 = DetectStage::run(ref50.points, ref50.segments, cfg.detect, &m50);

  StageMetrics m200{};
  const auto ref200 = RefineStage::run(build_highway_and_rural(200), cfg.refine, &m200);
  const auto det200 = DetectStage::run(ref200.points, ref200.segments, cfg.detect, &m200);

  ROADNET_CHECK(m200.admitted_crossing_segments == m50.admitted_crossing_segments,
                "expected O(1) saturation invariance between 50x and 200x highway volume (" +
                    std::to_string(m50.admitted_crossing_segments) + " vs " +
                    std::to_string(m200.admitted_crossing_segments) + ")");
  ROADNET_CHECK(m200.skipped_saturated_segments >= 3500,
                "expected >= 3500 saturated segments skipped at 200x volume");
  ROADNET_CHECK(m200.connected_intersections >= 1 && !det50.intersections.empty() &&
                    !det200.intersections.empty(),
                "expected rural 3-pass T-branch junction retained and connected");
}

// ---------------------------------------------------------------------------
// Test 2: v4.2 30s Turning-Chord Flyover & 60-degree Low-Angle Drift Purification
// Verifies >85% upstream false-crossing suppression while retaining T-junction turn anchors.
// ---------------------------------------------------------------------------
void test_v42_turning_chord_and_angle_purification() {
  std::vector<RawGpsPoint> raw;
  std::int64_t vid = 1;

  // (A) Parallel corridor with shallow 25-40 deg lane-change / GPS drift weaving segments.
  for (int i = 0; i < 12; ++i) {
    const double phase = static_cast<double>(i) * 18.0;
    std::vector<Point2D> weave;
    for (int k = 0; k <= 12; ++k) {
      const double x = -300.0 + static_cast<double>(k) * 50.0;
      const double y = ((k + i) % 2 == 0) ? -14.0 : 14.0;  // ~29 deg weaving crossings
      weave.push_back({x + (phase * 0.05), y});
    }
    append_vehicle_track(raw, vid++, weave, 5.0);
  }
  // Straight parallel collector lane at y = 30m.
  for (int i = 0; i < 8; ++i) {
    append_vehicle_track(raw, vid++, make_line({-300.0, 30.0 + i * 0.2}, {300.0, 30.0 + i * 0.2}, 40.0), 4.0);
  }

  // (B) 30-second sparse turning-chord flyovers: vehicles cut diagonally (-60, 0) -> (0, 60)
  // across the y=30 collector lane at 45 deg (45 deg local deflection > 20 deg gate).
  for (int i = 0; i < 10; ++i) {
    const double jitter = static_cast<double>(i - 5) * 0.5;
    std::vector<Point2D> chord_30s{
        {-240.0, jitter},
        {-150.0, jitter},
        {-60.0, jitter},
        {jitter, 60.0},
        {jitter, 150.0},
        {jitter, 240.0},
    };
    append_vehicle_track(raw, vid++, chord_30s, 30.0);
  }

  // (C) Genuine T-junction turn anchors at (0, 0) including a 40-deg skewed branch
  // verifying decoupling of `crossing_pair_min_angle_deg = 60` from `minimum_crossing_angle_deg = 15`.
  for (int i = 0; i < 6; ++i) {
    const double j = static_cast<double>(i - 3) * 0.5;
    std::vector<Point2D> t_turn{
        {-80.0, j}, {-40.0, j}, {j, j}, {j, 40.0}, {j, 80.0},
    };
    append_vehicle_track(raw, vid++, t_turn, 3.0);
  }

  auto cfg_v41 = PipelineConfig::SparseSingleDayV41();
  cfg_v41.detect.threads = 1;
  StageMetrics m41{};
  const auto ref41 = RefineStage::run(raw, cfg_v41.refine, &m41);
  const auto det41 = DetectStage::run(ref41.points, ref41.segments, cfg_v41.detect, &m41);

  auto cfg_v42 = PipelineConfig::MultiDayPurifiedV42();
  cfg_v42.detect.threads = 1;
  StageMetrics m42{};
  const auto ref42 = RefineStage::run(raw, cfg_v42.refine, &m42);
  const auto det42 = DetectStage::run(ref42.points, ref42.segments, cfg_v42.detect, &m42);

  ROADNET_CHECK(m41.raw_crossings_in_scope >= 50,
                "baseline v4.1 should experience heavy weaving/chord crossings, got " +
                    std::to_string(m41.raw_crossings_in_scope));
  const double suppression_ratio =
      1.0 - (static_cast<double>(m42.raw_crossings_in_scope) /
             static_cast<double>(std::max<std::int64_t>(1, m41.raw_crossings_in_scope)));
  ROADNET_CHECK(suppression_ratio > 0.85,
                "expected >85% upstream false-crossing suppression in v4.2, got " +
                    std::to_string(suppression_ratio * 100.0) + "%");
  ROADNET_CHECK(m42.skipped_turning_chord_segments > 0,
                "expected v4.2 3-point local deflection gate to skip turning chords");
  ROADNET_CHECK(m42.turn_candidates == m41.turn_candidates && m42.turn_candidates > 0,
                "v4.2 purification must retain 100% of T-junction turn anchors");
  ROADNET_CHECK(!det42.intersections.empty() && m42.connected_intersections >= 1,
                "expected connected T-junction retained under v4.2");
  (void)det41;
}

// ---------------------------------------------------------------------------
// Test 3: Rule-1 Corridor Multi-Junction Peak Split + <55m Sub-Peak Merge
//       & Rule-2 Equal-Arm Huber Recentering under 10:1 Main/Branch Imbalance (>3x error reduction)
// ---------------------------------------------------------------------------
void test_rule1_corridor_split_and_rule2_huber_recenter() {
  // Part 3A: Rule-1 elongated corridor (>160m) with 2 true turn hubs at x=0 and x=220
  // bridged by continuous corridor crossings, plus a dual-carriageway sub-peak pair (<55m apart).
  {
    std::vector<RawGpsPoint> raw;
    std::int64_t vid = 1;

    // Continuous East-West + dense 2m bridge crossings along x in [-10, 230] forming an
    // unsplit >220m highway corridor wall that persists past recursive halving into Rule-1 PCA split.
    for (int p = 0; p < 12; ++p) {
      append_vehicle_track(raw, vid++, make_line({-60.0, -2.5 + p * 0.45}, {280.0, -2.5 + p * 0.45}, 20.0));
    }
    for (int x = -8; x <= 228; x += 2) {
      for (int rep = 0; rep < 2; ++rep) {
        const double xf = static_cast<double>(x) + rep * 0.4;
        append_vehicle_track(raw, vid++, {{xf, -25.0}, {xf, 0.0}, {xf, 25.0}}, 2.0);
      }
    }
    // Strong turn peaks at Junction A (x = 0) and Junction B (x = 220).
    for (int rep = 0; rep < 8; ++rep) {
      const double j = static_cast<double>(rep - 4) * 0.5;
      append_vehicle_track(raw, vid++, {{-60.0, j}, {-30.0, j}, {j, j}, {j, 30.0}, {j, 60.0}});
      append_vehicle_track(raw, vid++,
                           {{160.0, j}, {190.0, j}, {220.0 + j, j}, {220.0 + j, 30.0}, {220.0 + j, 60.0}});
    }

    auto cfg = PipelineConfig::MultiDayPurifiedV42();
    cfg.detect.threads = 1;
    cfg.detect.cluster_eps_m = 15.0;
    cfg.detect.cluster_min_samples = 4;
    cfg.detect.max_candidate_radius_m = 60.0;
    cfg.detect.enable_corridor_turn_split = true;
    cfg.detect.enable_arm_line_recenter = false;
    cfg.detect.saturation_max_vehicles = 0;
    cfg.detect.superpoint_grid_m = 0.0;

    StageMetrics m{};
    const auto ref = RefineStage::run(raw, cfg.refine, &m);
    const auto det = DetectStage::run(ref.points, ref.segments, cfg.detect, &m);
    ROADNET_CHECK(m.corridor_turn_splits >= 1,
                  "expected Rule-1 corridor_turn_splits >= 1 on 240m bridged corridor");
    bool found_j1 = false;
    bool found_j2 = false;
    for (const auto& inter : det.intersections) {
      if (distance(inter.center, {0.0, 0.0}) < 20.0) {
        found_j1 = true;
      }
      if (distance(inter.center, {220.0, 0.0}) < 20.0) {
        found_j2 = true;
      }
    }
    ROADNET_CHECK(found_j1 && found_j2,
                  "expected Rule-1 split to isolate both junctions near (0,0) and (220,0)");
  }

  // Part 3B: <55m sub-peak merge (staggered dual-carriageway turn pockets 36m apart > eps=15m).
  {
    std::vector<RawGpsPoint> raw;
    std::int64_t vid = 1;
    for (int rep = 0; rep < 8; ++rep) {
      const double j = static_cast<double>(rep - 4) * 0.4;
      // Pocket 1 at (-18, -6)
      append_vehicle_track(raw, vid++,
                           {{-70.0, -6.0 + j}, {-40.0, -6.0 + j}, {-18.0 + j, -6.0 + j},
                            {-18.0 + j, 24.0}, {-18.0 + j, 54.0}});
      // Pocket 2 at (+18, +6) (distance = sqrt(36^2 + 12^2) = 37.9m < 55m, > eps=15m)
      append_vehicle_track(raw, vid++,
                           {{70.0, 6.0 + j}, {40.0, 6.0 + j}, {18.0 + j, 6.0 + j},
                            {18.0 + j, -24.0}, {18.0 + j, -54.0}});
    }
    auto cfg = PipelineConfig::MultiDayPurifiedV42();
    cfg.detect.threads = 1;
    cfg.detect.max_candidate_radius_m = 0.0;  // Disable hub consolidation to specifically test <55m merge.
    cfg.detect.enable_corridor_turn_split = true;
    cfg.detect.enable_arm_line_recenter = false;
    cfg.detect.subpeak_merge_distance_m = 55.0;

    StageMetrics m{};
    const auto ref = RefineStage::run(raw, cfg.refine, &m);
    const auto det = DetectStage::run(ref.points, ref.segments, cfg.detect, &m);
    ROADNET_CHECK(m.near_peak_merges >= 1, "expected <55m near_peak_merges >= 1");
    ROADNET_CHECK(det.intersections.size() == 1,
                  "expected staggered dual-carriageway pockets merged into 1 junction, got " +
                      std::to_string(det.intersections.size()));
  }

  // Part 3C: Rule-2 Equal-Arm Huber Recentering under 10:1 Main/Branch Imbalance (>3x error reduction).
  {
    std::vector<RawGpsPoint> raw;
    std::int64_t vid = 1;
    // True geometric intersection of East-West trunk (y = 0) and North branch (x = 0) is (0, 0).
    // 40 heavy East-West trunk vehicles (10:1 ratio vs 4 North branch vehicles).
    for (int p = 0; p < 40; ++p) {
      const double y = (p % 2 == 0) ? -1.0 : 1.0;
      append_vehicle_track(raw, vid++, make_line({-120.0, y}, {120.0, y}, 15.0));
    }
    // 4 sparse North branch vehicles (10:1 imbalance vs 40 trunk vehicles) turning strictly along
    // true road axes y = 0 and x = 0, intersecting at (0, 0).
    for (int b = 0; b < 4; ++b) {
      const double j = static_cast<double>(b - 1) * 0.3;
      std::vector<Point2D> branch_turn{
          {-100.0, j}, {-70.0, j}, {-45.0, j}, {-20.0, j},
          {j, j},
          {j, 18.0}, {j, 34.0}, {j, 50.0}, {j, 66.0}, {j, 85.0}, {j, 110.0},
      };
      append_vehicle_track(raw, vid++, branch_turn, 2.0);
    }
    // Localized heavy-trunk deceleration/weave scatter centered around (-14, 0) (chained into the
    // same eps=15m cluster as (0,0) and inside Rule-2's inner exclusion disk r < 12m around c0),
    // biasing the naive candidate median ~14m west of the true (0,0) arm intersection.
    for (int k = 0; k < 14; ++k) {
      const double x = -15.0 + static_cast<double>(k % 5 - 2) * 1.1;
      append_vehicle_track(raw, vid++, {{x, -4.0}, {x, 0.0}, {x, 4.0}}, 1.0);
    }

    auto cfg_no_rule2 = PipelineConfig::MultiDayPurifiedV42();
    cfg_no_rule2.detect.threads = 1;
    cfg_no_rule2.detect.enable_arm_line_recenter = false;
    cfg_no_rule2.detect.min_support_vehicles = 2;
    cfg_no_rule2.detect.cluster_min_samples = 4;

    StageMetrics m_before{};
    const auto ref = RefineStage::run(raw, cfg_no_rule2.refine, &m_before);
    const auto det_before = DetectStage::run(ref.points, ref.segments, cfg_no_rule2.detect, &m_before);

    auto cfg_rule2 = cfg_no_rule2;
    cfg_rule2.detect.enable_arm_line_recenter = true;
    StageMetrics m_after{};
    const auto det_after = DetectStage::run(ref.points, ref.segments, cfg_rule2.detect, &m_after);

    ROADNET_CHECK(det_before.intersections.size() == 1 && det_after.intersections.size() == 1,
                  "expected 1 junction before & after Rule-2 recentering");
    if (!det_before.intersections.empty() && !det_after.intersections.empty()) {
      const double err_before = distance(det_before.intersections.front().center, {0.0, 0.0});
      const double err_after = distance(det_after.intersections.front().center, {0.0, 0.0});
      ROADNET_CHECK(m_after.arm_recentered_clusters >= 1,
                    "expected arm_recentered_clusters >= 1");
      ROADNET_CHECK(err_before > 10.0 && err_after * 3.0 < err_before,
                    "expected >3x center-error reduction via Rule-2 equal-arm Huber recentering "
                    "(before=" + std::to_string(err_before) + "m, after=" +
                        std::to_string(err_after) + "m)");
    }
  }
}

// ---------------------------------------------------------------------------
// Test 4: Grade-Separated Overpass (conn == 0, zero turns) -> 0 Leakage into Clip / Network
// ---------------------------------------------------------------------------
void test_grade_separated_overpass_zero_leakage() {
  std::vector<RawGpsPoint> raw;
  std::int64_t vid = 1;
  // Elevated East-West deck (y = 0), 10 straight vehicles, ZERO turns.
  for (int i = 0; i < 10; ++i) {
    const double y = static_cast<double>(i - 5) * 0.4;
    append_vehicle_track(raw, vid++, make_line({-250.0, y}, {250.0, y}, 20.0));
  }
  // Ground-level North-South underpass (x = 0), 10 straight vehicles, ZERO turns.
  for (int i = 0; i < 10; ++i) {
    const double x = static_cast<double>(i - 5) * 0.4;
    append_vehicle_track(raw, vid++, make_line({x, -250.0}, {x, 250.0}, 20.0));
  }

  auto cfg = PipelineConfig::MultiDayPurifiedV42();
  cfg.detect.threads = 1;
  L1RoadNetPipeline pipeline(cfg);
  const auto res = pipeline.Run(raw);

  ROADNET_CHECK(res.metrics.detected_intersections == 1,
                "DetectStage should observe 1 planar overpass crossing");
  ROADNET_CHECK(res.metrics.ambiguous_intersections == 1 && res.metrics.connected_intersections == 0,
                "overpass with zero turns must have connectivity_status == 0");
  ROADNET_CHECK(res.intersections.size() == 1 && res.intersections[0].connectivity_status == 0,
                "expected connectivity_status == 0 on overpass node");

  // Clip must NEVER cut either route at the overpass!
  for (const auto& frag : res.corridor_fragments) {
    ROADNET_CHECK(!frag.from_intersection_id.has_value() && !frag.to_intersection_id.has_value(),
                  "overpass must produce 0 intersection cuts in ClipStage");
    ROADNET_CHECK(frag.length_m > 450.0, "expected unbroken ~500m overpass/underpass fragments");
  }

  // Network must have 0 confirmed intersections and 2 topologically disconnected edges (4 nodes).
  ROADNET_CHECK(res.network.confirmed_intersections.empty(),
                "expected 0 confirmed intersections in NetworkStage for grade-separated overpass");
  ROADNET_CHECK(res.network.edges.size() == 2 && res.network.nodes.size() == 4,
                "expected 2 disconnected edges and 4 terminal nodes (0 overpass leakage)");
}

// ---------------------------------------------------------------------------
// Test 5: End-to-End 5-Stage Continuous Corridor (Refine->Detect->Clip->Fit->Network) & GeoJSON
// ---------------------------------------------------------------------------
void test_end_to_end_corridor_and_geojson() {
  std::vector<RawGpsPoint> raw;
  std::int64_t vid = 1;
  const Polygon2D aoi = Polygon2D::from_box({-300.0, -240.0, 1100.0, 280.0});

  // Main arterial from (-400, 0) to (1200, 0) crossing AOI boundaries at x=-300 and x=1100.
  for (int i = 0; i < 12; ++i) {
    const double y = static_cast<double>(i % 3 - 1) * 0.7;
    append_vehicle_track(raw, vid++, make_line({-400.0, y}, {1200.0, y}, 25.0));
  }
  // Connected 4-way crossroad at (0, 0).
  for (int i = 0; i < 6; ++i) {
    const double x = static_cast<double>(i % 3 - 1) * 0.7;
    append_vehicle_track(raw, vid++, make_line({x, -200.0}, {x, 200.0}, 20.0));
    auto t1 = make_line({-200.0, x}, {0.0, x}, 20.0);
    auto t2 = make_line({x, 20.0}, {x, 200.0}, 20.0);
    t1.insert(t1.end(), t2.begin(), t2.end());
    append_vehicle_track(raw, vid++, t1);
    auto t3 = make_line({x, -200.0}, {x, 0.0}, 20.0);
    auto t4 = make_line({20.0, x}, {200.0, x}, 20.0);
    t3.insert(t3.end(), t4.begin(), t4.end());
    append_vehicle_track(raw, vid++, t3);
  }
  // Grade-separated overpass at (400, 0): straight through, zero turns.
  for (int i = 0; i < 8; ++i) {
    const double x = 400.0 + static_cast<double>(i % 3 - 1) * 0.5;
    append_vehicle_track(raw, vid++, make_line({x, -200.0}, {x, 200.0}, 20.0));
  }
  // Connected North T-branch at (800, 0) terminating inside AOI at (800, 220).
  for (int i = 0; i < 6; ++i) {
    const double j = static_cast<double>(i % 3 - 1) * 0.6;
    auto t1 = make_line({600.0, j}, {800.0, j}, 20.0);
    auto t2 = make_line({800.0 + j, 20.0}, {800.0 + j, 220.0}, 20.0);
    t1.insert(t1.end(), t2.begin(), t2.end());
    append_vehicle_track(raw, vid++, t1);
    auto t3 = make_line({800.0 + j, 220.0}, {800.0 + j, 0.0}, 20.0);
    auto t4 = make_line({820.0, j}, {1020.0, j}, 20.0);
    t3.insert(t3.end(), t4.begin(), t4.end());
    append_vehicle_track(raw, vid++, t3);
  }

  // Verify CSV round-trip I/O before running pipeline.
  const auto tmp_dir = std::filesystem::temp_directory_path() / "roadnet_l1_ctest_e2e";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto csv_path = tmp_dir / "corridor.csv";
  write_trajectories_csv(csv_path, raw);
  const auto reloaded = read_trajectories_csv(csv_path);
  ROADNET_CHECK(reloaded.size() == raw.size(), "CSV round-trip point count mismatch");

  auto cfg = PipelineConfig::MultiDayPurifiedV42();
  cfg.detect.threads = 2;
  L1RoadNetPipeline pipeline(cfg);
  const auto res = pipeline.Run(reloaded, aoi);

  ROADNET_CHECK(res.network.confirmed_intersections.size() == 2,
                "expected 2 confirmed intersections (crossroad + T-branch), got " +
                    std::to_string(res.network.confirmed_intersections.size()));
  ROADNET_CHECK(res.metrics.ambiguous_intersections == 1,
                "expected 1 unproved overpass in DetectStage");
  ROADNET_CHECK(res.network.edges.size() >= 6,
                "expected >= 6 network edges (arterial spans + crossroad/T branches + overpass)");

  // Graph connectivity check: verify Junction 1 (0,0) and Junction 2 (800,0) lie in the same
  // connected component while the overpass at x=400 is disconnected from the arterial component.
  std::map<std::int64_t, std::vector<std::int64_t>> adj;
  for (const auto& e : res.network.edges) {
    adj[e.from_node_id].push_back(e.to_node_id);
    adj[e.to_node_id].push_back(e.from_node_id);
  }
  std::int64_t j1_node = -1;
  std::int64_t j2_node = -1;
  for (const auto& n : res.network.nodes) {
    if (n.kind == EndpointKind::kIntersection && distance(n.position, {0.0, 0.0}) < 15.0) {
      j1_node = n.node_id;
    }
    if (n.kind == EndpointKind::kIntersection && distance(n.position, {800.0, 0.0}) < 15.0) {
      j2_node = n.node_id;
    }
  }
  ROADNET_CHECK(j1_node > 0 && j2_node > 0, "expected both intersection nodes present in graph");
  if (j1_node > 0 && j2_node > 0) {
    std::set<std::int64_t> visited{j1_node};
    std::queue<std::int64_t> q;
    q.push(j1_node);
    while (!q.empty()) {
      const auto u = q.front();
      q.pop();
      for (const auto v : adj[u]) {
        if (visited.insert(v).second) {
          q.push(v);
        }
      }
    }
    ROADNET_CHECK(visited.count(j2_node) == 1,
                  "expected continuous topological path connecting Junction 1 and Junction 2");
  }

  // Export GeoJSON & JSON metrics artifacts and validate non-empty RFC-7946 FeatureCollections.
  export_pipeline_artifacts(tmp_dir, res, "v42");
  for (const char* fname : {"intersections.geojson", "corridor_fragments.geojson",
                            "road_centerlines.geojson", "network_edges.geojson",
                            "network_nodes.geojson", "stage_metrics.json"}) {
    const auto p = tmp_dir / fname;
    ROADNET_CHECK(std::filesystem::exists(p) && std::filesystem::file_size(p) > 20,
                  std::string("missing or empty exported artifact: ") + fname);
    std::ifstream ifs(p);
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string content = ss.str();
    if (std::string(fname).ends_with(".geojson")) {
      ROADNET_CHECK(content.find("\"FeatureCollection\"") != std::string::npos,
                    std::string("invalid GeoJSON FeatureCollection in ") + fname);
    } else {
      ROADNET_CHECK(content.find("\"confirmed_intersections\": 2") != std::string::npos,
                    "metrics JSON missing confirmed_intersections == 2");
    }
  }
  std::filesystem::remove_all(tmp_dir);
}

void test_county_scale_fit_and_endpoint_lock() {
  // Large UTM-like coordinate offset to catch catastrophic floating-point cancellation
  // and verify L1-SCALE-01 verbatim intersection endpoint locking + 100 um snap tolerance.
  constexpr double kUtmX = 340000.0;
  constexpr double kUtmY = 3840000.0;
  const Point2D n_a{kUtmX, kUtmY};
  const Point2D n_b{kUtmX + 200.0, kUtmY};

  std::vector<CorridorFragment> frags;
  for (int v = 1; v <= 4; ++v) {
    const double jitter = (static_cast<double>(v % 2) - 0.5) * 0.8;
    // Exact dual-intersection corridor (tests O(1) RouteKey bucket)
    frags.push_back(CorridorFragment{
        .fragment_id = static_cast<std::int64_t>(frags.size()) + 1,
        .vehicle_id = v,
        .subtrack_id = 1,
        .geometry = {{n_a.x, n_a.y}, {kUtmX + 100.0, kUtmY + jitter}, {n_b.x, n_b.y}},
        .length_m = 200.0,
        .heading_rad = 0.0,
        .from_kind = EndpointKind::kIntersection,
        .to_kind = EndpointKind::kIntersection,
        .from_intersection_id = 10,
        .to_intersection_id = 20,
        .quality_flags = kFlagNone,
    });
    // Missing-ID corridor (tests spatial 3x3 cell fallback grouping)
    const double oy = kUtmY + 60.0;
    frags.push_back(CorridorFragment{
        .fragment_id = static_cast<std::int64_t>(frags.size()) + 1,
        .vehicle_id = v,
        .subtrack_id = 2,
        .geometry = {{kUtmX, oy + 0.05 * v}, {kUtmX + 100.0, oy + jitter}, {kUtmX + 200.0, oy}},
        .length_m = 200.0,
        .heading_rad = 0.0,
        .from_kind = EndpointKind::kTerminal,
        .to_kind = EndpointKind::kTerminal,
        .from_intersection_id = std::nullopt,
        .to_intersection_id = std::nullopt,
        .quality_flags = kFlagNone,
    });
  }

  // Add 120 distinct parallel dual-intersection corridors to exercise hash bucketing.
  for (int c = 0; c < 120; ++c) {
    const double cy = kUtmY + 200.0 + static_cast<double>(c) * 20.0;
    for (int v = 1; v <= 2; ++v) {
      frags.push_back(CorridorFragment{
          .fragment_id = static_cast<std::int64_t>(frags.size()) + 1,
          .vehicle_id = v,
          .subtrack_id = 10 + c,
          .geometry = {{kUtmX, cy}, {kUtmX + 80.0, cy + 0.1 * v}, {kUtmX + 160.0, cy}},
          .length_m = 160.0,
          .heading_rad = 0.0,
          .from_kind = EndpointKind::kIntersection,
          .to_kind = EndpointKind::kIntersection,
          .from_intersection_id = 100 + c * 2,
          .to_intersection_id = 101 + c * 2,
          .quality_flags = kFlagNone,
      });
    }
  }

  FitConfig fit_cfg{};
  fit_cfg.min_support_vehicles = 2;
  fit_cfg.route_group_distance_m = 4.0;
  fit_cfg.smoothing_lambda = 1.0;
  StageMetrics fm{};
  const auto centerlines = FitStage::run(frags, fit_cfg, false, &fm);

  ROADNET_CHECK(fm.route_groups == 122,
                "expected 122 grouped corridors, got " + std::to_string(fm.route_groups));
  ROADNET_CHECK(centerlines.size() == 122,
                "expected 122 fitted centerlines, got " + std::to_string(centerlines.size()));

  // Verify anchored intersection endpoints remain locked verbatim (zero drift).
  bool found_anchored = false;
  for (const auto& cl : centerlines) {
    if (cl.from_intersection_id == 10 && cl.to_intersection_id == 20) {
      found_anchored = true;
      ROADNET_CHECK(distance(cl.geometry.front(), n_a) == 0.0,
                    "anchored start endpoint drifted during FitStage");
      ROADNET_CHECK(distance(cl.geometry.back(), n_b) == 0.0,
                    "anchored end endpoint drifted during FitStage");
    }
  }
  ROADNET_CHECK(found_anchored, "missing anchored corridor (10 -> 20) in fitted output");

  // Verify NetworkStage accepts sub-100 um IEEE-754 drift and snaps cleanly.
  std::vector<IntersectionNode> nodes{
      {.intersection_id = 10, .center = n_a, .support_vehicles = 4, .support_subtracks = 4,
       .member_candidates = 1, .p95_radius_m = 5.0, .quality_score = 1.0, .connectivity_status = 1},
      {.intersection_id = 20, .center = n_b, .support_vehicles = 4, .support_subtracks = 4,
       .member_candidates = 1, .p95_radius_m = 5.0, .quality_score = 1.0, .connectivity_status = 1},
  };
  std::vector<TurnAnchor> turns{
      {.candidate_id = 1, .intersection_id = 10, .vehicle_id = 1, .subtrack_id = 1,
       .before_point_id = 1, .vertex_point_id = 2, .after_point_id = 3,
       .incoming_segment_id = 1, .outgoing_segment_id = 2,
       .before = n_a, .vertex = n_a, .after = n_a, .confirmed_connection = true},
      {.candidate_id = 2, .intersection_id = 20, .vehicle_id = 1, .subtrack_id = 1,
       .before_point_id = 4, .vertex_point_id = 5, .after_point_id = 6,
       .incoming_segment_id = 3, .outgoing_segment_id = 4,
       .before = n_b, .vertex = n_b, .after = n_b, .confirmed_connection = true},
  };
  RoadCenterline jittered{};
  for (const auto& cl : centerlines) {
    if (cl.from_intersection_id == 10 && cl.to_intersection_id == 20) {
      jittered = cl;
      break;
    }
  }
  jittered.geometry.front().x += 2.5e-5;  // 25 um drift (> legacy 1 um check, < 100 um guard)
  jittered.geometry.back().y -= 2.5e-5;
  NetworkConfig net_cfg{};
  net_cfg.endpoint_snap_radius_m = 0.0;  // Exercise the 1e-4 m floor directly
  StageMetrics nm{};
  const auto net = NetworkStage::run(std::span<const RoadCenterline>(&jittered, 1), nodes, turns,
                                     10.0, net_cfg, &nm);
  ROADNET_CHECK(net.edges.size() == 1, "expected jittered anchored edge to snap cleanly");
  ROADNET_CHECK(distance(net.edges.front().geometry.front(), n_a) == 0.0,
                "network edge start was not snapped verbatim to node position");
  ROADNET_CHECK(distance(net.edges.front().geometry.back(), n_b) == 0.0,
                "network edge end was not snapped verbatim to node position");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string filter = (argc > 1) ? std::string(argv[1]) : std::string("all");
  auto should_run = [&](const char* name) { return filter == "all" || filter == name; };

  if (should_run("directional_saturation_k12")) {
    test_directional_saturation_k12();
  }
  if (should_run("v42_turning_chord_and_angle_purification")) {
    test_v42_turning_chord_and_angle_purification();
  }
  if (should_run("rule1_corridor_split_and_rule2_huber_recenter")) {
    test_rule1_corridor_split_and_rule2_huber_recenter();
  }
  if (should_run("grade_separated_overpass_zero_leakage")) {
    test_grade_separated_overpass_zero_leakage();
  }
  if (should_run("end_to_end_corridor_and_geojson")) {
    test_end_to_end_corridor_and_geojson();
  }
  if (should_run("county_scale_fit_and_endpoint_lock")) {
    test_county_scale_fit_and_endpoint_lock();
  }

  if (g_failures > 0) {
    std::cerr << g_failures << " check(s) FAILED for filter '" << filter << "'\n";
    return 1;
  }
  std::cout << "[PASS] roadnet_l1 test suite (" << filter << ")\n";
  return 0;
}
