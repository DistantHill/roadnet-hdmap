#include "roadnet/l1/stages.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace roadnet::l1 {
namespace {

void canonicalize_fragment(CorridorFragment& frag, bool directed) {
  if (directed) {
    return;
  }
  bool should_reverse =
      std::make_tuple(frag.to_kind, frag.to_intersection_id, frag.geometry.back().x,
                      frag.geometry.back().y) <
      std::make_tuple(frag.from_kind, frag.from_intersection_id, frag.geometry.front().x,
                      frag.geometry.front().y);
  if (frag.from_kind == frag.to_kind && frag.from_intersection_id == frag.to_intersection_id &&
      distance(frag.geometry.front(), frag.geometry.back()) < 1e-7) {
    for (std::size_t i = 0; i < frag.geometry.size(); ++i) {
      const Point2D a = frag.geometry[i];
      const Point2D b = frag.geometry[frag.geometry.size() - 1 - i];
      if (std::tie(a.x, a.y) != std::tie(b.x, b.y)) {
        should_reverse = std::tie(b.x, b.y) < std::tie(a.x, a.y);
        break;
      }
    }
  }
  if (should_reverse) {
    std::reverse(frag.geometry.begin(), frag.geometry.end());
    std::swap(frag.from_kind, frag.to_kind);
    std::swap(frag.from_intersection_id, frag.to_intersection_id);
  }
}

double compute_quantile(std::vector<double> values, double fraction) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const auto idx = static_cast<std::size_t>(std::floor(fraction * static_cast<double>(values.size() - 1)));
  return values[idx];
}

constexpr std::size_t kCompareSamples = 33;

struct RouteKey {
  std::int64_t from_id = 0;
  std::int64_t to_id = 0;
  std::int64_t fx = 0;
  std::int64_t fy = 0;
  std::int32_t from_kind = 0;
  std::int32_t to_kind = 0;
  std::uint8_t spatial = 0;

  bool operator==(const RouteKey& o) const noexcept {
    return from_kind == o.from_kind && to_kind == o.to_kind &&
           from_id == o.from_id && to_id == o.to_id &&
           fx == o.fx && fy == o.fy && spatial == o.spatial;
  }
};

inline std::uint64_t mix64_route(std::uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

struct RouteKeyHash {
  std::size_t operator()(const RouteKey& k) const noexcept {
    std::uint64_t h = mix64_route(static_cast<std::uint64_t>(k.from_id) + 0x9e3779b97f4a7c15ULL);
    h = mix64_route(h ^ (static_cast<std::uint64_t>(k.to_id) + 0x517cc1b727220a95ULL));
    h = mix64_route(h ^ (static_cast<std::uint64_t>(k.fx) + 0x6c62272e07bb0142ULL));
    h = mix64_route(h ^ (static_cast<std::uint64_t>(k.fy) + 0x94d049bb133111ebULL));
    const std::uint64_t kinds =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.from_kind)) << 32) |
        static_cast<std::uint32_t>(k.to_kind);
    h = mix64_route(h ^ kinds ^ static_cast<std::uint64_t>(k.spatial));
    return static_cast<std::size_t>(h);
  }
};

inline std::int64_t route_cell(double v, double cell_w) {
  return static_cast<std::int64_t>(std::floor(v / cell_w));
}

RouteKey make_route_key(const CorridorFragment& f, double cell_w) {
  const bool exact_pair = f.from_intersection_id.has_value() && f.to_intersection_id.has_value();
  return RouteKey{
      .from_id = f.from_intersection_id.value_or(0),
      .to_id = f.to_intersection_id.value_or(0),
      .fx = exact_pair ? 0 : route_cell(f.geometry.front().x, cell_w),
      .fy = exact_pair ? 0 : route_cell(f.geometry.front().y, cell_w),
      .from_kind = static_cast<std::int32_t>(f.from_kind),
      .to_kind = static_cast<std::int32_t>(f.to_kind),
      .spatial = static_cast<std::uint8_t>(exact_pair ? 0 : 1),
  };
}

bool same_corridor_cached(const CorridorFragment& a, const Polyline2D& a_rep,
                          const CorridorFragment& b, std::optional<Polyline2D>& b_rep,
                          double tolerance_m) {
  if (a.from_kind != b.from_kind || a.to_kind != b.to_kind ||
      a.from_intersection_id != b.from_intersection_id ||
      a.to_intersection_id != b.to_intersection_id) {
    return false;
  }
  if (distance(a.geometry.front(), b.geometry.front()) > tolerance_m ||
      distance(a.geometry.back(), b.geometry.back()) > tolerance_m) {
    return false;
  }
  if (!b_rep.has_value()) {
    b_rep = resample_polyline_by_count(b.geometry, kCompareSamples);
  }
  for (std::size_t i = 0; i < kCompareSamples; ++i) {
    if (distance(a_rep[i], (*b_rep)[i]) > tolerance_m) {
      return false;
    }
  }
  return true;
}

/// Exact O(N) banded LDL^T solver for symmetric positive-definite pentadiagonal systems
/// `(I + lambda * D^T D) u = rhs` arising from constrained second-difference polyline smoothing
/// with fixed endpoints (zero external linear-algebra dependencies).
std::vector<double> solve_pentadiagonal_ldlt(const std::vector<double>& d0,
                                             const std::vector<double>& d1,
                                             const std::vector<double>& d2,
                                             const std::vector<double>& rhs) {
  const std::size_t n = d0.size();
  std::vector<double> diag(n, 0.0);
  std::vector<double> l1(n, 0.0);
  std::vector<double> l2(n, 0.0);

  for (std::size_t i = 0; i < n; ++i) {
    if (i >= 2) {
      l2[i] = d2[i - 2] / diag[i - 2];
    }
    if (i >= 1) {
      const double coupling = (i >= 2) ? (l2[i] * diag[i - 2] * l1[i - 1]) : 0.0;
      l1[i] = (d1[i - 1] - coupling) / diag[i - 1];
    }
    double di = d0[i];
    if (i >= 1) {
      di -= l1[i] * l1[i] * diag[i - 1];
    }
    if (i >= 2) {
      di -= l2[i] * l2[i] * diag[i - 2];
    }
    if (!std::isfinite(di) || di <= 1e-12) {
      throw std::runtime_error("constrained Laplacian pentadiagonal factorization failed");
    }
    diag[i] = di;
  }

  // Forward substitution: L z = rhs
  std::vector<double> z(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    double val = rhs[i];
    if (i >= 1) {
      val -= l1[i] * z[i - 1];
    }
    if (i >= 2) {
      val -= l2[i] * z[i - 2];
    }
    z[i] = val;
  }

  // Diagonal scaling + backward substitution: L^T u = D^{-1} z
  std::vector<double> u(n, 0.0);
  for (std::size_t idx = n; idx > 0; --idx) {
    const std::size_t i = idx - 1;
    double val = z[i] / diag[i];
    if (i + 1 < n) {
      val -= l1[i + 1] * u[i + 1];
    }
    if (i + 2 < n) {
      val -= l2[i + 2] * u[i + 2];
    }
    u[i] = val;
  }
  return u;
}

Polyline2D smooth_polyline_constrained(const Polyline2D& line, double lambda) {
  if (line.size() < 3 || lambda <= 0.0) {
    return line;
  }
  const std::size_t n = line.size() - 2;
  std::vector<double> d0(n, 1.0);
  std::vector<double> d1(n > 1 ? n - 1 : 0, 0.0);
  std::vector<double> d2(n > 2 ? n - 2 : 0, 0.0);
  std::vector<double> rhs_x(n, 0.0);
  std::vector<double> rhs_y(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    rhs_x[i] = line[i + 1].x;
    rhs_y[i] = line[i + 1].y;
  }

  constexpr double kCoeff[3] = {1.0, -2.0, 1.0};
  for (std::size_t mid = 1; mid <= n; ++mid) {
    for (int a = 0; a < 3; ++a) {
      const std::size_t row = mid - 1 + static_cast<std::size_t>(a);
      if (row == 0 || row == n + 1) {
        continue;
      }
      const std::size_t r = row - 1;
      for (int b = 0; b < 3; ++b) {
        const std::size_t col = mid - 1 + static_cast<std::size_t>(b);
        const double w = lambda * kCoeff[a] * kCoeff[b];
        if (col == 0 || col == n + 1) {
          rhs_x[r] -= w * line[col].x;
          rhs_y[r] -= w * line[col].y;
        } else {
          const std::size_t c = col - 1;
          if (c == r) {
            d0[r] += w;
          } else if (c == r + 1) {
            d1[r] += w;
          } else if (c == r + 2) {
            d2[r] += w;
          }
        }
      }
    }
  }

  const std::vector<double> solved_x = solve_pentadiagonal_ldlt(d0, d1, d2, rhs_x);
  const std::vector<double> solved_y = solve_pentadiagonal_ldlt(d0, d1, d2, rhs_y);
  Polyline2D result = line;
  for (std::size_t i = 0; i < n; ++i) {
    result[i + 1] = {solved_x[i], solved_y[i]};
  }
  return result;
}

}  // namespace

std::vector<RoadCenterline> FitStage::run(std::span<const CorridorFragment> fragments,
                                          const FitConfig& config, bool directed,
                                          StageMetrics* metrics) {
  if (config.route_group_distance_m <= 0.0 || config.resample_step_m <= 0.0 ||
      config.min_support_vehicles < 1 || config.huber_delta_m <= 0.0 ||
      config.smoothing_lambda < 0.0) {
    throw std::invalid_argument("FitStage received invalid fitting parameters");
  }

  const auto start_clock = std::chrono::steady_clock::now();
  std::vector<std::vector<CorridorFragment>> groups;
  std::vector<Polyline2D> group_reps;
  std::unordered_map<RouteKey, std::vector<std::size_t>, RouteKeyHash> route_index;
  const double cell_w = std::max(config.route_group_distance_m * 1.001, 1e-6);

  for (const auto& orig : fragments) {
    if (orig.geometry.size() < 2 || polyline_length(orig.geometry) <= 0.0) {
      continue;
    }
    CorridorFragment frag = orig;
    canonicalize_fragment(frag, directed);
    const RouteKey key = make_route_key(frag, cell_w);
    std::optional<Polyline2D> frag_rep;
    std::size_t matched = groups.size();

    if (key.spatial == 0) {
      if (const auto it = route_index.find(key); it != route_index.end()) {
        for (const std::size_t gidx : it->second) {
          if (same_corridor_cached(groups[gidx].front(), group_reps[gidx], frag, frag_rep,
                                   config.route_group_distance_m)) {
            matched = gidx;
            break;
          }
        }
      }
    } else {
      for (std::int64_t dx = -1; dx <= 1; ++dx) {
        for (std::int64_t dy = -1; dy <= 1; ++dy) {
          RouteKey probe = key;
          probe.fx += dx;
          probe.fy += dy;
          const auto it = route_index.find(probe);
          if (it == route_index.end()) {
            continue;
          }
          for (const std::size_t gidx : it->second) {
            if (gidx >= matched) {
              break;
            }
            if (same_corridor_cached(groups[gidx].front(), group_reps[gidx], frag, frag_rep,
                                     config.route_group_distance_m)) {
              matched = gidx;
              break;
            }
          }
        }
      }
    }

    if (matched == groups.size()) {
      const std::size_t gidx = groups.size();
      group_reps.push_back(frag_rep.has_value()
                               ? std::move(*frag_rep)
                               : resample_polyline_by_count(frag.geometry, kCompareSamples));
      groups.push_back({std::move(frag)});
      route_index[key].push_back(gidx);
    } else {
      groups[matched].push_back(std::move(frag));
    }
  }
  route_index.clear();
  std::vector<Polyline2D>().swap(group_reps);

  std::vector<RoadCenterline> centerlines;
  std::int64_t rejected_groups = 0;

  for (const auto& group : groups) {
    std::map<std::int64_t, std::int64_t> vehicle_counts;
    std::set<std::pair<std::int64_t, std::int64_t>> support_tracks;
    std::vector<double> lengths;
    lengths.reserve(group.size());
    for (const auto& f : group) {
      ++vehicle_counts[f.vehicle_id];
      support_tracks.emplace(f.vehicle_id, f.subtrack_id);
      lengths.push_back(polyline_length(f.geometry));
    }
    if (static_cast<std::int64_t>(vehicle_counts.size()) < config.min_support_vehicles) {
      ++rejected_groups;
      continue;
    }

    const std::size_t sample_count = static_cast<std::size_t>(
        std::max(2.0, std::ceil(compute_quantile(lengths, 0.5) / config.resample_step_m) + 1.0));
    std::vector<Polyline2D> resampled;
    resampled.reserve(group.size());
    for (const auto& f : group) {
      resampled.push_back(resample_polyline_by_count(f.geometry, sample_count));
    }

    // Equal-total-weight-per-unique-vehicle Huber IRLS at each arc-length station.
    // Anchored intersection endpoints are locked verbatim and interior updates are
    // shifted relative to the current estimate to prevent floating-point cancellation
    // at large projected coordinates (e.g., UTM easting/northing).
    const auto& group_first = group.front();
    Polyline2D center;
    center.reserve(sample_count);
    for (std::size_t s = 0; s < sample_count; ++s) {
      if (s == 0 && group_first.from_kind == EndpointKind::kIntersection) {
        center.push_back(group_first.geometry.front());
        continue;
      }
      if (s == sample_count - 1 && group_first.to_kind == EndpointKind::kIntersection) {
        center.push_back(group_first.geometry.back());
        continue;
      }
      std::vector<double> xs;
      std::vector<double> ys;
      xs.reserve(group.size());
      ys.reserve(group.size());
      for (const auto& line : resampled) {
        xs.push_back(line[s].x);
        ys.push_back(line[s].y);
      }
      Point2D est{compute_quantile(std::move(xs), 0.5), compute_quantile(std::move(ys), 0.5)};
      for (int iter = 0; iter < 12; ++iter) {
        const Point2D ref = est;
        double sum_dx = 0.0;
        double sum_dy = 0.0;
        double wsum = 0.0;
        for (std::size_t i = 0; i < group.size(); ++i) {
          const double d = distance(resampled[i][s], ref);
          const double huber_w = (d > config.huber_delta_m) ? (config.huber_delta_m / d) : 1.0;
          const double w = huber_w / static_cast<double>(vehicle_counts.at(group[i].vehicle_id));
          sum_dx += w * (resampled[i][s].x - ref.x);
          sum_dy += w * (resampled[i][s].y - ref.y);
          wsum += w;
        }
        const Point2D next{ref.x + sum_dx / wsum, ref.y + sum_dy / wsum};
        const double delta = distance(next, ref);
        est = next;
        if (delta < 1e-8) {
          break;
        }
      }
      center.push_back(est);
    }

    center = smooth_polyline_constrained(center, config.smoothing_lambda);

    bool corridor_supported = true;
    const auto min_support = static_cast<std::size_t>(config.min_support_vehicles);
    for (const Point2D p : center) {
      std::set<std::int64_t> cov_vehicles;
      for (const auto& f : group) {
        if (distance_to_polyline(p, f.geometry) <= config.route_group_distance_m) {
          cov_vehicles.insert(f.vehicle_id);
          if (cov_vehicles.size() >= min_support) {
            break;
          }
        }
      }
      if (cov_vehicles.size() < min_support) {
        corridor_supported = false;
        break;
      }
    }
    const double len = polyline_length(center);
    if (!corridor_supported || !is_simple_polyline(center) || len <= 0.0) {
      ++rejected_groups;
      continue;
    }

    std::vector<double> residuals;
    residuals.reserve(group.size());
    std::uint32_t flags = kFlagNone;
    for (std::size_t i = 0; i < group.size(); ++i) {
      double sum_err = 0.0;
      for (std::size_t s = 0; s < sample_count; ++s) {
        sum_err += distance(resampled[i][s], center[s]);
      }
      residuals.push_back(sum_err / static_cast<double>(sample_count));
      flags |= group[i].quality_flags;
    }

    const auto& proto = group.front();
    const double heading = normalize_angle_2pi(
        std::atan2(center.back().y - center.front().y, center.back().x - center.front().x));
    centerlines.push_back(RoadCenterline{
        .centerline_id = static_cast<std::int64_t>(centerlines.size()) + 1,
        .geometry = std::move(center),
        .length_m = len,
        .heading_rad = heading,
        .from_kind = proto.from_kind,
        .to_kind = proto.to_kind,
        .from_intersection_id = proto.from_intersection_id,
        .to_intersection_id = proto.to_intersection_id,
        .support_vehicles = static_cast<std::int64_t>(vehicle_counts.size()),
        .residual_p50_m = compute_quantile(residuals, 0.5),
        .residual_p95_m = compute_quantile(residuals, 0.95),
        .support_tracks = {support_tracks.begin(), support_tracks.end()},
        .quality_flags = flags,
    });
  }

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_clock)
          .count();
  if (metrics != nullptr) {
    metrics->route_groups = static_cast<std::int64_t>(groups.size());
    metrics->fitted_centerlines = static_cast<std::int64_t>(centerlines.size());
    metrics->rejected_route_groups = rejected_groups;
    metrics->fit_ms = elapsed_ms;
  }
  return centerlines;
}

}  // namespace roadnet::l1
