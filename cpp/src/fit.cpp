#include "roadnet/l1/stages.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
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

bool same_corridor(const CorridorFragment& a, const CorridorFragment& b, double tolerance_m) {
  if (a.from_kind != b.from_kind || a.to_kind != b.to_kind ||
      a.from_intersection_id != b.from_intersection_id ||
      a.to_intersection_id != b.to_intersection_id) {
    return false;
  }
  if (distance(a.geometry.front(), b.geometry.front()) > tolerance_m ||
      distance(a.geometry.back(), b.geometry.back()) > tolerance_m) {
    return false;
  }
  constexpr std::size_t kCompareSamples = 33;
  const Polyline2D sa = resample_polyline_by_count(a.geometry, kCompareSamples);
  const Polyline2D sb = resample_polyline_by_count(b.geometry, kCompareSamples);
  for (std::size_t i = 0; i < kCompareSamples; ++i) {
    if (distance(sa[i], sb[i]) > tolerance_m) {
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
  for (const auto& orig : fragments) {
    if (orig.geometry.size() < 2 || polyline_length(orig.geometry) <= 0.0) {
      continue;
    }
    CorridorFragment frag = orig;
    canonicalize_fragment(frag, directed);
    auto found = std::find_if(groups.begin(), groups.end(), [&](const auto& existing) {
      return same_corridor(existing.front(), frag, config.route_group_distance_m);
    });
    if (found == groups.end()) {
      groups.push_back({std::move(frag)});
    } else {
      found->push_back(std::move(frag));
    }
  }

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
    Polyline2D center;
    center.reserve(sample_count);
    for (std::size_t s = 0; s < sample_count; ++s) {
      std::vector<double> xs;
      std::vector<double> ys;
      xs.reserve(group.size());
      ys.reserve(group.size());
      for (const auto& line : resampled) {
        xs.push_back(line[s].x);
        ys.push_back(line[s].y);
      }
      Point2D est{compute_quantile(xs, 0.5), compute_quantile(ys, 0.5)};
      for (int iter = 0; iter < 12; ++iter) {
        double sx = 0.0;
        double sy = 0.0;
        double wsum = 0.0;
        for (std::size_t i = 0; i < group.size(); ++i) {
          const double d = distance(resampled[i][s], est);
          const double huber_w = (d > config.huber_delta_m) ? (config.huber_delta_m / d) : 1.0;
          const double w = huber_w / static_cast<double>(vehicle_counts.at(group[i].vehicle_id));
          sx += w * resampled[i][s].x;
          sy += w * resampled[i][s].y;
          wsum += w;
        }
        const Point2D next{sx / wsum, sy / wsum};
        const double delta = distance(next, est);
        est = next;
        if (delta < 1e-8) {
          break;
        }
      }
      center.push_back(est);
    }

    center = smooth_polyline_constrained(center, config.smoothing_lambda);

    bool corridor_supported = true;
    for (const Point2D p : center) {
      std::set<std::int64_t> cov_vehicles;
      for (const auto& f : group) {
        if (distance_to_polyline(p, f.geometry) <= config.route_group_distance_m) {
          cov_vehicles.insert(f.vehicle_id);
        }
      }
      if (static_cast<std::int64_t>(cov_vehicles.size()) < config.min_support_vehicles) {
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
