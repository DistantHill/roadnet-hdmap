#include "roadnet/l1/spatial_index.hpp"
#include "roadnet/l1/stages.hpp"

#if defined(ROADNET_HAS_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace roadnet::l1 {
namespace {

constexpr double kExactVertexTolM = 1e-6;
constexpr double kExactAxisSinTol = 1e-8;
constexpr double kArmAngleTolDeg = 25.0;
const double kArmSinTol = std::sin(kArmAngleTolDeg * kDegToRad);

struct CandidateSupport {
  std::int64_t vehicle_id = 0;
  std::int64_t subtrack_id = 0;
  std::int64_t point_id = 0;
  std::int64_t segment_id = 0;
};

struct DetectCandidate {
  std::int64_t id = 0;
  Point2D position{};
  int kind = 0;          // 1 = turn anchor, 2 = segment crossing
  int connectivity = 0;  // 1 = transition-confirmed, 0 = unconfirmed
  std::array<CandidateSupport, 2> supports{};
  std::size_t support_count = 0;
};

struct EvidenceKey {
  std::int64_t cx = 0;
  std::int64_t cy = 0;
  std::int64_t vehicle_id = 0;
  std::int64_t subtrack_id = 0;
  constexpr bool operator==(const EvidenceKey& other) const noexcept = default;
};

inline std::uint64_t mix_u64(std::uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

inline std::uint64_t hash_evidence_key(const EvidenceKey& k) noexcept {
  std::uint64_t h = mix_u64(static_cast<std::uint64_t>(k.cx));
  h = mix_u64(h ^ (static_cast<std::uint64_t>(k.cy) + 0x9e3779b97f4a7c15ULL));
  h = mix_u64(h ^ (static_cast<std::uint64_t>(k.vehicle_id) + 0x517cc1b727220a95ULL));
  h = mix_u64(h ^ (static_cast<std::uint64_t>(k.subtrack_id) + 0x6c62272e07bb0142ULL));
  return h;
}

/// Zero-tree-allocation open-addressing hash set deduplicating repeated `(cell, vehicle, subtrack)`
/// crossing supports per spatial neighborhood.
class FlatEvidenceSet {
 public:
  explicit FlatEvidenceSet(std::size_t initial_cap = 1024) {
    std::size_t cap = 64;
    while (cap < initial_cap) {
      cap <<= 1;
    }
    keys_.resize(cap);
    used_.assign(cap, 0);
    mask_ = cap - 1;
  }

  bool insert(const EvidenceKey& key) {
    if ((size_ + 1) * 10 >= keys_.size() * 6) {
      rehash(keys_.size() * 2);
    }
    std::size_t idx = static_cast<std::size_t>(hash_evidence_key(key)) & mask_;
    while (used_[idx]) {
      if (keys_[idx] == key) {
        return false;
      }
      idx = (idx + 1) & mask_;
    }
    used_[idx] = 1;
    keys_[idx] = key;
    ++size_;
    return true;
  }

 private:
  void rehash(std::size_t new_cap) {
    auto old_keys = std::move(keys_);
    auto old_used = std::move(used_);
    keys_.assign(new_cap, EvidenceKey{});
    used_.assign(new_cap, 0);
    mask_ = new_cap - 1;
    for (std::size_t i = 0; i < old_keys.size(); ++i) {
      if (!old_used[i]) {
        continue;
      }
      std::size_t idx = static_cast<std::size_t>(hash_evidence_key(old_keys[i])) & mask_;
      while (used_[idx]) {
        idx = (idx + 1) & mask_;
      }
      used_[idx] = 1;
      keys_[idx] = old_keys[i];
    }
  }

  std::vector<EvidenceKey> keys_{};
  std::vector<std::uint8_t> used_{};
  std::size_t mask_ = 0;
  std::size_t size_ = 0;
};

bool exact_segment_intersection(const TrackSegment& a, const TrackSegment& b,
                                Point2D& out_pt) noexcept {
  const double dax = a.to.x - a.from.x;
  const double day = a.to.y - a.from.y;
  const double dbx = b.to.x - b.from.x;
  const double dby = b.to.y - b.from.y;
  const double det = dax * (-dby) - (-dbx) * day;
  if (std::abs(det) < 1e-12) {
    return false;
  }
  const double rx = b.from.x - a.from.x;
  const double ry = b.from.y - a.from.y;
  const double ta = (rx * (-dby) - (-dbx) * ry) / det;
  const double tb = (dax * ry - rx * day) / det;
  if (!(ta >= 0.0 && ta <= 1.0 && tb >= 0.0 && tb <= 1.0)) {
    return false;
  }
  out_pt = {a.from.x + ta * dax, a.from.y + ta * day};
  return true;
}

bool same_axis(Point2D a, Point2D b, Point2D c, Point2D d, double sin_tol = kExactAxisSinTol) {
  const double ux = b.x - a.x;
  const double uy = b.y - a.y;
  const double vx = d.x - c.x;
  const double vy = d.y - c.y;
  const double un = std::hypot(ux, uy);
  const double vn = std::hypot(vx, vy);
  return un > 0.0 && vn > 0.0 && std::abs(ux * vy - uy * vx) <= sin_tol * un * vn;
}

bool proves_transition(const TurnAnchor& turn, const TrackSegment& a, const TrackSegment& b,
                       Point2D crossing) {
  if (distance(turn.vertex, crossing) > kExactVertexTolM) {
    return false;
  }
  return (same_axis(turn.before, turn.vertex, a.from, a.to) &&
          same_axis(turn.vertex, turn.after, b.from, b.to)) ||
         (same_axis(turn.before, turn.vertex, b.from, b.to) &&
          same_axis(turn.vertex, turn.after, a.from, a.to));
}

bool related_turns(const TurnAnchor& a, const TurnAnchor& b, double dist_tol, double sin_tol) {
  if (dist_tol >= 0.0 && distance(a.vertex, b.vertex) > dist_tol) {
    return false;
  }
  return same_axis(a.before, a.vertex, b.before, b.vertex, sin_tol) ||
         same_axis(a.before, a.vertex, b.vertex, b.after, sin_tol) ||
         same_axis(a.vertex, a.after, b.before, b.vertex, sin_tol) ||
         same_axis(a.vertex, a.after, b.vertex, b.after, sin_tol);
}

Point2D weiszfeld_geometric_median(const std::vector<std::size_t>& members,
                                   const std::vector<DetectCandidate>& candidates) {
  if (members.empty()) {
    return {};
  }
  if (members.size() == 1) {
    return candidates[members[0]].position;
  }
  double mx = 0.0;
  double my = 0.0;
  for (const std::size_t idx : members) {
    mx += candidates[idx].position.x;
    my += candidates[idx].position.y;
  }
  Point2D cur{mx / static_cast<double>(members.size()), my / static_cast<double>(members.size())};
  for (int iter = 0; iter < 200; ++iter) {
    double wx = 0.0;
    double wy = 0.0;
    double wsum = 0.0;
    std::size_t exact = 0;
    for (const std::size_t idx : members) {
      const Point2D p = candidates[idx].position;
      const double d = distance(p, cur);
      if (d <= 1e-12) {
        ++exact;
        continue;
      }
      const double w = 1.0 / d;
      wx += w * p.x;
      wy += w * p.y;
      wsum += w;
    }
    if (wsum == 0.0) {
      break;
    }
    Point2D next{wx / wsum, wy / wsum};
    if (exact > 0) {
      const double r_norm = std::hypot(wx - wsum * cur.x, wy - wsum * cur.y);
      if (r_norm <= static_cast<double>(exact)) {
        break;
      }
      const double gamma = static_cast<double>(exact) / r_norm;
      next = {(1.0 - gamma) * next.x + gamma * cur.x, (1.0 - gamma) * next.y + gamma * cur.y};
    }
    if (distance(next, cur) < 1e-5) {
      cur = next;
      break;
    }
    cur = next;
  }
  return cur;
}

double compute_p95_radius(const std::vector<std::size_t>& members,
                          const std::vector<DetectCandidate>& candidates, Point2D center) {
  if (members.empty()) {
    return 0.0;
  }
  std::vector<double> dists;
  dists.reserve(members.size());
  for (const std::size_t idx : members) {
    dists.push_back(distance(candidates[idx].position, center));
  }
  const std::size_t rank = std::min(
      dists.size() - 1,
      static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(dists.size()))) - 1);
  std::nth_element(dists.begin(), dists.begin() + static_cast<std::ptrdiff_t>(rank), dists.end());
  return dists[rank];
}

struct ArmSegment {
  Point2D from{};
  Point2D to{};
  double heading_rad = 0.0;
};

/// Rule 2: Equal-arm Huber IRLS recentering.
/// Minimizes \sum_{a \in Arms} \rho_\delta(\|(I - d_a d_a^T)(c - p_a)\|_2) + (\lambda/2)\|c - c_0\|_2^2
/// where in 2D `\|(I - d_a d_a^T)(c - p_a)\|_2 == |n_a^T (c - p_a)|` with unit normal `n_a = (-d_ay, d_ax)`.
/// Assigning unit weight per consolidated directional arm eliminates center drift toward heavy
/// arterial corridors under 10:1 or 100:1 main/branch traffic volume imbalance.
bool fit_equal_arm_huber_recenter(
    Point2D c0, const std::vector<ArmSegment>& arm_segments,
    const std::unordered_map<GridCell2D, std::vector<std::size_t>, GridCellHash>& arm_grid,
    double cell_size_m, Point2D& out_center) {
  constexpr double kRMin = 12.0;
  constexpr double kRMax = 68.0;
  constexpr double kMinCosAlign = 0.75;
  constexpr double kMinArmSepRad = 25.0 * kDegToRad;
  constexpr double kHuberDelta = 8.0;
  constexpr double kRidge = 1e-2;
  constexpr double kOutlierResidualM = 22.0;
  constexpr double kMaxShiftM = 42.0;

  struct LocalObs {
    Point2D mid{};
    double ux = 0.0;
    double uy = 0.0;
    double cos_align = 0.0;
    double phi = 0.0;
  };

  const GridCell2D center_cell = point_to_cell(c0, cell_size_m);
  std::vector<LocalObs> obs;
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      const auto it = arm_grid.find({center_cell.x + dx, center_cell.y + dy});
      if (it == arm_grid.end()) {
        continue;
      }
      for (const std::size_t si : it->second) {
        const auto& s = arm_segments[si];
        const Point2D mid{(s.from.x + s.to.x) * 0.5, (s.from.y + s.to.y) * 0.5};
        const double vx = mid.x - c0.x;
        const double vy = mid.y - c0.y;
        const double r = std::hypot(vx, vy);
        if (r < kRMin || r > kRMax) {
          continue;
        }
        const double ux = std::cos(s.heading_rad);
        const double uy = std::sin(s.heading_rad);
        const double cos_align = ux * (vx / r) + uy * (vy / r);
        if (std::abs(cos_align) < kMinCosAlign) {
          continue;
        }
        obs.push_back({mid, ux, uy, cos_align, std::atan2(vy, vx)});
      }
    }
  }
  if (obs.size() < 2) {
    return false;
  }

  constexpr int kSectors = 24;
  std::array<std::vector<std::size_t>, kSectors> sectors;
  for (std::size_t i = 0; i < obs.size(); ++i) {
    const double ang = normalize_angle_2pi(obs[i].phi);
    const int sec = std::min(kSectors - 1, static_cast<int>(ang / (kTwoPi / kSectors)));
    sectors[static_cast<std::size_t>(sec)].push_back(i);
  }

  std::vector<std::vector<std::size_t>> raw_arms;
  std::array<std::uint8_t, kSectors> visited{};
  for (int s = 0; s < kSectors; ++s) {
    if (sectors[static_cast<std::size_t>(s)].empty() || visited[static_cast<std::size_t>(s)]) {
      continue;
    }
    int cur = s;
    while (!sectors[static_cast<std::size_t>((cur + kSectors - 1) % kSectors)].empty() &&
           !visited[static_cast<std::size_t>((cur + kSectors - 1) % kSectors)] &&
           (cur + kSectors - 1) % kSectors != s) {
      cur = (cur + kSectors - 1) % kSectors;
    }
    std::vector<std::size_t> comp;
    int walk = cur;
    while (!sectors[static_cast<std::size_t>(walk)].empty() &&
           !visited[static_cast<std::size_t>(walk)]) {
      visited[static_cast<std::size_t>(walk)] = 1;
      for (const std::size_t oi : sectors[static_cast<std::size_t>(walk)]) {
        comp.push_back(oi);
      }
      walk = (walk + 1) % kSectors;
    }
    raw_arms.push_back(std::move(comp));
  }

  struct ArmLine {
    Point2D anchor{};
    double dx = 1.0;
    double dy = 0.0;
    double nx = 0.0;
    double ny = 1.0;
    double angle = 0.0;
    std::size_t obs_count = 0;
  };

  auto build_arm = [&](const std::vector<std::size_t>& members) -> ArmLine {
    double sin_sum = 0.0;
    double cos_sum = 0.0;
    std::size_t n_in = 0;
    std::size_t n_out = 0;
    for (const std::size_t oi : members) {
      sin_sum += std::sin(obs[oi].phi);
      cos_sum += std::cos(obs[oi].phi);
      if (obs[oi].cos_align > 0.0) {
        ++n_out;
      } else {
        ++n_in;
      }
    }
    const double mean_phi = std::atan2(sin_sum, cos_sum);
    const double rad_x = std::cos(mean_phi);
    const double rad_y = std::sin(mean_phi);
    const double w_in = (n_in > 0 && n_out > 0) ? (0.5 / static_cast<double>(n_in))
                                                : (n_in > 0 ? 1.0 / static_cast<double>(n_in) : 0.0);
    const double w_out =
        (n_in > 0 && n_out > 0) ? (0.5 / static_cast<double>(n_out))
                                : (n_out > 0 ? 1.0 / static_cast<double>(n_out) : 0.0);
    double px = 0.0;
    double py = 0.0;
    double dx_sum = 0.0;
    double dy_sum = 0.0;
    double w_tot = 0.0;
    for (const std::size_t oi : members) {
      const double w = (obs[oi].cos_align > 0.0) ? w_out : w_in;
      px += w * obs[oi].mid.x;
      py += w * obs[oi].mid.y;
      double ux = obs[oi].ux;
      double uy = obs[oi].uy;
      if (ux * rad_x + uy * rad_y < 0.0) {
        ux = -ux;
        uy = -uy;
      }
      dx_sum += w * ux;
      dy_sum += w * uy;
      w_tot += w;
    }
    ArmLine arm;
    arm.anchor = {px / w_tot, py / w_tot};
    const double dn = std::hypot(dx_sum, dy_sum);
    arm.dx = (dn > 1e-12) ? (dx_sum / dn) : rad_x;
    arm.dy = (dn > 1e-12) ? (dy_sum / dn) : rad_y;
    arm.nx = -arm.dy;
    arm.ny = arm.dx;
    arm.angle = mean_phi;
    arm.obs_count = members.size();
    return arm;
  };

  std::vector<ArmLine> arms;
  arms.reserve(raw_arms.size());
  for (const auto& m : raw_arms) {
    arms.push_back(build_arm(m));
  }

  while (arms.size() >= 2) {
    std::size_t best_i = 0;
    std::size_t best_j = 1;
    double min_d = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < arms.size(); ++i) {
      for (std::size_t j = i + 1; j < arms.size(); ++j) {
        const double d = std::abs(std::remainder(arms[i].angle - arms[j].angle, kTwoPi));
        if (d < min_d) {
          min_d = d;
          best_i = i;
          best_j = j;
        }
      }
    }
    if (min_d >= kMinArmSepRad) {
      break;
    }
    if (raw_arms[best_j].size() > raw_arms[best_i].size()) {
      std::swap(best_i, best_j);
    }
    raw_arms[best_i].insert(raw_arms[best_i].end(), raw_arms[best_j].begin(),
                            raw_arms[best_j].end());
    arms[best_i] = build_arm(raw_arms[best_i]);
    raw_arms.erase(raw_arms.begin() + static_cast<std::ptrdiff_t>(best_j));
    arms.erase(arms.begin() + static_cast<std::ptrdiff_t>(best_j));
  }
  if (arms.size() < 2) {
    return false;
  }

  auto solve_irls = [&](const std::vector<std::size_t>& active, Point2D init, Point2D& sol) {
    if (active.size() < 2) {
      return false;
    }
    double max_cross = 0.0;
    for (std::size_t i = 0; i < active.size(); ++i) {
      for (std::size_t j = i + 1; j < active.size(); ++j) {
        const double cr = std::abs(arms[active[i]].dx * arms[active[j]].dy -
                                   arms[active[i]].dy * arms[active[j]].dx);
        max_cross = std::max(max_cross, cr);
      }
    }
    if (max_cross < std::sin(20.0 * kDegToRad)) {
      return false;
    }
    Point2D cur = init;
    for (int iter = 0; iter < 5; ++iter) {
      double a00 = kRidge;
      double a01 = 0.0;
      double a11 = kRidge;
      double b0 = kRidge * c0.x;
      double b1 = kRidge * c0.y;
      for (const std::size_t ai : active) {
        const auto& arm = arms[ai];
        const double resid = arm.nx * (cur.x - arm.anchor.x) + arm.ny * (cur.y - arm.anchor.y);
        const double abs_r = std::abs(resid);
        const double w = (abs_r <= kHuberDelta) ? 1.0 : (kHuberDelta / abs_r);
        const double proj = arm.nx * arm.anchor.x + arm.ny * arm.anchor.y;
        a00 += w * arm.nx * arm.nx;
        a01 += w * arm.nx * arm.ny;
        a11 += w * arm.ny * arm.ny;
        b0 += w * arm.nx * proj;
        b1 += w * arm.ny * proj;
      }
      const double det = a00 * a11 - a01 * a01;
      if (!std::isfinite(det) || det <= 1e-6) {
        return false;
      }
      cur = {(a11 * b0 - a01 * b1) / det, (-a01 * b0 + a00 * b1) / det};
      if (!cur.is_finite()) {
        return false;
      }
    }
    sol = cur;
    return true;
  };

  std::vector<std::size_t> active(arms.size());
  std::iota(active.begin(), active.end(), 0);
  if (arms.size() >= 3) {
    std::size_t dom_a = 0;
    std::size_t dom_b = 1;
    double best_score = -1.0;
    for (std::size_t i = 0; i < arms.size(); ++i) {
      for (std::size_t j = i + 1; j < arms.size(); ++j) {
        const double cr = std::abs(arms[i].dx * arms[j].dy - arms[i].dy * arms[j].dx);
        if (cr < std::sin(25.0 * kDegToRad)) {
          continue;
        }
        const double score = static_cast<double>(arms[i].obs_count + arms[j].obs_count) * cr;
        if (score > best_score) {
          best_score = score;
          dom_a = i;
          dom_b = j;
        }
      }
    }
    Point2D dom_center{};
    if (best_score > 0.0 && solve_irls({dom_a, dom_b}, c0, dom_center)) {
      std::vector<std::size_t> kept;
      for (std::size_t i = 0; i < arms.size(); ++i) {
        if (i == dom_a || i == dom_b ||
            std::abs(arms[i].nx * (dom_center.x - arms[i].anchor.x) +
                     arms[i].ny * (dom_center.y - arms[i].anchor.y)) <= kOutlierResidualM) {
          kept.push_back(i);
        }
      }
      if (kept.size() >= 2) {
        active = std::move(kept);
      }
    }
  }

  Point2D c_star{};
  if (!solve_irls(active, c0, c_star) || distance(c_star, c0) > kMaxShiftM) {
    return false;
  }
  out_center = c_star;
  return true;
}

}  // namespace

DetectOutput DetectStage::run(std::span<const RefinedPoint> points,
                              std::span<const TrackSegment> segments, const DetectConfig& config,
                              StageMetrics* metrics, std::optional<BoundingBox2D> active_bounds,
                              double halo_m) {
  if (config.cluster_eps_m <= 0.0 || config.minimum_direction_baseline_m <= 0.0 ||
      config.cluster_min_samples < 1 || config.min_support_vehicles < 1 ||
      config.turn_window_each_side < 1) {
    throw std::invalid_argument("DetectStage received invalid clustering or window configuration");
  }

  const auto start_clock = std::chrono::steady_clock::now();
  const double turn_thresh_rad = config.turn_threshold_deg * kDegToRad;
  const double min_turn_cross_rad = config.minimum_crossing_angle_deg * kDegToRad;
  const double pair_min_cross_rad =
      ((config.crossing_pair_min_angle_deg > 0.0) ? config.crossing_pair_min_angle_deg
                                                  : config.minimum_crossing_angle_deg) *
      kDegToRad;

  auto accepts_point = [&](Point2D p) {
    return !active_bounds.has_value() || active_bounds->contains(p, halo_m);
  };
  auto accepts_box = [&](const BoundingBox2D& b) {
    return !active_bounds.has_value() || active_bounds->padded(halo_m).overlaps(b);
  };

  DetectOutput out;
  std::vector<DetectCandidate> candidates;
  SpatialGrid2D turn_grid(config.cluster_eps_m);
  std::vector<int64_t> sharp_turn_points;

  // 1. Sliding-window turn-anchor extraction & 3-point local deflection gate (30s chord filter).
  const auto win = static_cast<std::size_t>(config.turn_window_each_side);
  std::deque<RefinedPoint> track_win;
  std::deque<RefinedPoint> tri_win;
  for (std::size_t idx = 0; idx < points.size(); ++idx) {
    const auto& pt = points[idx];
    if (idx > 0 && (pt.vehicle_id != points[idx - 1].vehicle_id ||
                    pt.subtrack_id != points[idx - 1].subtrack_id)) {
      track_win.clear();
      tri_win.clear();
    }
    if (config.max_crossing_turn_deg > 0.0) {
      tri_win.push_back(pt);
      if (tri_win.size() == 3) {
        const double l1 = distance(tri_win[0].position, tri_win[1].position);
        const double l2 = distance(tri_win[1].position, tri_win[2].position);
        if (l1 > 1.0 && l2 > 1.0) {
          const double h1 = std::atan2(tri_win[1].position.y - tri_win[0].position.y,
                                       tri_win[1].position.x - tri_win[0].position.x);
          const double h2 = std::atan2(tri_win[2].position.y - tri_win[1].position.y,
                                       tri_win[2].position.x - tri_win[1].position.x);
          if (std::abs(std::remainder(h2 - h1, kTwoPi)) * kRadToDeg >
              config.max_crossing_turn_deg) {
            const bool in_scope =
                !active_bounds.has_value() ||
                accepts_box(BoundingBox2D::from_segment(tri_win[0].position, tri_win[1].position)) ||
                accepts_box(BoundingBox2D::from_segment(tri_win[1].position, tri_win[2].position));
            if (in_scope) {
              sharp_turn_points.push_back(tri_win[1].point_id);
            }
          }
        }
        tri_win.pop_front();
      }
    }
    track_win.push_back(pt);
    if (track_win.size() < win * 2 + 1) {
      continue;
    }
    const auto& center = track_win[win];
    const Point2D a = track_win.front().position;
    const Point2D b = center.position;
    const Point2D c = track_win.back().position;
    if (distance(a, b) >= config.minimum_direction_baseline_m &&
        distance(b, c) >= config.minimum_direction_baseline_m && accepts_point(b)) {
      const double in_h = std::atan2(b.y - a.y, b.x - a.x);
      const double out_h = std::atan2(c.y - b.y, c.x - b.x);
      if (std::abs(std::remainder(out_h - in_h, kTwoPi)) >= turn_thresh_rad) {
        const auto cand_id = static_cast<std::int64_t>(candidates.size()) + 1;
        DetectCandidate cand{.id = cand_id, .position = b, .kind = 1, .support_count = 1};
        cand.supports[0] = {center.vehicle_id, center.subtrack_id, center.point_id, 0};
        candidates.push_back(cand);
        out.turn_anchors.push_back(TurnAnchor{
            .candidate_id = cand_id,
            .vehicle_id = center.vehicle_id,
            .subtrack_id = center.subtrack_id,
            .before_point_id = track_win[win - 1].point_id,
            .vertex_point_id = center.point_id,
            .after_point_id = track_win[win + 1].point_id,
            .before = track_win[win - 1].position,
            .vertex = b,
            .after = track_win[win + 1].position,
        });
        turn_grid.insert(b, candidates.size() - 1);
      }
    }
    track_win.pop_front();
  }
  const auto turn_count = static_cast<std::int64_t>(out.turn_anchors.size());

  // 2. Bind adjacent segments to TurnAnchors, collect unfiltered arm geometry, purify chords,
  //    and apply the O(1) 10m x 12-dir directional saturation valve.
  std::unordered_map<std::int64_t, std::size_t> turn_by_point;
  turn_by_point.reserve(out.turn_anchors.size());
  for (std::size_t i = 0; i < out.turn_anchors.size(); ++i) {
    turn_by_point.emplace(out.turn_anchors[i].vertex_point_id, i);
  }

  std::sort(sharp_turn_points.begin(), sharp_turn_points.end());
  sharp_turn_points.erase(std::unique(sharp_turn_points.begin(), sharp_turn_points.end()),
                          sharp_turn_points.end());

  std::vector<TrackSegment> cross_segments;
  std::vector<ArmSegment> arm_segments;
  std::int64_t skipped_turning_chords = 0;
  std::int64_t skipped_long_segments = 0;
  std::int64_t skipped_saturated = 0;

  for (const auto& s : segments) {
    if (s.length_m <= 0.0) {
      continue;
    }
    if (const auto it = turn_by_point.find(s.to_point_id); it != turn_by_point.end()) {
      auto& ta = out.turn_anchors[it->second];
      if (s.from_point_id == ta.before_point_id && s.vehicle_id == ta.vehicle_id &&
          s.subtrack_id == ta.subtrack_id) {
        ta.incoming_segment_id = s.segment_id;
      }
    }
    if (const auto it = turn_by_point.find(s.from_point_id); it != turn_by_point.end()) {
      auto& ta = out.turn_anchors[it->second];
      if (s.to_point_id == ta.after_point_id && s.vehicle_id == ta.vehicle_id &&
          s.subtrack_id == ta.subtrack_id) {
        ta.outgoing_segment_id = s.segment_id;
      }
    }
    if (!accepts_box(s.bbox)) {
      continue;
    }
    if (config.enable_arm_line_recenter) {
      arm_segments.push_back({s.from, s.to, s.heading_rad});
    }
    if (config.max_crossing_segment_length_m > 0.0 &&
        s.length_m > config.max_crossing_segment_length_m) {
      ++skipped_long_segments;
      continue;
    }
    if ((config.exclude_turn_adjacent_chords &&
         (turn_by_point.count(s.from_point_id) || turn_by_point.count(s.to_point_id))) ||
        (config.max_crossing_turn_deg > 0.0 &&
         (std::binary_search(sharp_turn_points.begin(), sharp_turn_points.end(), s.from_point_id) ||
          std::binary_search(sharp_turn_points.begin(), sharp_turn_points.end(), s.to_point_id)))) {
      ++skipped_turning_chords;
      continue;
    }
    cross_segments.push_back(s);
  }
  std::vector<std::int64_t>().swap(sharp_turn_points);

  std::sort(cross_segments.begin(), cross_segments.end(),
            [](const TrackSegment& a, const TrackSegment& b) {
              return std::tie(a.bbox.min_x, a.segment_id) < std::tie(b.bbox.min_x, b.segment_id);
            });

  if (config.saturation_max_vehicles > 0) {
    std::size_t write_idx = 0;
    {
      DirectionalSaturationGrid sat_grid(config.saturation_cell_m, config.saturation_dir_bins,
                                         config.saturation_max_vehicles);
      for (std::size_t i = 0; i < cross_segments.size(); ++i) {
        if (sat_grid.try_admit_segment(cross_segments[i].from, cross_segments[i].to,
                                       cross_segments[i].heading_rad,
                                       cross_segments[i].vehicle_id)) {
          cross_segments[write_idx++] = cross_segments[i];
        } else {
          ++skipped_saturated;
        }
      }
    }  // Release sat_grid before shrinking cross_segments.
    cross_segments.resize(write_idx);
    cross_segments.shrink_to_fit();
  }
  const auto admitted_segments = static_cast<std::int64_t>(cross_segments.size());

  // Decoupled validation: TurnAnchors use `minimum_crossing_angle_deg` (15 deg), unaffected by 60 deg pair gate.
  for (std::size_t i = 0; i < out.turn_anchors.size(); ++i) {
    const auto& ta = out.turn_anchors[i];
    const double in_h = std::atan2(ta.vertex.y - ta.before.y, ta.vertex.x - ta.before.x);
    const double out_h = std::atan2(ta.after.y - ta.vertex.y, ta.after.x - ta.vertex.x);
    candidates[i].connectivity =
        (ta.incoming_segment_id != 0 && ta.outgoing_segment_id != 0 &&
         crossing_angle_rad(in_h, out_h) >= min_turn_cross_rad)
            ? 1
            : 0;
  }

  // 3. 36-bucket FlatAabbTree segment crossing scan with deterministic thread-local compaction.
  std::vector<FlatAabbTree::Item> tree_items;
  tree_items.reserve(cross_segments.size());
  for (const auto& s : cross_segments) {
    tree_items.push_back({s.bbox, s.heading_rad});
  }
  FlatAabbTree aabb_tree(tree_items);
  tree_items.clear();

  struct RawCrossing {
    std::size_t i = 0;
    std::size_t j = 0;
    std::int64_t cx = 0;
    std::int64_t cy = 0;
    Point2D pt{};
  };
  struct ThreadAccum {
    std::vector<RawCrossing> hits{};
    std::int64_t node_visits = 0;
    std::int64_t bbox_pairs = 0;
    std::int64_t angle_pairs = 0;
    std::int64_t raw_in_scope = 0;
    std::exception_ptr error{};
  };

  constexpr std::size_t kChunkSize = 64;
  const std::size_t n_seg = cross_segments.size();
  const std::size_t req_threads = static_cast<std::size_t>(std::max<std::int64_t>(1, config.threads));
  const std::size_t num_threads =
      (n_seg >= 256 && req_threads > 1)
          ? std::min(req_threads, std::max<std::size_t>(1, n_seg / kChunkSize))
          : 1;
  const std::size_t num_chunks = (n_seg + kChunkSize - 1) / kChunkSize;
  std::vector<ThreadAccum> thread_states(num_threads);
  std::atomic<std::size_t> next_chunk{0};

  auto scan_worker = [&](std::size_t tid) {
    try {
      auto& st = thread_states[tid];
      std::vector<int> stack;
      stack.reserve(128);
      FlatEvidenceSet local_seen(2048);
      for (;;) {
        const std::size_t chunk = next_chunk.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= num_chunks) {
          break;
        }
        const std::size_t begin = chunk * kChunkSize;
        const std::size_t end = std::min(n_seg, begin + kChunkSize);
        for (std::size_t i = begin; i < end; ++i) {
          const auto& a = cross_segments[i];
          const std::uint64_t mask =
              FlatAabbTree::compatible_direction_mask(a.heading_rad, pair_min_cross_rad);
          aabb_tree.query_upper_directional(
              i, a.bbox, mask, stack, st.node_visits, [&](std::size_t j) {
                const auto& b = cross_segments[j];
                ++st.bbox_pairs;
                if (a.vehicle_id == b.vehicle_id && a.subtrack_id == b.subtrack_id &&
                    (a.from_point_id == b.from_point_id || a.from_point_id == b.to_point_id ||
                     a.to_point_id == b.from_point_id || a.to_point_id == b.to_point_id)) {
                  return;
                }
                if (crossing_angle_rad(a.heading_rad, b.heading_rad) < pair_min_cross_rad) {
                  return;
                }
                ++st.angle_pairs;
                Point2D cross_pt{};
                if (!exact_segment_intersection(a, b, cross_pt) || !accepts_point(cross_pt)) {
                  return;
                }
                ++st.raw_in_scope;
                const GridCell2D ev_cell = point_to_cell(cross_pt, config.cluster_eps_m);
                const bool new_a =
                    local_seen.insert({ev_cell.x, ev_cell.y, a.vehicle_id, a.subtrack_id});
                const bool new_b =
                    local_seen.insert({ev_cell.x, ev_cell.y, b.vehicle_id, b.subtrack_id});
                if (new_a || new_b) {
                  st.hits.push_back({i, j, ev_cell.x, ev_cell.y, cross_pt});
                }
              });
        }
      }
    } catch (...) {
      thread_states[tid].error = std::current_exception();
    }
  };

  if (num_threads == 1) {
    scan_worker(0);
  } else {
#if defined(ROADNET_HAS_OPENMP)
#pragma omp parallel num_threads(static_cast<int>(num_threads))
    { scan_worker(static_cast<std::size_t>(omp_get_thread_num())); }
#else
    std::vector<std::thread> pool;
    pool.reserve(num_threads);
    for (std::size_t t = 0; t < num_threads; ++t) {
      pool.emplace_back(scan_worker, t);
    }
    for (auto& th : pool) {
      th.join();
    }
#endif
  }

  std::int64_t aabb_visits = 0;
  std::int64_t bbox_pairs = 0;
  std::int64_t angle_pairs = 0;
  std::int64_t raw_crossings = 0;
  std::size_t merged_cap = 0;
  for (const auto& st : thread_states) {
    if (st.error) {
      std::rethrow_exception(st.error);
    }
    aabb_visits += st.node_visits;
    bbox_pairs += st.bbox_pairs;
    angle_pairs += st.angle_pairs;
    raw_crossings += st.raw_in_scope;
    merged_cap += st.hits.size();
  }

  std::vector<RawCrossing> merged_hits;
  merged_hits.reserve(merged_cap);
  for (auto& st : thread_states) {
    merged_hits.insert(merged_hits.end(), st.hits.begin(), st.hits.end());
  }
  std::sort(merged_hits.begin(), merged_hits.end(), [](const RawCrossing& x, const RawCrossing& y) {
    return (x.i == y.i) ? (x.j < y.j) : (x.i < y.i);
  });

  FlatEvidenceSet global_seen(std::max<std::size_t>(512, merged_hits.size() * 2));
  std::int64_t retained_crossings = 0;
  for (const auto& rc : merged_hits) {
    const auto& a = cross_segments[rc.i];
    const auto& b = cross_segments[rc.j];
    const bool new_a = global_seen.insert({rc.cx, rc.cy, a.vehicle_id, a.subtrack_id});
    const bool new_b = global_seen.insert({rc.cx, rc.cy, b.vehicle_id, b.subtrack_id});
    if (!new_a && !new_b) {
      continue;
    }
    DetectCandidate cand{
        .id = static_cast<std::int64_t>(candidates.size()) + 1,
        .position = rc.pt,
        .kind = 2,
        .support_count = 2,
    };
    cand.supports[0] = {a.vehicle_id, a.subtrack_id, 0, a.segment_id};
    cand.supports[1] = {b.vehicle_id, b.subtrack_id, 0, b.segment_id};
    turn_grid.query_radius(
        rc.pt, config.cluster_eps_m, [&](std::size_t idx) { return candidates[idx].position; },
        [&](std::size_t turn_idx) {
          const auto& ta = out.turn_anchors[turn_idx];
          if (ta.incoming_segment_id != 0 && ta.outgoing_segment_id != 0 &&
              proves_transition(ta, a, b, rc.pt)) {
            cand.connectivity = 1;
          }
        });
    candidates.push_back(cand);
    ++retained_crossings;
  }
  turn_grid.clear();
  cross_segments.clear();

  // 4. Superpoint weighted DBSCAN + recursive split + consolidation + Rule 1 + connectivity + Rule 2.
  auto run_subset_dbscan = [&](const std::vector<std::size_t>& subset, double eps_m,
                               std::int64_t min_pts, double sp_grid_m) {
    std::vector<Point2D> pts;
    pts.reserve(subset.size());
    for (const std::size_t idx : subset) {
      pts.push_back(candidates[idx].position);
    }
    return run_weighted_dbscan(pts, eps_m, min_pts, sp_grid_m);
  };

  std::vector<std::size_t> all_indices(candidates.size());
  std::iota(all_indices.begin(), all_indices.end(), 0);
  auto db_res = run_subset_dbscan(all_indices, config.cluster_eps_m, config.cluster_min_samples,
                                  config.superpoint_grid_m);
  std::vector<std::size_t> labels = std::move(db_res.labels);
  const std::int64_t superpoint_count = db_res.superpoint_count;
  std::int64_t recursive_splits = 0;

  if (config.max_candidate_radius_m > 0.0) {
    std::map<std::size_t, std::vector<std::size_t>> init_groups;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      if (labels[i] != kDbscanNoise) {
        init_groups[labels[i]].push_back(i);
      }
    }
    struct Pending {
      std::vector<std::size_t> indices{};
      int depth = 0;
    };
    std::deque<Pending> queue;
    for (auto& [lbl, idxs] : init_groups) {
      queue.push_back({std::move(idxs), 0});
    }
    std::fill(labels.begin(), labels.end(), kDbscanNoise);
    std::size_t next_lbl = 0;
    const std::int64_t min_cap = std::max<std::int64_t>(config.cluster_min_samples, 36);

    while (!queue.empty()) {
      auto grp = std::move(queue.front());
      queue.pop_front();
      const Point2D c = weiszfeld_geometric_median(grp.indices, candidates);
      const double p95 = compute_p95_radius(grp.indices, candidates, c);
      const int next_depth = grp.depth + 1;
      const double eps_d = config.cluster_eps_m / std::pow(2.0, next_depth);
      if (p95 > config.max_candidate_radius_m && eps_d >= 2.0) {
        const std::int64_t ms_d =
            std::min<std::int64_t>(config.cluster_min_samples * (next_depth + 1), min_cap);
        const double eff_sp =
            (config.superpoint_grid_m > 0.0 && eps_d >= config.superpoint_grid_m * 2.0)
                ? config.superpoint_grid_m
                : 0.0;
        auto sub = run_subset_dbscan(grp.indices, eps_d, ms_d, eff_sp);
        std::map<std::size_t, std::vector<std::size_t>> sub_groups;
        for (std::size_t k = 0; k < grp.indices.size(); ++k) {
          if (sub.labels[k] != kDbscanNoise) {
            sub_groups[sub.labels[k]].push_back(grp.indices[k]);
          }
        }
        if (!sub_groups.empty()) {
          ++recursive_splits;
          for (auto& [sl, sidxs] : sub_groups) {
            queue.push_back({std::move(sidxs), next_depth});
          }
          continue;
        }
      }
      const std::size_t assigned = next_lbl++;
      for (const std::size_t idx : grp.indices) {
        labels[idx] = assigned;
      }
    }
  }

  struct Cluster {
    Point2D center{};
    double p95_radius_m = 0.0;
    double turn_spread_m = 0.0;
    std::int64_t count = 0;
    std::int64_t supported = 0;
    std::int64_t intersection_id = 0;
    bool connected = false;
    std::set<std::int64_t> vehicles{};
    std::set<std::pair<std::int64_t, std::int64_t>> subtracks{};
    std::vector<std::size_t> members{};
    std::vector<std::size_t> proved_turns{};
    std::set<std::size_t> confirmed_turns{};
  };

  auto populate_cluster = [&](const std::vector<std::size_t>& member_indices) {
    Cluster cl;
    for (const std::size_t idx : member_indices) {
      const auto& c = candidates[idx];
      ++cl.count;
      cl.supported += (c.connectivity == 1) ? 1 : 0;
      cl.members.push_back(idx);
      if (c.kind == 1 && c.connectivity == 1) {
        cl.proved_turns.push_back(idx);
      }
      for (std::size_t k = 0; k < c.support_count; ++k) {
        cl.vehicles.insert(c.supports[k].vehicle_id);
        cl.subtracks.insert({c.supports[k].vehicle_id, c.supports[k].subtrack_id});
      }
    }
    return cl;
  };

  std::map<std::size_t, std::vector<std::size_t>> grouped_members;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (labels[i] != kDbscanNoise) {
      grouped_members[labels[i]].push_back(i);
    }
  }
  std::map<std::size_t, Cluster> clusters;
  for (const auto& [lbl, idxs] : grouped_members) {
    Cluster cl = populate_cluster(idxs);
    if (static_cast<std::int64_t>(cl.vehicles.size()) >= config.min_support_vehicles) {
      cl.center = weiszfeld_geometric_median(cl.members, candidates);
      cl.p95_radius_m = compute_p95_radius(cl.members, candidates, cl.center);
    }
    clusters.emplace(lbl, std::move(cl));
  }

  std::int64_t consolidated_count = 0;
  if (config.max_candidate_radius_m > 0.0) {
    std::vector<std::size_t> order;
    for (const auto& [lbl, cl] : clusters) {
      if (static_cast<std::int64_t>(cl.vehicles.size()) >= config.min_support_vehicles) {
        order.push_back(lbl);
      }
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return (clusters.at(a).count == clusters.at(b).count)
                 ? (a < b)
                 : (clusters.at(a).count > clusters.at(b).count);
    });
    std::vector<std::size_t> hubs;
    for (const std::size_t lbl : order) {
      auto& sub = clusters.at(lbl);
      std::size_t target = kDbscanNoise;
      double best_d = config.max_candidate_radius_m + 1.0;
      for (const std::size_t h : hubs) {
        const double d = distance(sub.center, clusters.at(h).center);
        if (d <= config.max_candidate_radius_m && d < best_d) {
          best_d = d;
          target = h;
        }
      }
      if (target != kDbscanNoise) {
        auto& hub = clusters.at(target);
        for (const std::size_t idx : sub.members) {
          labels[idx] = target;
          hub.members.push_back(idx);
        }
        hub.count += sub.count;
        hub.supported += sub.supported;
        hub.proved_turns.insert(hub.proved_turns.end(), sub.proved_turns.begin(),
                                sub.proved_turns.end());
        hub.vehicles.insert(sub.vehicles.begin(), sub.vehicles.end());
        hub.subtracks.insert(sub.subtracks.begin(), sub.subtracks.end());
        hub.p95_radius_m = compute_p95_radius(hub.members, candidates, hub.center);
        clusters.erase(lbl);
        ++consolidated_count;
      } else {
        hubs.push_back(lbl);
      }
    }
  }

  // Rule 1: Elongated (>160m) corridor 1D PCA turn-density peak splitting.
  std::int64_t corridor_splits = 0;
  if (config.enable_corridor_turn_split && config.max_candidate_radius_m > 0.0) {
    const double strong_turn_rad = std::max(turn_thresh_rad, 35.0 * kDegToRad);
    const double min_peak_sep = std::max(config.subpeak_merge_distance_m,
                                         config.max_candidate_radius_m * 0.9);
    const double assign_radius = config.max_candidate_radius_m * 1.15;
    const double support_radius = std::max(25.0, config.max_candidate_radius_m * 0.75);
    constexpr double kBinWidthM = 15.0;
    std::size_t next_lbl = clusters.empty() ? 0 : (clusters.rbegin()->first + 1);

    std::vector<std::size_t> check_labels;
    for (const auto& [lbl, cl] : clusters) {
      if (static_cast<std::int64_t>(cl.vehicles.size()) >= config.min_support_vehicles) {
        check_labels.push_back(lbl);
      }
    }
    for (const std::size_t lbl : check_labels) {
      const auto it = clusters.find(lbl);
      if (it == clusters.end()) {
        continue;
      }
      const auto& cl = it->second;
      BoundingBox2D box;
      double mx = 0.0;
      double my = 0.0;
      for (const std::size_t idx : cl.members) {
        box.expand(candidates[idx].position);
        mx += candidates[idx].position.x;
        my += candidates[idx].position.y;
      }
      const double diag = std::hypot(box.max_x - box.min_x, box.max_y - box.min_y);
      if (diag <= 160.0 || cl.members.empty()) {
        continue;
      }
      mx /= static_cast<double>(cl.members.size());
      my /= static_cast<double>(cl.members.size());
      double cxx = 0.0;
      double cxy = 0.0;
      double cyy = 0.0;
      for (const std::size_t idx : cl.members) {
        const double dx = candidates[idx].position.x - mx;
        const double dy = candidates[idx].position.y - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
      }
      const double theta = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
      const double ux = std::cos(theta);
      const double uy = std::sin(theta);

      struct TurnProj {
        double s = 0.0;
        Point2D p{};
        std::int64_t vehicle = 0;
      };
      std::vector<TurnProj> strong_turns;
      double s_min = std::numeric_limits<double>::infinity();
      double s_max = -std::numeric_limits<double>::infinity();
      for (const std::size_t idx : cl.members) {
        if (candidates[idx].kind != 1 || idx >= out.turn_anchors.size()) {
          continue;
        }
        const auto& ta = out.turn_anchors[idx];
        const double in_dx = ta.vertex.x - ta.before.x;
        const double in_dy = ta.vertex.y - ta.before.y;
        const double out_dx = ta.after.x - ta.vertex.x;
        const double out_dy = ta.after.y - ta.vertex.y;
        if (std::hypot(in_dx, in_dy) == 0.0 || std::hypot(out_dx, out_dy) == 0.0) {
          continue;
        }
        const double ang =
            std::abs(std::remainder(std::atan2(out_dy, out_dx) - std::atan2(in_dy, in_dx), kTwoPi));
        if (ang < strong_turn_rad) {
          continue;
        }
        const double s = (ta.vertex.x - mx) * ux + (ta.vertex.y - my) * uy;
        s_min = std::min(s_min, s);
        s_max = std::max(s_max, s);
        strong_turns.push_back({s, ta.vertex, ta.vehicle_id});
      }
      if (static_cast<std::int64_t>(strong_turns.size()) < config.min_support_vehicles) {
        continue;
      }

      const std::size_t n_bins =
          std::max<std::size_t>(1, static_cast<std::size_t>(std::floor((s_max - s_min) / kBinWidthM)) + 1);
      std::vector<double> hist(n_bins, 0.0);
      std::vector<double> smooth(n_bins, 0.0);
      for (const auto& tp : strong_turns) {
        const std::size_t b =
            std::min(n_bins - 1, static_cast<std::size_t>(std::floor((tp.s - s_min) / kBinWidthM)));
        hist[b] += 1.0;
      }
      for (std::size_t b = 0; b < n_bins; ++b) {
        const double left = (b > 0) ? hist[b - 1] : 0.0;
        const double right = (b + 1 < n_bins) ? hist[b + 1] : 0.0;
        smooth[b] = 0.25 * left + 0.5 * hist[b] + 0.25 * right;
      }
      std::vector<std::size_t> raw_peaks;
      for (std::size_t b = 0; b < n_bins; ++b) {
        const double left = (b > 0) ? smooth[b - 1] : 0.0;
        const double right = (b + 1 < n_bins) ? smooth[b + 1] : 0.0;
        if (smooth[b] > 0.0 && smooth[b] >= left && smooth[b] >= right &&
            (smooth[b] > left || smooth[b] > right || n_bins == 1)) {
          raw_peaks.push_back(b);
        }
      }
      std::sort(raw_peaks.begin(), raw_peaks.end(), [&](std::size_t a, std::size_t b) {
        return (smooth[a] == smooth[b]) ? (a < b) : (smooth[a] > smooth[b]);
      });

      struct Peak {
        double s = 0.0;
        Point2D center{};
      };
      std::vector<Peak> peaks;
      for (const std::size_t b : raw_peaks) {
        const double ps = s_min + (static_cast<double>(b) + 0.5) * kBinWidthM;
        bool too_close = false;
        for (const auto& pk : peaks) {
          if (std::abs(pk.s - ps) < min_peak_sep) {
            too_close = true;
            break;
          }
        }
        if (too_close) {
          continue;
        }
        std::set<std::int64_t> near_vehs;
        double px = 0.0;
        double py = 0.0;
        std::size_t cnt = 0;
        for (const auto& tp : strong_turns) {
          if (std::abs(tp.s - ps) <= support_radius) {
            near_vehs.insert(tp.vehicle);
            px += tp.p.x;
            py += tp.p.y;
            ++cnt;
          }
        }
        if (static_cast<std::int64_t>(near_vehs.size()) >= config.min_support_vehicles && cnt > 0) {
          peaks.push_back({ps, {px / static_cast<double>(cnt), py / static_cast<double>(cnt)}});
        }
      }

      if (peaks.size() >= 2 || (peaks.size() == 1 && diag > 300.0)) {
        std::vector<std::vector<std::size_t>> sub_members(peaks.size());
        std::vector<std::size_t> dropped;
        for (const std::size_t idx : cl.members) {
          std::size_t best_k = peaks.size();
          double best_d = assign_radius + 1.0;
          for (std::size_t k = 0; k < peaks.size(); ++k) {
            const double d = distance(candidates[idx].position, peaks[k].center);
            if (d <= assign_radius && d < best_d) {
              best_d = d;
              best_k = k;
            }
          }
          if (best_k < peaks.size()) {
            sub_members[best_k].push_back(idx);
          } else {
            dropped.push_back(idx);
          }
        }
        std::vector<std::pair<std::size_t, Cluster>> built;
        for (std::size_t k = 0; k < peaks.size(); ++k) {
          if (sub_members[k].empty()) {
            continue;
          }
          Cluster sub = populate_cluster(sub_members[k]);
          if (static_cast<std::int64_t>(sub.vehicles.size()) >= config.min_support_vehicles) {
            sub.center =
                (static_cast<std::int64_t>(sub.proved_turns.size()) >= config.min_support_vehicles)
                    ? weiszfeld_geometric_median(sub.proved_turns, candidates)
                    : weiszfeld_geometric_median(sub.members, candidates);
            sub.p95_radius_m = compute_p95_radius(sub.members, candidates, sub.center);
            built.emplace_back(next_lbl++, std::move(sub));
          } else {
            dropped.insert(dropped.end(), sub_members[k].begin(), sub_members[k].end());
          }
        }
        if (!built.empty()) {
          for (const std::size_t idx : dropped) {
            labels[idx] = kDbscanNoise;
          }
          clusters.erase(it);
          for (auto& [sl, sc] : built) {
            for (const std::size_t idx : sc.members) {
              labels[idx] = sl;
            }
            clusters.emplace(sl, std::move(sc));
          }
          ++corridor_splits;
        }
      }
    }
  }

  // Dual-regime branch-transition connectivity confirmation (strictly rejects overpasses with 0 turns).
  std::int64_t intersection_count = 0;
  std::int64_t ambiguous_count = 0;
  for (auto& [lbl, cl] : clusters) {
    if (static_cast<std::int64_t>(cl.vehicles.size()) < config.min_support_vehicles) {
      continue;
    }
    if (!cl.proved_turns.empty()) {
      double spread = 0.0;
      const Point2D first_pt = out.turn_anchors[cl.proved_turns.front()].vertex;
      for (std::size_t k = 1; k < cl.proved_turns.size(); ++k) {
        spread = std::max(spread, distance(out.turn_anchors[cl.proved_turns[k]].vertex, first_pt));
      }
      cl.turn_spread_m = spread;
      if (spread <= 1e-3) {
        std::vector<std::size_t> pending_t{cl.proved_turns.front()};
        std::vector<std::size_t> rem(cl.proved_turns.begin() + 1, cl.proved_turns.end());
        std::vector<std::size_t> comp{cl.proved_turns.front()};
        while (!pending_t.empty() && !rem.empty()) {
          const std::size_t cur = pending_t.back();
          pending_t.pop_back();
          for (std::size_t i = 0; i < rem.size();) {
            if (related_turns(out.turn_anchors[cur], out.turn_anchors[rem[i]], kExactVertexTolM,
                              kExactAxisSinTol)) {
              pending_t.push_back(rem[i]);
              comp.push_back(rem[i]);
              rem[i] = rem.back();
              rem.pop_back();
            } else {
              ++i;
            }
          }
        }
        cl.connected = rem.empty() && spread <= kExactVertexTolM;
        if (cl.connected) {
          cl.confirmed_turns.insert(comp.begin(), comp.end());
        }
      } else {
        const std::size_t n_t = cl.proved_turns.size();
        std::vector<std::uint8_t> vis(n_t, 0);
        std::vector<std::size_t> best_comp;
        std::size_t best_vehs = 0;
        for (std::size_t s = 0; s < n_t; ++s) {
          if (vis[s]) {
            continue;
          }
          std::vector<std::size_t> st{s};
          std::vector<std::size_t> comp;
          std::set<std::int64_t> c_vehs;
          vis[s] = 1;
          while (!st.empty()) {
            const std::size_t u = st.back();
            st.pop_back();
            comp.push_back(cl.proved_turns[u]);
            c_vehs.insert(out.turn_anchors[cl.proved_turns[u]].vehicle_id);
            for (std::size_t v = 0; v < n_t; ++v) {
              if (!vis[v] && related_turns(out.turn_anchors[cl.proved_turns[u]],
                                           out.turn_anchors[cl.proved_turns[v]], -1.0, kArmSinTol)) {
                vis[v] = 1;
                st.push_back(v);
              }
            }
          }
          if (c_vehs.size() > best_vehs ||
              (c_vehs.size() == best_vehs && comp.size() > best_comp.size())) {
            best_vehs = c_vehs.size();
            best_comp = std::move(comp);
          }
        }
        if (!best_comp.empty() &&
            (best_comp.size() == n_t || best_comp.size() * 10 >= n_t * 6 ||
             static_cast<std::int64_t>(best_vehs) >= config.min_support_vehicles)) {
          cl.connected = true;
          cl.confirmed_turns.insert(best_comp.begin(), best_comp.end());
        }
      }
    }
    cl.intersection_id = ++intersection_count;
    if (!cl.connected) {
      ++ambiguous_count;
    }
  }

  // Rule 2: Equal-arm Huber IRLS recentering.
  std::int64_t arm_recentered = 0;
  if (config.enable_arm_line_recenter && intersection_count > 0 && !arm_segments.empty()) {
    constexpr double kArmCellM = 70.0;
    std::unordered_map<GridCell2D, std::vector<std::size_t>, GridCellHash> arm_grid;
    for (std::size_t si = 0; si < arm_segments.size(); ++si) {
      const Point2D mid{(arm_segments[si].from.x + arm_segments[si].to.x) * 0.5,
                        (arm_segments[si].from.y + arm_segments[si].to.y) * 0.5};
      arm_grid[point_to_cell(mid, kArmCellM)].push_back(si);
    }
    for (auto& [lbl, cl] : clusters) {
      if (cl.intersection_id > 0 && !(cl.connected && cl.turn_spread_m <= 1e-3)) {
        Point2D c_star{};
        if (fit_equal_arm_huber_recenter(cl.center, arm_segments, arm_grid, kArmCellM, c_star)) {
          cl.center = c_star;
          ++arm_recentered;
        }
      }
    }
  }
  arm_segments.clear();

  // Post-rule near-duplicate sub-peak merge (<55m Euclidean).
  std::int64_t near_peak_merges = 0;
  if ((config.enable_corridor_turn_split || config.enable_arm_line_recenter) &&
      config.subpeak_merge_distance_m > 0.0 && intersection_count > 1) {
    std::vector<std::size_t> active_lbls;
    for (const auto& [lbl, cl] : clusters) {
      if (cl.intersection_id > 0 && !(cl.connected && cl.turn_spread_m <= 1e-3)) {
        active_lbls.push_back(lbl);
      }
    }
    std::sort(active_lbls.begin(), active_lbls.end(), [&](std::size_t a, std::size_t b) {
      const auto& ca = clusters.at(a);
      const auto& cb = clusters.at(b);
      if (ca.vehicles.size() != cb.vehicles.size()) {
        return ca.vehicles.size() > cb.vehicles.size();
      }
      if (ca.proved_turns.size() != cb.proved_turns.size()) {
        return ca.proved_turns.size() > cb.proved_turns.size();
      }
      return (ca.count == cb.count) ? (a < b) : (ca.count > cb.count);
    });
    std::set<std::size_t> absorbed;
    for (std::size_t i = 0; i < active_lbls.size(); ++i) {
      const std::size_t ul = active_lbls[i];
      if (absorbed.count(ul)) {
        continue;
      }
      auto& u = clusters.at(ul);
      for (std::size_t j = i + 1; j < active_lbls.size(); ++j) {
        const std::size_t vl = active_lbls[j];
        if (absorbed.count(vl)) {
          continue;
        }
        auto& v = clusters.at(vl);
        if (distance(u.center, v.center) < config.subpeak_merge_distance_m) {
          u.count += v.count;
          u.supported += v.supported;
          u.connected = u.connected || v.connected;
          u.members.insert(u.members.end(), v.members.begin(), v.members.end());
          u.vehicles.insert(v.vehicles.begin(), v.vehicles.end());
          u.subtracks.insert(v.subtracks.begin(), v.subtracks.end());
          u.proved_turns.insert(u.proved_turns.end(), v.proved_turns.begin(), v.proved_turns.end());
          u.confirmed_turns.insert(v.confirmed_turns.begin(), v.confirmed_turns.end());
          for (const std::size_t idx : v.members) {
            labels[idx] = ul;
          }
          absorbed.insert(vl);
          ++near_peak_merges;
        }
      }
    }
    if (!absorbed.empty()) {
      for (const std::size_t vl : absorbed) {
        clusters.erase(vl);
      }
      intersection_count = 0;
      ambiguous_count = 0;
      for (auto& [lbl, cl] : clusters) {
        if (cl.intersection_id > 0) {
          cl.intersection_id = ++intersection_count;
          if (!cl.connected) {
            ++ambiguous_count;
          }
        }
      }
    }
  }

  out.intersections.reserve(static_cast<std::size_t>(intersection_count));
  for (const auto& [lbl, cl] : clusters) {
    if (cl.intersection_id <= 0) {
      continue;
    }
    const Point2D final_pt =
        (cl.connected && cl.turn_spread_m <= 1e-3)
            ? out.turn_anchors[cl.proved_turns.front()].vertex
            : cl.center;
    out.intersections.push_back(IntersectionNode{
        .intersection_id = cl.intersection_id,
        .center = final_pt,
        .support_vehicles = static_cast<std::int64_t>(cl.vehicles.size()),
        .support_subtracks = static_cast<std::int64_t>(cl.subtracks.size()),
        .member_candidates = cl.count,
        .p95_radius_m = compute_p95_radius(cl.members, candidates, final_pt),
        .quality_score = static_cast<double>(cl.supported) / static_cast<double>(cl.count),
        .connectivity_status = cl.connected ? 1 : 0,
    });
  }

  for (std::size_t i = 0; i < out.turn_anchors.size(); ++i) {
    const auto it = clusters.find(labels[i]);
    if (it != clusters.end() && it->second.intersection_id > 0) {
      out.turn_anchors[i].intersection_id = it->second.intersection_id;
      out.turn_anchors[i].confirmed_connection =
          it->second.connected && (it->second.confirmed_turns.count(i) > 0);
    }
  }

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_clock)
          .count();
  if (metrics != nullptr) {
    metrics->turn_candidates = turn_count;
    metrics->admitted_crossing_segments = admitted_segments;
    metrics->skipped_saturated_segments = skipped_saturated;
    metrics->skipped_turning_chord_segments = skipped_turning_chords;
    metrics->skipped_long_crossing_segments = skipped_long_segments;
    metrics->aabb_node_visits = aabb_visits;
    metrics->bbox_candidate_pairs = bbox_pairs;
    metrics->angle_compatible_pairs = angle_pairs;
    metrics->raw_crossings_in_scope = raw_crossings;
    metrics->crossing_candidates = retained_crossings;
    metrics->collapsed_repeated_support_pairs = raw_crossings - retained_crossings;
    metrics->superpoint_count = superpoint_count;
    metrics->recursive_split_events = recursive_splits;
    metrics->consolidated_subclusters = consolidated_count;
    metrics->corridor_turn_splits = corridor_splits;
    metrics->arm_recentered_clusters = arm_recentered;
    metrics->near_peak_merges = near_peak_merges;
    metrics->detected_intersections = intersection_count;
    metrics->connected_intersections = intersection_count - ambiguous_count;
    metrics->ambiguous_intersections = ambiguous_count;
    metrics->detect_ms = elapsed_ms;
  }
  return out;
}

}  // namespace roadnet::l1
