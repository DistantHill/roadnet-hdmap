#include "roadnet/l1/spatial_index.hpp"
#include "roadnet/l1/stages.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace roadnet::l1 {
namespace {

enum class RingLocation { kOutside, kBoundary, kInside };

struct IndexedRing {
  Polyline2D points{};
  BoundingBox2D box{};
};

struct IndexedPolygon {
  IndexedRing exterior{};
  std::vector<IndexedRing> holes{};
  BoundingBox2D box{};
};

struct ClipInterval {
  double from = 0.0;
  double to = 1.0;
  bool from_boundary = false;
  bool to_boundary = false;
};

double cross2d(Point2D a, Point2D b) noexcept { return a.x * b.y - a.y * b.x; }
Point2D sub2d(Point2D a, Point2D b) noexcept { return {a.x - b.x, a.y - b.y}; }

IndexedRing normalize_ring(const Polyline2D& src) {
  IndexedRing ring;
  ring.points.reserve(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    if (i + 1 == src.size() && !ring.points.empty() && distance(src[i], ring.points.front()) <= 1e-10) {
      continue;
    }
    ring.points.push_back(src[i]);
    ring.box.expand(src[i]);
  }
  if (ring.points.size() < 3) {
    throw std::invalid_argument("AOI polygon ring requires >= 3 distinct vertices");
  }
  return ring;
}

bool point_on_segment_tol(Point2D p, Point2D a, Point2D b) noexcept {
  const Point2D ab = sub2d(b, a);
  const Point2D ap = sub2d(p, a);
  const double scale = std::max({1.0, std::abs(ab.x), std::abs(ab.y)});
  if (std::abs(cross2d(ab, ap)) > 1e-8 * scale) {
    return false;
  }
  return p.x >= std::min(a.x, b.x) - 1e-8 && p.x <= std::max(a.x, b.x) + 1e-8 &&
         p.y >= std::min(a.y, b.y) - 1e-8 && p.y <= std::max(a.y, b.y) + 1e-8;
}

RingLocation locate_in_ring(const IndexedRing& ring, Point2D p) noexcept {
  if (!ring.box.contains(p, 1e-8)) {
    return RingLocation::kOutside;
  }
  bool inside = false;
  for (std::size_t i = 0, j = ring.points.size() - 1; i < ring.points.size(); j = i++) {
    const Point2D a = ring.points[j];
    const Point2D b = ring.points[i];
    if (point_on_segment_tol(p, a, b)) {
      return RingLocation::kBoundary;
    }
    if ((a.y > p.y) != (b.y > p.y) &&
        p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) {
      inside = !inside;
    }
  }
  return inside ? RingLocation::kInside : RingLocation::kOutside;
}

RingLocation locate_in_polygon(const IndexedPolygon& poly, Point2D p) noexcept {
  const RingLocation ext = locate_in_ring(poly.exterior, p);
  if (ext != RingLocation::kInside) {
    return ext;
  }
  for (const auto& hole : poly.holes) {
    const RingLocation loc = locate_in_ring(hole, p);
    if (loc == RingLocation::kBoundary) {
      return RingLocation::kBoundary;
    }
    if (loc == RingLocation::kInside) {
      return RingLocation::kOutside;
    }
  }
  return RingLocation::kInside;
}

void add_segment_ring_cuts(Point2D a, Point2D b, Point2D c, Point2D d,
                           std::vector<double>& params) {
  const Point2D ab = sub2d(b, a);
  const Point2D cd = sub2d(d, c);
  const Point2D ca = sub2d(c, a);
  const double det = cross2d(ab, cd);
  if (std::abs(det) >= 1e-12) {
    const double t = cross2d(ca, cd) / det;
    const double u = cross2d(ca, ab) / det;
    if (t >= -1e-12 && t <= 1.0 + 1e-12 && u >= -1e-12 && u <= 1.0 + 1e-12) {
      params.push_back(std::clamp(t, 0.0, 1.0));
    }
    return;
  }
  const double scale = std::max({1.0, std::abs(ab.x), std::abs(ab.y), std::abs(ca.x), std::abs(ca.y)});
  if (std::abs(cross2d(ab, ca)) > 1e-10 * scale) {
    return;
  }
  const double len2 = ab.x * ab.x + ab.y * ab.y;
  if (len2 <= 0.0) {
    return;
  }
  double t0 = ((c.x - a.x) * ab.x + (c.y - a.y) * ab.y) / len2;
  double t1 = ((d.x - a.x) * ab.x + (d.y - a.y) * ab.y) / len2;
  if (t0 > t1) {
    std::swap(t0, t1);
  }
  const double lo = std::max(0.0, t0);
  const double hi = std::min(1.0, t1);
  if (lo <= hi + 1e-12) {
    params.push_back(std::clamp(lo, 0.0, 1.0));
    params.push_back(std::clamp(hi, 0.0, 1.0));
  }
}

std::vector<ClipInterval> clip_segment_to_polygon(const IndexedPolygon& poly, Point2D a, Point2D b) {
  const BoundingBox2D seg_box = BoundingBox2D::from_segment(a, b);
  if (!seg_box.overlaps(poly.box)) {
    return {};
  }
  std::vector<double> params{0.0, 1.0};
  auto scan_ring = [&](const IndexedRing& ring) {
    if (!seg_box.overlaps(ring.box)) {
      return;
    }
    for (std::size_t i = 0, j = ring.points.size() - 1; i < ring.points.size(); j = i++) {
      add_segment_ring_cuts(a, b, ring.points[j], ring.points[i], params);
    }
  };
  scan_ring(poly.exterior);
  for (const auto& hole : poly.holes) {
    scan_ring(hole);
  }

  std::sort(params.begin(), params.end());
  params.erase(
      std::unique(params.begin(), params.end(),
                  [](double x, double y) { return std::abs(x - y) <= 1e-12; }),
      params.end());

  std::vector<ClipInterval> intervals;
  for (std::size_t i = 1; i < params.size(); ++i) {
    const double t0 = params[i - 1];
    const double t1 = params[i];
    if (t1 - t0 <= 1e-12) {
      continue;
    }
    if (locate_in_polygon(poly, lerp(a, b, 0.5 * (t0 + t1))) == RingLocation::kOutside) {
      continue;
    }
    if (!intervals.empty() && std::abs(intervals.back().to - t0) <= 1e-12) {
      intervals.back().to = t1;
    } else {
      intervals.push_back({t0, t1, false, false});
    }
  }
  for (auto& iv : intervals) {
    iv.from_boundary = (locate_in_polygon(poly, lerp(a, b, iv.from)) == RingLocation::kBoundary);
    iv.to_boundary = (locate_in_polygon(poly, lerp(a, b, iv.to)) == RingLocation::kBoundary);
  }
  return intervals;
}

struct BranchProof {
  Point2D before{};
  Point2D vertex{};
  Point2D after{};
};

bool matches_proved_branch(Point2D a, Point2D b, const std::vector<BranchProof>& proofs,
                           double capture_radius_m) {
  const double ux = b.x - a.x;
  const double uy = b.y - a.y;
  const double un = std::hypot(ux, uy);
  if (un == 0.0 || proofs.empty()) {
    return false;
  }
  double spread = 0.0;
  for (std::size_t i = 1; i < proofs.size(); ++i) {
    spread = std::max(spread, distance(proofs[i].vertex, proofs[0].vertex));
  }
  const bool exact_mode = (spread <= 1e-3);
  const double corridor_tol = exact_mode ? 1e-6 : std::min(capture_radius_m, 25.0);
  const double sin_tol = exact_mode ? 1e-8 : std::sin(25.0 * kDegToRad);
  for (const auto& pr : proofs) {
    if (distance(pr.vertex, project_to_segment(pr.vertex, a, b).first) > corridor_tol) {
      continue;
    }
    for (const Point2D arm_pt : {pr.before, pr.after}) {
      const double vx = arm_pt.x - pr.vertex.x;
      const double vy = arm_pt.y - pr.vertex.y;
      const double vn = std::hypot(vx, vy);
      if (vn > 0.0 && std::abs(ux * vy - uy * vx) <= sin_tol * un * vn) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

std::vector<CorridorFragment> ClipStage::run(std::span<const TrackSegment> segments,
                                             std::span<const IntersectionNode> intersections,
                                             std::span<const TurnAnchor> turn_anchors,
                                             const Polygon2D& aoi_polygon, const ClipConfig& config,
                                             StageMetrics* metrics) {
  const auto start_clock = std::chrono::steady_clock::now();
  std::vector<CorridorFragment> fragments;
  if (segments.empty()) {
    return fragments;
  }

  Polygon2D effective_aoi = aoi_polygon;
  if (effective_aoi.empty()) {
    BoundingBox2D all_bounds;
    for (const auto& s : segments) {
      all_bounds.expand(s.bbox);
    }
    effective_aoi = Polygon2D::from_box(all_bounds.padded(std::max(10.0, config.auto_aoi_halo_m)));
  }

  IndexedPolygon poly;
  poly.exterior = normalize_ring(effective_aoi.exterior);
  poly.box = poly.exterior.box;
  for (const auto& h : effective_aoi.holes) {
    poly.holes.push_back(normalize_ring(h));
  }

  std::map<std::int64_t, const IntersectionNode*> node_by_id;
  for (const auto& node : intersections) {
    node_by_id[node.intersection_id] = &node;
  }

  std::map<std::int64_t, std::vector<BranchProof>> transitions;
  for (const auto& ta : turn_anchors) {
    if (!ta.confirmed_connection || ta.intersection_id <= 0 ||
        ta.incoming_segment_id == 0 || ta.outgoing_segment_id == 0) {
      continue;
    }
    const auto it = node_by_id.find(ta.intersection_id);
    if (it == node_by_id.end() || it->second->connectivity_status != 1) {
      continue;
    }
    if (distance(ta.before, ta.vertex) > 0.0 && distance(ta.after, ta.vertex) > 0.0) {
      transitions[ta.intersection_id].push_back({ta.before, ta.vertex, ta.after});
    }
  }

  // Compact dense multi-day turn proofs per intersection (2m cell x 24 heading bins).
  for (auto& [nid, proofs] : transitions) {
    if (proofs.size() <= 32) {
      continue;
    }
    double spread = 0.0;
    for (std::size_t i = 1; i < proofs.size(); ++i) {
      spread = std::max(spread, distance(proofs[i].vertex, proofs[0].vertex));
    }
    if (spread <= 1e-3) {
      continue;
    }
    std::vector<BranchProof> compact;
    std::set<std::tuple<std::int64_t, std::int64_t, int, int>> seen;
    for (const auto& pr : proofs) {
      const auto gx = static_cast<std::int64_t>(std::floor(pr.vertex.x / 2.0));
      const auto gy = static_cast<std::int64_t>(std::floor(pr.vertex.y / 2.0));
      const double a1 = std::atan2(pr.before.y - pr.vertex.y, pr.before.x - pr.vertex.x);
      const double a2 = std::atan2(pr.after.y - pr.vertex.y, pr.after.x - pr.vertex.x);
      const int b1 = ((static_cast<int>(std::floor(((a1 + kPi) / kTwoPi) * 24.0)) % 24) + 24) % 24;
      const int b2 = ((static_cast<int>(std::floor(((a2 + kPi) / kTwoPi) * 24.0)) % 24) + 24) % 24;
      if (seen.emplace(gx, gy, b1, b2).second) {
        compact.push_back(pr);
      }
    }
    proofs.swap(compact);
  }

  // Strict Overpass Gating: ONLY intersections with `connectivity_status == 1` and confirmed
  // turning transitions may split routes. Grade-separated overpasses (`conn == 0`) are excluded.
  std::vector<const IntersectionNode*> active_nodes;
  const double radius = config.intersection_capture_radius_m;
  SpatialGrid2D node_grid(std::max(radius * 2.0, 60.0));
  for (const auto& node : intersections) {
    if (node.connectivity_status == 1 && transitions.count(node.intersection_id) > 0 &&
        locate_in_polygon(poly, node.center) != RingLocation::kOutside) {
      node_grid.insert(node.center, active_nodes.size());
      active_nodes.push_back(&node);
    }
  }

  struct ClippedPiece {
    Polyline2D points{};
    std::vector<std::uint8_t> is_boundary{};
    std::int64_t vehicle_id = 0;
    std::int64_t subtrack_id = 0;
  };
  struct Cut {
    double along = 0.0;
    Point2D point{};
    EndpointKind kind = EndpointKind::kTerminal;
    std::optional<std::int64_t> intersection_id{};
  };

  std::int64_t piece_count = 0;
  std::int64_t rejected_short = 0;
  std::vector<std::uint32_t> stamp(active_nodes.size(), 0);
  std::uint32_t cur_stamp = 0;
  std::vector<std::size_t> candidate_nodes;

  auto flush_piece = [&](ClippedPiece& piece) {
    if (piece.points.size() < 2) {
      piece = ClippedPiece{};
      return;
    }
    ++piece_count;
    std::vector<double> cum(piece.points.size(), 0.0);
    BoundingBox2D pbox;
    pbox.expand(piece.points.front());
    for (std::size_t i = 1; i < piece.points.size(); ++i) {
      cum[i] = cum[i - 1] + distance(piece.points[i - 1], piece.points[i]);
      pbox.expand(piece.points[i]);
    }
    std::vector<Cut> cuts{
        {0.0, piece.points.front(),
         piece.is_boundary.front() ? EndpointKind::kAoiBoundary : EndpointKind::kTerminal,
         std::nullopt},
        {cum.back(), piece.points.back(),
         piece.is_boundary.back() ? EndpointKind::kAoiBoundary : EndpointKind::kTerminal,
         std::nullopt},
    };

    ++cur_stamp;
    candidate_nodes.clear();
    const BoundingBox2D query_box = pbox.padded(radius);
    node_grid.query_box_cells(query_box, [&](std::size_t ni) {
      if (stamp[ni] != cur_stamp && query_box.contains(active_nodes[ni]->center)) {
        stamp[ni] = cur_stamp;
        candidate_nodes.push_back(ni);
      }
    });

    for (const std::size_t ni : candidate_nodes) {
      const auto& node = *active_nodes[ni];
      const auto& proofs = transitions.at(node.intersection_id);
      bool encounter = false;
      double exit_along = 0.0;
      double best_dist = std::numeric_limits<double>::infinity();
      Cut best_cut{};

      auto commit_encounter = [&]() {
        if (encounter) {
          cuts.push_back(best_cut);
        }
        encounter = false;
        best_dist = std::numeric_limits<double>::infinity();
      };

      for (std::size_t i = 1; i < piece.points.size(); ++i) {
        const Point2D a = piece.points[i - 1];
        const Point2D b = piece.points[i];
        const double span = cum[i] - cum[i - 1];
        if (span <= 0.0 || !BoundingBox2D::from_segment(a, b).contains(node.center, radius)) {
          commit_encounter();
          continue;
        }
        const auto [proj_pt, proj_t] = project_to_segment(node.center, a, b);
        const double d = distance(node.center, proj_pt);
        if (d > radius || !matches_proved_branch(a, b, proofs, radius)) {
          commit_encounter();
          continue;
        }
        const double ux = b.x - a.x;
        const double uy = b.y - a.y;
        const double vx = a.x - node.center.x;
        const double vy = a.y - node.center.y;
        const double qa = ux * ux + uy * uy;
        const double qb = 2.0 * (ux * vx + uy * vy);
        const double qc = vx * vx + vy * vy - radius * radius;
        const double disc = std::max(0.0, qb * qb - 4.0 * qa * qc);
        const double t_in = std::clamp((-qb - std::sqrt(disc)) / (2.0 * qa), 0.0, 1.0);
        const double t_out = std::clamp((-qb + std::sqrt(disc)) / (2.0 * qa), 0.0, 1.0);
        if (encounter && (cum[i - 1] + t_in * span) > exit_along + 1e-7) {
          commit_encounter();
        }
        if (!encounter || d < best_dist - 1e-10) {
          best_dist = d;
          best_cut = {cum[i - 1] + proj_t * span, node.center, EndpointKind::kIntersection,
                      node.intersection_id};
        }
        encounter = true;
        exit_along = cum[i - 1] + t_out * span;
      }
      commit_encounter();
    }

    std::sort(cuts.begin(), cuts.end(), [](const Cut& a, const Cut& b) {
      const int pa = (a.kind == EndpointKind::kIntersection) ? 0 : 1;
      const int pb = (b.kind == EndpointKind::kIntersection) ? 0 : 1;
      return std::tie(a.along, pa, a.intersection_id) < std::tie(b.along, pb, b.intersection_id);
    });
    std::vector<Cut> unique_cuts;
    for (const auto& c : cuts) {
      if (unique_cuts.empty() || std::abs(c.along - unique_cuts.back().along) >= 1e-7) {
        unique_cuts.push_back(c);
      }
    }

    for (std::size_t c = 1; c < unique_cuts.size(); ++c) {
      const auto& from = unique_cuts[c - 1];
      const auto& to = unique_cuts[c];
      Polyline2D geom{from.point};
      for (std::size_t i = 1; i + 1 < piece.points.size(); ++i) {
        if (cum[i] > from.along + 1e-8 && cum[i] < to.along - 1e-8) {
          geom.push_back(piece.points[i]);
        }
      }
      geom.push_back(to.point);
      const double len = polyline_length(geom);
      if (len < config.min_fragment_length_m ||
          static_cast<std::int64_t>(geom.size()) < config.min_fragment_points) {
        ++rejected_short;
        continue;
      }
      std::uint32_t flags = kFlagNone;
      if (from.kind == EndpointKind::kAoiBoundary || to.kind == EndpointKind::kAoiBoundary) {
        flags |= kFlagAoiBoundaryCut;
      }
      const double heading =
          normalize_angle_2pi(std::atan2(geom.back().y - geom.front().y, geom.back().x - geom.front().x));
      fragments.push_back(CorridorFragment{
          .fragment_id = static_cast<std::int64_t>(fragments.size()) + 1,
          .vehicle_id = piece.vehicle_id,
          .subtrack_id = piece.subtrack_id,
          .geometry = std::move(geom),
          .length_m = len,
          .heading_rad = heading,
          .from_kind = from.kind,
          .to_kind = to.kind,
          .from_intersection_id = from.intersection_id,
          .to_intersection_id = to.intersection_id,
          .quality_flags = flags,
      });
    }
    piece = ClippedPiece{};
  };

  ClippedPiece current;
  for (const auto& seg : segments) {
    if (!current.points.empty() &&
        (current.vehicle_id != seg.vehicle_id || current.subtrack_id != seg.subtrack_id ||
         distance(current.points.back(), seg.from) > 1e-7)) {
      flush_piece(current);
    }
    const auto intervals = clip_segment_to_polygon(poly, seg.from, seg.to);
    if (intervals.empty()) {
      flush_piece(current);
      continue;
    }
    for (const auto& iv : intervals) {
      const Point2D p0 = lerp(seg.from, seg.to, iv.from);
      const Point2D p1 = lerp(seg.from, seg.to, iv.to);
      if (!current.points.empty() && distance(current.points.back(), p0) > 1e-7) {
        flush_piece(current);
      }
      if (current.points.empty()) {
        current.vehicle_id = seg.vehicle_id;
        current.subtrack_id = seg.subtrack_id;
        current.points.push_back(p0);
        current.is_boundary.push_back(static_cast<std::uint8_t>(iv.from_boundary ? 1 : 0));
      } else {
        current.is_boundary.back() =
            static_cast<std::uint8_t>((current.is_boundary.back() != 0) || iv.from_boundary);
      }
      current.points.push_back(p1);
      current.is_boundary.push_back(static_cast<std::uint8_t>(iv.to_boundary ? 1 : 0));
      if (iv.to < 1.0 - 1e-10) {
        flush_piece(current);
      }
    }
  }
  flush_piece(current);

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_clock)
          .count();
  if (metrics != nullptr) {
    metrics->clipped_aoi_pieces = piece_count;
    metrics->corridor_fragments = static_cast<std::int64_t>(fragments.size());
    metrics->rejected_short_fragments = rejected_short;
    metrics->clip_ms = elapsed_ms;
  }
  return fragments;
}

}  // namespace roadnet::l1
