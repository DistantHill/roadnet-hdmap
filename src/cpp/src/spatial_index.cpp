#include "roadnet/l1/spatial_index.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace roadnet::l1 {
namespace {

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

}  // namespace

std::size_t GridCellHash::operator()(const GridCell2D& cell) const noexcept {
  const auto ux = static_cast<std::uint64_t>(cell.x);
  const auto uy = static_cast<std::uint64_t>(cell.y);
  const std::uint64_t mixed = splitmix64(ux) ^ splitmix64(uy + 0x9e3779b97f4a7c15ULL);
  return static_cast<std::size_t>(mixed);
}

std::int64_t coordinate_to_cell(double coord_m, double cell_size_m) {
  if (!std::isfinite(coord_m) || !std::isfinite(cell_size_m) || cell_size_m <= 0.0) {
    throw std::invalid_argument("coordinate_to_cell requires finite coordinate and positive cell size");
  }
  const long double idx = std::floor(static_cast<long double>(coord_m) / cell_size_m);
  if (idx < static_cast<long double>(INT64_MIN) + 1.0L ||
      idx > static_cast<long double>(INT64_MAX) - 1.0L) {
    throw std::invalid_argument("spatial grid coordinate index overflows int64");
  }
  return static_cast<std::int64_t>(idx);
}

GridCell2D point_to_cell(Point2D p, double cell_size_m) {
  return {coordinate_to_cell(p.x, cell_size_m), coordinate_to_cell(p.y, cell_size_m)};
}

// ---------------------------------------------------------------------------
// DirectionalSaturationGrid
// ---------------------------------------------------------------------------

DirectionalSaturationGrid::DirectionalSaturationGrid(double cell_size_m,
                                                     std::int64_t num_dir_bins,
                                                     std::int64_t max_vehicles)
    : cell_size_m_(cell_size_m), num_dir_bins_(num_dir_bins), max_vehicles_(max_vehicles) {
  if (cell_size_m_ <= 0.0 || num_dir_bins_ < 1 || num_dir_bins_ > 72 || max_vehicles_ < 0) {
    throw std::invalid_argument("invalid DirectionalSaturationGrid parameters");
  }
  scratch_voxels_.reserve(32);
}

std::size_t DirectionalSaturationGrid::VoxelKeyHash::operator()(const VoxelKey& key) const noexcept {
  std::uint64_t h = splitmix64(static_cast<std::uint64_t>(key.cx));
  h = splitmix64(h ^ (static_cast<std::uint64_t>(key.cy) + 0x9e3779b97f4a7c15ULL));
  h = splitmix64(h ^ (static_cast<std::uint64_t>(key.dir_bin) + 0x517cc1b727220a95ULL));
  return static_cast<std::size_t>(h);
}

bool DirectionalSaturationGrid::VoxelBucket::contains(std::int64_t vehicle_id) const noexcept {
  for (std::uint8_t i = 0; i < inline_count; ++i) {
    if (inline_vehicles[i] == vehicle_id) {
      return true;
    }
  }
  for (const std::int64_t v : overflow_vehicles) {
    if (v == vehicle_id) {
      return true;
    }
  }
  return false;
}

void DirectionalSaturationGrid::VoxelBucket::insert(std::int64_t vehicle_id) {
  if (inline_count < kInlineCap) {
    inline_vehicles[inline_count++] = vehicle_id;
  } else {
    overflow_vehicles.push_back(vehicle_id);
  }
}

std::int32_t DirectionalSaturationGrid::heading_to_bin(double heading_rad) const noexcept {
  const double bin_width = kTwoPi / static_cast<double>(num_dir_bins_);
  const double norm = normalize_angle_2pi(heading_rad);
  const auto bin = static_cast<std::int64_t>(norm / bin_width);
  return static_cast<std::int32_t>(std::clamp<std::int64_t>(bin, 0, num_dir_bins_ - 1));
}

bool DirectionalSaturationGrid::try_admit_segment(Point2D from, Point2D to, double heading_rad,
                                                  std::int64_t vehicle_id) {
  if (max_vehicles_ <= 0) {
    return true;
  }
  const std::int32_t dir = heading_to_bin(heading_rad);
  scratch_voxels_.clear();
  traverse_segment_grid_cells(from, to, cell_size_m_, [&](std::int64_t cx, std::int64_t cy) {
    scratch_voxels_.push_back({cx, cy, dir});
  });

  bool keep = false;
  for (const auto& voxel : scratch_voxels_) {
    const auto found = buckets_.find(voxel);
    if (found == buckets_.end() || found->second.size() < max_vehicles_) {
      keep = true;
      break;
    }
  }
  if (!keep) {
    return false;
  }
  for (const auto& voxel : scratch_voxels_) {
    auto& bucket = buckets_[voxel];
    if (bucket.size() < max_vehicles_ && !bucket.contains(vehicle_id)) {
      bucket.insert(vehicle_id);
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// FlatAabbTree
// ---------------------------------------------------------------------------

FlatAabbTree::FlatAabbTree(const std::vector<Item>& items) { build(items); }

std::size_t FlatAabbTree::direction_bucket(double heading_rad) noexcept {
  constexpr double kBucketWidth = kTwoPi / static_cast<double>(kDirectionBuckets);
  const double norm = normalize_angle_2pi(heading_rad);
  return std::min<std::size_t>(kDirectionBuckets - 1,
                               static_cast<std::size_t>(norm / kBucketWidth));
}

std::uint64_t FlatAabbTree::compatible_direction_mask(
    double heading_rad, double min_crossing_angle_rad,
    std::int64_t* compatible_buckets_out) noexcept {
  constexpr double kBucketWidth = kTwoPi / static_cast<double>(kDirectionBuckets);
  std::uint64_t mask = 0ULL;
  std::int64_t count = 0;
  for (std::size_t bucket = 0; bucket < kDirectionBuckets; ++bucket) {
    const double center = (static_cast<double>(bucket) + 0.5) * kBucketWidth;
    // Periodic triangular upper bound: center angle + half-bucket width conservatively
    // retains boundary segments for exact per-pair angular verification.
    if (crossing_angle_rad(heading_rad, center) + 0.5 * kBucketWidth + 1e-12 >=
        min_crossing_angle_rad) {
      mask |= (1ULL << bucket);
      ++count;
    }
  }
  if (compatible_buckets_out != nullptr) {
    *compatible_buckets_out += count;
  }
  return mask;
}

void FlatAabbTree::build(const std::vector<Item>& items) {
  nodes_.clear();
  item_bounds_.resize(items.size());
  item_indices_.resize(items.size());
  for (std::size_t i = 0; i < items.size(); ++i) {
    item_bounds_[i] = items[i].bounds;
    item_indices_[i] = i;
  }
  if (!items.empty()) {
    nodes_.reserve(items.size() / 4 + 1);
    build_recursive(items, 0, items.size());
  }
}

int FlatAabbTree::build_recursive(const std::vector<Item>& items, std::size_t begin,
                                  std::size_t end) {
  BoundingBox2D bounds;
  std::size_t max_idx = 0;
  std::uint64_t dir_mask = 0ULL;
  for (std::size_t k = begin; k < end; ++k) {
    const std::size_t id = item_indices_[k];
    bounds.expand(items[id].bounds);
    max_idx = std::max(max_idx, id);
    dir_mask |= (1ULL << direction_bucket(items[id].heading_rad));
  }

  const int node_index = static_cast<int>(nodes_.size());
  nodes_.push_back({bounds, begin, end, max_idx, dir_mask, -1, -1});

  if (end - begin > kLeafCapacity) {
    const bool split_x = (bounds.max_x - bounds.min_x) >= (bounds.max_y - bounds.min_y);
    const std::size_t mid = begin + (end - begin) / 2;
    std::nth_element(
        item_indices_.begin() + static_cast<std::ptrdiff_t>(begin),
        item_indices_.begin() + static_cast<std::ptrdiff_t>(mid),
        item_indices_.begin() + static_cast<std::ptrdiff_t>(end),
        [&](std::size_t a, std::size_t b) {
          const auto& ba = items[a].bounds;
          const auto& bb = items[b].bounds;
          const double ca = split_x ? (ba.min_x + ba.max_x) : (ba.min_y + ba.max_y);
          const double cb = split_x ? (bb.min_x + bb.max_x) : (bb.min_y + bb.max_y);
          return (ca == cb) ? (a < b) : (ca < cb);
        });
    const int left = build_recursive(items, begin, mid);
    const int right = build_recursive(items, mid, end);
    nodes_[static_cast<std::size_t>(node_index)].left = left;
    nodes_[static_cast<std::size_t>(node_index)].right = right;
  }
  return node_index;
}

// ---------------------------------------------------------------------------
// SpatialGrid2D & Weighted Superpoint DBSCAN
// ---------------------------------------------------------------------------

SpatialGrid2D::SpatialGrid2D(double cell_size_m) { reset(cell_size_m); }

void SpatialGrid2D::reset(double cell_size_m) {
  if (!std::isfinite(cell_size_m) || cell_size_m <= 0.0) {
    throw std::invalid_argument("SpatialGrid2D requires positive finite cell_size_m");
  }
  cell_size_m_ = cell_size_m;
  cells_.clear();
}

void SpatialGrid2D::insert(Point2D p, std::size_t item_index) {
  cells_[point_to_cell(p, cell_size_m_)].push_back(item_index);
}

namespace {

DbscanClusterResult run_core_weighted_dbscan(const std::vector<Point2D>& pts,
                                             const std::vector<std::int64_t>& weights,
                                             double eps_m, std::int64_t min_samples) {
  DbscanClusterResult result;
  result.labels.assign(pts.size(), kDbscanNoise);
  result.is_core.assign(pts.size(), 0);
  if (pts.empty()) {
    return result;
  }

  SpatialGrid2D grid(eps_m);
  for (std::size_t i = 0; i < pts.size(); ++i) {
    grid.insert(pts[i], i);
  }

  std::vector<std::uint8_t> queried(pts.size(), 0);
  std::vector<std::uint8_t> queued(pts.size(), 0);
  std::vector<std::size_t> neighbors;
  std::vector<std::size_t> frontier;
  neighbors.reserve(std::min<std::size_t>(pts.size(), 512));
  frontier.reserve(pts.size());

  auto query_point = [&](std::size_t idx) {
    neighbors.clear();
    ++result.radius_queries;
    std::int64_t weight_sum = 0;
    grid.query_radius(
        pts[idx], eps_m, [&](std::size_t k) { return pts[k]; },
        [&](std::size_t hit) {
          neighbors.push_back(hit);
          weight_sum += weights[hit];
        });
    result.is_core[idx] = static_cast<std::uint8_t>(weight_sum >= min_samples ? 1 : 0);
    queried[idx] = 1;
  };

  for (std::size_t seed = 0; seed < pts.size(); ++seed) {
    if (queried[seed]) {
      continue;
    }
    query_point(seed);
    if (!result.is_core[seed]) {
      continue;
    }
    ++result.cluster_count;
    frontier.clear();
    result.labels[seed] = seed;

    auto expand_neighbors = [&]() {
      for (const std::size_t nb : neighbors) {
        if (result.labels[nb] == kDbscanNoise) {
          result.labels[nb] = seed;
        }
        if (!queried[nb] && !queued[nb]) {
          queued[nb] = 1;
          frontier.push_back(nb);
        }
      }
    };

    expand_neighbors();
    for (std::size_t head = 0; head < frontier.size(); ++head) {
      const std::size_t current = frontier[head];
      query_point(current);
      if (result.is_core[current]) {
        expand_neighbors();
      }
    }
  }
  return result;
}

}  // namespace

DbscanClusterResult run_weighted_dbscan(const std::vector<Point2D>& points, double eps_m,
                                        std::int64_t min_samples, double superpoint_grid_m) {
  if (!std::isfinite(eps_m) || eps_m <= 0.0 || min_samples < 1) {
    throw std::invalid_argument("run_weighted_dbscan requires eps_m > 0 and min_samples >= 1");
  }
  if (points.empty()) {
    return {};
  }
  if (superpoint_grid_m <= 0.0) {
    const std::vector<std::int64_t> unit_weights(points.size(), 1);
    return run_core_weighted_dbscan(points, unit_weights, eps_m, min_samples);
  }

  struct SuperpointAccum {
    double sum_x = 0.0;
    double sum_y = 0.0;
    std::int64_t weight = 0;
  };

  std::unordered_map<GridCell2D, std::size_t, GridCellHash> cell_to_sp;
  cell_to_sp.reserve(points.size() / 2 + 1);
  std::vector<SuperpointAccum> accums;
  std::vector<std::size_t> member_sp(points.size(), 0);

  for (std::size_t i = 0; i < points.size(); ++i) {
    const GridCell2D key = point_to_cell(points[i], superpoint_grid_m);
    const auto [it, inserted] = cell_to_sp.emplace(key, accums.size());
    if (inserted) {
      accums.push_back({points[i].x, points[i].y, 1});
    } else {
      auto& a = accums[it->second];
      a.sum_x += points[i].x;
      a.sum_y += points[i].y;
      ++a.weight;
    }
    member_sp[i] = it->second;
  }

  std::vector<Point2D> sp_points;
  std::vector<std::int64_t> sp_weights;
  sp_points.reserve(accums.size());
  sp_weights.reserve(accums.size());
  for (const auto& a : accums) {
    const auto w = static_cast<double>(a.weight);
    sp_points.push_back({a.sum_x / w, a.sum_y / w});
    sp_weights.push_back(a.weight);
  }

  auto sp_clustered = run_core_weighted_dbscan(sp_points, sp_weights, eps_m, min_samples);

  DbscanClusterResult out;
  out.labels.resize(points.size(), kDbscanNoise);
  out.is_core.resize(points.size(), 0);
  for (std::size_t i = 0; i < points.size(); ++i) {
    const std::size_t sp_id = member_sp[i];
    out.labels[i] = sp_clustered.labels[sp_id];
    out.is_core[i] = sp_clustered.is_core[sp_id];
  }
  out.cluster_count = sp_clustered.cluster_count;
  out.superpoint_count = static_cast<std::int64_t>(sp_points.size());
  out.radius_queries = sp_clustered.radius_queries;
  return out;
}

}  // namespace roadnet::l1
