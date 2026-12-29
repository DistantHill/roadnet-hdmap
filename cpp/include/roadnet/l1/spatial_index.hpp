#pragma once

#include "roadnet/l1/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace roadnet::l1 {

/// Integer 2D grid coordinates `(cell_x, cell_y)`.
struct GridCell2D {
  std::int64_t x = 0;
  std::int64_t y = 0;

  constexpr bool operator==(const GridCell2D& other) const noexcept = default;
};

/// SplitMix64-based hash functor for 2D integer grid coordinates.
struct GridCellHash {
  std::size_t operator()(const GridCell2D& cell) const noexcept;
};

std::int64_t coordinate_to_cell(double coord_m, double cell_size_m);
GridCell2D point_to_cell(Point2D p, double cell_size_m);

/// Amanatides-Woo 2D DDA grid traversal visiting every square cell pierced by segment `[from, to]`.
template <typename Visitor>
void traverse_segment_grid_cells(Point2D from, Point2D to, double cell_size_m, Visitor&& visitor) {
  std::int64_t cx = coordinate_to_cell(from.x, cell_size_m);
  std::int64_t cy = coordinate_to_cell(from.y, cell_size_m);
  const std::int64_t end_x = coordinate_to_cell(to.x, cell_size_m);
  const std::int64_t end_y = coordinate_to_cell(to.y, cell_size_m);
  visitor(cx, cy);
  if (cx == end_x && cy == end_y) {
    return;
  }

  const double dx = to.x - from.x;
  const double dy = to.y - from.y;
  const std::int64_t step_x = (dx > 0.0) ? 1 : ((dx < 0.0) ? -1 : 0);
  const std::int64_t step_y = (dy > 0.0) ? 1 : ((dy < 0.0) ? -1 : 0);

  double t_max_x = std::numeric_limits<double>::infinity();
  double t_delta_x = std::numeric_limits<double>::infinity();
  if (step_x > 0) {
    t_max_x = ((static_cast<double>(cx) + 1.0) * cell_size_m - from.x) / dx;
    t_delta_x = cell_size_m / dx;
  } else if (step_x < 0) {
    t_max_x = (static_cast<double>(cx) * cell_size_m - from.x) / dx;
    t_delta_x = -cell_size_m / dx;
  }

  double t_max_y = std::numeric_limits<double>::infinity();
  double t_delta_y = std::numeric_limits<double>::infinity();
  if (step_y > 0) {
    t_max_y = ((static_cast<double>(cy) + 1.0) * cell_size_m - from.y) / dy;
    t_delta_y = cell_size_m / dy;
  } else if (step_y < 0) {
    t_max_y = (static_cast<double>(cy) * cell_size_m - from.y) / dy;
    t_delta_y = -cell_size_m / dy;
  }

  const double manhattan_span =
      std::abs(static_cast<double>(end_x) - static_cast<double>(cx)) +
      std::abs(static_cast<double>(end_y) - static_cast<double>(cy));
  const std::int64_t max_steps =
      (manhattan_span > 4096.0) ? 4096 : (static_cast<std::int64_t>(manhattan_span) + 2);

  for (std::int64_t step = 0; step < max_steps && (cx != end_x || cy != end_y); ++step) {
    if (t_max_x < t_max_y) {
      if (cx == end_x && step_y != 0) {
        cy += step_y;
        t_max_y += t_delta_y;
      } else {
        cx += step_x;
        t_max_x += t_delta_x;
      }
    } else if (t_max_y < t_max_x) {
      if (cy == end_y && step_x != 0) {
        cx += step_x;
        t_max_x += t_delta_x;
      } else {
        cy += step_y;
        t_max_y += t_delta_y;
      }
    } else {
      if (cx != end_x) {
        cx += step_x;
        t_max_x += t_delta_x;
      }
      if (cy != end_y) {
        cy += step_y;
        t_max_y += t_delta_y;
      }
    }
    visitor(cx, cy);
  }
  if (cx != end_x || cy != end_y) {
    visitor(end_x, end_y);
  }
}

/// O(D) -> O(1) directional spatial saturation filter (`cell_size_m x num_dir_bins`, cap `K`).
/// Bounds per-(cell, direction) distinct vehicle density to `max_vehicles` while retaining 100%
/// of low-volume rural branches (`<= K` vehicles).
class DirectionalSaturationGrid {
 public:
  DirectionalSaturationGrid(double cell_size_m, std::int64_t num_dir_bins,
                            std::int64_t max_vehicles);

  /// Admits segment `[from, to]` iff at least one pierced `(cell_x, cell_y, dir_bin)` voxel
  /// holds fewer than `max_vehicles` distinct vehicles.
  bool try_admit_segment(Point2D from, Point2D to, double heading_rad, std::int64_t vehicle_id);

  std::size_t voxel_count() const noexcept { return buckets_.size(); }

 private:
  struct VoxelKey {
    std::int64_t cx = 0;
    std::int64_t cy = 0;
    std::int32_t dir_bin = 0;
    constexpr bool operator==(const VoxelKey& other) const noexcept = default;
  };

  struct VoxelKeyHash {
    std::size_t operator()(const VoxelKey& key) const noexcept;
  };

  struct VoxelBucket {
    static constexpr std::uint8_t kInlineCap = 12;
    std::uint8_t inline_count = 0;
    std::array<std::int64_t, kInlineCap> inline_vehicles{};
    std::vector<std::int64_t> overflow_vehicles{};

    std::int64_t size() const noexcept {
      return static_cast<std::int64_t>(inline_count) +
             static_cast<std::int64_t>(overflow_vehicles.size());
    }
    bool contains(std::int64_t vehicle_id) const noexcept;
    void insert(std::int64_t vehicle_id);
  };

  std::int32_t heading_to_bin(double heading_rad) const noexcept;

  double cell_size_m_ = 10.0;
  std::int64_t num_dir_bins_ = 12;
  std::int64_t max_vehicles_ = 12;
  std::unordered_map<VoxelKey, VoxelBucket, VoxelKeyHash> buckets_{};
  std::vector<VoxelKey> scratch_voxels_{};
};

/// Cache-friendly flat AABB BVH with 36-bit directional occupancy bitmasks (10-degree bins).
/// Zero raw pointers; prunes entire subtrees in O(1) when:
/// 1) `node.max_item_index <= query_index` (canonical upper-triangular pair scan),
/// 2) `(node.direction_mask & compatible_mask) == 0` (no segment in subtree can cross at >= min_angle),
/// 3) `!node.bounds.overlaps(query_bounds)`.
class FlatAabbTree {
 public:
  static constexpr std::size_t kDirectionBuckets = 36;
  static constexpr std::size_t kLeafCapacity = 16;

  struct Item {
    BoundingBox2D bounds{};
    double heading_rad = 0.0;
  };

  struct Node {
    BoundingBox2D bounds{};
    std::size_t begin = 0;
    std::size_t end = 0;
    std::size_t max_item_index = 0;
    std::uint64_t direction_mask = 0;
    int left = -1;
    int right = -1;
  };

  FlatAabbTree() = default;
  explicit FlatAabbTree(const std::vector<Item>& items);

  void build(const std::vector<Item>& items);

  bool empty() const noexcept { return nodes_.empty(); }
  std::size_t node_count() const noexcept { return nodes_.size(); }

  static std::size_t direction_bucket(double heading_rad) noexcept;
  static std::uint64_t compatible_direction_mask(double heading_rad, double min_crossing_angle_rad,
                                                 std::int64_t* compatible_buckets_out = nullptr) noexcept;

  /// Upper-triangular directional crossing query (`candidate_index > query_index`).
  template <typename Visitor>
  void query_upper_directional(std::size_t query_index, const BoundingBox2D& query_bounds,
                               std::uint64_t compatible_mask, std::vector<int>& traversal_stack,
                               std::int64_t& node_visits, Visitor&& on_hit) const {
    if (nodes_.empty()) {
      return;
    }
    traversal_stack.clear();
    traversal_stack.push_back(0);
    while (!traversal_stack.empty()) {
      const int node_idx = traversal_stack.back();
      traversal_stack.pop_back();
      ++node_visits;
      const Node& node = nodes_[static_cast<std::size_t>(node_idx)];
      if (node.max_item_index <= query_index ||
          (node.direction_mask & compatible_mask) == 0ULL ||
          !query_bounds.overlaps(node.bounds)) {
        continue;
      }
      if (node.left >= 0) {
        traversal_stack.push_back(node.right);
        traversal_stack.push_back(node.left);
        continue;
      }
      for (std::size_t k = node.begin; k < node.end; ++k) {
        const std::size_t candidate_idx = item_indices_[k];
        if (candidate_idx > query_index && query_bounds.overlaps(item_bounds_[candidate_idx])) {
          on_hit(candidate_idx);
        }
      }
    }
  }

  /// General axis-aligned bounding-box overlap query.
  template <typename Visitor>
  void query_box(const BoundingBox2D& query_bounds, std::int64_t& node_visits,
                 Visitor&& on_hit) const {
    if (nodes_.empty()) {
      return;
    }
    std::vector<int> stack{0};
    while (!stack.empty()) {
      const int node_idx = stack.back();
      stack.pop_back();
      ++node_visits;
      const Node& node = nodes_[static_cast<std::size_t>(node_idx)];
      if (!query_bounds.overlaps(node.bounds)) {
        continue;
      }
      if (node.left >= 0) {
        stack.push_back(node.right);
        stack.push_back(node.left);
        continue;
      }
      for (std::size_t k = node.begin; k < node.end; ++k) {
        const std::size_t candidate_idx = item_indices_[k];
        if (query_bounds.overlaps(item_bounds_[candidate_idx])) {
          on_hit(candidate_idx);
        }
      }
    }
  }

 private:
  int build_recursive(const std::vector<Item>& items, std::size_t begin, std::size_t end);

  std::vector<std::size_t> item_indices_{};
  std::vector<BoundingBox2D> item_bounds_{};
  std::vector<Node> nodes_{};
};

/// Uniform 2D spatial grid hash supporting exact Euclidean radius & bounding-box queries.
class SpatialGrid2D {
 public:
  explicit SpatialGrid2D(double cell_size_m = 15.0);

  void reset(double cell_size_m);
  void clear() noexcept { cells_.clear(); }
  double cell_size_m() const noexcept { return cell_size_m_; }

  void insert(Point2D p, std::size_t item_index);

  /// Visits all indexed items within exact Euclidean distance `<= radius_m` of `center`.
  template <typename PointAccessor, typename Visitor>
  void query_radius(Point2D center, double radius_m, PointAccessor&& get_point,
                    Visitor&& on_hit) const {
    const std::int64_t gx0 = coordinate_to_cell(center.x - radius_m, cell_size_m_);
    const std::int64_t gx1 = coordinate_to_cell(center.x + radius_m, cell_size_m_);
    const std::int64_t gy0 = coordinate_to_cell(center.y - radius_m, cell_size_m_);
    const std::int64_t gy1 = coordinate_to_cell(center.y + radius_m, cell_size_m_);
    const double r2 = radius_m * radius_m;
    for (std::int64_t gx = gx0; gx <= gx1; ++gx) {
      for (std::int64_t gy = gy0; gy <= gy1; ++gy) {
        const auto found = cells_.find({gx, gy});
        if (found == cells_.end()) {
          continue;
        }
        for (const std::size_t idx : found->second) {
          const Point2D q = get_point(idx);
          const double dx = q.x - center.x;
          const double dy = q.y - center.y;
          if (dx * dx + dy * dy <= r2) {
            on_hit(idx);
          }
        }
      }
    }
  }

  /// Visits all items stored in cells overlapping `box` (coarse cell filter).
  template <typename Visitor>
  void query_box_cells(const BoundingBox2D& box, Visitor&& on_hit) const {
    if (!box.is_valid()) {
      return;
    }
    const std::int64_t gx0 = coordinate_to_cell(box.min_x, cell_size_m_);
    const std::int64_t gx1 = coordinate_to_cell(box.max_x, cell_size_m_);
    const std::int64_t gy0 = coordinate_to_cell(box.min_y, cell_size_m_);
    const std::int64_t gy1 = coordinate_to_cell(box.max_y, cell_size_m_);
    for (std::int64_t gx = gx0; gx <= gx1; ++gx) {
      for (std::int64_t gy = gy0; gy <= gy1; ++gy) {
        const auto found = cells_.find({gx, gy});
        if (found == cells_.end()) {
          continue;
        }
        for (const std::size_t idx : found->second) {
          on_hit(idx);
        }
      }
    }
  }

 private:
  double cell_size_m_ = 15.0;
  std::unordered_map<GridCell2D, std::vector<std::size_t>, GridCellHash> cells_{};
};

inline constexpr std::size_t kDbscanNoise = std::numeric_limits<std::size_t>::max();

struct DbscanClusterResult {
  std::vector<std::size_t> labels{};
  std::vector<std::uint8_t> is_core{};
  std::int64_t cluster_count = 0;
  std::int64_t superpoint_count = 0;
  std::int64_t radius_queries = 0;
};

/// Canonical-order DBSCAN (`border_points_are_noise = false`, exact `dist^2 <= eps^2`)
/// with optional `superpoint_grid_m` (e.g., 2.0 m) weighted superpoint pre-aggregation.
DbscanClusterResult run_weighted_dbscan(const std::vector<Point2D>& points, double eps_m,
                                        std::int64_t min_samples, double superpoint_grid_m = 0.0);

}  // namespace roadnet::l1
