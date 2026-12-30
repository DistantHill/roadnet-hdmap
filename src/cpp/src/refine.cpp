#include "roadnet/l1/stages.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace roadnet::l1 {
namespace {

struct WorkingPoint {
  std::int64_t source_id = 0;
  std::int64_t vehicle_id = 0;
  std::int64_t subtrack_id = 0;
  double timestamp_s = 0.0;
  double x = 0.0;
  double y = 0.0;
  std::optional<double> speed_mps{};
  std::optional<double> heading_rad{};
  double quality = 1.0;
  std::uint32_t flags = kFlagNone;
  bool is_synthetic = false;
};

bool is_preferred_duplicate(const WorkingPoint& a, const WorkingPoint& b) noexcept {
  if (a.quality != b.quality) {
    return a.quality > b.quality;
  }
  return std::tie(a.x, a.y, a.source_id) < std::tie(b.x, b.y, b.source_id);
}

}  // namespace

RefineOutput RefineStage::run(std::span<const RawGpsPoint> raw_points, const RefineConfig& config,
                              StageMetrics* metrics) {
  if (config.max_gap_s <= 0.0 || config.max_speed_mps <= 0.0 || config.stop_radius_m < 0.0 ||
      config.stop_min_duration_s <= 0.0) {
    throw std::invalid_argument("RefineStage requires positive kinematic thresholds");
  }

  const auto start_clock = std::chrono::steady_clock::now();
  RefineOutput out;

  std::vector<WorkingPoint> ordered;
  ordered.reserve(raw_points.size());
  std::int64_t auto_id = 0;
  for (const auto& rp : raw_points) {
    ++auto_id;
    if (rp.vehicle_id <= 0 || !std::isfinite(rp.timestamp_s) || !std::isfinite(rp.x) ||
        !std::isfinite(rp.y) || !std::isfinite(rp.quality)) {
      continue;
    }
    WorkingPoint wp;
    wp.source_id = (rp.point_id > 0) ? rp.point_id : auto_id;
    wp.vehicle_id = rp.vehicle_id;
    wp.timestamp_s = rp.timestamp_s;
    wp.x = rp.x;
    wp.y = rp.y;
    wp.speed_mps = rp.speed_mps;
    wp.heading_rad = rp.heading_rad;
    wp.quality = rp.quality;
    ordered.push_back(wp);
  }

  std::sort(ordered.begin(), ordered.end(), [](const WorkingPoint& a, const WorkingPoint& b) {
    return std::tie(a.vehicle_id, a.timestamp_s, a.source_id) <
           std::tie(b.vehicle_id, b.timestamp_s, b.source_id);
  });

  std::int64_t subtrack_id = 0;
  std::int64_t sequence = 0;
  std::int64_t duplicate_count = 0;
  std::int64_t gap_splits = 0;
  std::int64_t jump_splits = 0;
  std::int64_t stop_dropped = 0;
  std::int64_t orthogonal_inserted = 0;

  std::optional<WorkingPoint> last_emitted;
  std::int64_t last_point_id = 0;

  auto emit_final_point = [&](const WorkingPoint& rec) {
    const bool is_split = !last_emitted.has_value() || last_emitted->subtrack_id != rec.subtrack_id;
    if (is_split) {
      sequence = 0;
    }
    const std::int64_t point_id = static_cast<std::int64_t>(out.points.size()) + 1;
    out.points.push_back(RefinedPoint{
        .point_id = point_id,
        .vehicle_id = rec.vehicle_id,
        .subtrack_id = rec.subtrack_id,
        .sequence_in_subtrack = sequence++,
        .timestamp_s = rec.timestamp_s,
        .position = {rec.x, rec.y},
        .speed_mps = rec.speed_mps,
        .heading_rad = rec.heading_rad,
        .quality = rec.quality,
        .quality_flags = rec.flags,
        .is_synthetic = rec.is_synthetic,
    });

    if (!is_split) {
      const Point2D p0{last_emitted->x, last_emitted->y};
      const Point2D p1{rec.x, rec.y};
      const double seg_len = distance(p0, p1);
      if (seg_len > 0.0) {
        const std::int64_t seg_id = static_cast<std::int64_t>(out.segments.size()) + 1;
        const double heading = normalize_angle_2pi(std::atan2(p1.y - p0.y, p1.x - p0.x));
        out.segments.push_back(TrackSegment{
            .segment_id = seg_id,
            .vehicle_id = rec.vehicle_id,
            .subtrack_id = rec.subtrack_id,
            .from_point_id = last_point_id,
            .to_point_id = point_id,
            .from = p0,
            .to = p1,
            .bbox = BoundingBox2D::from_segment(p0, p1),
            .length_m = seg_len,
            .heading_rad = heading,
            .quality_flags = last_emitted->flags | rec.flags,
        });
      }
    }
    last_emitted = rec;
    last_point_id = point_id;
  };

  std::optional<WorkingPoint> prev_obs;
  std::optional<double> prev_incoming_heading;

  auto route_point = [&](const WorkingPoint& rec, const std::optional<WorkingPoint>& next_obs) {
    if (config.enable_orthogonal_insert && prev_obs.has_value() &&
        prev_obs->subtrack_id == rec.subtrack_id) {
      const auto& a = *prev_obs;
      auto h_first = a.heading_rad;
      auto h_second = rec.heading_rad;
      bool estimated = false;
      if (!config.require_observed_heading) {
        if (!h_first.has_value() && prev_incoming_heading.has_value()) {
          h_first = prev_incoming_heading;
          estimated = true;
        }
        if (!h_second.has_value() && next_obs.has_value() &&
            next_obs->subtrack_id == rec.subtrack_id &&
            std::hypot(next_obs->x - rec.x, next_obs->y - rec.y) > 0.0) {
          h_second = std::atan2(next_obs->y - rec.y, next_obs->x - rec.x);
          estimated = true;
        }
      }
      if (h_first.has_value() && h_second.has_value()) {
        const double delta_deg =
            std::abs(std::atan2(std::sin(*h_second - *h_first), std::cos(*h_second - *h_first))) *
            kRadToDeg;
        const double dt = rec.timestamp_s - a.timestamp_s;
        const double ax = std::cos(*h_first);
        const double ay = std::sin(*h_first);
        const double bx = std::cos(*h_second);
        const double by = std::sin(*h_second);
        const double det = ax * by - ay * bx;
        if (delta_deg >= config.orthogonal_heading_min_deg &&
            delta_deg <= config.orthogonal_heading_max_deg && dt > 0.0 &&
            dt <= config.orthogonal_max_gap_s && std::abs(det) > 1e-12) {
          const double rx = rec.x - a.x;
          const double ry = rec.y - a.y;
          const double forward = (rx * by - ry * bx) / det;
          const double backward = (ax * ry - ay * rx) / det;
          if (forward > 1e-9 && backward > 1e-9 && forward <= config.orthogonal_max_extension_m &&
              backward <= config.orthogonal_max_extension_m) {
            const double ratio = forward / (forward + backward);
            const double t_mid = a.timestamp_s + dt * ratio;
            if (t_mid > a.timestamp_s && t_mid < rec.timestamp_s) {
              WorkingPoint syn = a;
              syn.x = a.x + forward * ax;
              syn.y = a.y + forward * ay;
              syn.timestamp_s = t_mid;
              syn.speed_mps = (forward + backward) / dt;
              syn.heading_rad = std::nullopt;
              syn.quality = std::min(a.quality, rec.quality);
              syn.flags = a.flags | rec.flags | kFlagSyntheticCorner |
                          (estimated ? kFlagEstimatedHeading : 0u);
              syn.is_synthetic = true;
              if (std::isfinite(syn.x) && std::isfinite(syn.y)) {
                emit_final_point(syn);
                ++orthogonal_inserted;
              }
            }
          }
        }
      }
    }

    std::optional<double> incoming;
    if (prev_obs.has_value() && prev_obs->subtrack_id == rec.subtrack_id &&
        std::hypot(rec.x - prev_obs->x, rec.y - prev_obs->y) > 0.0) {
      incoming = std::atan2(rec.y - prev_obs->y, rec.x - prev_obs->x);
    }
    emit_final_point(rec);
    prev_obs = rec;
    prev_incoming_heading = incoming;
  };

  std::optional<WorkingPoint> route_pending;
  auto push_to_router = [&](WorkingPoint rec) {
    if (route_pending.has_value()) {
      route_point(*route_pending, rec);
    }
    route_pending = std::move(rec);
  };

  std::vector<WorkingPoint> stop_episode;
  bool stop_confirmed = false;
  auto flush_stop_episode = [&]() {
    if (stop_episode.empty()) {
      return;
    }
    if (stop_confirmed) {
      auto first = stop_episode.front();
      auto last = stop_episode.back();
      first.flags |= kFlagSampledStay;
      last.flags |= kFlagSampledStay;
      push_to_router(first);
      if (stop_episode.size() > 1) {
        push_to_router(last);
      }
      stop_dropped += std::max<std::int64_t>(0, static_cast<std::int64_t>(stop_episode.size()) - 2);
    } else {
      for (const auto& ep_pt : stop_episode) {
        push_to_router(ep_pt);
      }
    }
    stop_episode.clear();
    stop_confirmed = false;
  };

  std::optional<WorkingPoint> prior_raw;
  std::optional<WorkingPoint> stay_anchor;

  auto accept_deduplicated = [&](WorkingPoint rec) {
    bool split = !prior_raw.has_value() || prior_raw->vehicle_id != rec.vehicle_id;
    if (!split) {
      const double dt = rec.timestamp_s - prior_raw->timestamp_s;
      const double dist = std::hypot(rec.x - prior_raw->x, rec.y - prior_raw->y);
      if (dt > config.max_gap_s) {
        split = true;
        ++gap_splits;
        rec.flags |= kFlagTimeGapSplit;
      } else if (dt > 0.0 && (dist / dt) > config.max_speed_mps) {
        split = true;
        ++jump_splits;
        rec.flags |= kFlagSpeedJumpSplit;
      }
    }
    if (split) {
      ++subtrack_id;
      stay_anchor.reset();
    }
    rec.subtrack_id = subtrack_id;

    if (!stay_anchor.has_value() ||
        std::hypot(rec.x - stay_anchor->x, rec.y - stay_anchor->y) > config.stop_radius_m) {
      stay_anchor = rec;
    } else if ((rec.timestamp_s - stay_anchor->timestamp_s) >= config.stop_min_duration_s) {
      rec.flags |= kFlagSampledStay;
    }
    prior_raw = rec;

    if (!config.compress_stops) {
      push_to_router(std::move(rec));
      return;
    }

    if (!stop_episode.empty() &&
        (stop_episode.front().subtrack_id != rec.subtrack_id ||
         std::hypot(rec.x - stop_episode.front().x, rec.y - stop_episode.front().y) >
             config.stop_radius_m)) {
      flush_stop_episode();
    }
    stop_episode.push_back(std::move(rec));
    if (!stop_confirmed &&
        (stop_episode.back().timestamp_s - stop_episode.front().timestamp_s) >=
            config.stop_min_duration_s) {
      stop_confirmed = true;
    }
  };

  std::optional<WorkingPoint> selected;
  for (const auto& wp : ordered) {
    if (selected.has_value() &&
        (selected->vehicle_id != wp.vehicle_id || selected->timestamp_s != wp.timestamp_s)) {
      accept_deduplicated(std::move(*selected));
      selected.reset();
    }
    if (!selected.has_value()) {
      selected = wp;
    } else {
      if (is_preferred_duplicate(wp, *selected)) {
        selected = wp;
      }
      selected->flags |= kFlagDuplicateTimestamp;
      ++duplicate_count;
    }
  }
  if (selected.has_value()) {
    accept_deduplicated(std::move(*selected));
  }
  if (config.compress_stops) {
    flush_stop_episode();
  }
  if (route_pending.has_value()) {
    route_point(*route_pending, std::nullopt);
  }

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_clock)
          .count();
  if (metrics != nullptr) {
    metrics->input_points = static_cast<std::int64_t>(raw_points.size());
    metrics->refined_points = static_cast<std::int64_t>(out.points.size());
    metrics->track_segments = static_cast<std::int64_t>(out.segments.size());
    metrics->subtrack_count = subtrack_id;
    metrics->duplicate_timestamps = duplicate_count;
    metrics->gap_splits = gap_splits;
    metrics->speed_jump_splits = jump_splits;
    metrics->compressed_stop_points = stop_dropped;
    metrics->orthogonal_inserted_points = orthogonal_inserted;
    metrics->refine_ms = elapsed_ms;
  }
  return out;
}

}  // namespace roadnet::l1
