#include "bev_perception/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace bev_perception
{
namespace
{
constexpr double kInitialSpeed = 2.0;  // spread of the speed of a new object, m/s
constexpr double kGate = 9.21;         // 99% of a chi-square with two degrees of freedom
constexpr double kGrowth = 2.0;        // a real velocity exceeds this many times the growth
constexpr int kMaxMisses = 2;          // in a row, before an unconfirmed track is dropped
}  // namespace

Tracker::Tracker(const TrackerConfig & config)
: config_(config)
{
  for (const double v : {config.measurement_noise, config.acceleration_noise,
      static_cast<double>(config.min_hits), config.coast_time, config.max_radius,
      config.min_speed})
  {
    if (!std::isfinite(v) || v <= 0.0) {
      throw std::invalid_argument("all tracker parameters must be finite and positive");
    }
  }
}

void Tracker::predict(double dt)
{
  const double q = config_.acceleration_noise * config_.acceleration_noise;
  for (auto & t : tracks_) {
    t.x += t.vx * dt;
    t.y += t.vy * dt;
    t.radius += t.growth * dt;
    t.pp += dt * (2 * t.pv + dt * t.vv) + q * dt * dt * dt * dt / 4;
    t.pv += dt * t.vv + q * dt * dt * dt / 2;
    t.vv += q * dt * dt;
  }
}

void Tracker::correct(Track & t, double x, double y, double radius) const
{
  const double s = t.pp + config_.measurement_noise * config_.measurement_noise;
  const double kp = t.pp / s, kv = t.pv / s;
  const double dx = x - t.x, dy = y - t.y, dr = radius - t.radius;
  t.x += kp * dx;
  t.y += kp * dy;
  t.vx += kv * dx;
  t.vy += kv * dy;
  t.radius += kp * dr;
  t.growth += kv * dr;
  t.vv -= kv * t.pv;
  t.pv -= kp * t.pv;
  t.pp -= kp * t.pp;
}

std::vector<MovingCircle> Tracker::update(
  const std::vector<Object> & objects, const std::optional<Pose> & pose, double stamp)
{
  std::vector<MovingCircle> result;
  if (!pose) {
    for (const auto & object : objects) {
      for (const auto & circle : object.circles) {result.push_back({0, circle, 0.0, 0.0});}
    }
    return result;
  }

  // Forget old tracks before matching: after a long gap they would match anything.
  tracks_.erase(
    std::remove_if(
      tracks_.begin(), tracks_.end(), [&](const Track & t) {
        return stamp - t.last_seen > config_.coast_time;
      }), tracks_.end());
  predict(std::max(stamp - stamp_, 0.0));
  stamp_ = stamp;
  const double c = std::cos(pose->yaw), s = std::sin(pose->yaw);

  // The centre of a wall or of a half-visible object moves with the view, not
  // with the object, so it must not produce a velocity.
  const auto trackable = [this](const Object & o) {
      return !o.cut && o.radius <= config_.max_radius;
    };
  const auto in_odom = [&](const Object & o) {
      return std::pair{pose->x + c * o.x - s * o.y, pose->y + s * o.x + c * o.y};
    };

  // Match the closest pairs first.
  std::vector<std::tuple<double, std::size_t, std::size_t>> pairs;
  for (std::size_t i = 0; i < objects.size(); ++i) {
    if (!trackable(objects[i])) {continue;}
    const auto [x, y] = in_odom(objects[i]);
    for (std::size_t j = 0; j < tracks_.size(); ++j) {
      const auto & t = tracks_[j];
      const double variance = t.pp + config_.measurement_noise * config_.measurement_noise;
      const double distance = ((x - t.x) * (x - t.x) + (y - t.y) * (y - t.y)) / variance;
      if (distance <= kGate) {pairs.emplace_back(distance, i, j);}
    }
  }
  std::sort(pairs.begin(), pairs.end());
  std::vector<std::optional<std::size_t>> match(objects.size());
  std::vector<bool> taken(tracks_.size());
  for (const auto & [distance, i, j] : pairs) {
    if (match[i] || taken[j]) {continue;}
    match[i] = j;
    taken[j] = true;
  }

  const auto emit = [&](const Track * t, const Circle & circle) {
      MovingCircle m{t ? t->id : 0, circle, 0.0, 0.0};
      // When the visible part of an object changes, its centre shifts by about as
      // much as its radius, which is not motion.
      if (t && t->hits >= config_.min_hits && std::hypot(t->vx, t->vy) >=
        std::max(config_.min_speed, kGrowth * std::abs(t->growth)))
      {
        m.vx = c * t->vx + s * t->vy;
        m.vy = -s * t->vx + c * t->vy;
      }
      result.push_back(m);
    };

  for (std::size_t i = 0; i < objects.size(); ++i) {
    const Object & object = objects[i];
    if (trackable(object)) {
      const auto [x, y] = in_odom(object);
      if (match[i]) {
        correct(tracks_[*match[i]], x, y, object.radius);
      } else {
        match[i] = tracks_.size();
        tracks_.push_back(
          {next_id_++, x, y, 0.0, 0.0, config_.measurement_noise * config_.measurement_noise, 0.0,
            kInitialSpeed * kInitialSpeed, object.radius, 0.0, {}, 0, 0, stamp});
      }
      Track & t = tracks_[*match[i]];
      ++t.hits;
      t.misses = 0;
      t.last_seen = stamp;
      t.circles.clear();
      for (const auto & k : object.circles) {
        const double dx = k.x - object.x, dy = k.y - object.y;
        t.circles.push_back({c * dx - s * dy, s * dx + c * dy, k.radius, k.confidence});
      }
    }
    const Track * track = match[i] ? &tracks_[*match[i]] : nullptr;
    for (const auto & circle : object.circles) {emit(track, circle);}
  }

  // A static track inside an object that became untrackable is that object. A
  // moving one is someone who touched it, and keeps its velocity for a moment.
  const auto absorbed = [&](const Track & t) {
      const double dx = t.x - pose->x, dy = t.y - pose->y;
      const double x = c * dx + s * dy, y = -s * dx + c * dy;
      return std::hypot(t.vx, t.vy) < config_.min_speed && std::any_of(
        objects.begin(), objects.end(), [&](const Object & o) {
          return !trackable(o) && std::any_of(
            o.circles.begin(), o.circles.end(), [&](const Circle & k) {
              return std::hypot(k.x - x, k.y - y) <= k.radius;
            });
        });
    };
  tracks_.erase(
    std::remove_if(
      tracks_.begin(), tracks_.end(), [&](Track & t) {
        if (t.last_seen >= stamp) {return false;}
        return (++t.misses > kMaxMisses && t.hits < config_.min_hits) || absorbed(t);
      }), tracks_.end());
  for (const auto & t : tracks_) {
    if (t.last_seen >= stamp || t.hits < config_.min_hits) {continue;}
    for (const auto & k : t.circles) {
      const double dx = t.x + k.x - pose->x, dy = t.y + k.y - pose->y;
      emit(&t, {c * dx + s * dy, -s * dx + c * dy, k.radius, k.confidence});
    }
  }
  return result;
}
}  // namespace bev_perception
