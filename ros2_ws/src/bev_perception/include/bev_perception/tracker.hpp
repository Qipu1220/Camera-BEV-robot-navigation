#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "bev_perception/pose_buffer.hpp"
#include "bev_perception/postprocess.hpp"

namespace bev_perception
{
struct TrackerConfig
{
  double measurement_noise{0.1};   // of an object centre, m
  double acceleration_noise{2.0};  // how fast objects change velocity, m/s^2
  int min_hits{3};                 // detections before a velocity is trusted
  double coast_time{0.5};          // keep a lost object for this long, s
  double max_radius{2.0};          // larger objects, such as walls, are static, m
  double min_speed{0.15};          // slower than this counts as static, m/s
};

/// A circle in base_link with its velocity over ground, in the same axes.
struct MovingCircle
{
  std::uint32_t id;  // shared by all circles of one object; 0 if not tracked
  Circle circle;
  double vx, vy;
};

/// Estimates object velocities with one constant-velocity Kalman filter each.
/// Tracks live in the odometry frame, so the motion of the robot cancels out.
class Tracker
{
public:
  /// Throws std::invalid_argument if a parameter is not positive.
  explicit Tracker(const TrackerConfig & config);

  /// `objects` were seen at `stamp` (seconds) from `pose`. Returns all of
  /// them, plus confirmed tracks that were lost less than `coast_time` ago.
  /// Without a pose every velocity is zero, but tracks survive a short gap.
  std::vector<MovingCircle> update(
    const std::vector<Object> & objects, const std::optional<Pose> & pose, double stamp);

private:
  struct Track
  {
    std::uint32_t id;
    double x, y, vx, vy;
    double pp, pv, vv;  // covariance of position and velocity, equal for x and y
    double radius, growth;  // filtered like the position; growth in m/s
    std::vector<Circle> circles;  // relative to (x, y), axes of the odometry frame
    int hits, misses;
    double last_seen;
  };

  void predict(double dt);
  void correct(Track & track, double x, double y, double radius) const;

  TrackerConfig config_;
  std::vector<Track> tracks_;
  double stamp_{0.0};
  std::uint32_t next_id_{1};
};
}  // namespace bev_perception
