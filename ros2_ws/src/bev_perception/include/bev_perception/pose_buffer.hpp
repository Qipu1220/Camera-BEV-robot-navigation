#pragma once

#include <deque>
#include <optional>

namespace bev_perception
{
struct Pose {double x, y, yaw;};

/// Recent odometry, to look up where the robot was when an image was taken.
class PoseBuffer
{
public:
  /// `linear` and `angular` are the measured velocity. Ignores non-finite and
  /// out-of-order samples; starts over if the clock jumps back.
  void add(double stamp, const Pose & pose, double linear, double angular);
  /// Interpolates, or extrapolates up to 0.1 s past the newest sample.
  std::optional<Pose> at(double stamp) const;

private:
  struct Sample {double stamp; Pose pose; double linear, angular;};
  std::deque<Sample> samples_;
};
}  // namespace bev_perception
