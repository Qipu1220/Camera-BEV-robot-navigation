#include "bev_perception/pose_buffer.hpp"

#include <algorithm>
#include <cmath>

namespace bev_perception
{
namespace
{
constexpr double kKeep = 1.0;         // s
constexpr double kExtrapolate = 0.2;  // s, max_odometry_age of the supervisor
constexpr double kTwoPi = 6.283185307179586;
}  // namespace

void PoseBuffer::add(double stamp, const Pose & pose, double linear, double angular)
{
  if (!std::isfinite(stamp + pose.x + pose.y + pose.yaw + linear + angular)) {return;}
  if (!samples_.empty() && stamp <= samples_.back().stamp) {
    if (samples_.back().stamp - stamp < kKeep) {return;}
    samples_.clear();
  }
  samples_.push_back({stamp, pose, linear, angular});
  while (stamp - samples_.front().stamp > kKeep) {samples_.pop_front();}
}

std::optional<Pose> PoseBuffer::at(double stamp) const
{
  if (samples_.empty() || stamp < samples_.front().stamp) {return std::nullopt;}
  const auto after = std::lower_bound(
    samples_.begin(), samples_.end(), stamp,
    [](const Sample & s, double t) {return s.stamp < t;});
  if (after == samples_.end()) {
    const Sample & last = samples_.back();
    const double dt = stamp - last.stamp;
    if (dt > kExtrapolate) {return std::nullopt;}
    const double heading = last.pose.yaw + last.angular * dt / 2;
    return Pose{last.pose.x + last.linear * dt * std::cos(heading),
      last.pose.y + last.linear * dt * std::sin(heading), last.pose.yaw + last.angular * dt};
  }
  if (after == samples_.begin()) {return after->pose;}
  const Sample & a = *std::prev(after);
  const Sample & b = *after;
  const double f = (stamp - a.stamp) / (b.stamp - a.stamp);
  return Pose{a.pose.x + f * (b.pose.x - a.pose.x), a.pose.y + f * (b.pose.y - a.pose.y),
    a.pose.yaw + f * std::remainder(b.pose.yaw - a.pose.yaw, kTwoPi)};
}
}  // namespace bev_perception
