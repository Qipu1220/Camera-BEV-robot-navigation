// When to record: which decisions start a recording, how long it lasts, and the
// messages kept from before it. Free of ROS nodes and files.
#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <optional>
#include <stdexcept>
#include <utility>

#include "robot_interfaces/msg/safety_status.hpp"
#include "robot_interfaces/msg/supervisor_tick.hpp"

namespace stop_events
{

/// True for the decision that turns motion into a stop.
class StopDetector
{
public:
  bool operator()(const robot_interfaces::msg::SupervisorTick & tick)
  {
    constexpr double kStanding = 0.05;  // m/s and rad/s
    const bool stop = tick.action == robot_interfaces::msg::SafetyStatus::STOP;
    // At a goal the planner falls silent while the robot stands: nothing happened.
    // The same silence while driving is a fault.
    const bool idle = tick.reason == "COMMAND_STALE" &&
      std::abs(tick.odometry_linear) < kStanding && std::abs(tick.odometry_angular) < kStanding;
    const bool event = stop && was_moving_ && !idle;
    was_moving_ = !stop;
    return event;
  }

private:
  bool was_moving_{false};  // a supervisor that starts up in STOP is no event
};

/// Times are monotonic seconds.
class EventWindow
{
public:
  EventWindow(double after, double max_duration)
  : after_(after), max_duration_(max_duration)
  {
    if (!(after > 0.0) || !(max_duration >= after)) {
      throw std::invalid_argument("0 < after <= max_duration is required");
    }
  }

  /// Returns true if a new recording starts; during one, a stop only extends it.
  bool stop(double now)
  {
    const bool starts = !active();
    if (starts) {start_ = now;}
    end_ = std::min(now + after_, *start_ + max_duration_);
    return starts;
  }

  bool active() const {return start_.has_value();}

  /// Returns true once, when the recording is over.
  bool finish(double now)
  {
    if (!active() || now < end_) {return false;}
    start_.reset();
    return true;
  }

private:
  double after_;
  double max_duration_;
  std::optional<double> start_;
  double end_{0.0};
};

/// The messages of the last `duration` seconds.
template<typename T>
class History
{
public:
  explicit History(double duration)
  : duration_(duration)
  {
    if (!(duration >= 0.0) || std::isinf(duration)) {
      throw std::invalid_argument("the time before a stop must be finite and not negative");
    }
  }

  void push(double now, T item)
  {
    items_.emplace_back(now, std::move(item));
    while (items_.front().first < now - duration_) {items_.pop_front();}
  }

  const std::deque<std::pair<double, T>> & items() const {return items_;}

private:
  double duration_;
  std::deque<std::pair<double, T>> items_;
};

}  // namespace stop_events
