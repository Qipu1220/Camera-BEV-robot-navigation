#include "safety_supervisor/supervisor.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>

namespace safety_supervisor
{
namespace
{
constexpr double kStep = 0.05;       // rollout step, s
constexpr double kMoving = 1e-3;     // below this a velocity counts as zero
constexpr double kApproach = 1e-3;   // clearance loss that counts as approaching, m
constexpr double kMinSlowScale = 0.2;
constexpr double kReleaseTtc = 0.3;   // extra TTC required to leave STOP, s

bool finite(const Twist & t)
{
  return std::isfinite(t.linear) && std::isfinite(t.angular);
}

bool valid(const Perception & p)
{
  return std::all_of(
    p.obstacles.begin(), p.obstacles.end(), [](const Obstacle & o) {
      return std::isfinite(o.x) && std::isfinite(o.y) && std::isfinite(o.vx) &&
             std::isfinite(o.vy) && std::isfinite(o.radius) && o.radius >= 0.0;
    });
}

template<typename T>
bool fresh(const Aged<T> & input, double max_age)
{
  // The negated form also rejects a NaN age; a negative age is a clock fault.
  return input.value && input.age >= 0.0 && input.age <= max_age;
}

Decision stop(const std::string & reason, std::optional<double> ttc = std::nullopt)
{
  return {Action::Stop, reason, Twist{}, ttc};
}

/// Distance from the robot footprint to the obstacle edge after `t` seconds.
double clearance(const Config & c, const Twist & twist, const Obstacle & o, double t)
{
  const double heading = twist.angular * t;
  double rx = twist.linear * t;
  double ry = 0.0;
  if (std::abs(twist.angular) > 1e-6) {
    const double turn_radius = twist.linear / twist.angular;
    rx = turn_radius * std::sin(heading);
    ry = turn_radius * (1.0 - std::cos(heading));
  }
  const double dx = o.x + o.vx * t - rx;
  const double dy = o.y + o.vy * t - ry;
  const double local_x = std::cos(heading) * dx + std::sin(heading) * dy;
  const double local_y = -std::sin(heading) * dx + std::cos(heading) * dy;
  const double gap_x = std::max(std::abs(local_x) - c.half_length, 0.0);
  const double gap_y = std::max(std::abs(local_y) - c.half_width, 0.0);
  return std::hypot(gap_x, gap_y) - o.radius;
}
}  // namespace

std::optional<double> time_to_collision(
  const Config & config, const Twist & twist, const Perception & perception,
  double perception_age, double horizon)
{
  std::optional<double> earliest;
  const int steps = static_cast<int>(std::ceil((horizon + perception_age) / kStep));
  for (const auto & obstacle : perception.obstacles) {
    const double initial = clearance(config, twist, obstacle, 0.0);
    for (int i = 0; i <= steps; ++i) {
      const double t = i * kStep;  // measured from the capture time
      const double gap = clearance(config, twist, obstacle, t);
      // Inside the margin, moving away is allowed; otherwise the robot could
      // never leave a tight spot. Contact is never allowed.
      const bool violated =
        gap <= 0.0 || (gap < config.margin && gap < initial - kApproach);
      if (violated) {
        const double ttc = std::max(0.0, t - perception_age);
        earliest = earliest ? std::min(*earliest, ttc) : ttc;
        break;
      }
    }
  }
  return earliest;
}

Supervisor::Supervisor(const Config & config, std::optional<double> last_stop)
: config_(config), last_stop_(last_stop)
{
  for (const double v : {config.half_length, config.half_width, config.margin,
      config.max_linear, config.max_angular, config.max_decel, config.reaction_time,
      config.slow_ttc, config.degraded_linear, config.max_command_age,
      config.max_perception_age, config.max_odometry_age, config.clear_hold})
  {
    if (!std::isfinite(v) || v <= 0.0) {
      throw std::invalid_argument("all safety parameters must be finite and positive");
    }
  }
  if (config.slow_ttc <= config.reaction_time + config.max_linear / config.max_decel) {
    throw std::invalid_argument("slow_ttc must exceed the stopping time at max_linear");
  }
}

Decision Supervisor::evaluate(const Inputs & in) const
{
  if (!fresh(in.command, config_.max_command_age)) {return stop("COMMAND_STALE");}
  if (!finite(*in.command.value)) {return stop("COMMAND_INVALID");}
  if (!fresh(in.odometry, config_.max_odometry_age)) {return stop("ODOMETRY_STALE");}
  if (!finite(*in.odometry.value)) {return stop("ODOMETRY_INVALID");}
  if (!fresh(in.perception, config_.max_perception_age)) {return stop("PERCEPTION_STALE");}
  if (!valid(*in.perception.value)) {return stop("PERCEPTION_INVALID");}

  const Perception & seen = *in.perception.value;
  const Twist & measured = *in.odometry.value;
  Twist command = *in.command.value;
  command.linear = std::clamp(command.linear, -config_.max_linear, config_.max_linear);
  command.angular = std::clamp(command.angular, -config_.max_angular, config_.max_angular);

  const bool turning = std::abs(command.angular) > kMoving;
  if ((command.linear > kMoving && !seen.front) ||
    (command.linear < -kMoving && !seen.rear) ||
    (turning && !(seen.left && seen.right)))
  {
    return stop("BLIND_DIRECTION");
  }

  Decision decision{Action::Go, "CLEAR", command, std::nullopt};
  if (!(seen.front && seen.rear && seen.left && seen.right)) {
    decision.action = Action::Slow;
    decision.reason = "SECTOR_BLIND";
    // Scale both axes so the commanded curvature is preserved.
    const double speed = std::abs(command.linear);
    if (speed > config_.degraded_linear) {
      const double scale = config_.degraded_linear / speed;
      decision.output = {command.linear * scale, command.angular * scale};
    }
  }

  // Check the motion that was asked for and the motion actually happening.
  const double age = in.perception.age;
  auto ttc = time_to_collision(config_, command, seen, age, config_.slow_ttc);
  const auto measured_ttc = time_to_collision(config_, measured, seen, age, config_.slow_ttc);
  if (measured_ttc && (!ttc || *measured_ttc < *ttc)) {ttc = measured_ttc;}
  decision.time_to_collision = ttc;

  const double speed = std::max(std::abs(command.linear), std::abs(measured.linear));
  const double stopping_time = config_.reaction_time + speed / config_.max_decel;
  // Hysteresis: leaving STOP needs more room than staying in motion.
  const double threshold = stopping_time + (last_stop_ ? kReleaseTtc : 0.0);
  if (ttc && *ttc <= threshold) {return stop("OBSTACLE", ttc);}
  // Someone who walks ahead can stop at any moment, so always keep the stopping
  // distance that a static obstacle would need.
  Perception halted = seen;
  for (auto & o : halted.obstacles) {o.vx = o.vy = 0.0;}
  for (const Twist & twist : {command, measured}) {
    const auto halted_ttc = time_to_collision(config_, twist, halted, age, threshold);
    if (halted_ttc && *halted_ttc <= threshold) {return stop("OBSTACLE", halted_ttc);}
  }
  if (!ttc) {return decision;}
  if (*ttc < config_.slow_ttc) {
    const double scale = std::clamp(
      (*ttc - stopping_time) / (config_.slow_ttc - stopping_time), kMinSlowScale, 1.0);
    const Twist slowed{command.linear * scale, command.angular * scale};
    if (std::abs(slowed.linear) <= std::abs(decision.output.linear)) {
      decision.output = slowed;
    }
    decision.action = Action::Slow;
    decision.reason = "OBSTACLE_AHEAD";
  }
  return decision;
}

Decision Supervisor::decide(const Inputs & inputs, double now)
{
  Decision decision = evaluate(inputs);
  if (decision.action == Action::Stop) {
    // An idle planner is not a hazard, so it does not start the hold.
    if (decision.reason != "COMMAND_STALE") {last_stop_ = now;}
    return decision;
  }
  if (last_stop_ && now - *last_stop_ < config_.clear_hold) {
    return stop("CLEAR_HOLD", decision.time_to_collision);
  }
  last_stop_.reset();
  return decision;
}

}  // namespace safety_supervisor
