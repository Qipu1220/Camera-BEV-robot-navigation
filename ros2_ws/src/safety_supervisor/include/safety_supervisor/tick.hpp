// Conversion between the types of the decision logic and SupervisorTick. The node
// writes ticks and the replay reads them, so both directions live here.
#pragma once

#include <optional>

#include "robot_interfaces/msg/supervisor_tick.hpp"
#include "safety_supervisor/supervisor.hpp"

namespace safety_supervisor
{

inline Perception to_perception(const robot_interfaces::msg::TrackedObstacleArray & m)
{
  Perception p;
  p.front = m.front_visible;
  p.rear = m.rear_visible;
  p.left = m.left_visible;
  p.right = m.right_visible;
  p.obstacles.reserve(m.obstacles.size());
  for (const auto & o : m.obstacles) {
    p.obstacles.push_back({o.x, o.y, o.vx, o.vy, o.radius});
  }
  return p;
}

inline robot_interfaces::msg::SupervisorConfig to_msg(const Config & c)
{
  robot_interfaces::msg::SupervisorConfig m;
  m.half_length = c.half_length;
  m.half_width = c.half_width;
  m.margin = c.margin;
  m.max_linear = c.max_linear;
  m.max_angular = c.max_angular;
  m.max_decel = c.max_decel;
  m.reaction_time = c.reaction_time;
  m.slow_ttc = c.slow_ttc;
  m.degraded_linear = c.degraded_linear;
  m.max_command_age = c.max_command_age;
  m.max_perception_age = c.max_perception_age;
  m.max_odometry_age = c.max_odometry_age;
  m.clear_hold = c.clear_hold;
  return m;
}

inline Config to_config(const robot_interfaces::msg::SupervisorConfig & m)
{
  Config c;
  c.half_length = m.half_length;
  c.half_width = m.half_width;
  c.margin = m.margin;
  c.max_linear = m.max_linear;
  c.max_angular = m.max_angular;
  c.max_decel = m.max_decel;
  c.reaction_time = m.reaction_time;
  c.slow_ttc = m.slow_ttc;
  c.degraded_linear = m.degraded_linear;
  c.max_command_age = m.max_command_age;
  c.max_perception_age = m.max_perception_age;
  c.max_odometry_age = m.max_odometry_age;
  c.clear_hold = m.clear_hold;
  return c;
}

/// Fills in the inputs, except the obstacles: `Perception` has no room for their ids
/// and classes, so the caller sets `perception` to the message it received.
inline void set_inputs(robot_interfaces::msg::SupervisorTick & m, const Inputs & in)
{
  m.command_received = in.command.value.has_value();
  const Twist command = in.command.value.value_or(Twist{});
  m.command_linear = command.linear;
  m.command_angular = command.angular;
  m.command_age = in.command.age;
  m.odometry_received = in.odometry.value.has_value();
  const Twist odometry = in.odometry.value.value_or(Twist{});
  m.odometry_linear = odometry.linear;
  m.odometry_angular = odometry.angular;
  m.odometry_age = in.odometry.age;
  m.perception_received = in.perception.value.has_value();
  m.perception_age = in.perception.age;
}

inline Inputs to_inputs(const robot_interfaces::msg::SupervisorTick & m)
{
  Inputs in;
  in.command.age = m.command_age;
  if (m.command_received) {in.command.value = Twist{m.command_linear, m.command_angular};}
  in.odometry.age = m.odometry_age;
  if (m.odometry_received) {in.odometry.value = Twist{m.odometry_linear, m.odometry_angular};}
  in.perception.age = m.perception_age;
  if (m.perception_received) {in.perception.value = to_perception(m.perception);}
  return in;
}

inline void set_last_stop(
  robot_interfaces::msg::SupervisorTick & m, const std::optional<double> & last_stop)
{
  m.has_last_stop = last_stop.has_value();
  m.last_stop = last_stop.value_or(0.0);
}

inline std::optional<double> to_last_stop(const robot_interfaces::msg::SupervisorTick & m)
{
  return m.has_last_stop ? std::optional<double>(m.last_stop) : std::nullopt;
}

inline void set_decision(robot_interfaces::msg::SupervisorTick & m, const Decision & d)
{
  m.action = static_cast<uint8_t>(d.action);
  m.reason = d.reason;
  m.output_linear = d.output.linear;
  m.output_angular = d.output.angular;
  m.time_to_collision = d.time_to_collision.value_or(-1.0);
}

}  // namespace safety_supervisor
