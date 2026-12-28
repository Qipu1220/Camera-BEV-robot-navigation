#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "robot_interfaces/msg/safety_status.hpp"
#include "robot_interfaces/msg/supervisor_tick.hpp"
#include "robot_interfaces/msg/tracked_obstacle_array.hpp"
#include "safety_supervisor/supervisor.hpp"
#include "safety_supervisor/tick.hpp"

namespace safety_supervisor
{
using geometry_msgs::msg::TwistStamped;
using nav_msgs::msg::Odometry;
using robot_interfaces::msg::SafetyStatus;
using robot_interfaces::msg::SupervisorTick;
using robot_interfaces::msg::TrackedObstacleArray;
using SteadyClock = std::chrono::steady_clock;

class SupervisorNode : public rclcpp::Node
{
public:
  SupervisorNode()
  : Node("safety_supervisor"),
    base_frame_(declare_parameter<std::string>("base_frame", "base_link")),
    config_(load_config()),
    supervisor_(config_)
  {
    const double rate = declare_parameter<double>("rate_hz", 20.0);
    if (!std::isfinite(rate) || rate <= 0.0) {
      throw std::invalid_argument("rate_hz must be positive");
    }

    command_pub_ = create_publisher<TwistStamped>("cmd_vel", 1);
    status_pub_ = create_publisher<SafetyStatus>("safety/status", 10);
    tick_pub_ = create_publisher<SupervisorTick>("safety/tick", 10);

    command_sub_ = create_subscription<TwistStamped>(
      "cmd_vel_nav", 1, [this](TwistStamped::ConstSharedPtr m) {
        command_.set(Twist{m->twist.linear.x, m->twist.angular.z}, m->header.stamp);
      });
    odometry_sub_ = create_subscription<Odometry>(
      "odom", rclcpp::SensorDataQoS().keep_last(1), [this](Odometry::ConstSharedPtr m) {
        odometry_.set(
          Twist{m->twist.twist.linear.x, m->twist.twist.angular.z}, m->header.stamp);
      });
    perception_sub_ = create_subscription<TrackedObstacleArray>(
      "perception/obstacles", rclcpp::SensorDataQoS().keep_last(1),
      [this](TrackedObstacleArray::ConstSharedPtr m) {on_perception(std::move(m));});

    // Wall timer: the supervisor must keep running if simulated time freezes.
    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / rate), [this]() {tick();});
  }

private:
  template<typename T>
  struct Received
  {
    std::optional<T> value;
    rclcpp::Time stamp{0, 0, RCL_ROS_TIME};
    SteadyClock::time_point arrival;

    void set(T v, const builtin_interfaces::msg::Time & s)
    {
      value = std::move(v);
      stamp = rclcpp::Time(s, RCL_ROS_TIME);
      arrival = SteadyClock::now();
    }

    Aged<T> aged(const rclcpp::Time & now) const
    {
      if (!value) {return {};}
      const double since_stamp = (now - stamp).seconds();
      const double since_arrival =
        std::chrono::duration<double>(SteadyClock::now() - arrival).count();
      // A stamp clearly in the future means the clocks cannot be trusted.
      const double age = since_stamp < -0.05 ?
        std::numeric_limits<double>::infinity() : std::max({since_stamp, since_arrival, 0.0});
      return {value, age};
    }
  };

  Config load_config()
  {
    Config c;
    const auto load = [this](const char * name, double & value) {
        value = declare_parameter<double>(name, value);
      };
    load("half_length", c.half_length);
    load("half_width", c.half_width);
    load("margin", c.margin);
    load("max_linear", c.max_linear);
    load("max_angular", c.max_angular);
    load("max_decel", c.max_decel);
    load("reaction_time", c.reaction_time);
    load("slow_ttc", c.slow_ttc);
    load("degraded_linear", c.degraded_linear);
    load("max_command_age", c.max_command_age);
    load("max_perception_age", c.max_perception_age);
    load("max_odometry_age", c.max_odometry_age);
    load("clear_hold", c.clear_hold);
    return c;
  }

  void on_perception(TrackedObstacleArray::ConstSharedPtr m)
  {
    if (m->header.frame_id != base_frame_) {
      // Dropping it lets the previous message age out, which stops the robot.
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 1000, "obstacles are in '%s', expected '%s'",
        m->header.frame_id.c_str(), base_frame_.c_str());
      return;
    }
    perception_.set(to_perception(*m), m->header.stamp);
    perception_msg_ = std::move(m);
  }

  void tick()
  {
    const auto now = this->now();
    const double steady =
      std::chrono::duration<double>(SteadyClock::now().time_since_epoch()).count();
    const Inputs inputs{command_.aged(now), odometry_.aged(now), perception_.aged(now)};
    const auto last_stop = supervisor_.last_stop();
    const Decision d = supervisor_.decide(inputs, steady);

    TwistStamped command;
    command.header.stamp = now;
    command.header.frame_id = base_frame_;
    command.twist.linear.x = d.output.linear;
    command.twist.angular.z = d.output.angular;
    command_pub_->publish(command);

    SafetyStatus status;
    status.header = command.header;
    status.action = static_cast<uint8_t>(d.action);
    status.reason = d.reason;
    status.time_to_collision = static_cast<float>(d.time_to_collision.value_or(-1.0));
    status_pub_->publish(status);

    SupervisorTick tick;
    tick.header = command.header;
    tick.sequence = sequence_++;
    tick.now = steady;
    tick.config = to_msg(config_);
    set_inputs(tick, inputs);
    if (perception_msg_) {tick.perception = *perception_msg_;}
    set_last_stop(tick, last_stop);
    set_decision(tick, d);
    tick_pub_->publish(tick);

    if (d.reason != last_reason_) {
      RCLCPP_INFO(get_logger(), "%s -> %s", last_reason_.c_str(), d.reason.c_str());
      last_reason_ = d.reason;
    }
  }

  std::string base_frame_;
  Config config_;
  Supervisor supervisor_;
  Received<Twist> command_;
  Received<Twist> odometry_;
  Received<Perception> perception_;
  TrackedObstacleArray::ConstSharedPtr perception_msg_;  // what perception_ came from
  uint64_t sequence_{0};
  std::string last_reason_{"START"};

  rclcpp::Publisher<TwistStamped>::SharedPtr command_pub_;
  rclcpp::Publisher<SafetyStatus>::SharedPtr status_pub_;
  rclcpp::Publisher<SupervisorTick>::SharedPtr tick_pub_;
  rclcpp::Subscription<TwistStamped>::SharedPtr command_sub_;
  rclcpp::Subscription<Odometry>::SharedPtr odometry_sub_;
  rclcpp::Subscription<TrackedObstacleArray>::SharedPtr perception_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace safety_supervisor

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<safety_supervisor::SupervisorNode>());
  rclcpp::shutdown();
  return 0;
}
