// Decision logic of the safety supervisor. Deliberately free of ROS types so
// that every rule can be unit-tested without a running graph.
#pragma once

#include <optional>
#include <string>
#include <vector>

namespace safety_supervisor
{

struct Config
{
  double half_length{0.40};           // robot footprint, m
  double half_width{0.30};            // m
  double margin{0.30};                // clearance kept around the footprint, m
  double max_linear{1.5};             // m/s
  double max_angular{1.0};            // rad/s
  double max_decel{1.0};              // m/s^2
  double reaction_time{0.20};         // decision-to-brake delay, s
  double slow_ttc{4.0};               // start slowing below this TTC, s
  double degraded_linear{0.30};       // speed cap when a sector is blind, m/s
  double max_command_age{0.25};       // s
  double max_perception_age{0.30};    // s
  double max_odometry_age{0.20};      // s
  double clear_hold{0.50};            // clear time required to leave STOP, s
};

struct Twist {double linear{0.0}; double angular{0.0};};
struct Obstacle {double x, y, vx, vy, radius;};

struct Perception
{
  std::vector<Obstacle> obstacles;
  bool front{false}, rear{false}, left{false}, right{false};
};

/// An input and its age. A missing value means it was never received.
template<typename T>
struct Aged
{
  std::optional<T> value;
  double age{0.0};
};

struct Inputs
{
  Aged<Twist> command;
  Aged<Twist> odometry;
  Aged<Perception> perception;
};

enum class Action {Go, Slow, Stop};

struct Decision
{
  Action action{Action::Stop};
  std::string reason;
  Twist output;
  std::optional<double> time_to_collision;
};

/// Seconds from now until the safety margin is violated if the robot keeps
/// `twist` and obstacles keep their velocity. Empty if not within `horizon`.
std::optional<double> time_to_collision(
  const Config & config, const Twist & twist, const Perception & perception,
  double perception_age, double horizon);

class Supervisor
{
public:
  /// Throws std::invalid_argument if the configuration is unsafe.
  /// `last_stop` continues from the state of an earlier supervisor, for replay.
  explicit Supervisor(
    const Config & config, std::optional<double> last_stop = std::nullopt);

  /// `now` is a monotonic time in seconds.
  Decision decide(const Inputs & inputs, double now);

  /// Time of the last stop while it still affects decisions.
  std::optional<double> last_stop() const {return last_stop_;}

private:
  Decision evaluate(const Inputs & inputs) const;

  Config config_;
  std::optional<double> last_stop_;
};

}  // namespace safety_supervisor
