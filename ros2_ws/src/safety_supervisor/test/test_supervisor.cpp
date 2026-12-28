#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

#include "safety_supervisor/supervisor.hpp"
#include "safety_supervisor/tick.hpp"

using namespace safety_supervisor;  // NOLINT

namespace
{
Inputs driving(double linear, double angular = 0.0)
{
  Perception p;
  p.front = p.rear = p.left = p.right = true;
  Inputs in;
  in.command = {Twist{linear, angular}, 0.0};
  in.odometry = {Twist{linear, angular}, 0.0};
  in.perception = {p, 0.0};
  return in;
}

Decision decide(const Inputs & in) {return Supervisor(Config{}).decide(in, 0.0);}
}  // namespace

TEST(Supervisor, PassesCommandWhenClear)
{
  const auto d = decide(driving(1.0, 0.2));
  EXPECT_EQ(d.action, Action::Go);
  EXPECT_DOUBLE_EQ(d.output.linear, 1.0);
  EXPECT_DOUBLE_EQ(d.output.angular, 0.2);
}

TEST(Supervisor, ClampsSpeed)
{
  EXPECT_DOUBLE_EQ(decide(driving(9.0)).output.linear, Config{}.max_linear);
}

TEST(Supervisor, StopsWithoutAnyInput)
{
  EXPECT_EQ(decide(Inputs{}).action, Action::Stop);
}

TEST(Supervisor, StopsOnEachStaleInput)
{
  auto in = driving(1.0);
  in.command.age = 1.0;
  EXPECT_EQ(decide(in).reason, "COMMAND_STALE");
  in = driving(1.0);
  in.odometry.age = 1.0;
  EXPECT_EQ(decide(in).reason, "ODOMETRY_STALE");
  in = driving(1.0);
  in.perception.age = 1.0;
  EXPECT_EQ(decide(in).reason, "PERCEPTION_STALE");
}

TEST(Supervisor, StopsOnNonFiniteValues)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(decide(driving(nan)).reason, "COMMAND_INVALID");
  auto in = driving(1.0);
  in.odometry.value->linear = nan;
  EXPECT_EQ(decide(in).reason, "ODOMETRY_INVALID");
  in = driving(1.0);
  in.perception.value->obstacles = {{nan, 0, 0, 0, 0.3}};
  EXPECT_EQ(decide(in).reason, "PERCEPTION_INVALID");
}

TEST(Supervisor, StopsForCloseObstacleAndSlowsForFarOne)
{
  auto in = driving(1.0);
  in.perception.value->obstacles = {{1.8, 0, 0, 0, 0.3}};
  auto d = decide(in);
  EXPECT_EQ(d.action, Action::Stop);
  EXPECT_DOUBLE_EQ(d.output.linear, 0.0);

  in.perception.value->obstacles = {{3.5, 0, 0, 0, 0.3}};
  d = decide(in);
  EXPECT_EQ(d.action, Action::Slow);
  EXPECT_GT(d.output.linear, 0.0);
  EXPECT_LT(d.output.linear, 1.0);
}

TEST(Supervisor, IgnoresObstacleBesidePath)
{
  auto in = driving(1.0);
  in.perception.value->obstacles = {{2.0, 1.5, 0, 0, 0.3}};
  EXPECT_EQ(decide(in).action, Action::Go);
}

TEST(Supervisor, ReactsToPersonWalkingIntoPath)
{
  auto in = driving(1.0);
  in.perception.value->obstacles = {{1.5, 2.0, 0, -1.6, 0.3}};
  EXPECT_EQ(decide(in).action, Action::Stop);
}

TEST(Supervisor, KeepsStoppingDistanceToSomeoneWalkingAhead)
{
  auto in = driving(1.0);
  // Gap of 0.5 m, same speed: only a problem if the person stops.
  in.perception.value->obstacles = {{1.2, 0.0, 1.0, 0.0, 0.3}};
  EXPECT_EQ(decide(in).reason, "OBSTACLE");
  in.perception.value->obstacles = {{6.0, 0.0, 1.0, 0.0, 0.3}};
  EXPECT_EQ(decide(in).reason, "CLEAR");
}

TEST(Supervisor, OldPerceptionShortensTimeToCollision)
{
  Perception p;
  p.obstacles = {{3.0, 0, 0, 0, 0.3}};
  const auto now = time_to_collision(Config{}, Twist{1.0, 0}, p, 0.0, 4.0);
  const auto later = time_to_collision(Config{}, Twist{1.0, 0}, p, 0.2, 4.0);
  ASSERT_TRUE(now && later);
  EXPECT_NEAR(*now - *later, 0.2, 1e-9);
}

TEST(Supervisor, MayLeaveButNotApproachInsideMargin)
{
  auto in = driving(0.2);
  in.perception.value->obstacles = {{-0.8, 0, 0, 0, 0.3}};  // 0.1 m behind
  EXPECT_EQ(decide(in).action, Action::Go);
  in.command.value->linear = in.odometry.value->linear = -0.2;
  EXPECT_EQ(decide(in).action, Action::Stop);
}

TEST(Supervisor, ChecksMeasuredMotionNotOnlyCommand)
{
  auto in = driving(1.5);
  in.command.value->linear = 0.05;
  in.perception.value->obstacles = {{2.0, 0, 0, 0, 0.3}};
  EXPECT_EQ(decide(in).action, Action::Stop);
}

TEST(Supervisor, BlindSectorIsNotTreatedAsClear)
{
  auto in = driving(1.0);
  in.perception.value->front = false;
  EXPECT_EQ(decide(in).reason, "BLIND_DIRECTION");

  in = driving(1.0);
  in.perception.value->rear = false;
  const auto d = decide(in);
  EXPECT_EQ(d.reason, "SECTOR_BLIND");
  EXPECT_DOUBLE_EQ(d.output.linear, Config{}.degraded_linear);

  in = driving(0.0, 0.5);
  in.perception.value->left = false;
  EXPECT_EQ(decide(in).reason, "BLIND_DIRECTION");
}

TEST(Supervisor, StaysStoppedUntilClearForHoldTime)
{
  Supervisor s{Config{}};
  auto blocked = driving(1.0);
  blocked.perception.value->obstacles = {{1.0, 0, 0, 0, 0.3}};
  EXPECT_EQ(s.decide(blocked, 0.0).reason, "OBSTACLE");
  EXPECT_EQ(s.decide(driving(1.0), 0.2).reason, "CLEAR_HOLD");
  EXPECT_EQ(s.decide(driving(1.0), 0.6).action, Action::Go);
}

TEST(Supervisor, NeedsExtraRoomToLeaveStop)
{
  // TTC is 1.3 s and the stopping time 1.2 s: enough to keep going, but not
  // enough to start again after a stop.
  auto in = driving(1.0);
  in.perception.value->obstacles = {{2.28, 0, 0, 0, 0.3}};
  EXPECT_EQ(decide(in).action, Action::Slow);

  Supervisor s{Config{}};
  auto blocked = in;
  blocked.perception.value->obstacles[0].x = 1.5;
  EXPECT_EQ(s.decide(blocked, 0.0).reason, "OBSTACLE");
  EXPECT_EQ(s.decide(in, 5.0).reason, "OBSTACLE");
}

TEST(Supervisor, RejectsUnsafeConfiguration)
{
  Config c;
  c.max_decel = 0.0;
  EXPECT_THROW(Supervisor{c}, std::invalid_argument);
  c = Config{};
  c.slow_ttc = 1.0;
  EXPECT_THROW(Supervisor{c}, std::invalid_argument);
}

TEST(Supervisor, ContinuesFromAnEarlierStop)
{
  Supervisor s{Config{}, 10.0};
  EXPECT_EQ(s.decide(driving(1.0), 10.2).reason, "CLEAR_HOLD");
  EXPECT_EQ(s.last_stop(), 10.0);
  EXPECT_EQ(s.decide(driving(1.0), 10.6).action, Action::Go);
  EXPECT_FALSE(s.last_stop());
}

TEST(Tick, KeepsConfiguration)
{
  // Distinct values, so that swapped fields are noticed.
  const Config c{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
  const Config r = to_config(to_msg(c));
  EXPECT_EQ(
    (std::vector<double>{r.half_length, r.half_width, r.margin, r.max_linear, r.max_angular,
      r.max_decel, r.reaction_time, r.slow_ttc, r.degraded_linear, r.max_command_age,
      r.max_perception_age, r.max_odometry_age, r.clear_hold}),
    (std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}));
}

TEST(Tick, KeepsInputs)
{
  robot_interfaces::msg::SupervisorTick m;
  Inputs in;
  in.command = {Twist{1.0, 2.0}, 0.1};
  in.odometry.age = std::numeric_limits<double>::infinity();
  in.perception = {Perception{}, 0.3};
  set_inputs(m, in);
  m.perception.front_visible = m.perception.left_visible = true;
  m.perception.obstacles.resize(1);
  m.perception.obstacles[0].x = 4.0F;
  m.perception.obstacles[0].vy = -1.5F;

  const Inputs r = to_inputs(m);
  ASSERT_TRUE(r.command.value);
  EXPECT_EQ(r.command.value->linear, 1.0);
  EXPECT_EQ(r.command.value->angular, 2.0);
  EXPECT_EQ(r.command.age, 0.1);
  EXPECT_FALSE(r.odometry.value);
  EXPECT_EQ(r.odometry.age, in.odometry.age);
  ASSERT_TRUE(r.perception.value);
  EXPECT_EQ(r.perception.age, 0.3);
  EXPECT_TRUE(r.perception.value->front && r.perception.value->left);
  EXPECT_FALSE(r.perception.value->rear || r.perception.value->right);
  ASSERT_EQ(r.perception.value->obstacles.size(), 1u);
  EXPECT_EQ(r.perception.value->obstacles[0].x, 4.0);
  EXPECT_EQ(r.perception.value->obstacles[0].vy, -1.5);
}
