#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include "safety_supervisor/supervisor.hpp"
#include "safety_supervisor/tick.hpp"
#include "stop_events/replay.hpp"

using namespace safety_supervisor;  // NOLINT
using robot_interfaces::msg::SupervisorTick;

namespace
{
/// Drives towards an obstacle that disappears after 2 s: GO, SLOW, STOP, hold, GO.
std::vector<SupervisorTick> record()
{
  Supervisor supervisor{Config{}};
  std::vector<SupervisorTick> ticks;
  for (int i = 0; i < 80; ++i) {
    SupervisorTick t;
    t.sequence = 100 + i;
    t.now = 50.0 + 0.05 * i;
    t.config = to_msg(Config{});
    t.command_received = t.odometry_received = t.perception_received = true;
    t.command_linear = t.odometry_linear = 1.0;
    t.perception.front_visible = t.perception.rear_visible = true;
    t.perception.left_visible = t.perception.right_visible = true;
    if (i < 40) {
      t.perception.obstacles.resize(1);
      t.perception.obstacles[0].x = 6.0F - 0.1F * i;
      t.perception.obstacles[0].radius = 0.3F;
    }
    set_last_stop(t, supervisor.last_stop());
    set_decision(t, supervisor.decide(to_inputs(t), t.now));
    ticks.push_back(t);
  }
  return ticks;
}
}  // namespace

TEST(Replay, RepeatsEveryDecision)
{
  auto ticks = record();
  for (const char * reason : {"CLEAR", "OBSTACLE_AHEAD", "OBSTACLE", "CLEAR_HOLD"}) {
    EXPECT_TRUE(
      std::any_of(
        ticks.begin(), ticks.end(), [&](const auto & t) {return t.reason == reason;})) << reason;
  }
  std::reverse(ticks.begin(), ticks.end());  // the order in the bag does not matter
  const auto report = stop_events::replay(ticks);
  EXPECT_TRUE(report.mismatches.empty());
  EXPECT_EQ(report.gaps, 0u);
}

TEST(Replay, ContinuesAfterLostTicks)
{
  auto ticks = record();
  const auto hold = std::find_if(
    ticks.begin(), ticks.end(), [](const auto & t) {return t.reason == "CLEAR_HOLD";});
  ASSERT_NE(hold, ticks.end());
  // Lose the whole stop: only the recorded state explains the hold that follows.
  ticks.erase(ticks.begin() + 5, hold);
  const auto report = stop_events::replay(ticks);
  EXPECT_TRUE(report.mismatches.empty());
  EXPECT_EQ(report.gaps, 1u);
}

TEST(Replay, ReportsADifferentDecision)
{
  auto ticks = record();
  ticks[3].reason = "OBSTACLE";
  ticks[7].output_linear += 0.01;
  const auto report = stop_events::replay(ticks);
  ASSERT_EQ(report.mismatches.size(), 2u);
  EXPECT_EQ(report.mismatches[0].index, 3u);
  EXPECT_EQ(report.mismatches[1].index, 7u);
}
