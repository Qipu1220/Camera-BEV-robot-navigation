#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "stop_events/event_window.hpp"

using namespace stop_events;  // NOLINT
using robot_interfaces::msg::SafetyStatus;
using robot_interfaces::msg::SupervisorTick;

namespace
{
SupervisorTick tick(uint8_t action, const std::string & reason, double speed)
{
  SupervisorTick t;
  t.action = action;
  t.reason = reason;
  t.odometry_linear = speed;
  return t;
}
}  // namespace

TEST(StopDetector, FiresOnceWhenMotionEnds)
{
  StopDetector stopped;
  EXPECT_FALSE(stopped(tick(SafetyStatus::STOP, "PERCEPTION_STALE", 0.0)));  // start-up
  EXPECT_FALSE(stopped(tick(SafetyStatus::GO, "CLEAR", 1.0)));
  EXPECT_FALSE(stopped(tick(SafetyStatus::SLOW, "OBSTACLE_AHEAD", 1.0)));
  EXPECT_TRUE(stopped(tick(SafetyStatus::STOP, "OBSTACLE", 1.0)));
  EXPECT_FALSE(stopped(tick(SafetyStatus::STOP, "CLEAR_HOLD", 0.0)));
}

TEST(StopDetector, IgnoresSilentPlannerOnlyWhileStanding)
{
  StopDetector stopped;
  stopped(tick(SafetyStatus::GO, "CLEAR", 0.0));
  EXPECT_FALSE(stopped(tick(SafetyStatus::STOP, "COMMAND_STALE", 0.0)));
  stopped(tick(SafetyStatus::GO, "CLEAR", 1.0));
  EXPECT_TRUE(stopped(tick(SafetyStatus::STOP, "COMMAND_STALE", 1.0)));
}

TEST(EventWindow, RepeatedStopsExtendUpToTheLimit)
{
  EventWindow window(3.0, 5.0);
  EXPECT_FALSE(window.finish(0.0));
  EXPECT_TRUE(window.stop(10.0));
  EXPECT_FALSE(window.stop(12.0));
  EXPECT_FALSE(window.finish(14.0));
  EXPECT_FALSE(window.stop(14.0));  // would last until 17, but the limit is 15
  EXPECT_FALSE(window.finish(14.9));
  EXPECT_TRUE(window.finish(15.0));
  EXPECT_FALSE(window.finish(15.1));
  EXPECT_TRUE(window.stop(16.0));
}

TEST(EventWindow, RejectsBadDurations)
{
  EXPECT_THROW(EventWindow(0.0, 5.0), std::invalid_argument);
  EXPECT_THROW(EventWindow(6.0, 5.0), std::invalid_argument);
  EXPECT_THROW(History<int>(-1.0), std::invalid_argument);
}

TEST(History, KeepsTheLastSeconds)
{
  History<int> history(2.0);
  for (int i = 0; i < 6; ++i) {history.push(i, i);}
  ASSERT_EQ(history.items().size(), 3u);
  EXPECT_EQ(history.items().front().second, 3);
  EXPECT_EQ(history.items().back().second, 5);
}
