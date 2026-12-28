#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

#include "bev_perception/tracker.hpp"

using namespace bev_perception;  // NOLINT

namespace
{
constexpr double kDt = 0.1;

/// An object at a fixed place in the odometry frame, as seen from `pose`.
Object seen_from(const Pose & pose, double x, double y, double radius = 0.3)
{
  const double dx = x - pose.x, dy = y - pose.y;
  const double c = std::cos(pose.yaw), s = std::sin(pose.yaw);
  const double bx = c * dx + s * dy, by = -s * dx + c * dy;
  return {bx, by, radius, false, {{bx, by, radius, 1.0}}};
}
const Pose kOrigin{0.0, 0.0, 0.0};
}  // namespace

TEST(Tracker, CancelsTheMotionOfTheRobot)
{
  Tracker tracker{TrackerConfig{}};
  for (int i = 0; i < 30; ++i) {
    const double t = i * kDt;
    const Pose pose{std::sin(t), 1 - std::cos(t), t};  // 1 m/s, 1 rad/s
    const auto out = tracker.update(
      {seen_from(pose, 4.0, 1.0), seen_from(pose, 3.0, 3.0 - 1.2 * t)}, pose, t);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0].vx, 0.0);
    EXPECT_EQ(out[0].vy, 0.0);
    if (i < 10) {continue;}
    // 1.2 m/s towards -y of the odometry frame, in the axes of the robot.
    EXPECT_NEAR(out[1].vx, -1.2 * std::sin(t), 0.1);
    EXPECT_NEAR(out[1].vy, -1.2 * std::cos(t), 0.1);
  }
}

TEST(Tracker, TrustsAVelocityAfterThreeDetections)
{
  Tracker tracker{TrackerConfig{}};
  for (int i = 0; i < 3; ++i) {
    const auto out =
      tracker.update({seen_from(kOrigin, 3.0, 2.0 - 1.6 * i * kDt)}, kOrigin, i * kDt);
    ASSERT_EQ(out.size(), 1u);
    if (i < 2) {EXPECT_EQ(out[0].vy, 0.0);} else {EXPECT_NEAR(out[0].vy, -1.6, 0.4);}
  }
}

TEST(Tracker, KeepsALostObjectMovingForAMoment)
{
  Tracker tracker{TrackerConfig{}};
  std::uint32_t id = 0;
  for (int i = 0; i < 20; ++i) {
    id = tracker.update({seen_from(kOrigin, 3.0, 2.0 - i * kDt)}, kOrigin, i * kDt)[0].id;
  }
  const auto lost = tracker.update({}, kOrigin, 2.3);
  ASSERT_EQ(lost.size(), 1u);
  EXPECT_EQ(lost[0].id, id);
  EXPECT_NEAR(lost[0].circle.y, -0.3, 0.1);
  EXPECT_NEAR(lost[0].vy, -1.0, 0.1);
  // Found again under the same id, then gone for good.
  EXPECT_EQ(tracker.update({seen_from(kOrigin, 3.0, -0.4)}, kOrigin, 2.4)[0].id, id);
  EXPECT_TRUE(tracker.update({}, kOrigin, 3.0).empty());
}

TEST(Tracker, DropsAFalseDetectionAtOnce)
{
  Tracker tracker{TrackerConfig{}};
  tracker.update({seen_from(kOrigin, 3.0, 0.0)}, kOrigin, 0.0);
  EXPECT_TRUE(tracker.update({}, kOrigin, 0.1).empty());
}

TEST(Tracker, StartsOverAfterALongGap)
{
  Tracker tracker{TrackerConfig{}};
  std::uint32_t id = 0;
  for (int i = 0; i < 5; ++i) {
    id = tracker.update({seen_from(kOrigin, 3.0, 0.0)}, kOrigin, i * kDt)[0].id;
  }
  const auto out = tracker.update({seen_from(kOrigin, 4.0, 0.0)}, kOrigin, 5.0);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_NE(out[0].id, id);
  EXPECT_EQ(out[0].vx, 0.0);
}

TEST(Tracker, KeepsPeopleApartWhenTheyPass)
{
  Tracker tracker{TrackerConfig{}};
  std::vector<std::uint32_t> first, last;
  for (int i = 0; i <= 30; ++i) {
    const double y = -1.5 + i * kDt;
    const auto out = tracker.update(
      {seen_from(kOrigin, 3.0, y), seen_from(kOrigin, 3.7, -y)}, kOrigin, i * kDt);
    ASSERT_EQ(out.size(), 2u);
    last = {out[0].id, out[1].id};
    if (i == 0) {first = last;}
  }
  EXPECT_NE(first[0], first[1]);
  EXPECT_EQ(first, last);
}

TEST(Tracker, WallsAndCutObjectsAreStatic)
{
  Tracker tracker{TrackerConfig{}};
  for (int i = 0; i < 10; ++i) {
    auto cut = seen_from(kOrigin, 9.0, i * kDt);
    cut.cut = true;
    for (const auto & m :
      tracker.update({seen_from(kOrigin, 5.0, i * kDt, 3.0), cut}, kOrigin, i * kDt))
    {
      EXPECT_EQ(m.id, 0u);
      EXPECT_EQ(std::hypot(m.vx, m.vy), 0.0);
    }
  }
}

TEST(Tracker, ReportsObjectsWithoutAPose)
{
  Tracker tracker{TrackerConfig{}};
  for (int i = 0; i < 10; ++i) {
    tracker.update({seen_from(kOrigin, 3.0, i * kDt)}, kOrigin, i * kDt);
  }
  const auto out = tracker.update({seen_from(kOrigin, 3.0, 1.0)}, std::nullopt, 1.0);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 0u);
  EXPECT_EQ(out[0].vy, 0.0);
}

TEST(Tracker, RejectsBadParameters)
{
  TrackerConfig config;
  config.measurement_noise = 0.0;
  EXPECT_THROW(Tracker{config}, std::invalid_argument);
}

TEST(PoseBuffer, InterpolatesAcrossTheYawWrap)
{
  PoseBuffer buffer;
  EXPECT_FALSE(buffer.at(1.0));
  buffer.add(1.0, {0.0, 0.0, 3.1}, 1.0, 0.0);
  buffer.add(1.1, {0.2, 0.0, -3.1}, 1.0, 0.0);
  const auto pose = buffer.at(1.05);
  ASSERT_TRUE(pose);
  EXPECT_NEAR(pose->x, 0.1, 1e-9);
  EXPECT_NEAR(std::cos(pose->yaw), -1.0, 1e-3);
  EXPECT_FALSE(buffer.at(0.9));
}

TEST(PoseBuffer, ExtrapolatesOnlyBriefly)
{
  PoseBuffer buffer;
  buffer.add(1.0, {0.0, 0.0, 0.0}, 1.0, 0.0);
  buffer.add(0.9, {9.0, 9.0, 0.0}, 1.0, 0.0);  // out of order
  buffer.add(1.0, {NAN, 0.0, 0.0}, 1.0, 0.0);
  ASSERT_TRUE(buffer.at(1.05));
  EXPECT_NEAR(buffer.at(1.05)->x, 0.05, 1e-9);
  EXPECT_FALSE(buffer.at(1.2));
}
