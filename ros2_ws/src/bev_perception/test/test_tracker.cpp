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

TEST(Tracker, LostRackCoastsAsTilesNotAsOneDisc)
{
  Tracker tracker{TrackerConfig{}};
  Object rack{0.0, 1.2, 1.9, false, {}};
  for (int i = -3; i <= 3; ++i) {rack.circles.push_back({i * 0.5, 1.2, 0.3, 1.0});}
  for (int i = 0; i < 5; ++i) {tracker.update({rack}, kOrigin, i * kDt);}
  const auto lost = tracker.update({}, kOrigin, 0.5);
  EXPECT_EQ(lost.size(), rack.circles.size());
  for (const auto & m : lost) {EXPECT_NEAR(m.circle.radius, 0.3, 1e-9);}
  // Too large to track from now on: reported once, not also as a lost track.
  rack.radius = 2.1;
  EXPECT_EQ(tracker.update({rack}, kOrigin, 0.6).size(), rack.circles.size());
}

TEST(Tracker, AChangingShapeIsNotMotion)
{
  Tracker growing{TrackerConfig{}}, merging{TrackerConfig{}};
  for (int i = 0; i < 20; ++i) {
    // The far end comes into view at 1 m/s, so the centre moves at 0.5 m/s.
    const double half = 0.5 + 0.05 * i;
    for (const auto & m :
      growing.update({seen_from(kOrigin, 2.0 + half, 0.0, half)}, kOrigin, i * kDt))
    {
      EXPECT_EQ(m.vx, 0.0) << "growing, frame " << i;
    }
    // Someone steps against the far side of a pallet.
    const auto pallet = i < 5 ?
      seen_from(kOrigin, 3.0, 0.0, 0.6) : seen_from(kOrigin, 3.3, 0.0, 0.9);
    for (const auto & m : merging.update({pallet}, kOrigin, i * kDt)) {
      EXPECT_EQ(m.vx, 0.0) << "merging, frame " << i;
    }
  }
}

TEST(Tracker, SurvivesAShortOdometryGap)
{
  Tracker tracker{TrackerConfig{}};
  const auto person = [](int i) {return seen_from(kOrigin, 3.0, 2.0 - i * kDt);};
  for (int i = 0; i < 10; ++i) {tracker.update({person(i)}, kOrigin, i * kDt);}
  tracker.update({person(10)}, std::nullopt, 1.0);
  EXPECT_NEAR(tracker.update({person(11)}, kOrigin, 1.1)[0].vy, -1.0, 0.1);
}

TEST(Tracker, FindsTheVelocityOfAFlickeringObject)
{
  Tracker tracker{TrackerConfig{}};
  double vy = 0.0;
  for (int i = 0; i < 12; ++i) {
    std::vector<Object> seen;
    if (i % 3 != 2) {seen.push_back(seen_from(kOrigin, 3.0, 2.0 - i * kDt));}
    const auto out = tracker.update(seen, kOrigin, i * kDt);
    if (i == 2) {EXPECT_TRUE(out.empty());}  // not confirmed, so not kept in the output
    if (!out.empty()) {vy = out[0].vy;}
  }
  EXPECT_NEAR(vy, -1.0, 0.2);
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
  EXPECT_TRUE(buffer.at(1.15));
  EXPECT_FALSE(buffer.at(1.25));
}
