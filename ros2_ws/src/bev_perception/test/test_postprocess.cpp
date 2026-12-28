#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "bev_perception/postprocess.hpp"

using namespace bev_perception;  // NOLINT

namespace
{
const Grid kGrid{20, 0.1};  // covers -1 m to 1 m
std::vector<float> empty() {return std::vector<float>(400, 0.0f);}
}  // namespace

TEST(Postprocess, EmptyGridHasNoObstacles)
{
  EXPECT_TRUE(extract_objects(empty(), kGrid, 0.5, 5).empty());
}

TEST(Postprocess, RowIsForwardAndColumnIsLeft)
{
  auto grid = empty();
  grid[19 * 20 + 0] = 0.9f;
  const auto objects = extract_objects(grid, kGrid, 0.5, 5);
  ASSERT_EQ(objects.size(), 1u);
  EXPECT_TRUE(objects[0].cut);
  const auto & o = objects[0].circles;
  ASSERT_EQ(o.size(), 1u);
  EXPECT_NEAR(o[0].x, 0.95, 1e-9);
  EXPECT_NEAR(o[0].y, -0.95, 1e-9);
  EXPECT_NEAR(o[0].radius, 0.0707, 1e-3);
  EXPECT_NEAR(o[0].confidence, 0.9, 1e-6);
}

TEST(Postprocess, CirclesCoverEveryOccupiedCellOfAWall)
{
  auto grid = empty();
  for (int c = 0; c < 20; ++c) {grid[12 * 20 + c] = 1.0f;}
  const auto objects = extract_objects(grid, kGrid, 0.5, 5);
  ASSERT_EQ(objects.size(), 1u);
  const auto & circles = objects[0].circles;
  EXPECT_EQ(circles.size(), 4u);
  for (int c = 0; c < 20; ++c) {
    const double y = (c + 0.5) * 0.1 - 1.0;
    bool covered = false;
    for (const auto & o : circles) {
      covered |= std::hypot(o.x - 0.25, o.y - y) <= o.radius;
      EXPECT_LT(o.radius, 0.4);
    }
    EXPECT_TRUE(covered) << "column " << c;
  }
}

TEST(Postprocess, SeparatesObjectsInTheSameTile)
{
  auto grid = empty();
  grid[5 * 20 + 5] = grid[6 * 20 + 6] = 1.0f;  // touch diagonally
  grid[9 * 20 + 9] = 1.0f;
  const auto objects = extract_objects(grid, kGrid, 0.5, 5);
  ASSERT_EQ(objects.size(), 2u);
  EXPECT_NEAR(objects[0].x, -0.4, 1e-9);
  EXPECT_NEAR(objects[0].radius, 0.1414, 1e-3);
  EXPECT_FALSE(objects[0].cut);
}

TEST(Postprocess, NonFiniteCountsAsOccupied)
{
  auto grid = empty();
  grid[0] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(extract_objects(grid, kGrid, 0.5, 5).size(), 1u);
}

TEST(Postprocess, RejectsWrongSizes)
{
  EXPECT_THROW(extract_objects({0.0f}, kGrid, 0.5, 5), std::invalid_argument);
  EXPECT_THROW(extract_objects(empty(), kGrid, 0.5, 0), std::invalid_argument);
}
