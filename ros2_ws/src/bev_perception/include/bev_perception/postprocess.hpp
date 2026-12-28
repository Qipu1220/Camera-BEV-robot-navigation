#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bev_perception
{
/// Square occupancy grid centred on base_link. Row = x (forward), column = y (left).
struct Grid
{
  std::size_t cells = 200;
  double resolution = 0.1;  // metres per cell
};

struct Circle
{
  std::uint32_t id;  // tile index; not a track
  double x, y, radius, confidence;
};

/// Cover every occupied cell with circles, one per tile of `tile_cells`².
/// Tiles keep long objects such as walls from becoming one huge circle.
/// A non-finite probability counts as occupied.
std::vector<Circle> extract_obstacles(
  const std::vector<float> & occupancy, const Grid & grid,
  double threshold, std::size_t tile_cells);
}  // namespace bev_perception
