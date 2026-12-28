#pragma once

#include <cstddef>
#include <vector>

namespace bev_perception
{
/// Square occupancy grid centred on base_link. Row = x (forward), column = y (left).
struct Grid
{
  std::size_t cells = 200;
  double resolution = 0.1;  // metres per cell
};

struct Circle {double x, y, radius, confidence;};

/// Occupied cells that touch each other, also diagonally.
struct Object
{
  double x, y;       // mean of the cells
  double radius;     // reaches every cell from (x, y)
  bool cut;          // touches the grid border, so part of it may be missing
  std::vector<Circle> circles;  // cover every cell, one per tile
};

/// Group occupied cells into objects, each covered by one circle per tile of
/// `tile_cells`². Tiles keep long objects such as walls from becoming one huge
/// circle. A non-finite probability counts as occupied.
std::vector<Object> extract_objects(
  const std::vector<float> & occupancy, const Grid & grid,
  double threshold, std::size_t tile_cells);
}  // namespace bev_perception
