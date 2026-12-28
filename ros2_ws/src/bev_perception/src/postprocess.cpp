#include "bev_perception/postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace bev_perception
{
std::vector<Circle> extract_obstacles(
  const std::vector<float> & occupancy, const Grid & grid,
  double threshold, std::size_t tile_cells)
{
  const std::size_t n = grid.cells;
  if (tile_cells == 0 || occupancy.size() != n * n) {
    throw std::invalid_argument("occupancy grid or tile has the wrong size");
  }
  const auto centre = [&](std::size_t i) {
      return (static_cast<double>(i) + 0.5 - static_cast<double>(n) / 2.0) * grid.resolution;
    };

  std::vector<Circle> circles;
  std::vector<std::pair<double, double>> points;
  std::uint32_t id = 0;
  for (std::size_t row0 = 0; row0 < n; row0 += tile_cells) {
    for (std::size_t col0 = 0; col0 < n; col0 += tile_cells, ++id) {
      points.clear();
      double x = 0.0, y = 0.0, confidence = 0.0;
      for (std::size_t r = row0; r < std::min(row0 + tile_cells, n); ++r) {
        for (std::size_t c = col0; c < std::min(col0 + tile_cells, n); ++c) {
          const double p = occupancy[r * n + c];
          if (p < threshold) {continue;}  // false for NaN, which stays occupied
          points.emplace_back(centre(r), centre(c));
          x += points.back().first;
          y += points.back().second;
          confidence = std::max(confidence, std::isfinite(p) ? std::min(p, 1.0) : 1.0);
        }
      }
      if (points.empty()) {continue;}
      x /= static_cast<double>(points.size());
      y /= static_cast<double>(points.size());
      double radius = 0.0;
      for (const auto & [px, py] : points) {
        radius = std::max(radius, std::hypot(px - x, py - y));
      }
      // Reach the corners of the outermost cells, not just their centres.
      circles.push_back({id, x, y, radius + grid.resolution * std::sqrt(0.5), confidence});
    }
  }
  return circles;
}
}  // namespace bev_perception
