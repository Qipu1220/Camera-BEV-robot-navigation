#include "bev_perception/postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace bev_perception
{
namespace
{
struct Cell {double x, y, confidence;};

/// The circle around the mean of `cells` that covers all of them.
Circle enclose(const std::vector<Cell> & cells, double resolution)
{
  Circle circle{0.0, 0.0, 0.0, 0.0};
  for (const auto & c : cells) {
    circle.x += c.x / static_cast<double>(cells.size());
    circle.y += c.y / static_cast<double>(cells.size());
    circle.confidence = std::max(circle.confidence, c.confidence);
  }
  for (const auto & c : cells) {
    circle.radius = std::max(circle.radius, std::hypot(c.x - circle.x, c.y - circle.y));
  }
  // Reach the corners of the outermost cells, not just their centres.
  circle.radius += resolution * std::sqrt(0.5);
  return circle;
}
}  // namespace

std::vector<Object> extract_objects(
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

  std::vector<bool> pending(n * n);
  for (std::size_t i = 0; i < n * n; ++i) {
    pending[i] = !(occupancy[i] < threshold);  // true for NaN, which stays occupied
  }

  std::vector<Object> objects;
  std::vector<std::size_t> open;
  for (std::size_t start = 0; start < n * n; ++start) {
    if (!pending[start]) {continue;}
    std::vector<Cell> cells;
    std::map<std::size_t, std::vector<Cell>> tiles;
    bool cut = false;
    pending[start] = false;
    open.assign(1, start);
    while (!open.empty()) {
      const std::size_t row = open.back() / n, col = open.back() % n;
      const double p = occupancy[open.back()];
      open.pop_back();
      cells.push_back({centre(row), centre(col), std::isfinite(p) ? std::min(p, 1.0) : 1.0});
      tiles[row / tile_cells * n + col / tile_cells].push_back(cells.back());
      cut |= row == 0 || col == 0 || row == n - 1 || col == n - 1;
      for (std::size_t r = row - (row > 0); r <= std::min(row + 1, n - 1); ++r) {
        for (std::size_t c = col - (col > 0); c <= std::min(col + 1, n - 1); ++c) {
          if (pending[r * n + c]) {
            pending[r * n + c] = false;
            open.push_back(r * n + c);
          }
        }
      }
    }
    const Circle whole = enclose(cells, grid.resolution);
    Object object{whole.x, whole.y, whole.radius, cut, {}};
    for (const auto & tile : tiles) {
      object.circles.push_back(enclose(tile.second, grid.resolution));
    }
    objects.push_back(std::move(object));
  }
  return objects;
}
}  // namespace bev_perception
