// Repeats recorded decisions with the current supervisor code.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "robot_interfaces/msg/supervisor_tick.hpp"

namespace stop_events
{

struct Mismatch
{
  std::size_t index;  // into the sorted ticks
  std::string recorded;
  std::string replayed;
};

struct Report
{
  std::size_t gaps{0};  // places where ticks are missing
  std::vector<Mismatch> mismatches;
};

/// Sorts `ticks` by decision time and repeats every decision. The supervisor keeps its
/// own state between ticks; the recorded state is used at the start and after a gap.
Report replay(std::vector<robot_interfaces::msg::SupervisorTick> & ticks);

}  // namespace stop_events
