#include "stop_events/replay.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <sstream>

#include "safety_supervisor/supervisor.hpp"
#include "safety_supervisor/tick.hpp"

namespace stop_events
{
namespace
{
using robot_interfaces::msg::SupervisorTick;

// The robot and the replaying machine may round differently.
bool close(double a, double b) {return std::abs(a - b) <= 1e-6;}

bool same(const SupervisorTick & a, const SupervisorTick & b)
{
  return a.action == b.action && a.reason == b.reason &&
         close(a.output_linear, b.output_linear) && close(a.output_angular, b.output_angular) &&
         close(a.time_to_collision, b.time_to_collision);
}

std::string describe(const SupervisorTick & t)
{
  std::ostringstream out;
  out << t.reason << " (action " << int{t.action} << ", v " << t.output_linear << ", w " <<
    t.output_angular << ", ttc " << t.time_to_collision << ")";
  return out.str();
}
}  // namespace

Report replay(std::vector<SupervisorTick> & ticks)
{
  // Not by bag time: that clock can jump, which may be the very cause of the stop.
  std::stable_sort(
    ticks.begin(), ticks.end(), [](const auto & a, const auto & b) {return a.now < b.now;});

  Report report;
  std::optional<safety_supervisor::Supervisor> supervisor;
  for (std::size_t i = 0; i < ticks.size(); ++i) {
    const SupervisorTick & tick = ticks[i];
    const bool gap = i > 0 && tick.sequence != ticks[i - 1].sequence + 1;
    report.gaps += gap;
    if (!supervisor || gap) {
      supervisor.emplace(
        safety_supervisor::to_config(tick.config), safety_supervisor::to_last_stop(tick));
    }
    SupervisorTick repeated;
    safety_supervisor::set_decision(
      repeated, supervisor->decide(safety_supervisor::to_inputs(tick), tick.now));
    if (!same(tick, repeated)) {
      report.mismatches.push_back({i, describe(tick), describe(repeated)});
    }
  }
  return report;
}

}  // namespace stop_events
