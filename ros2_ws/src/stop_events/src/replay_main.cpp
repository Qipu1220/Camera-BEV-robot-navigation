// replay BAG...: repeat the decisions in recorded stops. Exits with 1 if any differs.
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "rclcpp/serialization.hpp"
#include "rclcpp/serialized_message.hpp"
#include "robot_interfaces/msg/supervisor_tick.hpp"
#include "rosbag2_cpp/reader.hpp"
#include "stop_events/replay.hpp"

using robot_interfaces::msg::SupervisorTick;

namespace
{
constexpr std::size_t kShown = 5;  // mismatches printed per bag

std::vector<SupervisorTick> read_ticks(const std::string & path)
{
  rosbag2_cpp::Reader reader;
  reader.open(path);
  // By type, because the topic may be in a namespace.
  rosbag2_storage::StorageFilter filter;
  for (const auto & topic : reader.get_all_topics_and_types()) {
    if (topic.type == "robot_interfaces/msg/SupervisorTick") {filter.topics.push_back(topic.name);}
  }
  std::vector<SupervisorTick> ticks;
  if (filter.topics.empty()) {return ticks;}  // an empty filter would read everything
  reader.set_filter(filter);
  const rclcpp::Serialization<SupervisorTick> serialization;
  while (reader.has_next()) {
    const rclcpp::SerializedMessage data(*reader.read_next()->serialized_data);
    serialization.deserialize_message(&data, &ticks.emplace_back());
  }
  return ticks;
}

bool replay_bag(const std::string & path)
{
  std::vector<SupervisorTick> ticks = read_ticks(path);
  if (ticks.empty()) {
    std::printf("%s: no safety/tick messages\n", path.c_str());
    return false;
  }
  const auto report = stop_events::replay(ticks);
  std::printf(
    "%s: %zu decisions, %zu differ, %zu gaps\n", path.c_str(), ticks.size(),
    report.mismatches.size(), report.gaps);
  const double start = ticks.front().now;
  std::string reason;
  for (const auto & tick : ticks) {
    if (tick.reason == reason) {continue;}
    reason = tick.reason;
    std::printf(
      "  %6.2f s  %-20s v %.2f m/s, ttc %.2f s\n", tick.now - start, reason.c_str(),
      tick.odometry_linear, tick.time_to_collision);
  }
  for (std::size_t i = 0; i < report.mismatches.size() && i < kShown; ++i) {
    const auto & m = report.mismatches[i];
    std::printf(
      "  differs at %.2f s: recorded %s, replayed %s\n", ticks[m.index].now - start,
      m.recorded.c_str(), m.replayed.c_str());
  }
  return report.mismatches.empty();
}
}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 2) {
    std::fprintf(stderr, "usage: replay BAG...\n");
    return 2;
  }
  bool ok = true;
  for (int i = 1; i < argc; ++i) {
    try {
      ok = replay_bag(argv[i]) && ok;
    } catch (const std::exception & e) {
      std::fprintf(stderr, "%s: %s\n", argv[i], e.what());
      ok = false;
    }
  }
  return ok ? 0 : 1;
}
