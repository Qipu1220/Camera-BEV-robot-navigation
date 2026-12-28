// Keeps the last seconds of some topics in memory and writes them to an MCAP bag when
// the supervisor stops the robot. A process of its own, so that a slow disk cannot
// delay the supervisor.
#include <chrono>
#include <cstdint>
#include <ctime>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp/serialization.hpp"
#include "robot_interfaces/msg/supervisor_tick.hpp"
#include "rosbag2_cpp/writer.hpp"
#include "rosbag2_storage/storage_options.hpp"
#include "stop_events/event_window.hpp"

namespace stop_events
{
using robot_interfaces::msg::SupervisorTick;

class RecorderNode : public rclcpp::Node
{
public:
  RecorderNode()
  : Node("stop_event_recorder"),
    directory_(declare_parameter<std::string>("directory")),
    min_free_bytes_(static_cast<double>(declare_parameter<int>("min_free_mb", 1024)) * 1e6),
    history_(declare_parameter<double>("before", 5.0)),
    window_(
      declare_parameter<double>("after", 3.0), declare_parameter<double>("max_duration", 60.0))
  {
    // Fail at the start, not at the first stop.
    std::filesystem::create_directories(directory_);

    const auto topics =
      declare_parameter<std::vector<std::string>>("topics", std::vector<std::string>{});
    for (const auto & entry : topics) {
      std::istringstream words(entry);
      std::string name, type, rest;
      if (!(words >> name >> type) || words >> rest) {
        throw std::invalid_argument("topics: expected \"topic type\", got \"" + entry + "\"");
      }
      // Best effort also receives from reliable publishers.
      subscribe(name, type, rclcpp::QoS(100).best_effort(), false);
    }
    // Reliable, because a lost tick is a gap in the replay.
    subscribe("safety/tick", "robot_interfaces/msg/SupervisorTick", rclcpp::QoS(100), true);

    timer_ = create_wall_timer(
      std::chrono::milliseconds(100), [this]() {
        if (window_.finish(steady_now())) {close();}
      });
  }

  ~RecorderNode() override {close();}

private:
  struct Message
  {
    std::shared_ptr<const rclcpp::SerializedMessage> data;
    std::string topic;
    std::string type;
    rclcpp::Time time;
  };

  static double steady_now()
  {
    return std::chrono::duration<double>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  void subscribe(
    const std::string & name, const std::string & type, const rclcpp::QoS & qos, bool is_tick)
  {
    const std::string topic = get_node_topics_interface()->resolve_topic_name(name);
    subscriptions_.push_back(create_generic_subscription(
        topic, type, qos,
        [this, topic, type, is_tick](std::shared_ptr<rclcpp::SerializedMessage> data) {
          on_message({std::move(data), topic, type, now()}, is_tick);
        }));
  }

  void on_message(const Message & message, bool is_tick)
  {
    const double now = steady_now();
    history_.push(now, message);
    if (writer_) {write(message);}
    if (!is_tick) {return;}

    SupervisorTick tick;
    rclcpp::Serialization<SupervisorTick>().deserialize_message(message.data.get(), &tick);
    if (stopped_(tick) && window_.stop(now)) {open(tick.reason, message.time);}
  }

  void open(const std::string & reason, const rclcpp::Time & time)
  {
    close();
    try {
      if (static_cast<double>(std::filesystem::space(directory_).available) < min_free_bytes_) {
        RCLCPP_ERROR(get_logger(), "stop not recorded: the disk is almost full");
        return;
      }
      const auto path = directory_ / ("stop_" + utc(time) + "_" + reason);
      rosbag2_storage::StorageOptions options;
      options.uri = path.string();
      options.storage_id = "mcap";
      // Without chunks, which would sit in memory and be lost in a crash.
      options.storage_preset_profile = "fastwrite";
      auto writer = std::make_unique<rosbag2_cpp::Writer>();
      writer->open(options);
      writer_ = std::move(writer);
      path_ = path.string();
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "stop not recorded: %s", e.what());
      return;
    }
    for (const auto & item : history_.items()) {
      if (writer_) {write(item.second);}
    }
  }

  void write(const Message & m)
  {
    try {
      writer_->write(m.data, m.topic, m.type, m.time);
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "recording ends early: %s", e.what());
      close();
    }
  }

  void close()
  {
    if (!writer_) {return;}
    const auto writer = std::move(writer_);
    try {
      writer->close();
      RCLCPP_INFO(get_logger(), "recorded %s", path_.c_str());
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "%s may be incomplete: %s", path_.c_str(), e.what());
    }
  }

  /// For example 20260131T235959.123
  static std::string utc(const rclcpp::Time & time)
  {
    const int64_t ms = time.nanoseconds() / 1000000;
    const std::time_t seconds = ms / 1000;
    std::tm parts{};
    gmtime_r(&seconds, &parts);
    std::ostringstream out;
    out << std::put_time(&parts, "%Y%m%dT%H%M%S") << '.' << std::setw(3) << std::setfill('0') <<
      ms % 1000;
    return out.str();
  }

  std::filesystem::path directory_;
  double min_free_bytes_;
  History<Message> history_;
  EventWindow window_;
  StopDetector stopped_;
  std::unique_ptr<rosbag2_cpp::Writer> writer_;
  std::string path_;
  std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace stop_events

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<stop_events::RecorderNode>());
  rclcpp::shutdown();
  return 0;
}
