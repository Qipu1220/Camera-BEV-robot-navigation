#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "bev_perception/engine.hpp"
#include "bev_perception/postprocess.hpp"
#include "rclcpp/rclcpp.hpp"
#include "robot_interfaces/msg/tracked_obstacle_array.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace bev_perception
{
using robot_interfaces::msg::TrackedObstacle;
using robot_interfaces::msg::TrackedObstacleArray;
using sensor_msgs::msg::Image;

// Also the camera order of the model input.
constexpr std::array<const char *, 4> kCameras{"front", "rear", "left", "right"};

class BevNode : public rclcpp::Node
{
public:
  BevNode()
  : Node("bev_perception"),
    base_frame_(declare_parameter<std::string>("base_frame", "base_link")),
    threshold_(declare_parameter<double>("threshold", 0.5)),
    tile_cells_(declare_parameter<int>("tile_cells", 5)),
    sync_tolerance_(declare_parameter<double>("sync_tolerance", 0.02)),
    partial_timeout_(declare_parameter<double>("partial_timeout", 0.05)),
    engine_(declare_parameter<std::string>("model_path", ""), declare_parameter<bool>("fp16", true))
  {
    if (tile_cells_ < 1) {throw std::invalid_argument("tile_cells must be positive");}
    if (engine_.cameras() != kCameras.size()) {
      throw std::invalid_argument("the model must take four cameras");
    }
    grid_.cells = engine_.cells();
    grid_.resolution = declare_parameter<double>("grid_resolution", 0.1);

    publisher_ = create_publisher<TrackedObstacleArray>(
      "perception/obstacles", rclcpp::SensorDataQoS().keep_last(1));
    for (std::size_t i = 0; i < kCameras.size(); ++i) {
      subscriptions_[i] = create_subscription<Image>(
        std::string("camera/") + kCameras[i] + "/image", rclcpp::SensorDataQoS().keep_last(1),
        [this, i](Image::ConstSharedPtr image) {on_image(i, std::move(image));});
    }
    // Publishes with the cameras that did arrive when one of them is lost.
    timer_ = create_wall_timer(std::chrono::milliseconds(10), [this]() {process(true);});
    RCLCPP_INFO(
      get_logger(), "ready: %zux%zu images, %zu cells of %.2f m",
      engine_.width(), engine_.height(), grid_.cells, grid_.resolution);
  }

private:
  void on_image(std::size_t camera, Image::ConstSharedPtr image)
  {
    // Dropping a bad image makes its sector blind, which the supervisor handles.
    if (image->encoding != "rgb8" || image->width != engine_.width() ||
      image->height != engine_.height() || image->step != image->width * 3 ||
      image->data.size() != static_cast<std::size_t>(image->step) * image->height)
    {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 1000, "%s camera: expected packed rgb8 %zux%zu",
        kCameras[camera], engine_.width(), engine_.height());
      return;
    }
    // One camera with a fast clock must not make the others look old.
    if ((stamp(*image) - now()).seconds() > 0.05) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 1000, "%s camera: stamp in the future", kCameras[camera]);
      return;
    }
    images_[camera] = std::move(image);
    process(false);
  }

  static rclcpp::Time stamp(const Image & image)
  {
    return rclcpp::Time(image.header.stamp, RCL_ROS_TIME);
  }

  void process(bool allow_partial)
  {
    rclcpp::Time newest = processed_;
    for (const auto & image : images_) {
      if (image) {newest = std::max(newest, stamp(*image));}
    }
    if (newest <= processed_) {return;}

    std::array<bool, kCameras.size()> visible{};
    rclcpp::Time oldest = newest;
    for (std::size_t i = 0; i < kCameras.size(); ++i) {
      visible[i] = images_[i] && (newest - stamp(*images_[i])).seconds() <= sync_tolerance_;
      if (visible[i]) {oldest = std::min(oldest, stamp(*images_[i]));}
    }
    const bool complete = std::all_of(visible.begin(), visible.end(), [](bool v) {return v;});
    if (!complete && !(allow_partial && (now() - newest).seconds() >= partial_timeout_)) {
      return;
    }
    processed_ = newest;

    const std::size_t bytes = engine_.height() * engine_.width() * 3;
    for (std::size_t i = 0; i < kCameras.size(); ++i) {
      if (visible[i]) {
        std::memcpy(engine_.input(i), images_[i]->data.data(), bytes);
      } else {
        std::memset(engine_.input(i), 0, bytes);
      }
    }

    TrackedObstacleArray message;
    message.header.stamp = oldest;
    message.header.frame_id = base_frame_;
    message.front_visible = visible[0];
    message.rear_visible = visible[1];
    message.left_visible = visible[2];
    message.right_visible = visible[3];
    for (const auto & c : extract_obstacles(engine_.infer(), grid_, threshold_, tile_cells_)) {
      TrackedObstacle o;
      o.id = c.id;
      o.class_id = TrackedObstacle::UNKNOWN;
      o.confidence = static_cast<float>(c.confidence);
      o.x = static_cast<float>(c.x);
      o.y = static_cast<float>(c.y);
      o.radius = static_cast<float>(c.radius);
      message.obstacles.push_back(o);  // no tracker yet: velocity stays zero
    }
    publisher_->publish(message);
  }

  std::string base_frame_;
  double threshold_;
  int tile_cells_;
  double sync_tolerance_;
  double partial_timeout_;
  Engine engine_;
  Grid grid_;
  std::array<Image::ConstSharedPtr, kCameras.size()> images_;
  rclcpp::Time processed_{0, 0, RCL_ROS_TIME};

  rclcpp::Publisher<TrackedObstacleArray>::SharedPtr publisher_;
  std::array<rclcpp::Subscription<Image>::SharedPtr, kCameras.size()> subscriptions_;
  rclcpp::TimerBase::SharedPtr timer_;
};
}  // namespace bev_perception

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<bev_perception::BevNode>());
  rclcpp::shutdown();
  return 0;
}
