#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "bev_perception/engine.hpp"
#include "bev_perception/pose_buffer.hpp"
#include "bev_perception/postprocess.hpp"
#include "bev_perception/tracker.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "robot_interfaces/msg/tracked_obstacle_array.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace bev_perception
{
using nav_msgs::msg::Odometry;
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
    engine_(declare_parameter<std::string>("model_path", ""), declare_parameter<bool>("fp16", true)),
    tracker_(load_tracker_config())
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
    odometry_sub_ = create_subscription<Odometry>(
      "odom", rclcpp::SensorDataQoS().keep_last(10),
      [this](Odometry::ConstSharedPtr m) {on_odometry(*m);});
    // Publishes with the cameras that did arrive when one of them is lost.
    timer_ = create_wall_timer(std::chrono::milliseconds(10), [this]() {process(true);});
    RCLCPP_INFO(
      get_logger(), "ready: %zux%zu images, %zu cells of %.2f m",
      engine_.width(), engine_.height(), grid_.cells, grid_.resolution);
  }

private:
  TrackerConfig load_tracker_config()
  {
    TrackerConfig c;
    const auto load = [this](const char * name, auto & value) {
        value = declare_parameter(std::string("tracker.") + name, value);
      };
    load("measurement_noise", c.measurement_noise);
    load("acceleration_noise", c.acceleration_noise);
    load("min_hits", c.min_hits);
    load("coast_time", c.coast_time);
    load("max_radius", c.max_radius);
    load("min_speed", c.min_speed);
    return c;
  }

  void on_odometry(const Odometry & m)
  {
    const auto & p = m.pose.pose.position;
    const auto & q = m.pose.pose.orientation;
    const double yaw = std::atan2(
      2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z));
    poses_.add(
      rclcpp::Time(m.header.stamp).seconds(), {p.x, p.y, yaw},
      m.twist.twist.linear.x, m.twist.twist.angular.z);
  }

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
    // The wait for the other cameras starts here, not at the capture: an image can
    // take longer than partial_timeout to arrive.
    if (!waiting_since_ && stamp(*image) > processed_) {
      waiting_since_ = std::chrono::steady_clock::now();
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
    const auto waited = waiting_since_ ?
      std::chrono::steady_clock::now() - *waiting_since_ : std::chrono::steady_clock::duration{};
    if (!complete && !(allow_partial &&
      std::chrono::duration<double>(waited).count() >= partial_timeout_))
    {
      return;
    }
    processed_ = newest;
    waiting_since_.reset();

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
    const auto pose = poses_.at(oldest.seconds());
    if (!pose) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000, "no odometry for the images: velocities are zero");
    }
    const auto objects = extract_objects(engine_.infer(), grid_, threshold_, tile_cells_);
    for (const auto & m : tracker_.update(objects, pose, oldest.seconds())) {
      TrackedObstacle o;
      o.id = m.id;
      o.class_id = TrackedObstacle::UNKNOWN;
      o.confidence = static_cast<float>(m.circle.confidence);
      o.x = static_cast<float>(m.circle.x);
      o.y = static_cast<float>(m.circle.y);
      o.vx = static_cast<float>(m.vx);
      o.vy = static_cast<float>(m.vy);
      o.radius = static_cast<float>(m.circle.radius);
      message.obstacles.push_back(o);
    }
    publisher_->publish(message);
  }

  std::string base_frame_;
  double threshold_;
  int tile_cells_;
  double sync_tolerance_;
  double partial_timeout_;
  Engine engine_;
  Tracker tracker_;
  PoseBuffer poses_;
  Grid grid_;
  std::array<Image::ConstSharedPtr, kCameras.size()> images_;
  rclcpp::Time processed_{0, 0, RCL_ROS_TIME};
  // Arrival of the first image that is newer than processed_.
  std::optional<std::chrono::steady_clock::time_point> waiting_since_;

  rclcpp::Publisher<TrackedObstacleArray>::SharedPtr publisher_;
  std::array<rclcpp::Subscription<Image>::SharedPtr, kCameras.size()> subscriptions_;
  rclcpp::Subscription<Odometry>::SharedPtr odometry_sub_;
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
