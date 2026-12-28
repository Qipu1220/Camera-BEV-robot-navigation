"""Start BEV perception only."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "model", default_value="/repo/models/proxy_bev.onnx",
            description="ONNX file that follows bev_perception/engine.hpp"),
        Node(
            package="bev_perception",
            executable="bev_node",
            name="bev_perception",
            parameters=[PathJoinSubstitution(
                [FindPackageShare("bev_perception"), "config", "bev.yaml"]),
                {"model_path": LaunchConfiguration("model")}],
            output="screen",
        ),
    ])
