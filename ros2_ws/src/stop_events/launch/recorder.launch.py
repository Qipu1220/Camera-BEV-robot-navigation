"""Record every stop of the safety supervisor as a separate MCAP bag."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("directory", description="where to write the recordings"),
        Node(
            package="stop_events",
            executable="recorder",
            name="stop_event_recorder",
            parameters=[PathJoinSubstitution(
                [FindPackageShare("stop_events"), "config", "recorder.yaml"]),
                {"directory": LaunchConfiguration("directory")}],
            output="screen",
        ),
    ])
