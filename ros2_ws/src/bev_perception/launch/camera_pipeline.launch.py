"""Start BEV perception together with the safety supervisor."""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        IncludeLaunchDescription(PathJoinSubstitution(
            [FindPackageShare("safety_supervisor"), "launch", "supervisor.launch.py"])),
        Node(
            package="bev_perception",
            executable="bev_node",
            name="bev_perception",
            parameters=[PathJoinSubstitution(
                [FindPackageShare("bev_perception"), "config", "bev.yaml"])],
            output="screen",
        ),
    ])
