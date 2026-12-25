from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config = PathJoinSubstitution(
        [FindPackageShare("safety_supervisor"), "config", "supervisor.yaml"]
    )
    return LaunchDescription([
        Node(
            package="safety_supervisor",
            executable="supervisor_node",
            name="safety_supervisor",
            parameters=[config],
            output="screen",
        )
    ])
