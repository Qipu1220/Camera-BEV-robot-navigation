"""Start Nav2 together with the safety supervisor."""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

SERVERS = [
    ("nav2_controller", "controller_server"),
    ("nav2_planner", "planner_server"),
    ("nav2_behaviors", "behavior_server"),
    ("nav2_bt_navigator", "bt_navigator"),
]


def generate_launch_description():
    config = PathJoinSubstitution(
        [FindPackageShare("robot_navigation"), "config", "nav2.yaml"])
    return LaunchDescription([
        IncludeLaunchDescription(PathJoinSubstitution(
            [FindPackageShare("safety_supervisor"), "launch", "supervisor.launch.py"])),
        *[Node(
            package=package,
            executable=executable,
            name=executable,
            parameters=[config],
            # Only the supervisor may publish cmd_vel.
            remappings=[("cmd_vel", "cmd_vel_nav")],
            output="screen",
        ) for package, executable in SERVERS],
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_navigation",
            parameters=[{
                "autostart": True,
                "node_names": [executable for _, executable in SERVERS],
            }],
            output="screen",
        ),
    ])
