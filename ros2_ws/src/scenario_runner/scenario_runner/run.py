"""Drive the real safety supervisor through closed-loop scenarios."""

import argparse
import json
import math
import sys
import time

import rclpy
import rclpy.utilities
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from robot_interfaces.msg import SafetyStatus, TrackedObstacle, TrackedObstacleArray

from scenario_runner.world import MARGIN, SCENARIOS, Scenario, World

DT = 0.02  # 50 Hz physics and odometry
PERCEPTION_EVERY = 5  # 10 Hz
SECTORS = ("front", "rear", "left", "right")
IDLE = Scenario("idle", (0.0, 0.0), "CLEAR", True)


class Runner(Node):
    def __init__(self):
        super().__init__("scenario_runner")
        self.nav_pub = self.create_publisher(TwistStamped, "cmd_vel_nav", 1)
        self.odom_pub = self.create_publisher(Odometry, "odom", qos_profile_sensor_data)
        self.obstacle_pub = self.create_publisher(
            TrackedObstacleArray, "perception/obstacles", qos_profile_sensor_data)
        self.create_subscription(TwistStamped, "cmd_vel", self._on_command, 1)
        self.create_subscription(SafetyStatus, "safety/status", self._on_status, 10)
        self.command = (0.0, 0.0)
        self.status = None
        self.reasons = []

    def _on_command(self, msg):
        self.command = (msg.twist.linear.x, msg.twist.angular.z)

    def _on_status(self, msg):
        self.status = msg
        if not self.reasons or self.reasons[-1] != msg.reason:
            self.reasons.append(msg.reason)

    def _spin_until(self, deadline):
        while (left := deadline - time.monotonic()) > 0:
            rclpy.spin_once(self, timeout_sec=left)

    def _publish(self, world, scenario, request, with_perception):
        stamp = self.get_clock().now().to_msg()

        nav = TwistStamped()
        nav.header.stamp = stamp
        nav.header.frame_id = "base_link"
        nav.twist.linear.x, nav.twist.angular.z = map(float, request)
        self.nav_pub.publish(nav)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = world.x
        odom.pose.pose.position.y = world.y
        odom.pose.pose.orientation.z = math.sin(world.yaw / 2)
        odom.pose.pose.orientation.w = math.cos(world.yaw / 2)
        odom.twist.twist.linear.x = world.linear
        odom.twist.twist.angular.z = world.angular
        self.odom_pub.publish(odom)

        if not with_perception:
            return
        msg = TrackedObstacleArray()
        msg.header.stamp = stamp
        msg.header.frame_id = "base_link"
        for sector in SECTORS:
            visible = world.t < scenario.camera_lost.get(sector, math.inf)
            setattr(msg, f"{sector}_visible", visible)
        for i, (actor, x, y, vx, vy) in enumerate(world.obstacles()):
            if world.t < actor.visible_from:
                continue
            msg.obstacles.append(TrackedObstacle(
                id=i, class_id=actor.class_id, confidence=1.0,
                x=x, y=y, vx=vx, vy=vy, radius=actor.radius))
        self.obstacle_pub.publish(msg)

    def wait_for_supervisor(self, timeout=15.0):
        deadline = time.monotonic() + timeout
        while self.status is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        return self.status is not None

    def run(self, scenario):
        # Feed a parked robot first, so state from the last scenario is cleared.
        parked = World([])
        for i in range(50):
            self._publish(parked, IDLE, (0.0, 0.0), i % PERCEPTION_EVERY == 0)
            self._spin_until(time.monotonic() + DT)

        world = World(scenario.actors)
        self.reasons.clear()
        clearance = world.clearance()
        next_tick = time.monotonic()
        for i in range(round(scenario.duration / DT)):
            perceive = i % PERCEPTION_EVERY == 0 and world.t < scenario.perception_frozen_at
            self._publish(world, scenario, scenario.command, perceive)
            next_tick += DT
            self._spin_until(next_tick)
            world.step(*self.command, DT)
            clearance = min(clearance, world.clearance())

        stopped = abs(world.linear) < 0.01
        checks = {
            "margin_kept": clearance >= MARGIN,
            "expected_reason": scenario.expected_reason in self.reasons,
            "moved": world.x > 0.5,
            "final_state": stopped == scenario.expect_stopped,
        }
        return {
            "scenario": scenario.name,
            "passed": all(checks.values()),
            "checks": checks,
            "min_clearance_m": None if math.isinf(clearance) else round(clearance, 2),
            "distance_m": round(world.x, 2),
            "reasons": list(self.reasons),
        }


def main():
    names = [s.name for s in SCENARIOS]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="*", help=f"any of: {', '.join(names)}")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    unknown = set(args.scenario) - set(names)
    if unknown:
        parser.error(f"unknown scenario: {', '.join(sorted(unknown))}")

    rclpy.init()
    node = Runner()
    try:
        if not node.wait_for_supervisor():
            print("safety_supervisor is not publishing safety/status", file=sys.stderr)
            return 2
        results = []
        for scenario in SCENARIOS:
            if args.scenario and scenario.name not in args.scenario:
                continue
            results.append(node.run(scenario))
            print(json.dumps(results[-1]), flush=True)
        passed = sum(r["passed"] for r in results)
        print(f"{passed}/{len(results)} scenarios passed")
        return 0 if passed == len(results) else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
