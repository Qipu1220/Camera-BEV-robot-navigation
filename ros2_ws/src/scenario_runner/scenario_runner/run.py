"""Drive the real safety supervisor through closed-loop scenarios."""

import argparse
import array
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
from rclpy.time import Time
from robot_interfaces.msg import SafetyStatus, TrackedObstacle, TrackedObstacleArray
from sensor_msgs.msg import Image

from scenario_runner.cameras import HEIGHT, WIDTH, Renderer
from scenario_runner.world import MARGIN, SCENARIOS, Scenario, World

DT = 0.02  # 50 Hz physics and odometry
PERCEPTION_EVERY = 5  # 10 Hz
SECTORS = ("front", "rear", "left", "right")
IDLE = Scenario("idle", (0.0, 0.0), "CLEAR", True)


class Runner(Node):
    draws_images = True  # with `camera`; False when a simulator publishes them
    perception_every = PERCEPTION_EVERY  # ticks

    def __init__(self, camera=False):
        super().__init__("scenario_runner")
        self.camera = camera  # obstacles come from bev_perception, not from the world
        self.renderer = Renderer() if camera and self.draws_images else None
        self.latencies = []  # capture to obstacles, seconds
        self.partial = 0  # frame sets with a missing camera
        self.nav_pub = self.create_publisher(TwistStamped, "cmd_vel_nav", 1)
        self.odom_pub = self.create_publisher(Odometry, "odom", qos_profile_sensor_data)
        if self.renderer:
            self.image_pubs = {
                s: self.create_publisher(Image, f"camera/{s}/image", qos_profile_sensor_data)
                for s in SECTORS}
        if camera:
            self.create_subscription(TrackedObstacleArray, "perception/obstacles",
                                     self._on_obstacles, qos_profile_sensor_data)
        else:
            self.obstacle_pub = self.create_publisher(
                TrackedObstacleArray, "perception/obstacles", qos_profile_sensor_data)
        self.create_subscription(TwistStamped, "cmd_vel", self._on_command, 1)
        self.create_subscription(SafetyStatus, "safety/status", self._on_status, 10)
        self.command = (0.0, 0.0)
        self.status = None
        self.reasons = []

    def _on_command(self, msg):
        self.command = (msg.twist.linear.x, msg.twist.angular.z)

    def _on_obstacles(self, msg):
        age = self.get_clock().now() - Time.from_msg(msg.header.stamp)
        self.latencies.append(age.nanoseconds / 1e9)
        self.partial += not all(getattr(msg, f"{s}_visible") for s in SECTORS)

    def _on_status(self, msg):
        self.status = msg
        if not self.reasons or self.reasons[-1] != msg.reason:
            self.reasons.append(msg.reason)

    def _spin_until(self, deadline):
        while (left := deadline - time.monotonic()) > 0:
            rclpy.spin_once(self, timeout_sec=left)

    def _publish(self, world, scenario, request, with_perception):
        """Publish one tick and return its stamp; without a request Nav2 commands."""
        stamp = self.get_clock().now().to_msg()

        if request is not None:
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

        if with_perception:
            if self.renderer:
                self._publish_images(world, scenario, stamp)
            elif not self.camera:
                self._publish_ground_truth(world, scenario, stamp)
        return stamp

    def _publish_images(self, world, scenario, stamp):
        discs = [(x, y, actor.radius) for actor, x, y, _, _ in world.obstacles()
                 if world.t >= actor.visible_from]
        # Drawn first and sent together: bev_perception does not wait long for a late camera.
        images = {sector: self.renderer.render(sector, discs).tobytes()
                  for sector in self.image_pubs
                  if world.t < scenario.camera_lost.get(sector, math.inf)}
        for sector, pixels in images.items():
            msg = Image(height=HEIGHT, width=WIDTH, encoding="rgb8", step=WIDTH * 3)
            msg.header.stamp = stamp
            msg.header.frame_id = f"camera_{sector}"
            msg.data = array.array("B", pixels)
            self.image_pubs[sector].publish(msg)

    def _publish_ground_truth(self, world, scenario, stamp):
        msg = TrackedObstacleArray()
        msg.header.stamp = stamp
        msg.header.frame_id = "base_link"
        for sector in SECTORS:
            visible = world.t < scenario.camera_lost.get(sector, math.inf)
            setattr(msg, f"{sector}_visible", visible)
        for i, (actor, x, y, vx, vy) in enumerate(world.obstacles(), 1):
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

    def wait_for_perception(self, timeout=120.0):
        """Feed images until obstacles come back; building the engine takes a while."""
        deadline = time.monotonic() + timeout
        while not self.latencies and time.monotonic() < deadline:
            self._publish(World([]), IDLE, (0.0, 0.0), True)
            self._spin_until(time.monotonic() + 0.1)
        return bool(self.latencies)

    def _park(self, ticks):
        """Publish a robot that stands at the origin of an empty world."""
        parked = World([])
        for i in range(ticks):
            self._publish(parked, IDLE, (0.0, 0.0), i % self.perception_every == 0)
            self._spin_until(time.monotonic() + DT)

    def _drive(self, world, scenario, request, until=lambda: False):
        """Simulate until the time limit or `until`; return the smallest clearance."""
        self.reasons.clear()
        self.latencies.clear()
        self.partial = 0
        clearance = world.clearance()
        next_tick = time.monotonic()
        for i in range(round(scenario.duration / DT)):
            if until():
                break
            perceive = i % self.perception_every == 0 and world.t < scenario.perception_frozen_at
            self._publish(world, scenario, request, perceive)
            next_tick += DT
            self._spin_until(next_tick)
            world.step(*self.command, DT)
            clearance = min(clearance, world.clearance())
        return clearance

    def _perception_result(self):
        """Describe what bev_perception sent during the last drive."""
        if not self.latencies:
            return {}
        ordered = sorted(self.latencies)
        return {
            "perception_ms": {
                "median": round(1000 * ordered[len(ordered) // 2], 1),
                "max": round(1000 * ordered[-1], 1)},
            "frame_sets": {"received": len(ordered), "partial": self.partial}}

    def run(self, scenario):
        # Feed a parked robot first, so state from the last scenario is cleared.
        self._park(50)
        world = World(scenario.actors)
        clearance = self._drive(world, scenario, scenario.command)

        stopped = abs(world.linear) < 0.01
        checks = {
            "margin_kept": clearance >= MARGIN,
            "expected_reason": scenario.expected_reason in self.reasons,
            "moved": world.x > 0.5,
            "final_state": stopped == scenario.expect_stopped,
        }
        if self.renderer and not scenario.camera_lost:
            checks["no_images_dropped"] = self.partial == 0
        return {
            "scenario": scenario.name,
            "passed": all(checks.values()),
            "checks": checks,
            "min_clearance_m": None if math.isinf(clearance) else round(clearance, 2),
            "distance_m": round(world.x, 2),
            "reasons": list(self.reasons),
            **self._perception_result(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="*", help="names to run; default: all")
    parser.add_argument("--camera", action="store_true",
                        help="take obstacles from bev_perception instead of ground truth; "
                             "draws its images unless Isaac Sim renders them")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--nav", action="store_true",
                      help="let Nav2 drive to goals, using simulated LiDAR")
    mode.add_argument("--isaac", action="store_true",
                      help="like --nav, with the sensors of Isaac Sim")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    if args.nav or args.isaac:
        # Imported here so that the other modes do not need Nav2.
        from scenario_runner.nav import NAV_SCENARIOS, IsaacRunner, NavRunner
        scenarios, runner = NAV_SCENARIOS, IsaacRunner if args.isaac else NavRunner
    else:
        scenarios, runner = SCENARIOS, Runner
    names = [s.name for s in scenarios]
    unknown = set(args.scenario) - set(names)
    if unknown:
        parser.error(f"unknown scenario: {', '.join(sorted(unknown))}; "
                     f"choose from {', '.join(names)}")

    selected = [s for s in scenarios if not args.scenario or s.name in args.scenario]

    rclpy.init()
    node = runner(camera=args.camera)
    try:
        if not node.wait_for_supervisor():
            print("safety_supervisor is not publishing safety/status", file=sys.stderr)
            return 2
        if args.camera and not node.wait_for_perception():
            print("bev_perception is not publishing perception/obstacles", file=sys.stderr)
            return 2
        if (args.nav or args.isaac) and not node.wait_for_nav2():
            print("Nav2 or its sensors did not become active", file=sys.stderr)
            return 2
        results = []
        for scenario in selected:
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
