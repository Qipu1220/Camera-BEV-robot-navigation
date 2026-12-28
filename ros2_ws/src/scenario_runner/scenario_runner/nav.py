"""Scenarios where Nav2 plans on simulated LiDAR and the supervisor has the last word."""

import array
import math
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from scenario_runner import bev, lidar
from scenario_runner.run import DT, IDLE, PERCEPTION_EVERY, SECTORS, Runner
from scenario_runner.world import HALF_LENGTH, HALF_WIDTH, MARGIN, Actor, World, shelf

ACTOR_HEIGHT = 1.8  # in Isaac Sim, m
LOW_HEIGHT = 0.15  # below the LiDAR plane at 0.2 m
SENSOR_YIELD = 0.9  # share of the requested scans and images that must arrive
SCAN_SLACK = 0.05  # range error allowed when checking the margin with the scan, m
BEV_AGREEMENT = 0.95  # share of the scan returns in known cells that the grid confirms
GOAL_TOLERANCE = 0.35  # Nav2 stops within 0.25 m, then the robot brakes


@dataclass
class NavScenario:
    name: str
    goal: tuple  # (x, y) in the odometry frame, facing +x
    expect_arrival: bool
    expected_reason: str = "CLEAR"  # must be reported at least once
    actors: list = field(default_factory=list)
    duration: float = 40.0  # time limit
    camera_lost: dict = field(default_factory=dict)  # sector -> time
    perception_frozen_at: float = math.inf


NAV_SCENARIOS = [
    NavScenario("nav_clear", (6.0, 0.0), True),
    # The same kind of pallet that ends `static_pallet`: Nav2 drives around it.
    NavScenario("nav_around_pallet", (8.0, 0.0), True,
                actors=[Actor(4.0, 0.0, radius=0.6, class_id=3)]),
    # Down one aisle, around the end of the shelf, to the next aisle.
    NavScenario("nav_next_aisle", (2.0, 3.6), True,
                actors=shelf(-2.0, 5.0, 1.8) + shelf(-2.0, 8.0, -1.8), duration=60.0),
    # Steps out from behind a shelf: the supervisor stops, then Nav2 continues.
    NavScenario("nav_person_emerging", (8.0, 0.0), True, "OBSTACLE",
                actors=[Actor(3.5, 2.0, vy=-1.6, class_id=1, start_time=2.0,
                              visible_from=2.2)]),
    # Lower than the LiDAR plane, so Nav2 plans straight through it.
    NavScenario("nav_low_pallet", (8.0, 0.0), False, "OBSTACLE",
                actors=[Actor(4.0, 0.0, radius=0.6, class_id=3, lidar_visible=False)],
                duration=20.0),
    NavScenario("nav_front_camera_lost", (8.0, 0.0), False, "BLIND_DIRECTION",
                camera_lost={"front": 3.0}, duration=15.0),
]


class NavRunner(Runner):
    """Sends goals to Nav2 instead of publishing velocities."""

    def __init__(self, camera=False):
        super().__init__(camera)
        self.scan_pub = self.create_publisher(LaserScan, "scan", qos_profile_sensor_data)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        mount = TransformStamped()
        mount.header.stamp = self.get_clock().now().to_msg()
        mount.header.frame_id = "base_link"
        mount.child_frame_id = "lidar"
        mount.transform.translation.z = 0.2
        mount.transform.rotation.w = 1.0
        self.static_tf.sendTransform(mount)
        self.navigate = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.nav_active = self.create_client(
            Trigger, "lifecycle_manager_navigation/is_active")
        self.clear_clients = [
            self.create_client(ClearEntireCostmap, f"{c}/clear_entirely_{c}")
            for c in ("global_costmap", "local_costmap")]

    def _publish(self, world, scenario, request, with_perception):
        stamp = super()._publish(world, scenario, None, with_perception)
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = "odom"
        tf.child_frame_id = "base_link"
        tf.transform.translation.x = world.x
        tf.transform.translation.y = world.y
        tf.transform.rotation.z = math.sin(world.yaw / 2)
        tf.transform.rotation.w = math.cos(world.yaw / 2)
        self.tf.sendTransform(tf)
        if with_perception:
            self._publish_scan(world, stamp)
        return stamp

    def _publish_scan(self, world, stamp):
        discs = [(x, y, actor.radius) for actor, x, y, _, _ in world.obstacles()
                 if actor.lidar_visible and world.t >= actor.visible_from]
        msg = LaserScan(
            angle_min=float(lidar.ANGLES[0]), angle_max=float(lidar.ANGLES[-1]),
            angle_increment=2 * math.pi / lidar.BEAMS,
            range_min=0.0, range_max=lidar.MAX_RANGE)
        msg.header.stamp = stamp
        msg.header.frame_id = "lidar"
        msg.ranges = array.array("f", lidar.scan(discs))
        self.scan_pub.publish(msg)

    def _sensor_checks(self):
        """Checks on the sensor source; the 2D LiDAR above needs none."""
        return {}

    def _park_until(self, future, timeout):
        """Keep the sensors of a parked robot alive while waiting; True when done."""
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            self._park(PERCEPTION_EVERY)
        return future.done()

    def wait_for_nav2(self, timeout=60.0):
        """Nav2 only activates once it receives transforms, so publish them."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._park(PERCEPTION_EVERY)
            if not self.nav_active.service_is_ready():
                continue
            future = self.nav_active.call_async(Trigger.Request())
            if self._park_until(future, 2.0) and future.result().success:
                return self.navigate.server_is_ready()
        return False

    def run(self, scenario):
        # Move the robot back to the start and forget the previous obstacles.
        self._park(50)
        cleared = [c.call_async(ClearEntireCostmap.Request()) for c in self.clear_clients]
        if not all(self._park_until(future, 5.0) for future in cleared):
            raise RuntimeError("Nav2 did not clear its costmaps")
        self._park(25)

        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "odom"
        goal.pose.pose.position.x, goal.pose.pose.position.y = map(float, scenario.goal)
        goal.pose.pose.orientation.w = 1.0
        accepted = self.navigate.send_goal_async(goal)
        if not self._park_until(accepted, 5.0) or not accepted.result().accepted:
            raise RuntimeError("Nav2 did not accept the goal")
        handle = accepted.result()
        result = handle.get_result_async()

        world = World(scenario.actors)
        clearance = self._drive(world, scenario, None, until=result.done)
        travel_time = world.t
        succeeded = result.done() and result.result().status == GoalStatus.STATUS_SUCCEEDED
        if not result.done():
            handle.cancel_goal_async()
            if not self._park_until(result, 10.0):
                raise RuntimeError("Nav2 did not cancel the goal")

        distance = math.dist((world.x, world.y), scenario.goal)
        arrived = succeeded and distance <= GOAL_TOLERANCE
        checks = {
            "margin_kept": clearance >= MARGIN,
            **self._sensor_checks(),
            "expected_reason": scenario.expected_reason in self.reasons,
            "moved": math.hypot(world.x, world.y) > 0.5,
            "arrival": arrived == scenario.expect_arrival,
        }
        return {
            "scenario": scenario.name,
            "passed": all(checks.values()),
            "checks": checks,
            "min_clearance_m": None if math.isinf(clearance) else round(clearance, 2),
            "goal_distance_m": round(distance, 2),
            "time_s": round(travel_time, 1),
            "reasons": list(self.reasons),
        }


class IsaacRunner(NavRunner):
    """Takes the scan and the camera images from Isaac Sim instead of the 2D LiDAR.

    This node still owns the robot and the actors. It sends their poses to
    `isaac/sensor_server.py`, which answers with sensor data that carries their stamp.
    """

    def __init__(self, camera=False):
        super().__init__(camera)
        self._reset_sensors()
        self.scene_pub = self.create_publisher(MarkerArray, "sim/scene", 1)
        self.create_subscription(LaserScan, "scan", self._on_scan, qos_profile_sensor_data)
        self.create_subscription(
            OccupancyGrid, "sim/bev", self._on_bev, qos_profile_sensor_data)
        for sector in SECTORS:
            self.create_subscription(
                Image, f"camera/{sector}/image",
                lambda _, s=sector: self._on_image(s), qos_profile_sensor_data)

    def _reset_sensors(self):
        self.scan_count = 0
        self.scan_clearance = math.inf  # to anything, including the warehouse itself
        self.image_counts = dict.fromkeys(SECTORS, 0)
        self.bev_count = 0
        self.bev_votes = Counter()  # scan returns that the grids confirm or contradict
        self.unpaired = {}  # stamp -> scan or grid that waits for the other

    def _on_scan(self, msg):
        self.scan_count += 1
        self._pair(msg)
        self.scan_clearance = min(self.scan_clearance, lidar.clearance(
            msg.ranges, HALF_LENGTH, HALF_WIDTH))

    def _on_bev(self, msg):
        self.bev_count += 1
        self._pair(msg)

    def _pair(self, msg):
        """Compare the scan and the grid of the same scene, whichever comes last."""
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        other = self.unpaired.pop(stamp, None)
        if other is None:
            self.unpaired[stamp] = msg
            if len(self.unpaired) > 10:  # its partner was dropped
                self.unpaired.pop(next(iter(self.unpaired)))
            return
        scan, grid = (msg, other) if isinstance(msg, LaserScan) else (other, msg)
        cells = np.array(grid.data, dtype=np.int8).reshape(bev.CELLS, bev.CELLS).T
        ranges = np.array(scan.ranges)
        hit = np.isfinite(ranges)
        confirmed, contradicted = bev.compare_with_scan(
            cells, ranges[hit] * np.cos(lidar.ANGLES[hit]),
            ranges[hit] * np.sin(lidar.ANGLES[hit]))
        self.bev_votes.update(returns=int(hit.sum()), confirmed=confirmed,
                              contradicted=contradicted)

    def _on_image(self, sector):
        self.image_counts[sector] += 1

    def _publish_scan(self, world, stamp):
        """Send the scene; the first marker is the robot, the others are actors."""
        robot = Marker(ns="robot", type=Marker.CUBE)
        robot.pose.position.x, robot.pose.position.y = world.x, world.y
        robot.pose.orientation.z = math.sin(world.yaw / 2)
        robot.pose.orientation.w = math.cos(world.yaw / 2)
        markers = [robot]
        for i, actor in enumerate(world.actors):
            if world.t < actor.visible_from:
                continue
            x, y, vx, vy = actor.state(world.t)
            heading = math.atan2(vy, vx)
            height = ACTOR_HEIGHT if actor.lidar_visible else LOW_HEIGHT
            marker = Marker(ns=str(actor.class_id), id=i, type=Marker.CYLINDER)
            marker.pose.position.x, marker.pose.position.y = float(x), float(y)
            marker.pose.position.z = height / 2
            marker.pose.orientation.z = math.sin(heading / 2)
            marker.pose.orientation.w = math.cos(heading / 2)
            marker.scale.x = marker.scale.y = 2.0 * actor.radius
            marker.scale.z = height
            markers.append(marker)
        for marker in markers:
            marker.header.stamp = stamp
            marker.header.frame_id = "odom"
        self.scene_pub.publish(MarkerArray(markers=markers))

    def wait_for_nav2(self, timeout=60.0):
        deadline = time.monotonic() + timeout
        while not self.scan_count and time.monotonic() < deadline:
            self._park(PERCEPTION_EVERY)
        if not self.scan_count:
            self.get_logger().error("Isaac Sim is not publishing scan")
            return False
        return super().wait_for_nav2(timeout)

    def _drive(self, world, scenario, request, until=lambda: False):
        self._reset_sensors()
        clearance = super()._drive(world, scenario, request, until)
        # Taken now, because the robot is parked at the start again after the drive.
        self.sensors = {
            "expected": round(world.t / (DT * PERCEPTION_EVERY)),
            "scans": self.scan_count,
            "images": dict(self.image_counts),
            "bev_grids": self.bev_count,
            "bev_votes": dict(self.bev_votes),
            "min_scan_clearance_m": None if math.isinf(self.scan_clearance)
            else round(self.scan_clearance, 2)}
        return clearance

    def _sensor_checks(self):
        enough = SENSOR_YIELD * self.sensors["expected"]
        gap = self.sensors["min_scan_clearance_m"]
        votes = Counter(self.sensors["bev_votes"])  # missing keys read zero
        judged = votes["confirmed"] + votes["contradicted"]
        return {
            "scan_margin_kept": gap is None or gap >= MARGIN - SCAN_SLACK,
            "scans_received": self.sensors["scans"] >= enough,
            "images_received": min(self.sensors["images"].values()) >= enough,
            "bev_received": self.sensors["bev_grids"] >= enough,
            # The scan comes from ray casts, the grid from overlap tests.
            "bev_matches_scan": votes["confirmed"] >= BEV_AGREEMENT * judged
            and (judged > 0 or votes["returns"] == 0),
        }

    def run(self, scenario):
        return {**super().run(scenario), "sensors": self.sensors}
