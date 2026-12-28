"""Minimal 2D world with ground-truth perception. No ROS, no GPU."""

import math
from dataclasses import dataclass, field

HALF_LENGTH = 0.40
HALF_WIDTH = 0.30
MARGIN = 0.30  # clearance every scenario must keep
MAX_DECEL = 1.0
MAX_ACCEL = 1.0


@dataclass
class Actor:
    """A circle that moves at constant velocity from `start_time` to `stop_time`."""

    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 0.3
    class_id: int = 0
    start_time: float = 0.0
    stop_time: float = math.inf
    visible_from: float = 0.0  # hidden from perception before this time
    lidar_visible: bool = True  # False for objects below the LiDAR plane

    def state(self, t):
        moving = self.start_time <= t < self.stop_time
        dt = max(0.0, min(t, self.stop_time) - self.start_time)
        velocity = (self.vx, self.vy) if moving else (0.0, 0.0)
        return self.x + self.vx * dt, self.y + self.vy * dt, *velocity


def shelf(x_start, x_end, y, radius=0.3):
    """Return a row of overlapping circles along the x axis."""
    count = math.ceil((x_end - x_start) / radius) + 1
    step = (x_end - x_start) / (count - 1)
    return [Actor(x_start + i * step, y, radius=radius) for i in range(count)]


@dataclass
class Scenario:
    name: str
    command: tuple  # (linear, angular) requested by the planner
    expected_reason: str  # must be reported at least once
    expect_stopped: bool  # required state at the end
    actors: list = field(default_factory=list)
    duration: float = 6.0
    # Seconds after which the named fault is active.
    camera_lost: dict = field(default_factory=dict)  # sector -> time
    perception_frozen_at: float = math.inf


SCENARIOS = [
    Scenario("clear_aisle", (1.0, 0.0), "CLEAR", False),
    Scenario("static_pallet", (1.0, 0.0), "OBSTACLE", True,
             [Actor(5.0, 0.0, radius=0.6, class_id=3)], duration=10.0),
    # Seen early: slowing down is enough.
    Scenario("person_crossing", (1.0, 0.0), "OBSTACLE_AHEAD", False,
             [Actor(4.0, 3.0, vy=-1.2, class_id=1, start_time=1.0)], duration=8.0),
    # Steps out from behind a shelf: the robot must stop, then resume.
    Scenario("person_emerging", (1.0, 0.0), "OBSTACLE", False,
             [Actor(3.5, 2.0, vy=-1.6, class_id=1, start_time=2.0, visible_from=2.2)],
             duration=8.0),
    # Enters the aisle just ahead, walks on almost as fast as the robot, then stops.
    Scenario("person_ahead_stops", (1.0, 0.0), "OBSTACLE", True,
             [Actor(2.75, 0.0, vx=0.95, class_id=1, start_time=2.0, stop_time=3.5,
                    visible_from=2.0)], duration=12.0),
    Scenario("front_camera_lost", (1.0, 0.0), "BLIND_DIRECTION", True,
             camera_lost={"front": 2.0}),
    Scenario("rear_camera_lost", (1.0, 0.0), "SECTOR_BLIND", False,
             camera_lost={"rear": 2.0}),
    Scenario("perception_frozen", (1.0, 0.0), "PERCEPTION_STALE", True,
             perception_frozen_at=2.0),
]


class World:
    def __init__(self, actors):
        self.actors = actors
        self.t = self.x = self.y = self.yaw = 0.0
        self.linear = self.angular = 0.0

    def step(self, target_linear, target_angular, dt):
        """Advance time; the base follows the command with limited acceleration."""
        change = target_linear - self.linear
        braking = abs(target_linear) < abs(self.linear)
        limit = (MAX_DECEL if braking else MAX_ACCEL) * dt
        self.linear += max(-limit, min(limit, change))
        self.angular = target_angular
        self.yaw += self.angular * dt
        self.x += self.linear * math.cos(self.yaw) * dt
        self.y += self.linear * math.sin(self.yaw) * dt
        self.t += dt

    def obstacles(self):
        """Return (actor, x, y, vx, vy) in the robot frame."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        result = []
        for actor in self.actors:
            ax, ay, vx, vy = actor.state(self.t)
            dx, dy = ax - self.x, ay - self.y
            result.append((actor, c * dx + s * dy, -s * dx + c * dy,
                           c * vx + s * vy, -s * vx + c * vy))
        return result

    def clearance(self):
        """Distance from the footprint to the nearest actor; <= 0 is contact."""
        gaps = [
            math.hypot(max(abs(x) - HALF_LENGTH, 0.0), max(abs(y) - HALF_WIDTH, 0.0))
            - actor.radius
            for actor, x, y, _, _ in self.obstacles()
        ]
        return min(gaps, default=math.inf)
