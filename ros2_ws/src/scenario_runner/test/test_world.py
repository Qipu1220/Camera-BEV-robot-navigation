import math

import pytest

from scenario_runner.world import Actor, World


def test_clearance_is_measured_from_the_footprint_edge():
    assert World([Actor(2.0, 0.0, radius=0.5)]).clearance() == pytest.approx(1.1)
    assert World([Actor(0.0, 0.0)]).clearance() < 0
    assert World([]).clearance() == math.inf


def test_braking_is_limited():
    world = World([])
    world.linear = 1.0
    world.step(0.0, 0.0, 0.1)
    assert world.linear == pytest.approx(0.9)


def test_obstacles_are_in_the_robot_frame():
    world = World([Actor(0.0, 2.0, vy=-1.0)])
    world.yaw = math.pi / 2
    _, x, y, vx, vy = world.obstacles()[0]
    assert (x, y, vx, vy) == pytest.approx((2.0, 0.0, -1.0, 0.0))


def test_an_actor_stops_at_its_stop_time():
    actor = Actor(1.0, 0.0, vx=1.0, stop_time=2.0)
    assert actor.state(1.0) == pytest.approx((2.0, 0.0, 1.0, 0.0))
    assert actor.state(5.0) == pytest.approx((3.0, 0.0, 0.0, 0.0))
