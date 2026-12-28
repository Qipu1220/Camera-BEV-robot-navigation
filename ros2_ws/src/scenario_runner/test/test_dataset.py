import itertools
import math

import numpy as np
import pytest

from scenario_runner.bev import (FREE, HALF_SIZE, OCCUPIED, RESOLUTION, UNKNOWN, GroundTruth,
                                 StaticLayer)
from scenario_runner.dataset import (OBSTACLES, capture_synthetic, next_scene, save_episode,
                                     scenes)
from scenario_runner.world import World


def visible(world):
    return [(a, x, y) for a, x, y, _, _ in world.obstacles() if a.visible_from == 0.0]


def in_room(x, y, half):
    """Walls 0.4 m thick around a room of 12 m x 6 m."""
    return (abs(x) + half > 6.0 or abs(y) + half > 3.0) and (
        abs(x) - half < 6.4 and abs(y) - half < 3.4)


def test_scenes_stay_inside_the_room_and_keep_their_distance():
    truth = GroundTruth(StaticLayer(in_room, half_size=12.0))
    seen = []

    def capture(world):
        grid = truth.grid([(x, y, a.radius) for a, x, y in visible(world)],
                          (world.x, world.y, world.yaw))
        return None, grid

    for world, _, _ in itertools.islice(scenes(np.random.default_rng(1), capture), 60):
        assert abs(world.x) < 5.5 and abs(world.y) < 2.5
        obstacles = visible(world)
        world.actors = [a for a, _, _ in obstacles]
        assert world.clearance() > 0
        seen += [a.class_id for a, _, _ in obstacles]
        for actor, _, _ in obstacles:
            assert abs(actor.x) + actor.radius < 6.05 and abs(actor.y) + actor.radius < 3.05
        for (a, ax, ay), (b, bx, by) in itertools.combinations(obstacles, 2):
            assert math.hypot(ax - bx, ay - by) > a.radius + b.radius
    assert set(seen) == {class_id for class_id, _, _ in OBSTACLES}


def test_no_scene_without_free_space():
    grid = np.full((200, 200), UNKNOWN, dtype=np.int8)
    assert next_scene(np.random.default_rng(0), World([]), grid) is None
    with pytest.raises(RuntimeError, match="no free space"):
        next(scenes(np.random.default_rng(0), lambda world: (None, grid)))


def test_images_and_grids_belong_together():
    for world, images, grid in itertools.islice(
            scenes(np.random.default_rng(2), capture_synthetic()), 5):
        assert images.shape == (4, 256, 384, 3)
        assert (grid == FREE).any()
        for actor, x, y in visible(world):
            i, j = (int((v + HALF_SIZE) / RESOLUTION) for v in (x, y))
            if 0 <= i < 200 and 0 <= j < 200:
                assert grid[i, j] in (OCCUPIED, UNKNOWN)


def test_episodes_are_added_and_read_back(tmp_path):
    samples = list(itertools.islice(scenes(np.random.default_rng(3), capture_synthetic()), 2))
    first, second = save_episode(tmp_path, samples), save_episode(tmp_path, samples)
    assert [first.name, second.name] == ["episode_0000", "episode_0001"]
    assert (np.load(second / "images.npy")[1] == samples[1][1]).all()
    assert (np.load(second / "grids.npy")[1] == samples[1][2]).all()
    assert np.load(second / "poses.npy").shape == (2, 3)
    assert len(list(tmp_path.iterdir())) == 2
