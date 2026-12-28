"""Random scenes for training the BEV model, and their files. No ROS, no GPU."""

import math
import os

import numpy as np

from scenario_runner.bev import CELLS, FREE, HALF_SIZE, RESOLUTION, GroundTruth
from scenario_runner.cameras import MOUNTS, Renderer
from scenario_runner.world import HALF_LENGTH, HALF_WIDTH, Actor, World

ROBOT_RADIUS = math.hypot(HALF_LENGTH, HALF_WIDTH) + 0.1
PERSON, PALLET = 1, 3  # as in robot_interfaces/TrackedObstacle
WALKING = 1.0  # m/s; only the direction shows in an image
# (class, radius, higher than the LiDAR). Isaac Sim keeps every obstacle it has ever
# shown, so scenes use a fixed set.
OBSTACLES = [(PERSON, 0.3, True)] * 4 + [
    (PALLET, radius, tall) for radius in (0.1, 0.3, 0.6, 0.8) for tall in (True, False)]


def _clear(free, radius):
    """Return the cells around which a disc of `radius` touches free cells only."""
    reach = math.ceil(radius / RESOLUTION)
    blocked = np.pad(~free, reach, constant_values=True)
    result = np.ones_like(free)
    for di in range(-reach, reach + 1):
        for dj in range(-reach, reach + 1):
            # The gap between the nearest edges of the two cells.
            gap = math.hypot(max(abs(di) - 1, 0), max(abs(dj) - 1, 0)) * RESOLUTION
            if gap < radius:
                result &= ~blocked[reach + di:reach + di + CELLS,
                                   reach + dj:reach + dj + CELLS]
    return result


def next_scene(rng, world, grid):
    """Return a new scene in the free space of `grid`, or None if there is no room.

    `grid` is the true grid of `world`. A free cell is in view of the robot, so the
    robot never ends up inside a rack or on the other side of a wall.
    """
    free = grid == FREE
    places = np.argwhere(_clear(free, ROBOT_RADIUS))
    if not len(places):
        return None

    def position(cell):
        """Return a random point of a cell, in base_link of `world`."""
        return (cell + rng.random(2)) * RESOLUTION - HALF_SIZE

    robot = position(rng.choice(places))
    present = rng.permutation(len(OBSTACLES))[:rng.integers(len(OBSTACLES) + 1)]
    placed = {}  # index -> position
    for index in present:
        radius = OBSTACLES[index][1]
        cells = np.argwhere(_clear(free, radius))
        centres = (cells + 0.5) * RESOLUTION - HALF_SIZE
        distance = np.hypot(*(centres - robot).T)
        ok = distance > ROBOT_RADIUS + radius + RESOLUTION
        for other, point in placed.items():
            ok &= (np.hypot(*(centres - point).T)
                   > radius + OBSTACLES[other][1] + RESOLUTION)
        if ok.any():
            # Without the weight, most obstacles would be far away.
            weight = ok / np.maximum(distance, 1.0)
            placed[index] = position(cells[rng.choice(len(cells), p=weight / weight.sum())])

    c, s = math.cos(world.yaw), math.sin(world.yaw)

    def to_odom(point):
        x, y = map(float, point)
        return world.x + c * x - s * y, world.y + s * x + c * y

    actors = []
    for index, (class_id, radius, tall) in enumerate(OBSTACLES):
        x, y = to_odom(placed.get(index, (0.0, 0.0)))
        heading = rng.uniform(-math.pi, math.pi)
        actors.append(Actor(
            x, y, WALKING * math.cos(heading), WALKING * math.sin(heading), radius, class_id,
            visible_from=0.0 if index in placed else math.inf, lidar_visible=tall))
    scene = World(actors)
    scene.x, scene.y = to_odom(robot)
    scene.yaw = rng.uniform(-math.pi, math.pi)
    return scene


def scenes(rng, capture):
    """Yield (world, images, grid) forever; `capture(world)` returns images and grid."""
    world = World([])
    while True:
        images, grid = capture(world)
        following = next_scene(rng, world, grid)
        at_start = not world.actors
        if following is None and at_start:
            raise RuntimeError("there is no free space around the start")
        if not at_start:  # the empty start would be in the data again and again
            yield world, images, grid
        world = following or World([])


def capture_synthetic():
    """Return a `capture` that draws red discs on an empty floor."""
    renderer, truth = Renderer(), GroundTruth()

    def capture(world):
        discs = [(x, y, actor.radius) for actor, x, y, _, _ in world.obstacles()
                 if world.t >= actor.visible_from]
        return np.stack([renderer.render(name, discs) for name in MOUNTS]), truth.grid(discs)

    return capture


def save_episode(directory, samples):
    """Write (world, images, grid) samples as the next episode; return its path.

    Plain .npy files, so that training can map them instead of loading everything.
    """
    directory.mkdir(parents=True, exist_ok=True)
    taken = [int(p.name.split("_")[1]) for p in directory.glob("episode_*")]
    path = directory / f"episode_{max(taken, default=-1) + 1:04d}"
    # Renamed at the end, so an interrupted write never looks like an episode.
    partial = directory / f".{path.name}.{os.getpid()}"
    partial.mkdir()
    worlds, images, grids = zip(*samples)
    np.save(partial / "images.npy", np.stack(images))
    np.save(partial / "grids.npy", np.stack(grids))
    np.save(partial / "poses.npy", np.array([(w.x, w.y, w.yaw) for w in worlds]))
    partial.rename(path)
    return path
