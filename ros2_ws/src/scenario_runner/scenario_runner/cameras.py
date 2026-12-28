"""Four synthetic cameras that look down at a flat floor. No ROS, no GPU."""

import math

import numpy as np

HEIGHT, WIDTH = 256, 384
FOCAL = 152.5  # pixels; 80 degrees vertical, 103 degrees horizontal
MOUNT_HEIGHT = 1.0
PITCH = math.radians(40)  # downwards
# name -> (x, y, yaw) in base_link. The order is the camera order of the model.
MOUNTS = {
    "front": (0.4, 0.0, 0.0),
    "rear": (-0.4, 0.0, math.pi),
    "left": (0.0, 0.3, math.pi / 2),
    "right": (0.0, -0.3, -math.pi / 2),
}
FLOOR = (120, 120, 120)
SKY = (180, 200, 230)
OBSTACLE = (255, 0, 0)


def _axes(yaw):
    """Return the forward, right and down axes of the camera in base_link."""
    c, s, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(PITCH), math.sin(PITCH)
    return (np.array([c * cp, s * cp, -sp]), np.array([s, -c, 0.0]),
            np.array([-c * sp, -s * sp, -cp]))


def project(name, x, y, z=0.0):
    """Project points at height `z`; return pixel u, v and whether they are in the image."""
    mx, my, yaw = MOUNTS[name]
    forward, right, down = _axes(yaw)
    points = np.stack([x - mx, y - my, np.full_like(x, z - MOUNT_HEIGHT)], axis=-1)
    depth = points @ forward
    safe = np.where(depth > 1e-6, depth, 1.0)
    u = (WIDTH - 1) / 2 + FOCAL * (points @ right) / safe
    v = (HEIGHT - 1) / 2 + FOCAL * (points @ down) / safe
    seen = (depth > 1e-6) & (u >= 0) & (u <= WIDTH - 1) & (v >= 0) & (v <= HEIGHT - 1)
    return u, v, seen


def _floor_points(name):
    """Return where the ray of each pixel meets the floor; NaN above the horizon."""
    mx, my, yaw = MOUNTS[name]
    forward, right, down = _axes(yaw)
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH]
    rays = (forward + ((u - (WIDTH - 1) / 2) / FOCAL)[..., None] * right
            + ((v - (HEIGHT - 1) / 2) / FOCAL)[..., None] * down)
    with np.errstate(divide="ignore"):
        scale = np.where(rays[..., 2] < -1e-6, -MOUNT_HEIGHT / rays[..., 2], np.nan)
    return mx + scale * rays[..., 0], my + scale * rays[..., 1]


class Renderer:
    """Draws obstacles as flat red discs, so the floor projection is exact."""

    def __init__(self):
        self._floor = {name: _floor_points(name) for name in MOUNTS}
        self._background = {
            name: np.where(np.isnan(x)[..., None], SKY, FLOOR).astype(np.uint8)
            for name, (x, _) in self._floor.items()
        }

    def render(self, name, discs):
        """Return an RGB image of `discs`, a list of (x, y, radius) in base_link."""
        image = self._background[name].copy()
        x, y = self._floor[name]
        for cx, cy, radius in discs:
            image[(x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2] = OBSTACLE
        return image
