"""Ground-truth BEV grid: free, occupied or not seen by any camera. No ROS, no GPU.

Same layout as the output of the model (see bev_perception/postprocess.hpp): centred
on base_link, row = x (forward), column = y (left).
"""

import math

import numpy as np

from scenario_runner.cameras import MOUNTS, project

CELLS = 200
RESOLUTION = 0.1  # metres per cell
HALF_SIZE = CELLS * RESOLUTION / 2
FREE, OCCUPIED, UNKNOWN = 0, 100, -1  # as in nav_msgs/OccupancyGrid

BEAMS = 1440  # lines of sight per camera
STEP = RESOLUTION / 2  # along a line of sight


def cell_centres():
    """Return x and y of every cell in base_link."""
    centres = (np.arange(CELLS) + 0.5) * RESOLUTION - HALF_SIZE
    return np.meshgrid(centres, centres, indexing="ij")


def touches(cells):
    """Return which cells are in `cells` or next to one of them, also diagonally."""
    padded = np.pad(cells, 1)
    rows = padded[:-2] | padded[1:-1] | padded[2:]
    return rows[:, :-2] | rows[:, 1:-1] | rows[:, 2:]


class StaticLayer:
    """What never moves, rasterised once in the odometry frame.

    `hits_box(x, y, half)` tells whether anything touches the square of half-width
    `half` around (x, y). Empty squares are not divided further, so a mostly empty
    building needs few queries.
    """

    RESOLUTION = 0.05  # finer than the BEV grid, which is rotated against this one
    BLOCK = 64  # cells per side of the first squares; a power of two

    def __init__(self, hits_box, half_size=24.0):
        blocks = math.ceil(2 * half_size / (self.BLOCK * self.RESOLUTION))
        self.cells = blocks * self.BLOCK
        self.half_size = self.cells * self.RESOLUTION / 2
        self.occupied = np.zeros((self.cells, self.cells), dtype=bool)
        todo = [(i * self.BLOCK, j * self.BLOCK, self.BLOCK)
                for i in range(blocks) for j in range(blocks)]
        while todo:
            i, j, size = todo.pop()
            half = size * self.RESOLUTION / 2
            if not hits_box(i * self.RESOLUTION + half - self.half_size,
                            j * self.RESOLUTION + half - self.half_size, half):
                continue
            if size == 1:
                self.occupied[i, j] = True
                continue
            size //= 2
            todo += [(i + di, j + dj, size) for di in (0, size) for dj in (0, size)]

    def sample(self, x, y):
        """Return whether points are occupied, and whether the layer covers them."""
        i = np.floor((x + self.half_size) / self.RESOLUTION).astype(int)
        j = np.floor((y + self.half_size) / self.RESOLUTION).astype(int)
        covered = (i >= 0) & (i < self.cells) & (j >= 0) & (j < self.cells)
        last = self.cells - 1
        return self.occupied[i.clip(0, last), j.clip(0, last)] & covered, covered


class GroundTruth:
    """Turns obstacles and a robot pose into the grid a perfect model would return.

    Every obstacle hides what is behind it, whatever its height. This can call a cell
    unknown that a camera sees over a low pallet, but never calls a hidden cell free.
    """

    def __init__(self, static=None):
        self.static = static
        self.x, self.y = cell_centres()
        # Points closer together than a static cell, so that no thin post is missed.
        offsets = (np.arange(3) - 1) * RESOLUTION / 3
        self._samples = [(self.x + dx, self.y + dy) for dx in offsets for dy in offsets]
        self._views = [self._view(name) for name in MOUNTS]

    def _view(self, name):
        """Precompute the lines of sight of a camera; it is fixed to the grid."""
        mx, my, _ = MOUNTS[name]
        angles = np.arange(BEAMS) * (2 * math.pi / BEAMS)
        distances = np.arange(0.0, 2 * math.sqrt(2) * HALF_SIZE, STEP)
        i, j = (np.floor((m + np.outer(f(angles), distances) + HALF_SIZE) / RESOLUTION)
                .astype(int) for m, f in ((mx, np.cos), (my, np.sin)))
        inside = (i >= 0) & (i < CELLS) & (j >= 0) & (j < CELLS)
        # The extra index past the grid is always empty.
        line_cells = np.where(inside, i * CELLS + j, CELLS * CELLS)

        _, _, in_image = project(name, self.x, self.y)
        beam = np.arctan2(self.y - my, self.x - mx) % (2 * math.pi) * BEAMS / (2 * math.pi)
        below = np.floor(beam).astype(int) % BEAMS
        return (line_cells, in_image, np.hypot(self.x - mx, self.y - my),
                below, (below + 1) % BEAMS)

    def occupancy(self, discs, pose=(0.0, 0.0, 0.0)):
        """Return which cells an obstacle touches, and which cells are known at all."""
        occupied = np.zeros((CELLS, CELLS), dtype=bool)
        known = np.ones_like(occupied)
        for cx, cy, radius in discs:
            dx = np.maximum(abs(self.x - cx) - RESOLUTION / 2, 0.0)
            dy = np.maximum(abs(self.y - cy) - RESOLUTION / 2, 0.0)
            occupied |= dx ** 2 + dy ** 2 <= radius ** 2
        if self.static is not None:
            px, py, yaw = pose
            c, s = math.cos(yaw), math.sin(yaw)
            for x, y in self._samples:
                hit, covered = self.static.sample(px + c * x - s * y, py + s * x + c * y)
                occupied |= hit
                known &= covered
        return occupied, known

    def grid(self, discs, pose=(0.0, 0.0, 0.0)):
        """Return the int8 grid; `discs` are (x, y, radius) in base_link.

        `pose` is the robot in the odometry frame and only moves the static layer.
        """
        occupied, known = self.occupancy(discs, pose)
        # Where the static layer ends, nothing is known about what blocks the view.
        blocking = np.append(occupied | ~known, False)
        seen = np.zeros_like(occupied)
        in_any_image = np.zeros_like(occupied)
        for line_cells, in_image, distance, below, above in self._views:
            blocked = blocking[line_cells]
            first = np.where(blocked.any(axis=1), blocked.argmax(axis=1) * STEP, np.inf)
            near = np.minimum(first[below], first[above])
            far = np.maximum(first[below], first[above])
            # Of an obstacle, the cells at the surface are seen.
            reach = np.where(occupied, far + 1.5 * RESOLUTION, near)
            seen |= in_image & (distance < reach)
            in_any_image |= in_image
        # A line that grazes a long face enters it far from most of its cells. These are
        # seen as well if the floor right in front of them is.
        seen |= occupied & in_any_image & touches(seen & ~occupied)
        return np.where(seen & known, np.where(occupied, OCCUPIED, FREE),
                        UNKNOWN).astype(np.int8)


def compare_with_circles(grid, circles, reach=5.0):
    """Compare perceived obstacles, (x, y, radius) in base_link, with the true `grid`.

    Within `reach` of the robot, counts the occupied cells, those of them that a circle
    covers (one cell of error allowed), and the circles that touch known free floor only.
    """
    x, y = cell_centres()
    near = np.hypot(x, y) <= reach
    occupied = near & (grid == OCCUPIED)
    covered = np.zeros_like(occupied)
    judged = false_circles = 0
    for cx, cy, radius in circles:
        distance = math.hypot(cx, cy)
        if distance > reach + radius + RESOLUTION:
            continue  # touches no cell within reach
        touched = np.hypot(x - cx, y - cy) <= radius + RESOLUTION
        covered |= touched
        if distance <= reach:
            judged += 1
            false_circles += bool((grid[touched] == FREE).all())
    return {"occupied": int(occupied.sum()), "covered": int((occupied & covered).sum()),
            "circles": judged, "false_circles": false_circles}


def compare_with_scan(grid, x, y):
    """Count range returns at (x, y) in base_link that `grid` confirms and contradicts.

    A return is confirmed by an occupied cell at most one cell away, and contradicted
    by a free cell without one. Returns in unknown cells or off the grid say nothing.
    """
    i = np.floor((np.asarray(x) + HALF_SIZE) / RESOLUTION).astype(int)
    j = np.floor((np.asarray(y) + HALF_SIZE) / RESOLUTION).astype(int)
    inside = (i >= 0) & (i < CELLS) & (j >= 0) & (j < CELLS)
    i, j = i[inside], j[inside]
    padded = np.pad(grid == OCCUPIED, 1)
    near = np.zeros(i.shape, dtype=bool)
    for di in range(3):
        for dj in range(3):
            near |= padded[i + di, j + dj]
    return int(near.sum()), int(((grid[i, j] == FREE) & ~near).sum())
