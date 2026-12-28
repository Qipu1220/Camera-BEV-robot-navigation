import math

import numpy as np
import pytest

from scenario_runner import lidar
from scenario_runner.bev import (FREE, HALF_SIZE, OCCUPIED, RESOLUTION, UNKNOWN, GroundTruth,
                                 StaticLayer, cell_centres, compare_with_circles,
                                 compare_with_scan)
from scenario_runner.world import shelf

X, Y = cell_centres()


def cell(x, y):
    return int((x + HALF_SIZE) / RESOLUTION), int((y + HALF_SIZE) / RESOLUTION)


def boxes(*rects):
    """A building of (x_min, x_max, y_min, y_max) boxes."""
    return lambda x, y, half: any(
        x + half > x0 and x - half < x1 and y + half > y0 and y - half < y1
        for x0, x1, y0, y1 in rects)


def test_rows_run_forward_and_columns_run_left():
    grid = GroundTruth().grid([(4.0, 2.0, 0.3)])
    assert grid[cell(3.75, 1.95)] == OCCUPIED
    assert grid[cell(2.0, 4.0)] == FREE


def test_empty_floor_is_free_except_where_no_camera_looks():
    grid = GroundTruth().grid([])
    assert not (grid == OCCUPIED).any()
    assert (grid[(abs(X) > 0.7) | (abs(Y) > 0.6)] == FREE).all()
    assert grid[cell(0.05, 0.05)] == UNKNOWN  # under the robot


@pytest.mark.parametrize("x, y", [(3.0, 0.0), (-3.0, 0.0), (0.0, 3.0), (0.0, -3.0)])
def test_what_is_behind_an_obstacle_is_unknown(x, y):
    grid = GroundTruth().grid([(x, y, 0.5)])
    assert grid[cell(0.6 * x, 0.6 * y)] == FREE
    assert grid[cell(2 * x, 2 * y)] == UNKNOWN
    assert grid[cell(-x, -y)] == FREE


@pytest.mark.parametrize("yaw", np.radians([0, 3, 10, 30]))
@pytest.mark.parametrize("face", [1.0, 1.5])
def test_the_face_of_a_shelf_along_the_aisle_is_seen(face, yaw):
    truth = GroundTruth(StaticLayer(boxes((-24.0, 24.0, face, face + 1.0))))
    occupied, _ = truth.occupancy([], (0.0, 0.0, yaw))
    grid = truth.grid([], (0.0, 0.0, yaw))
    behind = math.sin(yaw) * X + math.cos(yaw) * Y - face
    front = np.pad(~occupied & (behind < 0), 1)
    surface = occupied & (front[:-2, 1:-1] | front[2:, 1:-1] | front[1:-1, :-2])
    assert surface.sum() > 150
    assert (grid[surface] == OCCUPIED).mean() > 0.9  # the rest is behind steps of the raster
    assert (grid[behind > 0.3] == UNKNOWN).all()


def test_a_small_object_does_not_fall_between_cells():
    assert (GroundTruth().grid([(3.0, 0.0, 0.01)]) == OCCUPIED).any()


def test_the_static_layer_matches_the_building():
    layer = StaticLayer(boxes((1.0, 1.5, -2.0, 2.0)), half_size=4.0)
    hit, covered = layer.sample(np.array([1.25, 0.9, 1.6, 99.0]), np.array([0.0, 0, 0, 0]))
    assert hit.tolist() == [True, False, False, False]
    assert covered.tolist() == [True, True, True, False]


def test_empty_space_needs_few_queries():
    calls = []
    StaticLayer(lambda *box: bool(calls.append(box)))
    assert len(calls) < 1000


def test_the_building_turns_against_the_robot():
    # A wall at x = 5 in the odometry frame; the robot at x = 2 faces +y.
    truth = GroundTruth(StaticLayer(boxes((5.0, 5.3, -20.0, 20.0))))
    grid = truth.grid([], pose=(2.0, 0.0, math.pi / 2))
    assert grid[cell(0.05, -3.05)] == OCCUPIED  # 3 m to the right
    assert grid[cell(0.05, -2.5)] == FREE
    assert grid[cell(0.05, -5.0)] == UNKNOWN
    assert grid[cell(5.0, 0.05)] == FREE


@pytest.mark.parametrize("yaw", np.radians([0, 17, 45, 80]))
def test_a_thin_post_is_never_missed(yaw):
    layer = StaticLayer(boxes((3.01, 3.02, 0.01, 0.02)))
    for x in np.arange(0.0, 0.1, 0.013):
        occupied, _ = GroundTruth(layer).occupancy([], (x, 0.0, yaw))
        assert occupied.any()


def test_nothing_is_known_beyond_the_static_layer():
    truth = GroundTruth(StaticLayer(boxes(), half_size=5.0))
    grid = truth.grid([])
    assert grid[cell(3.0, 0.0)] == FREE
    assert (grid[abs(X) > 6.5] == UNKNOWN).all()


@pytest.mark.parametrize("pose", [(0.0, 0.0, 0.0), (2.0, 0.3, 0.6), (4.0, -0.5, -2.5)])
def test_no_hidden_cell_is_free(pose):
    """Check every free cell with an exact line of sight from the cameras."""
    from scenario_runner.cameras import MOUNTS
    discs = [(3.0, 0.5, 0.3), (-2.0, -3.0, 0.6), (1.0, 4.0, 0.3)]
    grid = GroundTruth(StaticLayer(boxes((-30, 30, -2.6, -2.5)))).grid(discs, pose)
    visible = np.zeros(grid.shape, dtype=bool)
    for mx, my, _ in MOUNTS.values():
        dx, dy = X - mx, Y - my
        hidden = np.zeros(grid.shape, dtype=bool)
        for cx, cy, radius in discs:
            t = (((cx - mx) * dx + (cy - my) * dy) / (dx ** 2 + dy ** 2)).clip(0, 1)
            hidden |= np.hypot(mx + t * dx - cx, my + t * dy - cy) < radius
        # The wall is a line in the odometry frame.
        s, c = math.sin(pose[2]), math.cos(pose[2])
        start, end = (pose[1] + s * px + c * py + 2.55 for px, py in ((mx, my), (X, Y)))
        visible |= ~hidden & (start * end > 0)
    assert (grid == FREE).any()
    assert visible[grid == FREE].all()


def scan_points(discs):
    ranges = lidar.scan(discs)
    hit = np.isfinite(ranges)
    return ranges[hit] * np.cos(lidar.ANGLES[hit]), ranges[hit] * np.sin(lidar.ANGLES[hit])


def test_the_scan_confirms_a_correct_grid_and_contradicts_a_mirrored_one():
    discs = [(a.x, a.y, a.radius) for a in shelf(-2.0, 5.0, 1.8)] + [(4.0, -1.0, 0.6)]
    grid = GroundTruth().grid(discs)
    confirmed, contradicted = compare_with_scan(grid, *scan_points(discs))
    assert confirmed > 50
    assert contradicted == 0
    for wrong in (grid[:, ::-1], grid.T, np.roll(grid, 5, axis=1)):
        confirmed, contradicted = compare_with_scan(wrong, *scan_points(discs))
        assert contradicted > 0.05 * (confirmed + contradicted)


def test_perceived_circles_are_compared_with_the_true_grid():
    grid = GroundTruth().grid([(3.0, 0.0, 0.3), (0.0, 3.0, 0.3)])
    both = compare_with_circles(grid, [(3.0, 0.0, 0.3), (0.0, 3.0, 0.3)])
    assert both["covered"] == both["occupied"] > 0
    assert (both["circles"], both["false_circles"]) == (2, 0)

    one = compare_with_circles(grid, [(3.0, 0.0, 0.3), (-3.0, 0.0, 0.2)])
    assert 0 < one["covered"] < one["occupied"]
    assert one["false_circles"] == 1  # there is only free floor behind the robot

    # What is hidden, or far away, is not judged.
    assert compare_with_circles(grid, [(4.5, 0.0, 0.2), (-8.0, 0.0, 0.2)]) == {
        "occupied": both["occupied"], "covered": 0, "circles": 1, "false_circles": 0}
