import numpy as np
import pytest

from scenario_runner.cameras import OBSTACLE, Renderer, project
from scenario_runner.make_proxy_model import CELLS, RESOLUTION, floor_grid
from scenario_runner.world import HALF_LENGTH, HALF_WIDTH


@pytest.mark.parametrize("camera, x, y", [
    ("front", 3.0, 0.5), ("rear", -3.0, 0.5), ("left", 0.5, 3.0), ("right", 0.5, -3.0)])
def test_a_disc_is_drawn_where_it_projects(camera, x, y):
    image = Renderer().render(camera, [(x, y, 0.3)])
    u, v, seen = project(camera, np.array(x), np.array(y))
    assert seen
    assert tuple(image[round(float(v)), round(float(u))]) == OBSTACLE
    red = np.argwhere((image == OBSTACLE).all(axis=-1))
    assert red.mean(axis=0) == pytest.approx([float(v), float(u)], abs=3)


def test_cameras_leave_no_gap_around_the_robot():
    _, mask = floor_grid()
    centres = (np.arange(CELLS) + 0.5 - CELLS / 2) * RESOLUTION
    x, y = np.meshgrid(centres, centres, indexing="ij")
    near = (abs(x) < HALF_LENGTH + 0.3) & (abs(y) < HALF_WIDTH + 0.3)
    assert mask.max(axis=0)[0][~near].all()
