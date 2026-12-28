import math

import numpy as np
import pytest

from scenario_runner.lidar import ANGLES, BEAMS, clearance, scan
from scenario_runner.world import shelf

AHEAD = BEAMS // 2


def test_a_beam_measures_the_near_edge():
    assert ANGLES[AHEAD] == pytest.approx(0.0)
    assert scan([(3.0, 0.0, 0.5)])[AHEAD] == pytest.approx(2.5)


def test_beams_that_hit_nothing_read_infinity():
    ranges = scan([(3.0, 0.0, 0.5)])
    assert np.isinf(ranges[0])  # straight behind
    assert np.isinf(scan([])).all()
    assert np.isinf(scan([(20.0, 0.0, 0.5)])).all()


def test_the_nearest_object_hides_those_behind_it():
    assert scan([(6.0, 0.0, 0.5), (3.0, 0.0, 0.5)])[AHEAD] == pytest.approx(2.5)


def test_an_object_on_the_left_has_a_positive_angle():
    hits = ANGLES[np.isfinite(scan([(0.0, 2.0, 0.3)]))]
    assert hits.mean() == pytest.approx(math.pi / 2, abs=0.02)


def test_a_shelf_has_no_gaps():
    actors = shelf(-1.0, 4.0, 1.5)
    assert (actors[0].x, actors[-1].x) == pytest.approx((-1.0, 4.0))
    ranges = scan([(a.x, a.y, a.radius) for a in actors])
    across = (ANGLES > math.radians(25)) & (ANGLES < math.radians(120))
    assert np.isfinite(ranges[across]).all()


def test_clearance_is_measured_from_the_footprint():
    assert clearance(scan([]), 0.4, 0.3) == math.inf
    assert clearance(scan([(3.0, 0.0, 0.5)]), 0.4, 0.3) == pytest.approx(2.1)
    assert clearance(scan([(0.0, -2.0, 0.5)]), 0.4, 0.3) == pytest.approx(1.2)
