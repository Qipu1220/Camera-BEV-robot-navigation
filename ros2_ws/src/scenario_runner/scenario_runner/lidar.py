"""A planar LiDAR in the 2D world. No ROS, no GPU."""

import math

import numpy as np

BEAMS = 360
MAX_RANGE = 10.0
ANGLES = -math.pi + np.arange(BEAMS) * (2 * math.pi / BEAMS)


def scan(discs):
    """Return the range of each beam; `discs` are (x, y, radius) in the LiDAR frame.

    A beam that hits nothing within MAX_RANGE reads infinity.
    """
    ranges = np.full(BEAMS, np.inf)
    cos, sin = np.cos(ANGLES), np.sin(ANGLES)
    for x, y, radius in discs:
        along = x * cos + y * sin  # closest approach of the beam to the centre
        half_chord_sq = radius ** 2 - (x * sin - y * cos) ** 2
        hit = (half_chord_sq >= 0) & (along > 0)
        entry = along - np.sqrt(np.where(hit, half_chord_sq, 0.0))
        ranges = np.where(hit, np.minimum(ranges, np.maximum(entry, 0.0)), ranges)
    return np.where(ranges <= MAX_RANGE, ranges, np.inf)


def clearance(ranges, half_length, half_width):
    """Distance from a centred footprint to the nearest return of a scan."""
    ranges = np.asarray(ranges, dtype=float)
    hit = np.isfinite(ranges)
    x, y = ranges[hit] * np.cos(ANGLES[hit]), ranges[hit] * np.sin(ANGLES[hit])
    gaps = np.hypot(np.maximum(np.abs(x) - half_length, 0.0),
                    np.maximum(np.abs(y) - half_width, 0.0))
    return float(gaps.min(initial=np.inf))
