"""How well predicted occupancy matches the true grid. NumPy only."""

import numpy as np
from scenario_runner import bev

NEAR = 5.0  # metres; the range of UC-01


class Metrics:
    """Counts cells over many grids. Cells that no camera sees do not count."""

    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.counts = dict.fromkeys(
            ("both", "either", "near_occupied", "near_found", "near_free", "near_false"), 0)
        self.near = np.hypot(*bev.cell_centres()) < NEAR

    def add(self, probability, grid):
        """Add one grid; `probability` has its shape."""
        predicted = ~(probability < self.threshold)  # like bev_node, NaN is occupied
        occupied, free = grid == bev.OCCUPIED, grid == bev.FREE
        for name, cells in {
            "both": predicted & occupied,
            "either": (predicted & (occupied | free)) | occupied,
            "near_occupied": occupied & self.near,
            "near_found": occupied & self.near & bev.touches(predicted),
            "near_free": free & self.near & ~bev.touches(occupied),
            "near_false": free & self.near & ~bev.touches(occupied) & predicted,
        }.items():
            self.counts[name] += int(cells.sum())

    def result(self):
        def share(part, whole):
            return self.counts[part] / self.counts[whole] if self.counts[whole] else None

        return {
            "iou": share("both", "either"),
            # One cell of error is allowed in the next two.
            "recall_5m": share("near_found", "near_occupied"),
            "false_alarms_5m": share("near_false", "near_free"),
        }
