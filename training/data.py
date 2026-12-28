"""Recorded episodes as training samples."""

import bisect
import itertools

import numpy as np
import torch
from model import FREE, OCCUPIED, UNKNOWN
from scenario_runner import bev
from scenario_runner.cameras import MOUNTS, project

IGNORE = -100  # cells without a label, as in torch.nn.functional.cross_entropy
FRONT, REAR, LEFT, RIGHT = range(len(MOUNTS))


def classes(grid):
    """Turn a recorded grid into class numbers."""
    result = np.full(grid.shape, UNKNOWN, dtype=np.int64)
    result[grid == bev.FREE] = FREE
    result[grid == bev.OCCUPIED] = OCCUPIED
    return result


def mirror(images, labels):
    """Swap left and right; the mounts are symmetric, so this is exact."""
    return images[[FRONT, REAR, RIGHT, LEFT]][:, :, ::-1], labels[:, ::-1]


def turn(images, labels):
    """Turn the robot by 180 degrees."""
    return images[[REAR, FRONT, RIGHT, LEFT]], labels[::-1, ::-1]


class Episodes(torch.utils.data.Dataset):
    """All samples in the given directories. `augment` is for training only."""

    def __init__(self, directories, augment=False, drop_camera=0.1):
        paths = sorted(p for d in directories for p in d.glob("episode_*"))
        if not paths:
            raise FileNotFoundError(f"no episodes in {', '.join(map(str, directories))}")
        self.images = [np.load(p / "images.npy", mmap_mode="r") for p in paths]
        self.grids = [np.load(p / "grids.npy", mmap_mode="r") for p in paths]
        self.ends = list(itertools.accumulate(len(g) for g in self.grids))
        self.augment = augment
        self.drop_camera = drop_camera
        self.in_image = np.stack([project(name, *bev.cell_centres())[2] for name in MOUNTS])

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        episode = bisect.bisect_right(self.ends, index)
        index -= self.ends[episode] - len(self.grids[episode])
        images = np.array(self.images[episode][index])
        labels = classes(self.grids[episode][index])
        if self.augment:
            images, labels = self._augment(images, labels)
        return torch.from_numpy(images.copy()), torch.from_numpy(labels.copy())

    def _augment(self, images, labels):
        # torch seeds itself per worker and epoch; NumPy would repeat itself.
        rng = np.random.default_rng(int(torch.randint(2 ** 31, ())))
        if rng.random() < 0.5:
            images, labels = mirror(images, labels)
        if rng.random() < 0.5:
            images, labels = turn(images, labels)
        # Exposure and white balance per camera, then sensor noise.
        gain = rng.uniform(0.7, 1.3, (4, 1, 1, 1)) * rng.uniform(0.9, 1.1, (4, 1, 1, 3))
        images = images * gain.astype(np.float32)
        # In place and in float32: this is most of the time to load a sample.
        noise = rng.standard_normal(images.shape, dtype=np.float32)
        noise *= rng.uniform(0.0, 6.0)
        images += noise
        images = images.clip(0, 255, out=images).astype(np.uint8)
        if rng.random() < self.drop_camera:
            images, labels = self.drop(images, labels, rng.integers(len(MOUNTS)))
        return images, labels

    def drop(self, images, labels, camera):
        """Blank a camera like bev_node does when its image is missing."""
        images, labels = images.copy(), labels.copy()
        images[camera] = 0
        others = np.delete(self.in_image, camera, axis=0).any(axis=0)
        labels[~others] = UNKNOWN
        # The label does not say which camera saw a cell in two images.
        labels[others & self.in_image[camera]] = IGNORE
        return images, labels
