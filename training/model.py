"""The BEV occupancy model: four camera images in, one grid around the robot out."""

import copy

import numpy as np
import torch
from scenario_runner.bev import CELLS, cell_centres
from scenario_runner.cameras import HEIGHT, MOUNTS, WIDTH, project
from torch import nn
from torch.nn import functional as F

FREE, OCCUPIED, UNKNOWN = range(3)  # classes; UNKNOWN is what no camera sees
# Image features are looked up at these heights above each cell, because an obstacle
# is not flat. Metres; the top of the images is level with the cameras, at 1 m.
HEIGHTS = (0.0, 0.3, 0.6, 0.9)


def lookup():
    """Return where every cell and height is in each image, and whether it is there."""
    x, y = cell_centres()
    grids, masks = [], []
    for name in MOUNTS:
        views = [project(name, x, y, z) for z in HEIGHTS]
        u, v, seen = (np.concatenate(parts) for parts in zip(*views))
        # In the convention of align_corners=False, which holds at any feature stride.
        grid = np.stack([(2 * u + 1) / WIDTH - 1, (2 * v + 1) / HEIGHT - 1], axis=-1)
        grids.append(np.where(seen[..., None], grid, -2.0))
        masks.append(seen[None])
    return (torch.tensor(np.stack(grids), dtype=torch.float32),
            torch.tensor(np.stack(masks), dtype=torch.float32))


def block(inputs, outputs, stride=1):
    layers = []
    for i in range(2):
        layers += [nn.Conv2d(inputs if i == 0 else outputs, outputs, 3,
                             stride if i == 0 else 1, 1, bias=False),
                   nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    """Halves the resolution at every width after the first, then restores it."""

    def __init__(self, inputs, widths):
        super().__init__()
        self.down = nn.ModuleList(
            block(a, b, 1 if i == 0 else 2)
            for i, (a, b) in enumerate(zip((inputs, *widths), widths)))
        self.up = nn.ModuleList(
            block(a + b, a) for a, b in zip(widths, widths[1:]))

    def forward(self, x):
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
        skips.pop()
        for layer in reversed(self.up):
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
            x = layer(torch.cat([skips.pop(), x], dim=1))
        return x


class BevModel(nn.Module):
    def __init__(self):
        super().__init__()
        features = 48
        self.stem = block(3, 32, stride=2)
        self.images = nn.Sequential(block(32, features, stride=2),
                                    UNet(features, (features, 96, 128)))
        grid, mask = lookup()
        self.register_buffer("grid", grid, persistent=False)
        self.register_buffer("mask", mask, persistent=False)
        # The number of cameras per height tells the grid layers where they are.
        self.register_buffer("count", mask.sum(0).view(1, len(HEIGHTS), CELLS, CELLS),
                             persistent=False)
        self.squeeze = nn.Conv2d((features + 1) * len(HEIGHTS), 48, 1)
        self.bev = UNet(48, (48, 96, 128, 128))
        self.head = nn.Conv2d(48, 3, 1)

    def forward(self, images):
        """Turn uint8 [batch, camera, height, width, 3] into class scores per cell."""
        batch, cameras = images.shape[:2]
        x = images.flatten(0, 1).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        x = self.images(self.stem(x))
        x = F.grid_sample(x, self.grid.repeat(batch, 1, 1, 1).to(x.dtype), mode="bilinear",
                          padding_mode="zeros", align_corners=False)
        x = x * self.mask.repeat(batch, 1, 1, 1)
        channels = x.shape[1]
        x = x.view(batch, cameras, channels, len(HEIGHTS), CELLS, CELLS).sum(1)
        x = x / self.count.unsqueeze(1).clamp(min=1.0)
        x = x.flatten(1, 2)
        x = torch.cat([x, self.count.repeat(batch, 1, 1, 1).to(x.dtype)], dim=1)
        return self.head(self.bev(self.squeeze(x)))


class Deployed(nn.Module):
    """The model behind the contract of bev_perception/engine.hpp."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        # TensorRT accepts uint8 only as the input of a cast, so that has to come first.
        return self.model(images.float().unsqueeze(0)).softmax(1)[:, OCCUPIED:OCCUPIED + 1]


def export(model, path):
    """Write the model as ONNX, with the opset of the stand-in model."""
    deployed = Deployed(copy.deepcopy(model).cpu().float()).eval()
    images = torch.zeros((len(MOUNTS), HEIGHT, WIDTH, 3), dtype=torch.uint8)
    torch.onnx.export(deployed, (images,), str(path), input_names=["images"],
                      output_names=["occupancy"], opset_version=17, dynamo=False)
