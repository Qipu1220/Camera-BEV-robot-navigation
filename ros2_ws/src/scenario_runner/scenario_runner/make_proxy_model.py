"""Write an ONNX stand-in for the BEV model.

It is not trained: it projects the floor into each synthetic camera and marks red
pixels as occupied. It follows the input and output contract of the real model
(see bev_perception/engine.hpp) and only works on images from `cameras.py`.
"""

import argparse
from pathlib import Path

import numpy as np

from scenario_runner.cameras import HEIGHT, MOUNTS, WIDTH, project

CELLS = 200
RESOLUTION = 0.1


def floor_grid():
    """Return the sampling grid and the visibility of every cell, per camera."""
    centres = (np.arange(CELLS) + 0.5 - CELLS / 2) * RESOLUTION
    x, y = np.meshgrid(centres, centres, indexing="ij")
    grids, masks = [], []
    for name in MOUNTS:
        u, v, seen = project(name, x, y)
        grid = np.stack([2 * u / (WIDTH - 1) - 1, 2 * v / (HEIGHT - 1) - 1], axis=-1)
        grids.append(np.where(seen[..., None], grid, -2.0))
        masks.append(seen)
    return np.stack(grids).astype(np.float32), np.stack(masks)[:, None].astype(np.float32)


def build():
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    grid, mask = floor_grid()
    constants = {
        "scale": np.array(1 / 255, np.float32),
        # red - (green + blue) / 2: 1 for obstacles, <= 0 for floor and sky
        "redness": np.array([1, -0.5, -0.5], np.float32).reshape(1, 3, 1, 1),
        "grid": grid,
        "mask": mask,
    }
    nodes = [
        helper.make_node("Cast", ["images"], ["float"], to=TensorProto.FLOAT),
        helper.make_node("Transpose", ["float"], ["nchw"], perm=[0, 3, 1, 2]),
        helper.make_node("Mul", ["nchw", "scale"], ["unit"]),
        helper.make_node("Conv", ["unit", "redness"], ["score"]),
        helper.make_node("GridSample", ["score", "grid"], ["sampled"],
                         mode="bilinear", padding_mode="zeros", align_corners=1),
        helper.make_node("Mul", ["sampled", "mask"], ["masked"]),
        helper.make_node("Relu", ["masked"], ["positive"]),
        helper.make_node("ReduceMax", ["positive"], ["occupancy"], axes=[0], keepdims=1),
    ]
    graph = helper.make_graph(
        nodes, "proxy_bev",
        [helper.make_tensor_value_info(
            "images", TensorProto.UINT8, [len(MOUNTS), HEIGHT, WIDTH, 3])],
        [helper.make_tensor_value_info(
            "occupancy", TensorProto.FLOAT, [1, 1, CELLS, CELLS])],
        [numpy_helper.from_array(value, name) for name, value in constants.items()])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model


def main():
    import onnx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), str(path))


if __name__ == "__main__":
    main()
