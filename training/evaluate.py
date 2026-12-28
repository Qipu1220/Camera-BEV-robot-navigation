"""Measure an ONNX model, as bev_node would run it, on recorded episodes."""

import argparse
import json
import pathlib

import numpy as np
import onnxruntime
from metrics import Metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=pathlib.Path)
    parser.add_argument("data", type=pathlib.Path, nargs="+")
    parser.add_argument("--threshold", type=float, default=0.5, help="as in bev.yaml")
    args = parser.parse_args()

    episodes = sorted(p for d in args.data for p in d.glob("episode_*"))
    if not episodes:
        parser.error("no episodes in the given directories")
    session = onnxruntime.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    metrics = Metrics(args.threshold)
    samples = 0
    for episode in episodes:
        images = np.load(episode / "images.npy", mmap_mode="r")
        grids = np.load(episode / "grids.npy", mmap_mode="r")
        samples += len(grids)
        for image, grid in zip(images, grids):
            occupancy, = session.run(["occupancy"], {"images": np.array(image)})
            metrics.add(occupancy[0, 0], np.array(grid))
    print(json.dumps({"samples": samples, **metrics.result()}, indent=2))


if __name__ == "__main__":
    main()
