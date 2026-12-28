"""Record camera images with their true BEV grids, to train the BEV model.

Asks a running Isaac Sim (`isaac/sensor_server.py`) for random scenes. With
`--synthetic` it draws the red discs of `cameras.py` instead, without ROS or a GPU.
"""

import argparse
import itertools
import pathlib

import numpy as np

from scenario_runner import bev, dataset
from scenario_runner.cameras import HEIGHT, MOUNTS, WIDTH

ANSWER_TIMEOUT = 2.0  # for one scene, s
START_TIMEOUT = 60.0  # until the first answer, s


class IsaacCapture:
    """Sends a scene to Isaac Sim and waits for the images and the grid of it."""

    def __init__(self, settle):
        # Imported here so that --synthetic does not need ROS.
        import rclpy
        from nav_msgs.msg import OccupancyGrid
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from visualization_msgs.msg import MarkerArray

        self.settle = settle
        self.spin_once = rclpy.spin_once
        rclpy.init()
        self.node = rclpy.create_node("record_dataset")
        self.scene_pub = self.node.create_publisher(MarkerArray, "sim/scene", 1)
        self.stamp = None  # of the last scene sent
        self.answers = {}  # camera name or "grid" -> message with that stamp
        self.node.create_subscription(
            OccupancyGrid, "sim/bev", lambda msg: self._on_answer("grid", msg),
            qos_profile_sensor_data)
        for name in MOUNTS:
            self.node.create_subscription(
                Image, f"camera/{name}/image",
                lambda msg, name=name: self._on_answer(name, msg), qos_profile_sensor_data)
        self.timeout = START_TIMEOUT

    def _on_answer(self, key, msg):
        if msg.header.stamp == self.stamp:
            self.answers[key] = msg

    def _send(self, world, wanted):
        """Send the scene; return whether all `wanted` answers arrived in time."""
        from scenario_runner.nav import scene_message

        clock = self.node.get_clock()
        self.answers.clear()
        self.stamp = clock.now().to_msg()
        self.scene_pub.publish(scene_message(world, self.stamp))
        deadline = clock.now().nanoseconds + ANSWER_TIMEOUT * 1e9
        while not wanted <= self.answers.keys() and clock.now().nanoseconds < deadline:
            self.spin_once(self.node, timeout_sec=0.1)
        return wanted <= self.answers.keys()

    def __call__(self, world):
        clock = self.node.get_clock()
        deadline = clock.now().nanoseconds + self.timeout * 1e9
        while clock.now().nanoseconds < deadline:
            # The renderer blends frames over time, so a jump leaves traces of the
            # last scene. Show the new one for a few frames first.
            if (all(self._send(world, {"grid"}) for _ in range(self.settle))
                    and self._send(world, {"grid", *MOUNTS})):
                self.timeout = 5 * ANSWER_TIMEOUT
                images = np.stack([
                    np.frombuffer(self.answers[name].data, np.uint8)
                    .reshape(HEIGHT, WIDTH, 3) for name in MOUNTS])
                # The message runs along x first, the grid along y.
                grid = np.array(self.answers["grid"].data, np.int8)
                return images, grid.reshape(bev.CELLS, bev.CELLS).T
        raise RuntimeError("Isaac Sim does not answer sim/scene")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=pathlib.Path, help="directory; episodes are added")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--episode", type=int, default=250, help="samples per file")
    parser.add_argument("--seed", type=int, help="default: different in every run")
    parser.add_argument("--settle", type=int, default=8,
                        help="frames to show a scene before the one that is recorded")
    parser.add_argument("--synthetic", action="store_true",
                        help="draw red discs instead of using Isaac Sim")
    args = parser.parse_args()
    if args.samples < 1 or args.episode < 1 or args.settle < 0:
        parser.error("--samples and --episode must be positive, --settle not negative")

    capture = dataset.capture_synthetic() if args.synthetic else IsaacCapture(args.settle)
    source = dataset.scenes(np.random.default_rng(args.seed), capture)
    done = 0
    while done < args.samples:
        samples = list(itertools.islice(source, min(args.episode, args.samples - done)))
        done += len(samples)
        print(f"{done}/{args.samples} {dataset.save_episode(args.output, samples)}",
              flush=True)


if __name__ == "__main__":
    main()
