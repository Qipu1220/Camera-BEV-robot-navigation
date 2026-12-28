import itertools
import sys

import numpy as np
import onnx
import onnxruntime
import pytest
import torch
import train
from data import IGNORE, Episodes, classes, mirror, turn
from metrics import Metrics
from model import FREE, HEIGHTS, OCCUPIED, UNKNOWN, BevModel, export, lookup
from scenario_runner import bev, dataset
from scenario_runner.cameras import HEIGHT, MOUNTS, WIDTH, Renderer, project

DISCS = [(4.03, 2.02, 0.6), (-3.04, 1.03, 0.3), (0.52, -4.03, 0.3)]


def sample(discs):
    renderer = Renderer()
    images = np.stack([renderer.render(name, discs) for name in MOUNTS])
    return images, classes(bev.GroundTruth().grid(discs))


@pytest.fixture
def episodes(tmp_path):
    source = dataset.scenes(np.random.default_rng(0), dataset.capture_synthetic())
    for name in ("train", "val"):
        dataset.save_episode(tmp_path / name, list(itertools.islice(source, 2)))
    return tmp_path


@pytest.mark.parametrize("change, moved", [
    (mirror, [(x, -y, r) for x, y, r in DISCS]),
    (turn, [(-x, -y, r) for x, y, r in DISCS])])
def test_augmentation_equals_moving_the_obstacles(change, moved):
    """Labels may differ where a shadow or an obstacle ends, by one cell."""
    images, labels = change(*sample(DISCS))
    expected_images, expected_labels = sample(moved)
    assert (images == expected_images).all()
    assert (labels != expected_labels).mean() < 0.01
    for value in (FREE, OCCUPIED, UNKNOWN):
        assert bev.touches(expected_labels == value)[labels == value].all()


def test_features_are_looked_up_where_the_point_projects():
    """Sample an image that holds its own pixel coordinates."""
    grid, mask = lookup()
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    coordinates = torch.tensor(np.stack([u, v]))[None]
    x, y = bev.cell_centres()
    for camera, name in enumerate(MOUNTS):
        found = torch.nn.functional.grid_sample(
            coordinates, grid[camera:camera + 1], align_corners=False)[0]
        for level, z in enumerate(HEIGHTS):
            rows = slice(level * bev.CELLS, (level + 1) * bev.CELLS)
            u, v, seen = project(name, x, y, z)
            assert (mask[camera, 0, rows].numpy() == seen).all()
            assert np.abs(found[0, rows].numpy() - u)[seen].max() < 0.01
            assert np.abs(found[1, rows].numpy() - v)[seen].max() < 0.01


def test_a_lost_camera_leaves_no_label_it_alone_justifies(episodes):
    data = Episodes([episodes / "train"])
    images, labels = sample([])
    dropped, changed = data.drop(images, labels, 0)
    assert not dropped[0].any() and (dropped[1:] == images[1:]).all()
    assert images[0].any() and (labels != IGNORE).all()  # the originals are untouched
    ahead = changed[150, 100]  # 5 m ahead, where only the front camera looks
    assert labels[150, 100] == FREE and ahead == UNKNOWN
    assert not (changed[data.in_image[0]] == FREE).any()
    assert (changed[~data.in_image[0]] == labels[~data.in_image[0]]).all()


def test_metrics():
    grid = np.full((bev.CELLS, bev.CELLS), bev.FREE, dtype=np.int8)
    grid[120:122, 100:104] = bev.OCCUPIED
    grid[:50] = bev.UNKNOWN
    perfect = Metrics()
    perfect.add((grid == bev.OCCUPIED) + (grid == bev.UNKNOWN) * 1.0, grid)
    assert perfect.result() == {"iou": 1.0, "recall_5m": 1.0, "false_alarms_5m": 0.0}
    blind = Metrics()
    blind.add(np.zeros(grid.shape), grid)
    assert blind.result() == {"iou": 0.0, "recall_5m": 0.0, "false_alarms_5m": 0.0}
    broken = Metrics()
    broken.add(np.full(grid.shape, np.nan), grid)
    assert broken.result()["false_alarms_5m"] == 1.0
    shifted = Metrics()
    shifted.add(np.roll(grid == bev.OCCUPIED, 1, axis=0) * 1.0, grid)
    result = shifted.result()
    assert result["iou"] < 1 and result["recall_5m"] == 1 and result["false_alarms_5m"] == 0


def test_the_exported_model_keeps_the_contract_and_the_result(tmp_path):
    torch.manual_seed(0)
    model = BevModel().eval()
    export(model, tmp_path / "bev.onnx")
    session = onnxruntime.InferenceSession(str(tmp_path / "bev.onnx"))
    given, = session.get_inputs()
    returned, = session.get_outputs()
    assert (given.name, given.type, given.shape) == (
        "images", "tensor(uint8)", [4, HEIGHT, WIDTH, 3])
    assert (returned.name, returned.type, returned.shape) == (
        "occupancy", "tensor(float)", [1, 1, bev.CELLS, bev.CELLS])
    # TensorRT rejects any other operation on uint8.
    nodes = onnx.load(tmp_path / "bev.onnx").graph.node
    assert [node.op_type for node in nodes if "images" in node.input] == ["Cast"]
    images, _ = sample(DISCS)
    occupancy, = session.run(None, {"images": images})
    with torch.inference_mode():
        expected = model(torch.from_numpy(images)[None]).softmax(1)[:, OCCUPIED:OCCUPIED + 1]
    np.testing.assert_allclose(occupancy, expected.numpy(), atol=1e-4)


def test_training_writes_its_results(episodes, monkeypatch):
    output = episodes / "models"
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--train", str(episodes / "train"), "--val", str(episodes / "val"),
        "--output", str(output), "--epochs", "1", "--batch", "2", "--workers", "0"])
    train.main()
    assert {p.name for p in output.iterdir()} == {"bev.pt", "bev.onnx", "metrics.json"}


def test_validation_data_must_differ_from_training_data(episodes, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--train", str(episodes / "train"), "--val", str(episodes / "train")])
    with pytest.raises(SystemExit):
        train.main()
