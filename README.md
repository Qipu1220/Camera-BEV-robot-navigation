# Camera-BEV-robot-navigation

[![CI](https://github.com/Qipu1220/Camera-BEV-robot-navigation/actions/workflows/ci.yml/badge.svg)](https://github.com/Qipu1220/Camera-BEV-robot-navigation/actions/workflows/ci.yml)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-22314E)
![PyTorch](https://img.shields.io/badge/PyTorch-training-EE4C2C)
![TensorRT FP16](https://img.shields.io/badge/TensorRT-FP16-76B900)
![Isaac Sim 6.3](https://img.shields.io/badge/Isaac_Sim-6.3-76B900)

Four cameras in, one bird's-eye-view (BEV) occupancy grid out, and a warehouse robot that
stops for what the grid shows. A PyTorch model is trained on Isaac Sim images, runs in C++
with TensorRT, and feeds a safety supervisor that has the last word over Nav2.

![A worker steps out in front of the robot; the model finds them and the robot stops](docs/images/demo.gif)

*Closed loop in a simulated warehouse that the model was not trained in. The supervisor sees
only the orange circles, which come from the camera images.*

> **Status: simulation only.** Nothing here has seen a real camera, a Jetson or a real
> robot. Nav2 plans on a simulated LiDAR; the BEV model feeds the supervisor.

**Contents:** [Results](#results) · [Method](#method) · [Quick start](#quick-start) ·
[Training and evaluation](#training-and-evaluation) · [Repository layout](#repository-layout) ·
[Roadmap](#roadmap) · [Limits](#limits)

## Results

Measured in December 2026 on an NVIDIA DGX Spark.

### BEV occupancy

1000 validation samples from a warehouse that is not in the training data:

| Metric | Value |
|---|---|
| IoU of occupied cells, ±10 m | **0.667** |
| Occupied cells found within 5 m ¹ | **98.1%** |
| Free cells within 5 m reported as occupied ¹ | **0.03%** |
| Parameters | 2.36 M |
| Inference, TensorRT FP16 on a DGX Spark, four images | 1.6 ms (mean) |

| Distance | Occupied cells found ¹ ² |
|---|---|
| up to 5 m | 98–99% |
| 5–7 m | 95% |
| 7–10 m | 87% |

¹ One cell (0.1 m) of error allowed. ² Every fourth validation sample.

The validation set also chose the epoch, and both warehouses come from the same NVIDIA asset
set, with the same people and cylinders, so expect less elsewhere.

![Camera images, true grid and predicted grid for three validation samples](docs/images/predictions.png)

*Validation samples at the 90th, 50th and 10th percentile of IoU, among 100 evenly spaced
ones without the nearly empty scenes. The model does not say which cells it cannot see. Its
largest errors are at loaded pallet jacks, as in the last row: seen, but one or two cells too
far away. The training warehouse has none.*

![Validation IoU and recall per epoch](docs/images/training.png)

### Closed loop in Isaac Sim

The model replaces ground truth as the input of the supervisor. A run passes if the robot
keeps 0.30 m from everything, reaches the goal exactly when it should, reacts for the expected
reason, and no sensor data is lost.

| Scenario | Training warehouse | Unseen warehouse | Smallest clearance | With ground truth |
|---|---|---|---|---|
| `nav_clear`: free aisle | 2/2 | 2/2 | – | – |
| `nav_around_pallet`: drive around a pallet | 2/2 | 2/2 | 1.14 m | 1.16 m |
| `nav_next_aisle`: around the end of a shelf | 2/2 | 2/2 | 0.98 m | 0.99 m |
| `nav_person_emerging`: a person steps out | 10/10 | 10/10 | **0.32 m** | 0.60 m |
| `nav_low_pallet`: below the LiDAR, must stop | 2/2 | 2/2 | 1.76 m | 1.51 m |
| `nav_front_camera_lost`: must stop | 2/2 | 2/2 | – | – |
| **Total** | **20/20** | **20/20** | | 6/6 |

- **The person is a close call.** The robot kept 0.32 to 0.46 m at 1 m/s. An earlier batch had
  one run at 0.23 m, while the test program itself was delaying commands; that is fixed.
- **Latency is above target.** From capture to obstacles takes 138–171 ms (median per run) and up
  to 422 ms, mostly for rendering. The target is 200 ms (p99) to the command.
- **Image rate.** Isaac Sim delivered 19 to 24 Hz of the 25 Hz requested.

### Checks without Isaac Sim

| Check | Result |
|---|---|
| Unit tests | 100/100 |
| Supervisor scenarios, 2D world | 8/8 |
| Nav2 scenarios, 2D world | 6/6 |
| Supervisor scenarios, TensorRT with the stand-in model (`jetson-sim`) | 8/8 |
| Nav2 scenarios, TensorRT with the stand-in model | 6/6 |
| Decisions that differ when recorded stops are replayed | 0 |

### Latency in `jetson-sim`

From capture to published obstacles, with drawn images at 10 Hz. `jetson-sim` has the CPU
cores (6) and memory (8 GB) of a small Jetson Orin, but **the full GPU of the DGX Spark**:

| Model | Median per scenario | Largest |
|---|---|---|
| Trained BEV model, TensorRT FP16 | 3.3–4.6 ms | 7.3 ms |
| Stand-in model | 1.9–3.3 ms | 4.0 ms |

Only frame sets with all four images count; for a lost camera the node waits another 30 ms.
The trained model is timed here, not judged: it has never seen the flat red discs of these
images, misses them, and passes 5 of the 8 scenarios.

**These are not Jetson numbers.** A Jetson Orin has a much smaller GPU, so expect it to be
slower. Its latency, power and temperature are still to be measured on the device.

## Method

```mermaid
flowchart LR
  I["4 RGB images<br/>256 × 384"] --> E["Shared image encoder<br/>stride 4"]
  E --> L["Look up features at 4 heights<br/>above every cell, average cameras"]
  L --> U["BEV U-Net"] --> G["Occupancy<br/>200 × 200 cells of 0.1 m"]
  G --> T["Circles and<br/>Kalman tracker"] --> S["Safety supervisor<br/>50 Hz"]
  N["Nav2 on LiDAR"] --> S --> R["Velocity command"]
```

- **View transform.** The camera geometry is known, so features are looked up by projection at
  0, 0.3, 0.6 and 0.9 m above each cell. Nothing about depth has to be learned.
- **Classes.** Free, occupied and not seen, with cross-entropy and weight 5 on occupied. The
  exported model returns the probability of occupied.
- **Augmentation.** Mirroring, half turns, exposure, white balance and noise, and blanking a
  camera, as happens when an image is missing.
- **Tracking.** Touching cells form one object. A Kalman filter per object estimates its
  velocity, so the supervisor can predict where a person will be.
- **Supervisor.** Rolls the requested and the measured motion forward, and slows or stops the
  robot before the margin is violated. Stale input or a blind camera stops it too.

| Dataset (Isaac Sim) | Warehouse | Samples |
|---|---|---|
| Training | `full_warehouse` | 5000 |
| Validation | `warehouse` | 1000 |

Each sample has four images and the true grid, with random robot poses, people and pallets.
Details are in [architecture](docs/architecture.md).

## Quick start

Needs only Docker; no GPU.

```bash
docker compose build scenarios
docker compose run --rm scenarios                   # closed-loop scenarios
docker compose run --rm unit-tests
```

Run a single scenario:

```bash
docker compose run --rm scenarios /repo/scripts/run_scenarios.sh person_crossing
```

### Navigation

Nav2 plans on a simulated LiDAR and drives through the supervisor. No GPU needed.

```bash
docker compose run --rm scenarios /repo/scripts/run_scenarios.sh --nav
```

### Record and replay stops

With `RECORD_DIR`, every stop is saved as an MCAP bag, from 5 s before to 3 s after it.
At the end the supervisor code repeats the recorded decisions; any difference is an error.
This works with `--nav` too.

```bash
docker compose run --rm -e RECORD_DIR=/recordings -v ./data/recordings:/recordings scenarios
```

To replay the bags later, for example after changing the supervisor:

```bash
docker compose run --rm --build -v ./data/recordings:/recordings scenarios \
  bash -c '. install/setup.bash && ros2 run stop_events replay /recordings/*/stop_*'
```

### Camera pipeline (NVIDIA GPU)

Needs an ARM64 machine with the NVIDIA Container Toolkit; developed on a DGX Spark.

```bash
docker compose build jetson-sim
docker compose run --rm jetson-sim    # synthetic cameras -> TensorRT -> supervisor
```

`jetson-sim` limits the CPU cores and memory, not the GPU. It checks that the
software works on ARM64 with TensorRT; it does **not** predict Jetson speed, power
or temperature. Choose other cores with `JETSON_SIM_CPUS`.

### Isaac Sim warehouse (DGX Spark)

The navigation scenarios again, with the LiDAR and four cameras of Isaac Sim 6.3.
Running it means accepting the
[NVIDIA Omniverse license](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html).
The image is a 17 GB download, and the first start takes several minutes to fetch the
scene from NVIDIA and compile shaders.

```bash
export ACCEPT_EULA=Y
docker compose --profile isaac run --rm --build isaac-scenarios
docker compose --profile isaac down        # stops Isaac Sim, keeps its caches
```

Tested on a DGX Spark with driver 595.112; NVIDIA validates 580.159.

With a trained model in `models/bev.onnx` (see [training](#training-and-evaluation)), the same
scenarios can run without ground truth for the supervisor. Its obstacles then come from
the camera images:

```bash
docker compose --profile isaac run --rm --build isaac-bev-scenarios
docker compose --profile isaac down
```

## Training and evaluation

Try the whole path without a GPU, on drawn images of red discs:

```bash
docker compose run --rm --build training-tests
```

On a DGX Spark, record random scenes in Isaac Sim, then train. Validation data must come
from another building, because neighbouring poses in the same one look alike.

```bash
export ACCEPT_EULA=Y
docker compose --profile isaac run --rm --build isaac-record --samples 5000 /data/train
docker compose --profile isaac down
export ISAAC_ENVIRONMENT=/Isaac/Environments/Simple_Warehouse/warehouse.usd ISAAC_ORIGIN="0 0 0"
docker compose --profile isaac run --rm isaac-record --samples 1000 /data/val
docker compose --profile isaac down
docker compose --profile train run --rm --build train \
  python train.py --train /data/train --val /data/val --batch 16
```

This writes `models/bev.onnx`. The origin must be on free floor; the recorder stops if it
is not. It also stops when something else keeps the GPU busy for 10 s; run it again to add
the missing samples. Images take about 1.2 MB per sample. On a DGX Spark, recording took
about 0.5 s per sample and the 30 epochs about an hour.

To measure an exported model again:

```bash
docker compose --profile train run --rm train python evaluate.py /models/bev.onnx /data/val
```

Neither the dataset nor the weights are in git.

## Repository layout

| Path | Purpose |
|---|---|
| `ros2_ws/src/robot_interfaces` | Messages shared by perception, safety and simulation |
| `ros2_ws/src/safety_supervisor` | C++ node that gates every velocity command |
| `ros2_ws/src/bev_perception` | C++ TensorRT node: four camera images to tracked obstacles |
| `ros2_ws/src/robot_navigation` | Nav2 configuration and launch file |
| `ros2_ws/src/stop_events` | C++ recorder that saves each stop as MCAP, and the replay of its decisions |
| `ros2_ws/src/scenario_runner` | Closed-loop scenarios: obstacles, people, sensor faults, Nav2 goals |
| `isaac/` | Isaac Sim as a sensor: robot and obstacle poses in; scan, images and true BEV grid out |
| `training/` | BEV model in PyTorch: training, ONNX export, evaluation |
| `docs/` | [Architecture](docs/architecture.md), [use cases](docs/use-cases.md), [decisions](docs/adr) |

More in [architecture](docs/architecture.md#limits) and [use cases](docs/use-cases.md).
