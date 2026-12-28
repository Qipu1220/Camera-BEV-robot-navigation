# Camera-BEV-robot-navigation

Multi-camera BEV perception and safe navigation for warehouse robots, built with
ROS 2, TensorRT and Isaac Sim.

> **Status: early development.** The safety layer works in a lightweight 2D
> simulation with ground-truth obstacles. The camera pipeline runs on TensorRT with
> a hand-made stand-in for the BEV model and tracks moving obstacles. Nav2 drives to
> goals in the same 2D simulation, planning on a simulated LiDAR, or in an Isaac Sim
> warehouse. There, a BEV model trained on Isaac Sim images can feed the supervisor instead
> of ground truth. Nothing has seen a real camera, a Jetson or a real robot.

## Try it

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

With a trained model in `models/bev.onnx` (see [below](#train-the-bev-model)), the same
scenarios can run without ground truth for the supervisor. Its obstacles then come from
the camera images:

```bash
docker compose --profile isaac run --rm --build isaac-bev-scenarios
docker compose --profile isaac down
```

On a DGX Spark all six scenarios passed, twice in the building the model was trained in and
twice in the one it was not. A person who steps out from behind a shelf was the closest
call: in ten runs per building the robot kept 0.32 to 0.46 m, where 0.30 m is required and
ground truth gives 0.60 m. The difference is mostly the 0.14 to 0.17 s from an image to its
obstacles, of which rendering is the largest part.

### Train the BEV model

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

Result on the 1000 validation samples, which also chose the best epoch (16 of 30):

| | |
|---|---|
| IoU of occupied cells, ±10 m | 0.67 |
| Occupied cells found within 5 m, one cell of error allowed | 98.1% |
| Free cells within 5 m reported as occupied | 0.03% |

Both buildings come from the same NVIDIA set, with the same people and cylinders, so expect
less elsewhere. The largest errors are at a loaded pallet jack, which the training building
does not show: it is seen, but placed one or two cells too far away.

## What is here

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

## Roadmap

- [x] Safety supervisor, fault scenarios, CI
- [x] TensorRT camera pipeline with a stand-in model
- [x] Obstacle tracking (velocity)
- [x] Nav2 with simulated LiDAR in the 2D world
- [x] Isaac Sim warehouse (sensors only; the robot has no physics)
- [x] Ground-truth BEV from the simulator
- [x] Recorder and training code for the BEV model
- [x] BEV occupancy model trained on ±10 m indoor data (simulated)
- [x] Stop-event recording and replay (MCAP)
- [x] Trained BEV model in the loop in Isaac Sim (supervisor only; Nav2 plans on LiDAR)
- [ ] Nav2 costmap plugin for the BEV grid
- [ ] Latency and thermal benchmarks on Jetson Orin

## Limits

The supervisor is not a certified safety function. A real robot also needs an
independent hardware stop. See [architecture](docs/architecture.md#limits).
