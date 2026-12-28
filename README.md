# Camera-BEV-robot-navigation

Multi-camera BEV perception and safe navigation for warehouse robots, built with
ROS 2, TensorRT and Isaac Sim.

> **Status: early development.** The safety layer works in a lightweight 2D
> simulation with ground-truth obstacles. The camera pipeline runs on TensorRT with
> a hand-made stand-in for the BEV model and tracks moving obstacles. Nav2 drives to
> goals in the same 2D simulation, planning on a simulated LiDAR. There is no
> trained model or Isaac Sim yet, and nothing has run on a Jetson or a real robot.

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

### Camera pipeline (NVIDIA GPU)

Needs an ARM64 machine with the NVIDIA Container Toolkit; developed on a DGX Spark.

```bash
docker compose build jetson-sim
docker compose run --rm jetson-sim    # synthetic cameras -> TensorRT -> supervisor
```

`jetson-sim` limits the CPU cores and memory, not the GPU. It checks that the
software works on ARM64 with TensorRT; it does **not** predict Jetson speed, power
or temperature. Choose other cores with `JETSON_SIM_CPUS`.

## What is here

| Path | Purpose |
|---|---|
| `ros2_ws/src/robot_interfaces` | Messages shared by perception, safety and simulation |
| `ros2_ws/src/safety_supervisor` | C++ node that gates every velocity command |
| `ros2_ws/src/bev_perception` | C++ TensorRT node: four camera images to tracked obstacles |
| `ros2_ws/src/robot_navigation` | Nav2 configuration and launch file |
| `ros2_ws/src/scenario_runner` | Closed-loop scenarios: obstacles, people, sensor faults, Nav2 goals |
| `docs/` | [Architecture](docs/architecture.md), [use cases](docs/use-cases.md), [decisions](docs/adr) |

## Roadmap

- [x] Safety supervisor, fault scenarios, CI
- [x] TensorRT camera pipeline with a stand-in model
- [x] Obstacle tracking (velocity)
- [x] Nav2 with simulated LiDAR in the 2D world
- [ ] Isaac Sim warehouse
- [ ] Ground-truth BEV from the simulator
- [ ] BEV occupancy model trained on ±10 m indoor data
- [ ] Stop-event recording and replay (MCAP)
- [ ] Latency and thermal benchmarks on Jetson Orin

## Limits

The supervisor is not a certified safety function. A real robot also needs an
independent hardware stop. See [architecture](docs/architecture.md#limits).
