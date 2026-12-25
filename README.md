# Camera-BEV-robot-navigation

Multi-camera BEV perception and safe navigation for warehouse robots, built with
ROS 2, TensorRT and Isaac Sim.

> **Status: early development.** The safety layer works in a lightweight 2D
> simulation with ground-truth obstacles. BEV perception, Nav2 and Isaac Sim are
> not integrated yet, and nothing has run on a Jetson or a real robot.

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

## What is here

| Path | Purpose |
|---|---|
| `ros2_ws/src/robot_interfaces` | Messages shared by perception, safety and simulation |
| `ros2_ws/src/safety_supervisor` | C++ node that gates every velocity command |
| `ros2_ws/src/scenario_runner` | Closed-loop scenarios: obstacles, a crossing person, sensor faults |
| `docs/` | [Architecture](docs/architecture.md), [use cases](docs/use-cases.md), [decisions](docs/adr) |

## Roadmap

- [x] Safety supervisor, fault scenarios, CI
- [ ] Isaac Sim warehouse and Nav2 with simulated LiDAR
- [ ] Ground-truth BEV from the simulator
- [ ] BEV occupancy model trained on ±10 m indoor data
- [ ] Stop-event recording and replay (MCAP)
- [ ] Latency and thermal benchmarks on Jetson Orin

## Limits

The supervisor is not a certified safety function. A real robot also needs an
independent hardware stop. See [architecture](docs/architecture.md#limits).
