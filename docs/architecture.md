# Architecture

Solid boxes exist today. Dashed boxes are planned.

```mermaid
flowchart LR
  cam[Cameras]:::planned --> bev[BEV perception<br/>C++ / CUDA / TensorRT]:::planned
  bev --> track[Tracking]:::planned
  track -- perception/obstacles --> sup[safety_supervisor]
  bev --> costmap[Nav2 costmap plugin]:::planned
  costmap --> nav[Nav2]:::planned
  nav -- cmd_vel_nav --> sup
  run[scenario_runner<br/>2D world, ground truth] -- perception/obstacles --> sup
  run -- cmd_vel_nav, odom --> sup
  sup -- cmd_vel --> base[Base controller / simulator]:::planned
  sup -- cmd_vel --> run
  classDef planned stroke-dasharray: 5 5
```

## Topic contract

Simulation and the real robot must publish the same topics, so that only the
data source changes.

| Topic | Type | Notes |
|---|---|---|
| `perception/obstacles` | `robot_interfaces/TrackedObstacleArray` | In `base_link`; stamped with **capture** time |
| `odom` | `nav_msgs/Odometry` | Measured velocity |
| `cmd_vel_nav` | `geometry_msgs/TwistStamped` | Planner request; Nav2 needs `enable_stamped_cmd_vel: true` |
| `cmd_vel` | `geometry_msgs/TwistStamped` | Only the supervisor publishes this |
| `safety/status` | `robot_interfaces/SafetyStatus` | Action, reason, time to collision |

## Supervisor rules

Evaluated in order at 20 Hz. The first STOP wins.

1. A missing, stale, future-stamped or non-finite input stops the robot.
2. Moving into a sector without camera coverage stops the robot. Rotating
   needs both sides. Any other blind sector caps the speed.
3. Requested and measured motion are both rolled forward against moving
   obstacles. If the margin would be violated within the stopping time, stop;
   if later but within `slow_ttc`, slow down.
4. Leaving a stop needs 0.3 s more time to collision than staying in motion, and
   the path must stay clear for `clear_hold`. A planner that keeps requesting
   full speed at a static obstacle stays stopped; it must replan or slow down.

## Limits

- The supervisor is ordinary software, not a certified safety function. A real
  robot also needs an independent hardware stop (safety-rated sensor, E-stop)
  and a motor controller that halts when `cmd_vel` stops arriving.
- Obstacles are circles with constant velocity; the base is differential drive.
- It cannot react to an obstacle that perception does not report.
