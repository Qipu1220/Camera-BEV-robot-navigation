# Architecture

Solid boxes exist today. Dashed boxes are planned.

```mermaid
flowchart LR
  cam[Cameras]:::planned --> bev[bev_perception<br/>C++ / TensorRT, tracker]
  run -- synthetic camera images --> bev
  run -- odom --> bev
  bev -- perception/obstacles --> sup[safety_supervisor]
  bev --> costmap[Nav2 costmap plugin]:::planned
  costmap --> nav[Nav2]
  run -- scan, odom, tf --> nav
  run -- sim/scene --> isaac[Isaac Sim warehouse<br/>replaces the 2D scan and the images]
  isaac -- camera images --> bev
  isaac -- scan --> nav
  nav -- cmd_vel_nav --> sup
  run[scenario_runner<br/>2D world, ground truth] -- perception/obstacles --> sup
  run -- cmd_vel_nav, odom --> sup
  sup -- cmd_vel --> base[Base controller / simulator]:::planned
  sup -- cmd_vel --> run
  sup -- safety/tick --> rec[stop_events<br/>MCAP recorder]
  classDef planned stroke-dasharray: 5 5
```

## Topic contract

Simulation and the real robot must publish the same topics, so that only the
data source changes.

| Topic | Type | Notes |
|---|---|---|
| `perception/obstacles` | `robot_interfaces/TrackedObstacleArray` | In `base_link`; stamped with **capture** time |
| `camera/{front,rear,left,right}/image` | `sensor_msgs/Image` | Packed `rgb8` at the model input size; stamped with capture time |
| `odom` | `nav_msgs/Odometry` | Measured velocity and pose; the pose may drift but must not jump |
| `scan` | `sensor_msgs/LaserScan` | Beams that hit nothing read infinity; Nav2 plans on this |
| `cmd_vel_nav` | `geometry_msgs/TwistStamped` | Planner request; Nav2 needs `enable_stamped_cmd_vel: true` |
| `sim/scene` | `visualization_msgs/MarkerArray` | Simulation only: robot and obstacle poses for Isaac Sim |
| `sim/bev` | `nav_msgs/OccupancyGrid` | Simulation only: true grid in `base_link`; 0 free, 100 occupied, -1 not seen |
| `/tf` | `odom` → `base_link` → `lidar` | Same pose as `odom` |
| `cmd_vel` | `geometry_msgs/TwistStamped` | Only the supervisor publishes this |
| `safety/status` | `robot_interfaces/SafetyStatus` | Action, reason, time to collision |
| `safety/tick` | `robot_interfaces/SupervisorTick` | Every decision with its exact inputs, for replay |

## BEV perception

`bev_node` runs one ONNX model with TensorRT. The model contract is in
`bev_perception/engine.hpp`: four `uint8` RGB images in, one occupancy grid out.

- The four images of one moment are processed together. If a camera is
  missing 30 ms after the first image arrived, the rest are processed and that sector is
  reported as not visible.
- Every occupied cell is covered by a circle, one per 0.2 m tile. With larger tiles the
  circles bulge so far out of a shelf that the supervisor stops where Nav2 sees room.
- Touching cells form one object. A Kalman filter per object estimates its velocity
  in the odometry frame, so the motion of the robot cancels out. A velocity is
  reported from the third detection on; a lost object is kept for 0.5 s.
- Objects over 2 m in radius or cut by the grid border count as static, because
  their visible centre moves with the view. Without odometry everything does.
- `perception.launch.py` takes the ONNX file as `model`; the default is the stand-in.
- `make_proxy_model` writes the stand-in model. It is not trained: it projects the
  floor and looks for the red discs that `scenario_runner --camera` draws.

### Training

- `record_dataset` jumps to random scenes. The next pose and the obstacles go to free
  cells of the current true grid, so the robot cannot end up in a rack or outside.
  The renderer blends frames over time, so each scene is shown for some frames first.
- `training/model.py` looks up image features at four heights above every cell, averages
  them over the cameras that see the point, and runs a small U-Net on the grid.
- It learns three classes: free, occupied and not seen. The exported model returns only
  the probability of occupied, as `engine.hpp` asks. A cell that is hidden therefore
  reads as not occupied, and `bev_node` does not say that it is unknown.
- Training blanks a camera at times, as `bev_node` does when an image is missing.
- `evaluate.py` measures an ONNX file. Its recall counts cells, not objects, so it is
  not the number of UC-01.
- Of the occupied cells, the trained model finds 98–99% up to 5 m, 95% from 5 m to 7 m and
  87% from 7 m to 10 m (every fourth validation sample, one cell of error allowed).

## Navigation

`robot_navigation` configures Nav2: NavFn plans, Regulated Pure Pursuit follows the
path. Its `cmd_vel` is remapped to `cmd_vel_nav`, so the supervisor has the last word.

- There is no map or localisation. Both costmaps are in the odometry frame and hold
  what the LiDAR has seen; unseen space is treated as passable when planning.
- The Nav2 footprint is padded by more than the supervisor's margin. Otherwise Nav2
  would plan paths on which the supervisor stops the robot.
- Nav2 does not know why the robot was stopped. If that lasts, it runs its recovery
  behaviors, which also pass through the supervisor.

## Isaac Sim

`isaac/sensor_server.py` is only a sensor. `scenario_runner --isaac` still moves the
robot and the obstacles and judges the result, so the scenarios are those of `--nav`.

- Every scan and image carries the stamp of the scene it shows. The renderer is four
  steps behind, about 0.17 s from pose to image on a DGX Spark; `RENDER_DELAY` accounts
  for this and must be measured again after an Isaac Sim update.
- The LiDAR casts rays against collision shapes. It has no noise or reflectivity.
  Visible meshes of the building without a collision shape get one at the start.
- The cameras have the geometry of `cameras.py`. Without `--camera` nothing reads the
  images; the scenarios only check that they arrive.
- With `--isaac --camera`, `bev_node` runs a trained model on the images, and its obstacles
  replace the ground truth of the supervisor. Nav2 still plans on the LiDAR. The result is
  judged on true positions, and `sensors.obstacles` compares what was perceived with
  `sim/bev`.
- A lost camera is a camera that Isaac Sim is told not to publish.
- `run_scenarios.sh` starts the processes that read images one after the other. Fast DDS can
  otherwise break the shared memory of a process that starts at the same time as others;
  it then falls back to UDP and loses images (`Failed to create segment` in the log).
- `sim/bev` is what a perfect model would return for the images with the same stamp.
  Obstacles come from their known poses, the building from its collision shapes between
  0.05 m and 1.5 m, rasterised once at the start. Cells that no camera sees are unknown,
  never free. Every obstacle hides all that is behind it, so cells that are seen over a
  low pallet are unknown too. `bev.py` computes it.
- The scenarios fail if the scan contradicts more than 5% of what the grid shows. This
  catches wrong axes or poses, but only at the height of the LiDAR.
- Without `--camera` the supervisor gets ground truth, which does not include the
  building. The scan is checked against the margin as well, so contact with a rack fails a
  scenario.

## Supervisor rules

Evaluated in order at 50 Hz. The first STOP wins.

1. A missing, stale, future-stamped or non-finite input stops the robot.
2. Moving into a sector without camera coverage stops the robot. Rotating
   needs both sides. Any other blind sector caps the speed.
3. Requested and measured motion are both rolled forward against moving
   obstacles. If the margin would be violated within the stopping time, stop;
   if later but within `slow_ttc`, slow down. The stop check also runs as if every
   obstacle stopped now, because a person walking ahead can stop at any moment.
4. Leaving a stop needs 0.3 s more time to collision than staying in motion, and
   the path must stay clear for `clear_hold`. A planner that keeps requesting
   full speed at a static obstacle stays stopped; it must replan or slow down.

## Stop events

`stop_events` keeps the last seconds of the topics in `recorder.yaml` in memory and writes
them to an MCAP bag when the supervisor turns motion into a stop.

- The supervisor publishes `safety/tick`: inputs, their ages, its state, its parameters
  and the decision. The other topics do not tell which messages it had at that moment.
  The replay needs only these ticks; the rest is there for a person to look at.
- The recorder is a process of its own, so a slow disk cannot delay the supervisor.
- If the recorder is killed, replay the `.mcap` file itself: it holds nearly everything up
  to that moment, but the bag has no `metadata.yaml`.
- A planner that falls silent while the robot stands, as at a goal, is not an event.
- Further stops extend a recording, up to `max_duration`.
- `replay` runs the ticks through the current supervisor code. It answers whether that code
  still decides the same, not where the robot would have gone after another decision.

## Limits

- The supervisor is ordinary software, not a certified safety function. A real
  robot also needs an independent hardware stop (safety-rated sensor, E-stop)
  and a motor controller that halts when `cmd_vel` stops arriving.
- Obstacles are circles with constant velocity; the base is differential drive.
- In Isaac Sim the robot has no body or wheels, people slide without walking, and
  pallets are cylinders.
- Nav2 sees only the LiDAR plane. At an object below it, such as an empty pallet,
  the supervisor stops the robot and the goal is not reached (`nav_low_pallet`). The
  planned costmap plugin is meant to close this gap.
- With a trained model in Isaac Sim, the robot came as close as 0.32 m to someone who
  stepped out in front of it at 1 m/s; 0.30 m is required. Slower perception would not do.
- The tracker has only been tested in simulation. For its first two images, and while
  someone touches a shelf or another large object in the grid, a moving person
  counts as static. Two people who touch are one object.
- While the visible part of an object grows or shrinks quickly, it counts as static.
  Slower changes, for example behind another object, can still give a wrong velocity.
- The cameras sit at 1 m and their top image row looks straight ahead, so nothing above
  1 m is ever in an image. An overhang above that height is invisible.
- `bev_node` cannot report cells that no camera sees, such as right next to the robot.
- Stop recordings are never deleted; below `min_free_mb` new stops are not recorded. If the
  supervisor itself dies, no recording starts. Camera images are not recorded by default.
- The supervisor cannot react to an obstacle that perception does not report.
