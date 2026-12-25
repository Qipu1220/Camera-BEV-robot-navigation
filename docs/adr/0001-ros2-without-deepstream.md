# ADR 0001: ROS 2 for the robot, no DeepStream in the control loop

**Status:** accepted

**Context.** The robot needs time-aligned transforms, odometry, navigation, motor
control and replay. DeepStream is built for high-throughput video analytics and
provides none of these.

**Decision.** Use ROS 2 Jazzy. Keep preprocessing, inference and postprocessing
in one C++/CUDA node so images stay on the GPU.

**Consequences.** We handle camera decoding and batching ourselves. DeepStream
remains an option for fixed ceiling cameras running on a separate machine.
