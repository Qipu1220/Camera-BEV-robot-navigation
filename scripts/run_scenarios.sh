#!/usr/bin/env bash
# Start the supervisor, run the scenarios against it, return their exit code.
# With --camera as first argument, bev_perception runs in the loop as well; with
# --nav, Nav2 does; with --isaac, Nav2 on the sensors of a running Isaac Sim.
# BEV_MODEL is the ONNX file for --camera; default: the stand-in model.
set -eo pipefail
cd "$(dirname "$0")/../ros2_ws"
source /opt/ros/jazzy/setup.bash
source install/setup.bash

launch=(safety_supervisor supervisor.launch.py)
if [[ "${1:-}" == --camera ]]; then
  launch=(bev_perception camera_pipeline.launch.py ${BEV_MODEL:+"model:=$BEV_MODEL"})
elif [[ "${1:-}" == --nav || "${1:-}" == --isaac ]]; then
  launch=(robot_navigation navigation.launch.py)
fi

# Job control, because bash otherwise makes background jobs ignore SIGINT.
set -m
ros2 launch "${launch[@]}" &
supervisor=$!
trap 'kill -INT "$supervisor" 2>/dev/null || true; wait "$supervisor" || true' EXIT

ros2 run scenario_runner run "$@"
