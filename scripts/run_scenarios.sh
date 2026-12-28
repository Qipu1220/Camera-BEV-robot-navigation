#!/usr/bin/env bash
# Start the supervisor, run the scenarios against it, return their exit code.
# With --camera as first argument, bev_perception runs in the loop as well.
set -eo pipefail
cd "$(dirname "$0")/../ros2_ws"
source /opt/ros/jazzy/setup.bash
source install/setup.bash

launch=(safety_supervisor supervisor.launch.py)
if [[ "${1:-}" == --camera ]]; then
  launch=(bev_perception camera_pipeline.launch.py)
fi

# Job control, because bash otherwise makes background jobs ignore SIGINT.
set -m
ros2 launch "${launch[@]}" &
supervisor=$!
trap 'kill -INT "$supervisor" 2>/dev/null || true; wait "$supervisor" || true' EXIT

ros2 run scenario_runner run "$@"
