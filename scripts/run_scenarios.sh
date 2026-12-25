#!/usr/bin/env bash
# Start the supervisor, run the scenarios against it, return their exit code.
set -eo pipefail
cd "$(dirname "$0")/../ros2_ws"
source /opt/ros/jazzy/setup.bash
source install/setup.bash

# Job control, because bash otherwise makes background jobs ignore SIGINT.
set -m
ros2 launch safety_supervisor supervisor.launch.py &
supervisor=$!
trap 'kill -INT "$supervisor" 2>/dev/null || true; wait "$supervisor" || true' EXIT

ros2 run scenario_runner run "$@"
