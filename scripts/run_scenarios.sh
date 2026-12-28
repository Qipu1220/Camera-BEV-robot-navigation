#!/usr/bin/env bash
# Start the supervisor, run the scenarios against it, return their exit code.
# With --camera, bev_perception runs in the loop as well; with --nav, Nav2 does; with
# --isaac, Nav2 on the sensors of a running Isaac Sim. --camera goes with either.
# BEV_MODEL is the ONNX file for --camera; default: the stand-in model, which only
# understands drawn images, so --isaac needs a trained one.
# With RECORD_DIR set, every stop is recorded there and replayed at the end.
set -eo pipefail
cd "$(dirname "$0")/../ros2_ws"
source /opt/ros/jazzy/setup.bash
source install/setup.bash

launch=(safety_supervisor supervisor.launch.py)
perception=()
for argument in "$@"; do
  case "$argument" in
    --camera) perception=(bev_perception perception.launch.py ${BEV_MODEL:+"model:=$BEV_MODEL"}) ;;
    --nav | --isaac) launch=(robot_navigation navigation.launch.py) ;;
  esac
done
if [[ " $* " == *" --isaac "* && " $* " == *" --camera "* && ! -f "${BEV_MODEL:-}" ]]; then
  echo "--isaac --camera needs a trained model: set BEV_MODEL to its ONNX file" >&2
  exit 2
fi

# Job control, because bash otherwise makes background jobs ignore SIGINT.
set -m
jobs=()
stop_jobs() {
  if ((${#jobs[@]})); then
    kill -INT "${jobs[@]}" 2>/dev/null || true
    wait "${jobs[@]}" || true
  fi
  jobs=()
}
trap stop_jobs EXIT

if [[ -n "${RECORD_DIR:-}" ]]; then
  # A directory of its own, so that only the stops of this run are replayed.
  recordings="$RECORD_DIR/$(date -u +%Y%m%dT%H%M%S)"
  ros2 launch stop_events recorder.launch.py "directory:=$recordings" &
  jobs+=($!)
fi
# Fast DDS clears abandoned shared memory whenever a process starts, and can delete what
# another one is just creating. That one then falls back to UDP, which drops images, so
# whatever reads images starts while nothing else does.
settle() { if [[ " $* " == *" --isaac "* || " $* " == *" --camera "* ]]; then sleep 5; fi; }
if ((${#perception[@]})); then
  settle "$@"
  ros2 launch "${perception[@]}" &
  jobs+=($!)
  settle "$@"
fi
ros2 launch "${launch[@]}" &
jobs+=($!)
settle "$@"

ros2 run scenario_runner run "$@"

if [[ -n "${RECORD_DIR:-}" ]]; then
  stop_jobs  # closes the last recording
  # Without any stop the pattern stays as it is, and the replay fails on it.
  ros2 run stop_events replay "$recordings"/stop_*
fi
