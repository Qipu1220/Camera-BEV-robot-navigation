#!/usr/bin/env bash
# Record training data from a running Isaac Sim; see record_dataset --help.
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source "$(dirname "$0")/../ros2_ws/install/setup.bash"
exec ros2 run scenario_runner record_dataset "$@"
