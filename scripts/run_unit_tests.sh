#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../ros2_ws"
source /opt/ros/jazzy/setup.bash
source install/setup.bash
colcon test --event-handlers console_direct+ --return-code-on-test-failure
colcon test-result --verbose
