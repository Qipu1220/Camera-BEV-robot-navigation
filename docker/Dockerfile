FROM ros:jazzy-ros-base

WORKDIR /repo/ros2_ws
# Copy manifests first so that dependencies are cached across code changes.
COPY ros2_ws/src/bev_perception/package.xml src/bev_perception/
COPY ros2_ws/src/robot_interfaces/package.xml src/robot_interfaces/
COPY ros2_ws/src/robot_navigation/package.xml src/robot_navigation/
COPY ros2_ws/src/safety_supervisor/package.xml src/safety_supervisor/
COPY ros2_ws/src/scenario_runner/package.xml src/scenario_runner/
COPY ros2_ws/src/stop_events/package.xml src/stop_events/
RUN apt-get update \
  && rosdep update \
  && rosdep install --from-paths src --ignore-src -y \
  && rm -rf /var/lib/apt/lists/*

COPY ros2_ws/src src
RUN . /opt/ros/jazzy/setup.sh && colcon build --event-handlers console_direct+
COPY scripts /repo/scripts
# A new volume takes these permissions; Isaac Sim and the recorder are not root.
RUN install -d -m 1777 /data

CMD ["/repo/scripts/run_scenarios.sh"]
