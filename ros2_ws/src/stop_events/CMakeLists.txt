cmake_minimum_required(VERSION 3.22)
project(stop_events)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(robot_interfaces REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_storage REQUIRED)
find_package(safety_supervisor REQUIRED)

add_library(replay_core STATIC src/replay.cpp)
target_include_directories(replay_core PUBLIC include)
target_link_libraries(replay_core safety_supervisor::supervisor_core)
ament_target_dependencies(replay_core robot_interfaces)

add_executable(recorder src/recorder_node.cpp)
target_include_directories(recorder PRIVATE include)
ament_target_dependencies(recorder rclcpp robot_interfaces rosbag2_cpp rosbag2_storage)

add_executable(replay src/replay_main.cpp)
target_link_libraries(replay replay_core)
ament_target_dependencies(replay rclcpp robot_interfaces rosbag2_cpp rosbag2_storage)

install(TARGETS recorder replay DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_event_window test/test_event_window.cpp)
  target_include_directories(test_event_window PRIVATE include)
  ament_target_dependencies(test_event_window robot_interfaces)
  ament_add_gtest(test_replay test/test_replay.cpp)
  target_link_libraries(test_replay replay_core)
endif()

ament_package()
