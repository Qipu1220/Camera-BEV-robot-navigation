cmake_minimum_required(VERSION 3.22)
project(safety_supervisor)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(robot_interfaces REQUIRED)

add_library(supervisor_core STATIC src/supervisor.cpp)
target_include_directories(supervisor_core PUBLIC include)

add_executable(supervisor_node src/supervisor_node.cpp)
target_link_libraries(supervisor_node supervisor_core)
ament_target_dependencies(supervisor_node geometry_msgs nav_msgs rclcpp robot_interfaces)

install(TARGETS supervisor_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_supervisor test/test_supervisor.cpp)
  target_link_libraries(test_supervisor supervisor_core)
endif()

ament_package()
