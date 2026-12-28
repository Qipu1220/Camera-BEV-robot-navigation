cmake_minimum_required(VERSION 3.22)
project(bev_perception)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(robot_interfaces REQUIRED)
find_package(sensor_msgs REQUIRED)

add_library(bev_postprocess STATIC src/postprocess.cpp)
target_include_directories(bev_postprocess PUBLIC include)

# Machines without a GPU (CI) still build and test the postprocessing.
find_package(CUDAToolkit QUIET)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h)
find_library(TENSORRT_LIBRARY nvinfer)
find_library(TENSORRT_ONNX_LIBRARY nvonnxparser)

if(CUDAToolkit_FOUND AND TENSORRT_INCLUDE_DIR AND TENSORRT_LIBRARY AND TENSORRT_ONNX_LIBRARY)
  add_executable(bev_node src/bev_node.cpp src/engine.cpp)
  target_include_directories(bev_node SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR})
  target_link_libraries(bev_node
    bev_postprocess CUDA::cudart ${TENSORRT_LIBRARY} ${TENSORRT_ONNX_LIBRARY})
  ament_target_dependencies(bev_node rclcpp robot_interfaces sensor_msgs)
  install(TARGETS bev_node DESTINATION lib/${PROJECT_NAME})
else()
  message(STATUS "CUDA or TensorRT not found: bev_node is not built")
endif()

install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_postprocess test/test_postprocess.cpp)
  target_link_libraries(test_postprocess bev_postprocess)
endif()

ament_package()
