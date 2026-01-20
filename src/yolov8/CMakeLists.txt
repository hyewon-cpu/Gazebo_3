
cmake_minimum_required(VERSION 2.8.3)
project(yolov8)

add_compile_options(-std=c++14)
set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall")

find_package(catkin REQUIRED COMPONENTS
  rospy
  sensor_msgs
  std_msgs
  sensor_msgs
  cv_bridge
)

find_package(OpenCV)

catkin_python_setup()


catkin_package(
  CATKIN_DEPENDS
  rospy
  sensor_msgs
  std_msgs
  cv_bridge
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)

catkin_install_python(PROGRAMS
  src/detect.py
  src/detect_rt.py
  src/vis.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
