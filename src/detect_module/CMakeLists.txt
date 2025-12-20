cmake_minimum_required(VERSION 3.0.2)
project(detect_module)

find_package(catkin REQUIRED COMPONENTS
  rospy
  sensor_msgs
  cv_bridge
)

catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS rospy sensor_msgs cv_bridge
)

install(PROGRAMS
   src/recognition_module/detector.py
   DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
