cmake_minimum_required(VERSION 3.0.2)
project(ocr_module)

find_package(catkin REQUIRED COMPONENTS
  rospy
)

catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS rospy
)

install(PROGRAMS
   src/ocr_module/ocr.py
   DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
