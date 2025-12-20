cmake_minimum_required(VERSION 3.0.2)
project(speak_moudle)

find_package(catkin REQUIRED COMPONENTS
  rospy
)

catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS rospy
)

install(PROGRAMS
   src/speak_moudle/speak.py
   DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
