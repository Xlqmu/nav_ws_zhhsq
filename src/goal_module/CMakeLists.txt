cmake_minimum_required(VERSION 3.0.2)
project(goal_module)

find_package(catkin REQUIRED COMPONENTS
  rospy
  actionlib
  move_base_msgs
  geometry_msgs
  tf
)

catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS rospy actionlib move_base_msgs geometry_msgs tf
)

install(PROGRAMS
   src/navigation_module/navigation.py
   DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
