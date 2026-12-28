cmake_minimum_required(VERSION 3.8)
project(caterpillar_phase2)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch rviz urdf worlds
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS scripts/waypoint_controller.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
