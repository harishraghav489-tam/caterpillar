cmake_minimum_required(VERSION 3.8)
project(caterpillar_phase3)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(
  DIRECTORY config launch rviz worlds
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/generate_arena_world.py
    scripts/dummy_detector_node.py
    scripts/costmap_node.py
    scripts/astar_planner_node.py
    scripts/mission_controller_node.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
