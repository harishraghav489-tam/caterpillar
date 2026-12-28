# Caterpillar Robot Simulation — Phase 1

This workspace contains **Phase 1** of the Caterpillar robot simulation for **Ubuntu 24.04**, **ROS 2 Jazzy**, **Gazebo Harmonic**, and **`ros_gz_bridge`**.

Phase 1 sets up:
1. A 9 m × 5 m sand-coloured arena in Gazebo Harmonic using only local shapes (no online models).
2. A basic 1.20 m × 0.50 m × 0.70 m rectangular robot URDF with valid mass, inertia, collision geometry, and visual placeholders for a camera and an IMU.
3. A ROS 2 launch file that starts Gazebo, spawns the robot in the starting zone, bridges `/clock` from Gazebo to ROS 2, and configures ROS nodes to use simulation time.

> **Note:** Motor control, EKF, localization, mapping, A*, LiDAR/SLAM, camera detection, and autonomous movement are intentionally excluded from Phase 1.

---

## 1. Folder Structure

```text
localization/
├── README.md
└── src/
    └── caterpillar_phase1/
        ├── CMakeLists.txt
        ├── package.xml
        ├── launch/
        │   └── phase1.launch.py
        ├── urdf/
        │   └── caterpillar_robot.urdf
        └── worlds/
            └── phase1_arena.sdf
```

---

## 2. Install Dependencies, Build, and Launch

### Install ROS 2 Jazzy & Gazebo Harmonic packages (Ubuntu 24.04)

Make sure your ROS 2 Jazzy environment is installed, then install the Gazebo Harmonic integration packages:

```bash
sudo apt update
sudo apt install -y \
  ros-jazzy-ros-gz-sim \
  ros-jazzy-ros-gz-bridge \
  ros-jazzy-robot-state-publisher \
  python3-colcon-common-extensions
```

### Build the workspace

```bash
source /opt/ros/jazzy/setup.bash
cd /home/stark/Documents/localization
colcon build --symlink-install
```

### Launch Phase 1

```bash
source /opt/ros/jazzy/setup.bash
source /home/stark/Documents/localization/install/setup.bash
ros2 launch caterpillar_phase1 phase1.launch.py
```

---

## 3. File-by-File Explanation (Simple English)

### `src/caterpillar_phase1/package.xml`
- `<name>caterpillar_phase1</name>`: Sets the ROS 2 package name.
- `<buildtool_depend>ament_cmake</buildtool_depend>`: Tells ROS 2 to build this package with CMake.
- `<exec_depend>...</exec_depend>`: Lists the runtime packages needed when launching (`launch`, `launch_ros`, `robot_state_publisher`, `ros_gz_bridge`, `ros_gz_sim`).

### `src/caterpillar_phase1/CMakeLists.txt`
- `find_package(ament_cmake REQUIRED)`: Loads the ROS 2 CMake build system.
- `install(DIRECTORY launch urdf worlds DESTINATION share/${PROJECT_NAME})`: Copies the `launch/`, `urdf/`, and `worlds/` folders into the ROS 2 `install/` directory so `ros2 launch` can find them.
- `ament_package()`: Finalizes the package for `colcon`.

### `src/caterpillar_phase1/worlds/phase1_arena.sdf`
- `<sdf version="1.8">`: Uses the SDF format supported by Gazebo Harmonic.
- `<plugin filename="gz-sim-physics-system" ...>`: Enables physics simulation.
- `<plugin filename="gz-sim-user-commands-system" ...>`: Allows spawning models and user interaction in Gazebo.
- `<plugin filename="gz-sim-scene-broadcaster-system" ...>`: Broadcasts the 3D scene to the Gazebo GUI.
- `<light type="directional" name="sun">`: Adds local sunlight without downloading any online models.
- `arena_floor`: A 9.0 m (length, X) × 5.0 m (width, Y) × 0.1 m thick box with a sand-coloured material (`0.76 0.65 0.45 1`). Its pose `0 0 -0.05 0 0 0` places the top surface at `z = 0.0`.
- `arena_walls`: Four low perimeter walls around the 9 m × 5 m boundary.
- `starting_zone`, `excavation_zone`, `construction_zone`: Flat, visual-only coloured pads marking approximate zones. Their `<pose>` values are at the top of the zones section so they are easy to update once final 2027 coordinates are confirmed.
- `rock_1`, `rock_2`, `rock_3`: Three static rock obstacles built from local `<sphere>` and `<box>` shapes with both `<collision>` and `<visual>` geometry.
- `crater_placeholder_1`, `crater_placeholder_2`, `crater_placeholder_3`: Three dark circular pads. **These crater placeholders are visual only**—they have no `<collision>` tag, so they mark approximate crater locations without affecting robot physics.

### `src/caterpillar_phase1/urdf/caterpillar_robot.urdf`
- `<robot name="caterpillar_robot">`: Defines the robot model name.
- `base_link`:
  - `<box size="1.20 0.50 0.70"/>`: Sets the body to 1.20 m long, 0.50 m wide, and 0.70 m tall.
  - `<origin xyz="0 0 0.35" .../>`: Shifts the box up by half its height (`0.35` m) so the `base_link` frame sits at the bottom center of the robot.
  - `<mass value="50.0"/>` and `<inertia .../>`: Gives the robot valid 50 kg rigid-body mass and box inertia values.
  - `<collision>`: Matches the 1.20 m × 0.50 m × 0.70 m box so Gazebo handles ground contact properly.
- `camera_link` and `camera_joint`: A small dark box attached via a `fixed` joint at the front (`xyz="0.60 0.0 0.65"`) as a visual placeholder for a camera.
- `imu_link` and `imu_joint`: A small blue box attached via a `fixed` joint on top (`xyz="0.0 0.0 0.72"`) as a visual placeholder for an IMU.

### `src/caterpillar_phase1/launch/phase1.launch.py`
- `get_package_share_directory('caterpillar_phase1')`: Finds the installed `caterpillar_phase1` folder.
- `gz_sim`: Includes `ros_gz_sim`'s `gz_sim.launch.py` and passes `-r <world_file>` so Gazebo Harmonic opens `phase1_arena.sdf` and starts running immediately.
- `robot_state_publisher`: Reads `caterpillar_robot.urdf`, publishes it on `/robot_description`, broadcasts the robot's TF transforms, and sets `'use_sim_time': True`.
- `spawn_robot`: Runs `ros_gz_sim`'s `create` executable to spawn `caterpillar_robot` from `/robot_description` into the starting zone (`-x -3.2 -y 0.0 -z 0.05`).
- `clock_bridge`: Runs `ros_gz_bridge`'s `parameter_bridge` with `/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock` to forward Gazebo's simulation clock to the ROS 2 `/clock` topic.

---

## 4. Confirming Gazebo Clock Messages Reach ROS 2

While `phase1.launch.py` is running, open a **second terminal**, source ROS 2 Jazzy, and run:

1. **Check that `/clock` exists:**
   ```bash
   source /opt/ros/jazzy/setup.bash
   ros2 topic list
   ```
   You should see `/clock` in the output.

2. **Print live clock messages from Gazebo:**
   ```bash
   ros2 topic echo /clock
   ```
   You should see `clock:` messages with advancing `sec` and `nanosec` fields.

3. **Check the publish rate:**
   ```bash
   ros2 topic hz /clock
   ```
   You should see a steady publish rate (typically around 1000 Hz or matching Gazebo's simulation step rate).

4. **Verify `use_sim_time` on `robot_state_publisher`:**
   ```bash
   ros2 param get /robot_state_publisher use_sim_time
   ```
   This should return `Boolean value is: True`.
