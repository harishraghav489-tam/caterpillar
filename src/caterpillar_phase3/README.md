# Caterpillar Robot Simulation — Phase 3

Phase 3 adds **dummy rock & hole detection**, a **2D costmap with rectangular inflation**, **A* path planning & replanning**, a **mission state machine**, and **RViz2 visualization** on top of the Phase 1 arena and Phase 2 diff-drive + EKF localization stack.

---

## 1. Folder Structure

```text
localization/
└── src/
    ├── caterpillar_phase1/                      # Phase 1 arena (unchanged)
    ├── caterpillar_phase2/                      # Phase 2 URDF, EKF, diff-drive (reused)
    └── caterpillar_phase3/
        ├── CMakeLists.txt
        ├── package.xml
        ├── README.md
        ├── caterpillar_phase3/
        │   ├── __init__.py
        │   └── costmap_astar.py                 # Costmap, rectangular inflation, A* library
        ├── config/
        │   └── phase3_params.yaml               # Hazards, costmap, A*, mission parameters
        ├── launch/
        │   └── phase3.launch.py                 # Full Phase 3 Gazebo + ROS 2 + RViz launch
        ├── rviz/
        │   └── phase3.rviz                      # Preconfigured RViz2 layout
        ├── scripts/
        │   ├── dummy_detector_node.py           # Dummy rock/hole publisher + demo hazard
        │   ├── costmap_node.py                  # Original & inflated OccupancyGrid + markers
        │   ├── astar_planner_node.py            # A* planner & replanner
        │   └── mission_controller_node.py       # Mission state machine & path follower
        ├── test/
        │   └── test_costmap_astar.py            # Unit tests for costmap, inflation, A*
        └── worlds/
            └── phase3_arena.sdf                 # 9x5 m arena with 3 rocks + 3 hole markers
```

---

## 2. Coordinate Frames & Arena Assumptions

- **Gazebo World vs. `map` and `odom`:**
  - The robot spawns in Gazebo at `(-3.2, 0.0, 0.01)` inside `starting_zone`.
  - Its local `odom` origin `(0.0, 0.0, 0.0)` starts at that spawn pose, and `map -> odom` is an identity static transform at startup (`x_map = x_gazebo + 3.2`, `y_map = y_gazebo`).
  - The 9.0 m × 5.0 m arena spans `x ∈ [-1.3, 7.7]`, `y ∈ [-2.5, 2.5]` in `map` coordinates.
- **Physical Holes Note:** Because the Gazebo arena floor is a single flat box collider, `hole_1`, `hole_2`, and `hole_3` are implemented as **visible dark circular markers** (`phase3_arena.sdf`) and the floor remains flat beneath them. Their positions match `phase3_params.yaml`.
- **2027 Coordinates & Bucket Reach:**
  - Exact 2027 arena coordinates still need confirmation.
  - Robot length is `1.20 m` (`robot_half_length_m = 0.60 m`) and assumed `bucket_reach_m = 0.60 m` (configurable in `config/phase3_params.yaml`).
  - Stopping approach poses subtract `1.20 m` (`0.60 + 0.60`) along X from the zone centers so the bucket tip reaches the target without driving the body onto it.

---

## 3. Costmap & Rectangular Inflation (Simple English)

1. **Conservative Turning Footprint:** The robot is `1.20 m × 0.50 m`. When turning in place, its farthest corner from center is:
   $$R_{\text{robot}} = \sqrt{0.60^2 + 0.25^2} = 0.65\text{ m}$$
   We use this `0.65 m` circular turning radius (never half-width `0.25 m` alone). *Limitation:* It is conservative along the robot's narrow sides, so gaps narrower than `1.30 m + clearances` are treated as blocked even if the robot could pass straight through without turning.
2. **Inflation Margin:**
   $$M = R_{\text{robot}} + d_{\text{safety}} + d_{\text{error}} + \frac{\text{resolution}}{2} = 0.65 + 0.15 + 0.10 + 0.05 = 0.95\text{ m}$$
   Each hazard rectangle is expanded by `M` on every side. Arena walls are inflated inward by `R_robot + d_safety = 0.80 m` so the robot stays inside the 9 m × 5 m boundary.
3. **No Double Inflation:** `/costmap/original` (`100` occupied) is built first and kept separate; `/costmap/inflated` (`99` inflated) is always computed fresh from `/costmap/original`.
4. **Unknown Cells Test Mode:** `treat_unknown_as_free_test_mode: true` marks unmapped arena cells as free (`0`) for this simulation demo. Set it to `false` to preserve unmapped cells as unknown (`-1`), which A* will not cross.

---

## 4. Nodes & Topics

| Topic | Type | Description |
| :--- | :--- | :--- |
| `/clock` | `rosgraph_msgs/Clock` | Bridged from Gazebo Harmonic (`use_sim_time: true`). |
| `/cmd_vel` | `geometry_msgs/Twist` | Velocity commands to Gazebo `DiffDrive` (not real motors). |
| `/wheel/odom` | `nav_msgs/Odometry` | Simulated wheel encoder odometry from Gazebo physics. |
| `/imu/data` | `sensor_msgs/Imu` | Simulated IMU from Gazebo physics (no compass). |
| `/odometry/filtered` | `nav_msgs/Odometry` | Phase 2 EKF estimated pose used for navigation. |
| `/dummy_detections` | `std_msgs/String` | JSON list of **dummy** rock/hole detections (not real camera data). |
| `/costmap/original` | `nav_msgs/OccupancyGrid` | Uninflated hazard footprints (`100`). |
| `/costmap/inflated` | `nav_msgs/OccupancyGrid` | Inflated planning grid (`99` unsafe, `0` free, `-1` unknown). |
| `/costmap/hazard_footprints` | `visualization_msgs/MarkerArray` | Red rocks and purple holes in RViz. |
| `/costmap/inflation_boxes` | `visualization_msgs/MarkerArray` | Translucent orange rectangular inflation boxes. |
| `/planned_path` | `nav_msgs/Path` | Initial A* path (cyan in RViz). |
| `/replanned_path` | `nav_msgs/Path` | Updated A* path after dynamic hazard replanning (magenta in RViz). |
| `/mission_state` | `std_msgs/String` | Current state (`PLAN_TO_EXCAVATION`, `MOVE_TO_EXCAVATION`, `EXCAVATING`, `PLAN_TO_CONSTRUCTION`, `MOVE_TO_CONSTRUCTION`, `DUMPING`, `COMPLETE`, `STOPPED`). |

---

## 5. Install, Build, and Run

### Install dependencies (Ubuntu 24.04 + ROS 2 Jazzy)

```bash
sudo apt update
sudo apt install -y \
  ros-jazzy-ros-gz-sim \
  ros-jazzy-ros-gz-bridge \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-robot-localization \
  ros-jazzy-rviz2 \
  ros-jazzy-tf2-ros \
  python3-colcon-common-extensions
```

### Build & Run

```bash
source /opt/ros/jazzy/setup.bash
cd /home/stark/Documents/localization
colcon build --symlink-install
source install/setup.bash
ros2 launch caterpillar_phase3 phase3.launch.py
```

---

## 6. Customizing Parameters & Replacing Dummy Data Later

- **Change goals, hazards, clearance, or excavation/dumping times:** Edit `src/caterpillar_phase3/config/phase3_params.yaml` (`excavation_target_x/y`, `construction_target_x/y`, `bucket_reach_m`, `initial_hazards`, `safety_clearance_m`, `localization_detection_error_m`, `excavation_duration_sec`, `dumping_duration_sec`). Keep `worlds/phase3_arena.sdf` in sync if you move visual rocks/holes in Gazebo.
- **Replace dummy detections with real perception:** Have your teammate's detector node publish the same JSON schema on `/dummy_detections` (or update `detections_topic` in `phase3_params.yaml` and `_detections_callback` in `scripts/costmap_node.py`).
- **Replace timed excavation/dumping:** Replace `run_excavation_placeholder()` and `run_dumping_placeholder()` in `scripts/mission_controller_node.py` with real actuator/bucket controls.
