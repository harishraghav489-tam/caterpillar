import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    esp_share = get_package_share_directory('esp_robot')
    phase2_share = get_package_share_directory('caterpillar_phase2')
    phase3_share = get_package_share_directory('caterpillar_phase3')

    esp_robot_cfg = os.path.join(esp_share, 'config', 'robot.yaml')
    esp_ekf_cfg = os.path.join(esp_share, 'config', 'ekf.yaml')
    xacro_file = os.path.join(phase2_share, 'urdf', 'caterpillar_robot.urdf.xacro')
    phase3_params = os.path.join(phase3_share, 'config', 'phase3_params.yaml')
    ekf_slip_cfg = os.path.join(phase3_share, 'config', 'ekf_slip_recovery.yaml')
    rviz_config = os.path.join(phase3_share, 'rviz', 'phase3.rviz')

    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    port = LaunchConfiguration('port')
    launch_rviz = LaunchConfiguration('launch_rviz')
    launch_gui = LaunchConfiguration('gui')
    start_x = LaunchConfiguration('start_x')
    start_y = LaunchConfiguration('start_y')
    start_yaw = LaunchConfiguration('start_yaw')
    use_dummy_obstacles = LaunchConfiguration('use_dummy_obstacles')
    stall_time = ParameterValue(LaunchConfiguration('stall_time'), value_type=float)

    return LaunchDescription([
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0', description='ESP32 serial port.'),
        DeclareLaunchArgument('launch_rviz', default_value='true', description='Launch RViz2.'),
        DeclareLaunchArgument('gui', default_value='true', description='Launch esp_robot dashboard GUI.'),
        DeclareLaunchArgument('start_x', default_value='1.0', description='Robot starting X in map frame.'),
        DeclareLaunchArgument('start_y', default_value='-1.0', description='Robot starting Y in map frame.'),
        DeclareLaunchArgument('start_yaw', default_value='0.0', description='Robot starting yaw in map frame (rad).'),
        DeclareLaunchArgument('use_dummy_obstacles', default_value='true', description='Publish simulated arena.yaml rocks/craters on real robot.'),
        DeclareLaunchArgument('stall_time', default_value='2.0', description='ESP32 wheel stall timeout in s (0.0 disables stall lockout).'),

        # 1. Actual ESP32 robot driver: reads encoders (/odom) + IMU (/imu/data, /imu/heading) and drives motors via /cmd_vel
        # publish_tf:=False so esp_robot's ekf_filter_node is the sole odom -> base_link publisher
        Node(
            package='esp_robot',
            executable='driver',
            name='esp_driver',
            output='screen',
            parameters=[esp_robot_cfg, {'port': port, 'publish_tf': False, 'use_sim_time': False, 'stall_time': stall_time}],
        ),

        # 2. Actual robot EKF (from esp_robot/config/ekf.yaml): fuses /odom + /imu/heading -> /odometry/filtered + odom->base_link
        Node(
            package='robot_localization',
            executable='ekf_node',
            name='ekf_filter_node',
            output='screen',
            parameters=[esp_ekf_cfg, {'use_sim_time': False}],
        ),

        # 3. URDF & joint TFs (base_link -> imu_link, camera_link, wheels, conveyor, hopper, dump_outlet)
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description, 'use_sim_time': False}],
        ),
        Node(
            package='joint_state_publisher',
            executable='joint_state_publisher',
            output='screen',
            parameters=[{'use_sim_time': False}],
        ),

        # 4. Static map -> odom TF linking local EKF origin (0,0,0) to arena starting pose
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='map_to_odom_broadcaster',
            arguments=[
                '--x', start_x, '--y', start_y, '--z', '0',
                '--roll', '0', '--pitch', '0', '--yaw', start_yaw,
                '--frame-id', 'map', '--child-frame-id', 'odom',
            ],
            parameters=[{'use_sim_time': False}],
        ),

        # 5. Caterpillar Phase 3 perception, costmap, A* planner, and single /cmd_vel mission controller (real-time)
        Node(
            package='caterpillar_phase3',
            executable='dummy_detector_node.py',
            name='dummy_detector_node',
            output='screen',
            parameters=[phase3_params, {'use_sim_time': False, 'use_dummy_obstacles': use_dummy_obstacles}],
        ),
        Node(
            package='caterpillar_phase3',
            executable='costmap_node.py',
            name='costmap_node',
            output='screen',
            parameters=[phase3_params, {'use_sim_time': False}],
        ),
        Node(
            package='caterpillar_phase3',
            executable='astar_planner_node.py',
            name='astar_planner_node',
            output='screen',
            parameters=[phase3_params, {'use_sim_time': False}],
        ),
        Node(
            package='caterpillar_phase3',
            executable='mission_controller_node.py',
            name='mission_controller_node',
            output='screen',
            parameters=[
                phase3_params,
                ekf_slip_cfg,
                {
                    'use_sim_time': False,
                    'wheel_odom_topic': '/odom',
                    'minimum_linear_velocity': 0.20,
                    'maximum_linear_velocity': 0.35,
                    'minimum_angular_velocity': 0.70,
                    'maximum_angular_velocity': 1.10,
                    'maximum_angular_acceleration': 1.80,
                    'minimum_lookahead_distance': 0.75,
                    'maximum_lookahead_distance': 1.20,
                    'maximum_linear_acceleration': 0.50,
                    'progress_timeout': 6.0,
                    'oscillation_timeout': 6.0,
                },
            ],
        ),

        # 6. Optional esp_robot GUI dashboard (without esp_robot/navigator to avoid cmd_vel conflict) & RViz2
        Node(
            package='esp_robot',
            executable='gui',
            output='screen',
            condition=IfCondition(launch_gui),
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config],
            parameters=[{'use_sim_time': False}],
            condition=IfCondition(launch_rviz),
        ),
    ])
