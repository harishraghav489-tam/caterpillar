import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('caterpillar_phase2')
    ros_gz_sim_share = get_package_share_directory('ros_gz_sim')

    world_file = os.path.join(pkg_share, 'worlds', 'phase2_test_arena.sdf')
    urdf_file = os.path.join(pkg_share, 'urdf', 'caterpillar_phase2.urdf')
    ekf_config = os.path.join(pkg_share, 'config', 'ekf.yaml')
    waypoints_config = os.path.join(pkg_share, 'config', 'waypoints.yaml')
    rviz_config = os.path.join(pkg_share, 'rviz', 'phase2.rviz')

    with open(urdf_file, 'r', encoding='utf-8') as f:
        robot_description = f.read()

    launch_rviz = LaunchConfiguration('launch_rviz')
    declare_launch_rviz = DeclareLaunchArgument(
        'launch_rviz',
        default_value='true',
        description='Whether to launch RViz2 to visualize EKF pose and waypoints.',
    )

    # 1. Start Gazebo Harmonic with the unobstructed Phase 2 test arena
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_share, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'-r {world_file}'}.items(),
    )

    # 2. Publish robot URDF and static TF tree (base_footprint -> base_link -> sensors)
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[
            {'robot_description': robot_description},
            {'use_sim_time': True},
        ],
    )

    # 3. Spawn robot at Gazebo (-3.2, 0.0, 0.01) -> corresponds to local odom (0, 0, 0)
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=[
            '-topic', 'robot_description',
            '-name', 'caterpillar_robot',
            '-x', '-3.2',
            '-y', '0.0',
            '-z', '0.01',
        ],
        parameters=[{'use_sim_time': True}],
    )

    # 4. Bridge Gazebo <-> ROS 2 topics (clock, cmd_vel, simulated wheel odom, simulated IMU)
    ros_gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        output='screen',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/wheel/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU',
        ],
        parameters=[{'use_sim_time': True}],
    )

    # 5. Run robot_localization EKF fusing simulated /wheel/odom + /imu/data
    ekf_node = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        output='screen',
        parameters=[ekf_config, {'use_sim_time': True}],
    )

    # 6. Run the fixed-waypoint controller
    waypoint_controller = Node(
        package='caterpillar_phase2',
        executable='waypoint_controller.py',
        name='waypoint_controller',
        output='screen',
        parameters=[waypoints_config, {'use_sim_time': True}],
    )

    # 7. Launch RViz2 (optional)
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(launch_rviz),
    )

    return LaunchDescription([
        declare_launch_rviz,
        gz_sim,
        robot_state_publisher,
        spawn_robot,
        ros_gz_bridge,
        ekf_node,
        waypoint_controller,
        rviz_node,
    ])
