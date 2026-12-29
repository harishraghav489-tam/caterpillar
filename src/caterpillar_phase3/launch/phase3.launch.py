import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    phase2_share = get_package_share_directory('caterpillar_phase2')
    phase3_share = get_package_share_directory('caterpillar_phase3')
    ros_gz_sim_share = get_package_share_directory('ros_gz_sim')

    world_file = os.path.join(phase3_share, 'worlds', 'phase3_arena.sdf')
    xacro_file = os.path.join(phase2_share, 'urdf', 'caterpillar_robot.urdf.xacro')
    ekf_config = os.path.join(phase2_share, 'config', 'ekf.yaml')
    phase3_params = os.path.join(phase3_share, 'config', 'phase3_params.yaml')
    rviz_config = os.path.join(phase3_share, 'rviz', 'phase3.rviz')

    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    launch_rviz = LaunchConfiguration('launch_rviz')
    declare_launch_rviz = DeclareLaunchArgument(
        'launch_rviz',
        default_value='true',
        description='Launch RViz2 for Phase 3 visualization.',
    )

    # 1. Start Gazebo Harmonic with the Phase 3 arena (3 rocks + 3 hole markers)
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_share, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'-r {world_file}'}.items(),
    )

    # 2. Publish robot URDF (reusing Phase 2 diff-drive + IMU URDF)
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[
            {'robot_description': robot_description},
            {'use_sim_time': True},
        ],
    )

    # 2b. Publish wheel joint states so robot_state_publisher broadcasts all 4 wheel TFs
    joint_state_publisher = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    # 3. Spawn robot at Gazebo (1.0, -1.0, 0.115) -> starting zone centre, yaw 0 (+X)
    spawn_robot = TimerAction(
        period=4.0,
        actions=[
            Node(
                package='ros_gz_sim',
                executable='create',
                output='screen',
                arguments=[
                    '-topic', 'robot_description',
                    '-name', 'caterpillar_robot',
                    '-x', '1.0',
                    '-y', '-1.0',
                    '-z', '0.115',
                    '-Y', '0.0',
                ],
            )
        ],
    )

    # 4. Bridge Gazebo <-> ROS 2 topics (reusing /clock, /cmd_vel, /wheel/odom, /imu/data)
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

    # 5. Static map -> odom TF: maps local odom (0,0,0) to arena starting pose (1.0, -1.0, 0.0)
    map_to_odom_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='map_to_odom_broadcaster',
        arguments=[
            '--x', '1.0', '--y', '-1.0', '--z', '0',
            '--roll', '0', '--pitch', '0', '--yaw', '0',
            '--frame-id', 'map', '--child-frame-id', 'odom',
        ],
        parameters=[{'use_sim_time': True}],
    )

    # 6. Phase 2 EKF node (fuses /wheel/odom + /imu/data -> /odometry/filtered)
    ekf_node = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        output='screen',
        parameters=[ekf_config, {'use_sim_time': True}],
    )

    # 7. Dummy rock and hole detection node
    dummy_detector = Node(
        package='caterpillar_phase3',
        executable='dummy_detector_node.py',
        name='dummy_detector_node',
        output='screen',
        parameters=[phase3_params, {'use_sim_time': True}],
    )

    # 8. 2D costmap + rectangular inflation node
    costmap_node = Node(
        package='caterpillar_phase3',
        executable='costmap_node.py',
        name='costmap_node',
        output='screen',
        parameters=[phase3_params, {'use_sim_time': True}],
    )

    # 9. A* path planner node
    astar_planner = Node(
        package='caterpillar_phase3',
        executable='astar_planner_node.py',
        name='astar_planner_node',
        output='screen',
        parameters=[phase3_params, {'use_sim_time': True}],
    )

    # 10. Mission state machine & path follower
    mission_controller = Node(
        package='caterpillar_phase3',
        executable='mission_controller_node.py',
        name='mission_controller_node',
        output='screen',
        parameters=[phase3_params, {'use_sim_time': True}],
    )

    # 11. RViz2 visualization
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
        SetParameter(name='use_sim_time', value=True),
        declare_launch_rviz,
        gz_sim,
        robot_state_publisher,
        joint_state_publisher,
        spawn_robot,
        ros_gz_bridge,
        map_to_odom_tf,
        ekf_node,
        dummy_detector,
        costmap_node,
        astar_planner,
        mission_controller,
        rviz_node,
    ])
