import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(get_package_share_directory('esp_robot'), 'config', 'robot.yaml')
    ekf_config = os.path.join(get_package_share_directory('esp_robot'), 'config', 'ekf.yaml')
    port = ParameterValue(LaunchConfiguration('port'), value_type=str)
    ekf = LaunchConfiguration('ekf')
    # with the EKF running, only the EKF may publish odom -> base_link
    wheel_tf = ParameterValue(PythonExpression(["'", ekf, "' != 'true'"]), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('ekf', default_value='true'),
        DeclareLaunchArgument('imu_yaw', default_value='0.0'),
        DeclareLaunchArgument('imu_roll', default_value='0.0'),   # 3.14159 if upside down
        Node(package='esp_robot', executable='driver', output='screen',
             parameters=[config, {'port': port, 'publish_tf': wheel_tf}]),
        Node(package='esp_robot', executable='navigator', output='screen', parameters=[config]),
        Node(package='robot_localization', executable='ekf_node', name='ekf_filter_node',
             output='screen', parameters=[ekf_config], condition=IfCondition(ekf)),
        # IMU position and mounting on the robot: x y z yaw pitch roll
        Node(package='tf2_ros', executable='static_transform_publisher',
             arguments=['--x', '0', '--y', '0', '--z', '0',
                        '--yaw', LaunchConfiguration('imu_yaw'), '--pitch', '0',
                        '--roll', LaunchConfiguration('imu_roll'),
                        '--frame-id', 'base_link', '--child-frame-id', 'imu_link']),
        Node(package='esp_robot', executable='gui', output='screen',
             condition=IfCondition(LaunchConfiguration('gui'))),
    ])
