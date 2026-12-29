# esp_robot

## Install
    sudo apt install python3-serial python3-tk ros-$ROS_DISTRO-teleop-twist-keyboard ros-$ROS_DISTRO-robot-localization
    sudo usermod -aG dialout $USER        # log out and in afterwards
    mkdir -p ~/ros2_ws/src && cp -r esp_robot ~/ros2_ws/src/
    cd ~/ros2_ws && colcon build --packages-select esp_robot && source install/setup.bash

## Run
    ros2 launch esp_robot robot.launch.py                 # driver + dashboard
    ros2 launch esp_robot robot.launch.py gui:=false      # headless Jetson
    ros2 run esp_robot gui                                # dashboard on a laptop (same ROS_DOMAIN_ID)

## Drive with cmd_vel
Hold W A S D in the dashboard (click outside the command box first), or use:

    ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.2 -p turn:=0.8

## Command line
    ros2 topic echo /esp/rx                # raw serial
    ros2 topic echo /wheel/encoders
    ros2 topic echo /imu/data
    ros2 topic echo /odom
    ros2 topic echo /esp/status            # everything, as JSON
    ros2 topic pub --once /esp/command std_msgs/msg/String "{data: 'HELP'}"
    ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"
    ros2 service call /motor/stop std_srvs/srv/Trigger
    ros2 service call /motor/estop std_srvs/srv/Trigger
    ros2 service call /motor/reset_estop std_srvs/srv/Trigger

Only the driver opens the serial port. Close miniterm, Arduino monitor and older scripts.

## EKF (config/ekf.yaml)
Wheel speed /odom + IMU EULER yaw /imu/heading -> /odometry/filtered and TF odom->base_link.
Disable with `ekf:=false`. IMU mounted rotated: `imu_yaw:=1.5708` (radians).
IMU mounted upside down: `imu_roll:=3.14159`.

    ros2 topic hz /imu/data              # must be about 10 Hz
    ros2 topic echo /imu/data --field angular_velocity     # rad/s, z positive turning left
    ros2 topic echo /odometry/filtered

## Arena navigation (config/robot.yaml, esp_navigator)
1. Put the robot on the `start` pose, then press Reset odom.
2. List obstacles/craters (or click them on the arena map), press Preview.
3. Press Start route. Cancel route, STOP, Space or E-STOP stops it.

There are no obstacle sensors: only listed obstacles (and places where a wheel
stalled) are avoided. Position is dead reckoning and drifts. Manual W A S D
is not limited by the arena.
