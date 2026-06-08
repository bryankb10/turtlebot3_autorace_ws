#!/usr/bin/env python3
#
# autorace_lane_only.launch.py
#
# Bringup for PURE LANE FOLLOWING only - NO core_controller.
# This matches your proven-good separate-terminal setup (detect_lane ->
# control_lane), just in one command with the remaps baked in.
#
# Use this to confirm the stack drives smoothly. Add the controller back
# ONLY once we know it's not interfering.
#
# Launch sim separately first:
#   ros2 launch turtlebot3_gazebo turtlebot3_autorace_2020.launch.py
# then:
#   ros2 launch turtlebot3_autorace_mission autorace_lane_only.launch.py

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def gen_include(pkg, launch_file):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory(pkg), 'launch', launch_file)
        )
    )


def generate_launch_description():
    intrinsic = gen_include(
        'turtlebot3_autorace_camera',
        'intrinsic_camera_calibration.launch.py')
    extrinsic = gen_include(
        'turtlebot3_autorace_camera',
        'extrinsic_camera_calibration.launch.py')

    detect_lane = TimerAction(
        period=4.0,
        actions=[gen_include('turtlebot3_autorace_detect',
                             'detect_lane.launch.py')]
    )

    # control_lane with BOTH remaps (input lane center, output to wheels).
    control_lane = TimerAction(
        period=7.0,
        actions=[Node(
            package='turtlebot3_autorace_mission',
            executable='control_lane',
            name='control_lane',
            remappings=[
                ('/control/lane', '/detect/lane'),
                ('/control/cmd_vel', '/cmd_vel'),
            ],
            output='screen',
        )]
    )

    return LaunchDescription([
        intrinsic,
        extrinsic,
        detect_lane,
        control_lane,
    ])