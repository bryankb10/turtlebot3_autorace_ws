#!/usr/bin/env python3
#
# autorace_bringup.launch.py
#
# One-command bringup for the full AutoRace control stack, with the inter-node
# remaps wired correctly (the thing that kept getting lost when launching
# piecemeal with `ros2 run`). Starts:
#   - camera calibration (intrinsic + extrinsic)  -> produces /camera/image_projected
#   - detect_lane                                  -> /detect/lane
#   - control_lane  (REMAP /control/lane <- /detect/lane)  -> /cmd_vel
#   - core_controller                              -> gates /control/max_vel
#
# NOTE: launch the Gazebo sim SEPARATELY first (it's heavy and you often want
# to restart the stack without restarting the sim):
#     ros2 launch turtlebot3_gazebo turtlebot3_autorace_2020.launch.py
# then:
#     ros2 launch turtlebot3_autorace_mission autorace_bringup.launch.py
#
# TIMING: calibration must be up before detect_lane (which needs the projected
# image), and detect_lane before control_lane. We stagger starts with
# TimerActions so the pipeline comes up in order and the intrinsic-calibration
# load race (the blank /camera/image_projected you hit) is avoided.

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
    # 1) Calibration (t=0): produces rectified + projected images.
    intrinsic = gen_include(
        'turtlebot3_autorace_camera',
        'intrinsic_camera_calibration.launch.py')
    extrinsic = gen_include(
        'turtlebot3_autorace_camera',
        'extrinsic_camera_calibration.launch.py')

    # 2) Lane detection (t=4s): needs /camera/image_projected to exist first.
    detect_lane = TimerAction(
        period=4.0,
        actions=[gen_include('turtlebot3_autorace_detect',
                             'detect_lane.launch.py')]
    )

    # 3) control_lane (t=7s): TWO remaps required (both confirmed by testing):
    #    - input : /control/lane    <- /detect/lane   (gets the lane center)
    #    - output: /control/cmd_vel -> /cmd_vel        (drives the wheels)
    #    control_lane publishes /control/cmd_vel, but the wheel plugin
    #    (turtlebot3_diff_drive) listens on /cmd_vel, so the output MUST be
    #    remapped or the robot never moves.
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

    # 4) core_controller (t=9s): gates /control/max_vel, sequences missions.
    core_controller = TimerAction(
        period=9.0,
        actions=[Node(
            package='turtlebot3_autorace_mission',
            executable='core_controller',
            name='core_controller',
            output='screen',
        )]
    )

    return LaunchDescription([
        intrinsic,
        extrinsic,
        detect_lane,
        control_lane,
        core_controller,
    ])