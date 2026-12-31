"""현장 bringup: 실제 카메라 검출과 현장 값(config/)으로 파이프라인 전체를 띄운다.

  ros2 launch drop_bringup real.launch.py                          # 로봇 연결 없음(검출·추적·계획만 확인)
  ros2 launch drop_bringup real.launch.py robot_backend:=fake      # 팔만 시뮬레이션, 나머지는 실제
  ros2 launch drop_bringup real.launch.py robot_backend:=doosan    # 실제 로봇. 드라이버를 먼저 띄운다

로봇 드라이버(robot.launch.py)와 카메라(camera.launch.py)는 따로 띄운다. 투입은 tools/robot/drop_task.py로 시작한다.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

DEFAULTS = {
    'robot_backend': ('disabled', 'disabled | fake | doosan'),
    'vision_params_file': ('config/vision_node.yaml', 'vision_node 현장 파라미터'),
    'site_params_file': ('config/pipeline_site.yaml', 'tracker·planner·robot_controller 현장 파라미터'),
    'orchestrator_overlay': ('config/orchestrator_site.yaml', 'orchestrator 현장 값'),
    'records_dir': ('', '사이클 기록 폴더. 비우면 record_logger 기본값'),
}


def generate_launch_description():
    drop = os.path.join(get_package_share_directory('drop_bringup'), 'launch', 'drop.launch.py')
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in DEFAULTS.items()]
        + [IncludeLaunchDescription(PythonLaunchDescriptionSource(drop),
                                    launch_arguments={k: LaunchConfiguration(k) for k in DEFAULTS}.items())])
