"""D455를 띄우고, 보정 파일이 있으면 base_link → camera_link static TF를 발행한다.

1280x800 RGB(약 3 MB)를 best effort로 받으려면 같은 PC의 모든 참여 노드가 FastDDS SHM 세그먼트를 키운
프로파일을 써야 한다(config/fastdds_large_shm.xml). 이 launch 안의 노드에는 자동으로 적용되고,
따로 띄우는 노드·ros2 CLI는 셸에서 FASTRTPS_DEFAULT_PROFILES_FILE을 같은 파일로 export한다.

vision_node가 depth를 쓰려면 align_depth:=true로 띄운다. 컬러와 같은 크기·같은 stamp의
`/camera/camera/aligned_depth_to_color/image_raw`(16UC1, mm)가 나온다.
depth_profile 기본값을 848x480으로 둔 이유: D455의 최소 측정 거리(Min-Z)는 1280x720에서 약 52 cm인데
이 현장 보정값으로 벨트면은 카메라에서 0.52~0.55 m, 뚜껑 테두리는 약 0.51 m라 그 경계에 걸린다.
Min-Z는 depth 가로 해상도에 비례하므로 848x480이면 약 34 cm(계산값)까지 내려간다.
정렬된 depth는 depth 해상도와 무관하게 컬러 크기로 나온다.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SHARE = get_package_share_directory('drop_bringup')
FASTDDS_PROFILE = os.path.join(SHARE, 'config', 'fastdds_large_shm.xml')


def include_camera(context):
    rs_launch = os.path.join(get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')
    actions = [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(rs_launch),
        launch_arguments={
            'rgb_camera.color_profile': '1280,800,30',
            'enable_color': 'true',
            'enable_depth': LaunchConfiguration('enable_depth'),
            'depth_module.depth_profile': LaunchConfiguration('depth_profile'),
            'align_depth.enable': LaunchConfiguration('align_depth'),
            'enable_sync': LaunchConfiguration('align_depth'),     # 컬러·depth를 같은 stamp의 한 쌍으로 낸다
            'pointcloud.enable': 'false',
            'rgb_camera.enable_auto_exposure': LaunchConfiguration('auto_exposure'),
        }.items(),
    )]
    extrinsics = LaunchConfiguration('extrinsics_file').perform(context)
    if extrinsics:
        actions.append(Node(package='calibration', executable='camera_tf_publisher', name='camera_tf_publisher',
                            parameters=[{'extrinsics_file': extrinsics}], output='screen'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('enable_depth', default_value='true', description='평면 확인·이상 감시용 depth'),
        DeclareLaunchArgument('align_depth', default_value='false', choices=['true', 'false'],
                              description='컬러에 정렬된 depth 발행(vision_node depth_topic용). enable_depth도 켜야 한다'),
        DeclareLaunchArgument('depth_profile', default_value='848,480,30',
                              description='depth 스트림 "가로,세로,fps". 가까운 작업면(약 0.5 m)은 848x480 권장'),
        DeclareLaunchArgument('auto_exposure', default_value='true',
                              description='OFF-1 조명 확정 후 false + 노출 고정'),
        DeclareLaunchArgument('extrinsics_file', default_value='',
                              description='camera_extrinsics.yaml. 비우면 static TF를 발행하지 않는다'),
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', FASTDDS_PROFILE),
        OpaqueFunction(function=include_camera),
    ])
