"""현장 설정(config/)이 노드가 실제로 읽는 이름이고 서로 맞는지. ROS는 선언되지 않은 파라미터를 조용히 무시한다."""
import os
import re

import pytest
import yaml

rclpy = pytest.importorskip('rclpy')

from intercept_planner.fixed_release import FixedReleaseParams  # noqa: E402
from intercept_planner.intercept_planner_node import InterceptPlannerNode  # noqa: E402
from orchestrator.orchestrator_node import OrchestratorNode, merge_config  # noqa: E402
from robot_control.gripper_adapter import PulseTable  # noqa: E402
from robot_control.intercept_place import InterceptCfg, move_time_s  # noqa: E402
from robot_control.robot_controller_node import RobotControllerNode  # noqa: E402
from tracking.tracker_node import TrackerNode  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 3))
SITE = yaml.safe_load(open(os.path.join(REPO, 'config', 'pipeline_site.yaml'), encoding='utf-8'))
OVERLAY = yaml.safe_load(open(os.path.join(REPO, 'config', 'orchestrator_site.yaml'), encoding='utf-8'))
ROBOT = SITE['robot_controller_node']['ros__parameters']
STONE_MAX_M = 0.018


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.mark.parametrize('cls', [TrackerNode, InterceptPlannerNode, RobotControllerNode])
def test_every_site_parameter_is_declared_by_its_node(ros, cls):
    node = cls()
    try:
        params = SITE[node.get_name()]['ros__parameters']
        assert [k for k in params if not node.has_parameter(k)] == []
    finally:
        node.destroy_node()


def test_tracker_and_planner_share_the_conveyor_frame():
    assert (SITE['tracker_node']['ros__parameters']['T_base_conveyor']
            == SITE['intercept_planner_node']['ros__parameters']['T_base_conveyor'])


def test_orchestrator_and_controller_agree():
    with open(OrchestratorNode._default_config(), encoding='utf-8') as fh:
        cfg = merge_config(yaml.safe_load(fh), OVERLAY)
    judge = cfg['judge']
    table = PulseTable.from_samples(list(zip(ROBOT['gripper.table_pulse'], ROBOT['gripper.table_width_m'])))
    goal = judge['release']['d_stone_max_m'] + judge['release']['delta_open_m']
    assert abs(table.width_to_pulse(goal) - 450) <= 5                               # 현장에서 쓴 해제 목표
    assert goal - ROBOT['intercept.open_tolerance_m'] > STONE_MAX_M                  # 열렸다고 볼 때는 돌이 빠진 뒤다
    assert judge['retreat']['safe_z_m'] == ROBOT['safe_z_m'] < ROBOT['travel_z_m'] - ROBOT['travel_tolerance_m']
    assert judge['pick_stone']['grip_current_min_ma'] == ROBOT['grip_min_current_ma']
    lo, hi = ROBOT['doosan.workspace_min_m'], ROBOT['doosan.workspace_max_m']
    for key in ('standby_pose', 'safe_pose', 'intercept.side_xyz_m'):
        assert all(a <= v <= b for a, v, b in zip(lo, ROBOT[key], hi)), key


def test_planner_lead_covers_the_controller_schedule():
    """planner가 받아 준 계획을 controller가 늦었다고 버리면 안 된다."""
    place, plan = InterceptCfg(), FixedReleaseParams()
    side = ROBOT['intercept.side_xyz_m']
    release = (plan.aim_x_m + plan.x_offset_m, 0.09, 0.083 + plan.release_above_rim_m)
    dist = sum((a - b) ** 2 for a, b in zip(side, release)) ** 0.5
    assert plan.lead_s >= place.drop_delay_s + place.arrive_before_s + move_time_s(dist, place.v_mps, place.a_mps2)


def test_pipeline_uses_the_values_proven_with_moving_drop():
    with open(os.path.join(REPO, 'tools', 'robot', 'moving_drop.py'), encoding='utf-8') as fh:
        src = fh.read()

    def default(flag):
        return float(re.search(rf"'{flag}', type=(?:float|int), default=([\d.]+)", src).group(1))
    place, plan = InterceptCfg(), FixedReleaseParams()
    assert (place.drop_delay_s, place.arrive_before_s, place.block_dist_m, place.hold_after_s) == (
        default('--drop-delay-s'), default('--arrive-before-fire-s'), default('--block-dist-m'),
        default('--hold-after-s'))
    assert (plan.aim_x_m, plan.x_offset_m) == (default('--rel-x'), default('--x-offset-m'))
    assert ROBOT['standby_pose'][:2] == [default('--rel-x'), default('--wait-y')]
