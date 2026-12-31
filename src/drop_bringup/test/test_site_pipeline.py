"""고정 해제점 방식(MODE_INTERCEPT)의 전체 파이프라인. 현장 설정 파일(config/)과 실제 노드로 돌리고 세계만 흉내 낸다.

- backend:=doosan + 가상 드라이버: 공깃돌이 실제로 뚜껑 안에 떨어지는지까지 본다. `dsr_msgs2`가 있을 때만 돈다.
  새 노드가 접속하는 순간 heartbeat가 0.3 s를 넘게 밀리면 감시 노드가 세우므로 판정은 PC에서 한다(realtime_pc).
- backend:=fake: 드라이버 없이 단계 순서와 해제 시각을 본다.
"""
import os
import signal
import subprocess
import sys
import tempfile
import time

import pytest

os.environ.setdefault('RMW_FASTRTPS_PUBLICATION_MODE', 'ASYNCHRONOUS')      # drop.launch.py와 같게
rclpy = pytest.importorskip('rclpy')

from drop_interfaces.action import DropTask  # noqa: E402
from drop_interfaces.msg import InterceptPlan, RobotStatus, StepRecord, TaskStatus  # noqa: E402
from drop_ros import Harness, from_time, wait_future  # noqa: E402
from site_sim import SiteSim, SiteWorld  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 3))
STEPS = ['PRECHECK', 'DETECT_STONE', 'PICK_STONE', 'MOVE_STANDBY', 'WAIT_CAP', 'PLAN_INTERCEPT', 'APPROACH', 'RELEASE',
          'RETREAT', 'VERIFY']
RELEASE_X, AIM_X = 0.675, 0.670
BRINGUP_SETTLE_S = 5.0     # 기동 직후 heartbeat 발행이 잠깐 멈출 수 있다(test_i0_real_controller와 같음)
_SEQ = [0]


class Site:
    def __init__(self, tmp_path, backend, **world):
        _SEQ[0] += 1
        self.domain = 130 + (os.getpid() + _SEQ[0] * 13) % 70
        rclpy.init(domain_id=self.domain)
        self.world = SiteWorld(**world)
        self.sim = SiteSim(rclpy.get_default_context(), self.world, driver=backend == 'doosan')
        env = dict(os.environ, ROS_DOMAIN_ID=str(self.domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
        self.log = tempfile.TemporaryFile(mode='w+', encoding='utf-8')
        self.proc = subprocess.Popen(
            ['ros2', 'launch', 'drop_bringup', 'drop.launch.py', 'use_mock_vision:=false', f'robot_backend:={backend}',
             'site_params_file:=config/pipeline_site.yaml', 'orchestrator_overlay:=config/orchestrator_site.yaml',
             'launch_vision:=false', f'records_dir:={tmp_path}'],
            env=env, stdout=self.log, stderr=subprocess.STDOUT, text=True, start_new_session=True, cwd=REPO)
        self.h = Harness()
        try:
            self._connect()
        except BaseException:
            self.close()                   # 기동 실패도 로그를 남기고 내린다
            raise

    def _connect(self):
        self.states = self.h.record(TaskStatus, 'task/status')
        self.steps = self.h.record(StepRecord, 'task/step_record')
        self.plans = self.h.record(InterceptPlan, 'drop/intercept_plan')
        self.robot = self.h.record(RobotStatus, 'robot/status')
        self.client = self.h.action(DropTask, 'drop_task', timeout=30.0)
        self.h.wait_for(lambda: self.robot and self.robot[-1][1].ready and self.robot[-1][1].gripper_alive, 40.0,
                        'controller 준비')
        self.h.sleep(BRINGUP_SETTLE_S)

    def drop(self, max_passes=4, timeout_s=150.0):
        self.states.clear()
        self.steps.clear()
        goal = DropTask.Goal(mode=DropTask.Goal.MODE_INTERCEPT, max_belt_speed=0.07, timeout=timeout_s,
                             max_passes=max_passes)
        handle = wait_future(self.client.send_goal_async(goal), 5.0)
        assert handle.accepted
        return handle

    def result(self, handle, timeout_s=170.0):
        return wait_future(handle.get_result_async(), timeout_s).result

    def seen_steps(self):
        """기록된 단계. task/status는 마지막 값만 남아(depth 1) 짧은 단계를 놓칠 수 있다."""
        self.h.wait_for(lambda: self.steps and self.steps[-1][1].step_name == 'VERIFY', 3.0, '마지막 단계 기록')
        return [m.step_name for _, m in self.steps]

    def close(self):
        self.h.close()
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.sim.close()
        self.log.seek(0)
        print(self.log.read()[-12000:])
        rclpy.shutdown()


@pytest.fixture
def site(tmp_path, request):
    s = None

    def start(backend, **world):
        nonlocal s
        s = Site(tmp_path, backend, **world)
        return s
    yield start
    if s is not None:
        s.close()


def assert_sequence(steps):
    """보낸 통과(WAIT_CAP·PLAN_INTERCEPT·APPROACH의 반복)를 빼면 정해진 순서다."""
    first = list(dict.fromkeys(steps))
    assert first == STEPS, steps


def test_fake_backend_releases_when_the_cap_arrives(site):
    s = site('fake')
    res = s.result(s.drop())
    # 시뮬레이션 팔은 세계의 공깃돌을 옮기지 않는다. 지나간 뚜껑은 비어 있고 판정은 그것을 실패로 낸다
    assert res.result == DropTask.Result.FAILURE, res.reason_code
    assert_sequence(s.seen_steps())
    last = [m for _, m in s.plans if m.status == InterceptPlan.OK][-1]
    assert last.target_tcp_pose.position.x == pytest.approx(RELEASE_X, abs=1e-6)
    assert last.target_tcp_pose.position.y == pytest.approx(0.09, abs=0.001)
    arrive = from_time(last.release_time)
    assert abs(arrive - s.world.cap_arrival(AIM_X, arrive)) < 0.08
    assert not s.robot[-1][1].holding


@pytest.mark.realtime_pc
def test_doosan_backend_drops_two_stones_into_the_cap(site):
    pytest.importorskip('dsr_msgs2')
    s = site('doosan', speed_mps=0.035)
    for n in (1, 2):
        res = s.result(s.drop())
        assert res.result == DropTask.Result.SUCCESS, (res.reason_code, s.world.drops)
        assert_sequence(s.seen_steps())
        assert len(s.world.drops) == n and s.world.drops[-1]['inside'], s.world.drops
    assert s.world.gripper.drl_starts == 1                                  # 두 번째 사이클은 같은 루프를 쓴다
    assert abs(s.world.tcp()[1] - 0.16) < 0.002                             # 벨트 옆으로 비켜섰다


@pytest.mark.realtime_pc
def test_drop_task_tool_moves_every_stone_and_parks(site):
    """빠른 벨트에서 tools/robot/drop_task.py로 두 개를 넣고 원위치로 돌아온다."""
    pytest.importorskip('dsr_msgs2')
    s = site('doosan', speed_mps=0.050)
    env = dict(os.environ, ROS_DOMAIN_ID=str(s.domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
    out = subprocess.run([sys.executable, os.path.join(REPO, 'tools', 'robot', 'drop_task.py'), '--count', '2'],
                         env=env, capture_output=True, text=True, timeout=240)
    print(out.stdout, out.stderr)
    assert out.returncode == 0 and '2회 중 성공 2회' in out.stdout
    assert [d['inside'] for d in s.world.drops] == [True, True]
    assert abs(s.world.tcp() - [0.373, 0.0, 0.405]).max() < 0.002


@pytest.mark.realtime_pc
def test_doosan_protective_stop_ends_the_cycle_and_blocks_the_next(site):
    pytest.importorskip('dsr_msgs2')
    s = site('doosan')
    handle = s.drop()
    s.h.wait_for(lambda: s.states and s.states[-1][1].state == 'WAIT_CAP', 90.0, 'WAIT_CAP')
    s.world.robot_state = 5
    res = s.result(handle)
    assert res.result == DropTask.Result.PROTECTIVE_STOP
    assert s.robot[-1][1].protective_stop and not s.robot[-1][1].ready
    assert s.world.held is not None and not s.world.drops                    # 쥔 채로 멈춘다
    assert s.result(s.drop(), 20.0).result == DropTask.Result.NOT_ATTEMPTED


@pytest.mark.realtime_pc
def test_doosan_cancel_while_waiting_puts_the_stone_back(site):
    pytest.importorskip('dsr_msgs2')
    s = site('doosan')
    start = list(s.world.stones[0])
    handle = s.drop()
    s.h.wait_for(lambda: s.states and s.states[-1][1].state == 'WAIT_CAP', 90.0, 'WAIT_CAP')
    handle.cancel_goal_async()
    res = s.result(handle)
    assert res.result == DropTask.Result.CANCELED
    s.h.wait_for(lambda: s.world.held is None, 5.0, '반납')
    assert not s.world.drops
    assert abs(s.world.stones[0][0] - start[0]) < 0.003 and abs(s.world.stones[0][1] - start[1]) < 0.003


def test_doosan_backend_refuses_without_a_driver(site, tmp_path):
    """드라이버가 없으면 controller는 활성화되지 않는다."""
    pytest.importorskip('dsr_msgs2')
    env = dict(os.environ, ROS_DOMAIN_ID='229', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
    code = ('import rclpy,sys; from rclpy.lifecycle import TransitionCallbackReturn as R; '
            'from robot_control.robot_controller_node import RobotControllerNode as N; rclpy.init(args=sys.argv); '
            'sys.exit(0 if N().trigger_configure() != R.SUCCESS else 1)')
    args = []
    for k, v in {'backend': 'doosan', 'travel_z_m': 0.28, 'close_pulse': 750, 'gripper.table_pulse': '[450,750]',
                 'gripper.table_width_m': '[0.037,0.009]'}.items():
        args += ['-p', f'{k}:={v}']
    t0 = time.monotonic()
    assert subprocess.run([sys.executable, '-c', code, '--ros-args', *args], env=env, timeout=30).returncode == 0
    assert time.monotonic() - t0 < 20.0
