"""로봇·그리퍼 상태 감시."""
import numpy as np
import pytest

from robot_control.doosan_status import DoosanStatusMonitor
from robot_control.dsr_register_io import DsrError


class Robot:
    def __init__(self):
        self.state, self.mode, self.fail = 1, 1, False

    def robot_state(self):
        if self.fail:
            raise DsrError('SERVICE_TIMEOUT')
        return self.state

    def robot_mode(self):
        return self.mode

    def current_posx(self):
        return [500.0, 0.0, 300.0, 0.0, 180.0, 0.0]


class Loop:
    counter, error = 0, 0

    def read_loop_counter(self):
        return self.counter

    def read_register(self, address, count=1):
        return self.error


@pytest.fixture
def rig():
    now = [100.0]
    robot, loop = Robot(), Loop()
    return DoosanStatusMonitor(robot, loop, clock=lambda: now[0]), robot, loop, now


def test_reports_pose_and_readiness(rig):
    m, robot, loop, _ = rig
    assert not m.latest().connected                          # 아직 읽지 못했다
    m.poll()
    s = m.latest()
    assert s.connected and s.ready and s.gripper_alive and not s.protective_stop
    np.testing.assert_allclose(s.position_m, [0.5, 0.0, 0.3])
    robot.mode = 0
    m.poll()
    assert not m.latest().ready                              # 수동 모드


@pytest.mark.parametrize('state, protective', [(1, False), (2, False), (3, True), (5, True), (6, True),
                                               (9, True), (10, True)])
def test_protective_states(rig, state, protective):
    m, robot, _, _ = rig
    robot.state = state
    m.poll()
    assert m.latest().protective_stop is protective and m.latest().ready is not protective


def test_lost_driver_is_disconnected_after_the_limit(rig):
    m, robot, _, now = rig
    m.poll()
    robot.fail = True
    now[0] += 0.5
    m.poll()
    assert m.latest().connected
    now[0] += 0.6
    assert not m.latest().connected and not m.latest().ready


def test_stalled_gripper_loop_is_dead(rig):
    m, _, loop, now = rig
    m.poll()
    now[0] += 3.0
    m.poll()
    assert m.latest().gripper_alive                          # 지령을 실행하는 동안은 카운터가 멈춘다
    now[0] += 1.5
    m.poll()
    assert not m.latest().gripper_alive
    loop.counter += 1
    m.poll()
    assert m.latest().gripper_alive
