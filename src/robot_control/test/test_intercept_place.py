"""고정 해제점 투입 순서기."""
from dataclasses import replace

import numpy as np
import pytest

from fakes.clock import FakeClock
from robot_control.belt_sync import PlanSample
from robot_control.intercept_place import OPEN_FAILED, OPENED, OPENING, InterceptCfg, InterceptPlacer, move_time_s
from robot_control.skill_logic import Result

TARGET = np.array([0.675, 0.09, 0.2636])
SIDE = np.array([0.67, 0.16, 0.2844])
CFG = InterceptCfg()


class Arm:
    """팔·그리퍼 대역. 손가락은 트리거 뒤 `open_s`에 다 열린다."""

    def __init__(self, clock, speed=1.0, open_s=1.5):
        self.clock, self.speed, self.open_s = clock, speed, open_s
        self.pos, self.seg = SIDE.copy(), None
        self.calls = []
        self.t_move = self.t_fire = self.armed = None
        self.reach_error, self.reject, self.open_fail = '', '', False
        self.halt_ok = True

    def tcp_position(self):
        self.calls.append(('tcp', self.clock.ros_now()))
        if self.seg:
            t0, dur, p0, p1 = self.seg
            s = min(1.0, (self.clock.steady_now() - t0) / dur)
            self.pos = p0 + (p1 - p0) * s
        return self.pos.copy()

    def check_target(self, pos):
        return self.reach_error

    def arm_open(self, width):
        self.armed = width

    def start_move(self, pos, v, a):
        if self.reject:
            return self.reject
        self.t_move = self.clock.ros_now()
        self.seg = (self.clock.steady_now(), move_time_s(float(np.linalg.norm(pos - self.pos)), v, a) / self.speed,
                    self.pos.copy(), np.asarray(pos))
        return ''

    def trigger_open(self):
        self.t_fire = self.clock.ros_now()
        return True

    def open_progress(self):
        if self.open_fail:
            return OPEN_FAILED, float('nan')
        done = self.clock.ros_now() - self.t_fire >= self.open_s
        return (OPENED, 0.037) if done else (OPENING, 0.018)

    def halt(self):
        self.calls.append(('halt', self.clock.ros_now()))
        self.seg = None
        return self.halt_ok

    def retreat(self):
        self.calls.append(('retreat', self.clock.ros_now()))
        self.pos, self.seg = SIDE.copy(), None
        return '', self.pos


def sample(arrive, revision=1, source=None, status=0):
    return PlanSample(3, 7, 0, revision, 0.0, arrive - 3.0 if source is None else source, arrive, arrive + 5.0,
                      (TARGET[0], TARGET[1]), (0.05, 0.0), status=status, release_z_m=TARGET[2])


class Rig:
    def __init__(self, plan, cfg=CFG, **arm):
        self.clock = FakeClock()
        self.arm = Arm(self.clock, **arm)
        self.fb, self.quiet = [], []
        self.cancel_at = self.stop_at = float('inf')
        self.plan = plan
        self.placer = InterceptPlacer(
            self.arm, cfg, self.clock, self.clock.advance, lambda: self.plan(self.clock.ros_now()), safe_z_m=0.27,
            cancel=lambda: self.clock.ros_now() >= self.cancel_at, stop=lambda: self.clock.ros_now() >= self.stop_at,
            feedback=lambda phase, m, done, rev: self.fb.append((phase, done, m, self.clock.ros_now())),
            quiet=self.quiet.append)

    def run(self):
        return self.placer.run(0.037, 0.022)

    def done(self):
        return [p for p, d, _, _ in self.fb if d]


def live(arrive, until=None):
    """검출이 계속 들어오는 계획: 개정마다 근거 영상이 새것이다."""
    def plan(now):
        return sample(arrive, revision=int(now * 30), source=min(now, until or now) - 0.05)
    return plan


def test_opens_one_drop_delay_before_the_cap_arrives():
    r = Rig(live(1004.0))
    res = r.run()
    assert (res.result, res.released) == (Result.OK, True)
    assert r.arm.t_fire == pytest.approx(1004.0 - CFG.drop_delay_s, abs=0.004)
    travel = move_time_s(float(np.linalg.norm(TARGET - SIDE)), CFG.v_mps, CFG.a_mps2)
    assert r.arm.t_move == pytest.approx(1004.0 - CFG.drop_delay_s - CFG.arrive_before_s - travel, abs=0.012)
    assert r.done() == ['APPROACH', 'RELEASE', 'RETREAT']
    assert r.arm.armed == 0.037


def test_follows_the_latest_arrival_estimate():
    def plan(now):
        return sample(1004.0 if now < 1001.0 else 1004.4, revision=int(now * 30), source=now - 0.05)
    r = Rig(plan)
    assert r.run().result is Result.OK
    assert r.arm.t_fire == pytest.approx(1004.4 - CFG.drop_delay_s, abs=0.004)


def test_ignores_estimates_once_the_gripper_is_over_the_cap():
    """해제점 가까이에서는 그리퍼가 뚜껑을 가린다. 그때 들어온 예상은 쓰지 않는다."""
    r = Rig(None)

    def plan(now):
        near = np.linalg.norm(r.arm.pos - TARGET) < CFG.block_dist_m - 0.01
        return sample(1009.0 if near else 1004.0, revision=int(now * 30), source=now - 0.05)
    r.plan = plan
    assert r.run().result is Result.OK
    assert r.arm.t_fire == pytest.approx(1004.0 - CFG.drop_delay_s, abs=0.004)


def test_no_service_call_right_before_the_trigger():
    r = Rig(live(1004.0))
    r.run()
    assert not [t for name, t in r.arm.calls if r.arm.t_fire - 0.04 < t < r.arm.t_fire]
    assert r.quiet[0] is True and r.quiet[-1] is False


@pytest.mark.parametrize('plan, reason', [
    (live(1001.0), 'TOO_LATE'),                                      # 출발할 시간이 이미 지났다
    (live(1006.0, until=1001.0), 'PLAN_STALE'),                      # 출발 전에 뚜껑이 사라졌다
    (lambda now: sample(1006.0, 1 if now < 1001 else 2, status=0 if now < 1001 else 4), 'PLAN_STALE')])
def test_misses_the_pass_without_moving(plan, reason):
    r = Rig(plan)
    res = r.run()
    assert (res.result, res.reason_code, res.released) == (Result.FAILED, reason, False)
    assert r.arm.t_move is None and r.arm.t_fire is None


@pytest.mark.parametrize('plan, reason', [(lambda now: None, 'PLAN_NOT_FOUND'),
                                          (lambda now: sample(1005.0, status=1), 'PLAN_INVALID')])
def test_refuses_without_a_usable_plan(plan, reason):
    res = Rig(plan).run()
    assert (res.result, res.reason_code) == (Result.PRECONDITION, reason)


def test_refuses_an_unreachable_target_before_arming():
    r = Rig(live(1004.0))
    r.arm.reach_error = 'UNREACHABLE'
    assert r.run().reason_code == 'UNREACHABLE' and r.arm.armed is None


def test_keeps_the_stone_when_the_arm_is_not_there():
    r = Rig(live(1004.0), speed=0.5)                                 # 팔이 절반 속도로 간다
    res = r.run()
    assert (res.reason_code, res.released) == ('NOT_AT_RELEASE', False)
    assert r.arm.t_fire is None and r.arm.calls[-1][0] == 'halt'


@pytest.mark.parametrize('attr, reason', [('cancel_at', 'CANCELED'), ('stop_at', 'STOPPED')])
def test_cancel_or_stop_while_moving_halts_with_the_stone(attr, reason):
    r = Rig(live(1004.0))
    setattr(r, attr, 1002.7)
    res = r.run()
    assert (res.result, res.reason_code, res.released) == (Result.CANCELED, reason, False)
    assert r.arm.calls[-1][0] == 'halt' and r.arm.t_fire is None


def test_unconfirmed_halt_is_a_fault():
    r = Rig(live(1004.0))
    r.cancel_at, r.arm.halt_ok = 1002.7, False
    res = r.run()
    assert (res.result, res.reason_code) == (Result.FAULT, 'STOP_NOT_CONFIRMED')


def test_cancel_after_the_trigger_still_finishes():
    r = Rig(live(1004.0))
    r.cancel_at = 1003.6
    assert r.run().result is Result.OK


def test_failed_open_reports_the_stone_as_held():
    r = Rig(live(1004.0))
    r.arm.open_fail = True
    res = r.run()
    assert (res.reason_code, res.released) == ('OPEN_FAILED', False)
    assert 'retreat' not in [c[0] for c in r.arm.calls]


def test_open_not_confirmed_is_not_success():
    r = Rig(live(1004.0), open_s=60.0)
    res = r.run()
    assert (res.result, res.reason_code, res.released) == (Result.FAILED, 'OPEN_NOT_CONFIRMED', True)


def test_holds_height_until_the_stone_has_fallen():
    r = Rig(live(1004.0), open_s=0.1)
    r.run()
    t_retreat = next(t for n, t in r.arm.calls if n == 'retreat')
    assert t_retreat - r.arm.t_fire >= CFG.drop_delay_s + CFG.hold_after_s - 1e-6


@pytest.mark.parametrize('bad', [{'v_mps': 0.0}, {'drop_delay_s': -0.1}, {'arrive_tol_m': 0.01},
                                 {'a_mps2': float('nan')}])
def test_invalid_config_is_rejected(bad):
    with pytest.raises(ValueError):
        replace(CFG, **bad)
