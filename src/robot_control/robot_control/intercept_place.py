"""고정 해제점 투입(MODE_INTERCEPT)의 순서와 시각. ROS와 무관한 순수 모듈.

벨트 옆에서 기다리다가 뚜껑 도착에 맞춰 해제점으로 들어가고, 돌이 떨어지는 시간(`drop_delay_s`)만큼 먼저 연다.
팔은 벨트를 따라가지 않는다. 2026-11-14 현장에서 30개를 연속으로 넣은 tools/robot/moving_drop.py의 순서와 같다.

  개방 예약 → (도착 − drop_delay − arrive_before − 이동 시간)에 출발 → (도착 − drop_delay)에 트리거
  → 손가락이 열릴 때까지 높이 유지 → 들어 올림 → 벨트 옆으로 뺌

도착 예상은 계획(`InterceptPlan.release_time`)의 새 개정으로 계속 고치고, 팔이 해제점 `block_dist_m` 안으로
들어온 뒤에는 고치지 않는다(그리퍼가 뚜껑을 가려 검출 중심이 밀린다).
트리거 전의 모든 실패는 돌을 쥔 채(`released=False`) 끝난다. 출발 전 실패(`SKIP_REASONS`)는 팔이 움직이지 않았으므로
orchestrator가 이번 통과만 보내고 다음 뚜껑을 기다린다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .skill_logic import Result, SkillResult

SKIP_REASONS = frozenset({'TOO_LATE', 'PLAN_STALE'})     # 출발 전에 이번 통과를 포기한 이유
OPENING, OPENED, OPEN_FAILED = 'OPENING', 'OPENED', 'FAILED'


def move_time_s(dist_m: float, v_mps: float, a_mps2: float) -> float:
    """사다리꼴 속도 직선 이동 시간(가감속 포함)."""
    if dist_m <= v_mps * v_mps / a_mps2:
        return 2.0 * math.sqrt(dist_m / a_mps2)
    return dist_m / v_mps + v_mps / a_mps2


@dataclass(frozen=True)
class InterceptCfg:
    drop_delay_s: float = 0.6          # 트리거 → 돌이 뚜껑 높이에 닿기까지(실측)
    arrive_before_s: float = 0.2       # 트리거보다 이만큼 먼저 해제점에 도착한다
    v_mps: float = 0.1                 # 해제점으로 들어가는 이동
    a_mps2: float = 0.3
    block_dist_m: float = 0.05         # 이 안에서는 도착 예상을 고치지 않는다
    arrive_tol_m: float = 0.0015
    fire_gate_m: float = 0.005         # 트리거 때 TCP가 해제점에서 이보다 멀면 열지 않는다
    late_tol_s: float = 0.15           # 출발이 이보다 늦으면 이번 통과를 보낸다
    source_age_max_s: float = 1.0      # 출발할 때 도착 예상의 근거 영상이 이보다 오래되면 보낸다
    hold_after_s: float = 0.6          # 돌이 떨어진 뒤 높이를 유지하는 시간
    open_timeout_s: float = 4.0        # 트리거 뒤 개방 확인 제한시간(상태 표본이 약 0.6 s마다 올라온다)
    quiet_s: float = 0.05              # 트리거 직전 이 시간 동안 다른 서비스를 부르지 않는다
    poll_s: float = 0.01
    spin_s: float = 0.002

    def __post_init__(self):
        if any(not math.isfinite(float(v)) or float(v) < 0.0 for v in self.__dict__.values()):
            raise ValueError('intercept: 유한한 0 이상의 값 필요')
        if min(self.v_mps, self.a_mps2, self.arrive_tol_m, self.poll_s, self.spin_s) <= 0.0:
            raise ValueError('intercept: 속도·가속도·허용오차·주기는 양수')
        if self.arrive_tol_m > self.fire_gate_m:
            raise ValueError('intercept: arrive_tol_m은 fire_gate_m 이하')


class InterceptTransport(Protocol):
    def tcp_position(self) -> np.ndarray: ...
    def check_target(self, pos_m) -> str: ...                 # 도달할 수 없으면 이유, 있으면 ''
    def arm_open(self, width_m: float) -> None: ...
    def start_move(self, pos_m, v_mps: float, a_mps2: float) -> str: ...      # 비동기. 거절 이유 또는 ''
    def trigger_open(self) -> bool: ...
    def open_progress(self) -> tuple[str, float]: ...         # (OPENING|OPENED|FAILED, 폭 [m])
    def halt(self) -> bool: ...                               # 멈추고 정지를 확인했으면 True
    def retreat(self) -> tuple[str, np.ndarray]: ...          # 들어 올린 뒤 벨트 옆으로. (실패 이유 또는 '', TCP)


@dataclass
class _Run:
    target: np.ndarray
    t_move: float
    t_arrive: float
    source: float
    revision: int
    t_start: float | None = None       # 출발(steady)
    arrived: bool = False
    dist: float = math.inf
    blocked: bool = False
    metrics: dict = field(default_factory=dict)


class InterceptPlacer:
    """한 번의 투입. `run()`은 끝날 때까지 돌아오지 않는다(action 콜백 스레드에서 부른다)."""

    def __init__(self, transport: InterceptTransport, cfg: InterceptCfg, clock, sleep: Callable[[float], None],
                 plan: Callable[[], object | None], safe_z_m: float,
                 cancel: Callable[[], bool] = lambda: False, stop: Callable[[], bool] = lambda: False,
                 feedback: Callable[[str, dict, bool, int], None] = lambda *_: None,
                 quiet: Callable[[bool], None] = lambda _on: None):
        self.t, self.cfg, self.clock, self._sleep = transport, cfg, clock, sleep
        self._plan, self._cancel, self._stop = plan, cancel, stop
        self._feedback, self._quiet = feedback, quiet
        self.safe_z_m = float(safe_z_m)
        self.fired_ros: float | None = None
        self.log: dict = {}

    # ------------------------------------------------------------ 진행
    def run(self, open_width_m: float, open_min_width_m: float, deadline_ros: float = 0.0) -> SkillResult:
        c = self.cfg
        sample = self._plan()
        if sample is None:
            return SkillResult(Result.PRECONDITION, 'PLAN_NOT_FOUND', released=False)
        if sample.status != 0:
            return SkillResult(Result.PRECONDITION, 'PLAN_INVALID', released=False)
        self._feedback('APPROACH', {}, False, sample.revision)
        target = np.array([*sample.release_xy_m, sample.release_z_m], dtype=float)
        reason = self.t.check_target(target)
        if reason:
            return SkillResult(Result.PRECONDITION, reason, released=False)
        start = self.t.tcp_position()
        if not np.all(np.isfinite(start)):
            return SkillResult(Result.FAULT, 'TCP_READ_FAILED', released=False)
        r = _Run(target, move_time_s(float(np.linalg.norm(target - start)), c.v_mps, c.a_mps2),
                 sample.release_s, sample.source_stamp_s, sample.revision)
        self.t.arm_open(open_width_m)
        try:
            early = self._approach(r, deadline_ros)
        finally:
            self._quiet(False)
        if early is not None:
            return early
        return self._after_trigger(r, open_min_width_m)

    def _approach(self, r: _Run, deadline_ros: float) -> SkillResult | None:
        """출발 → 도착 → 트리거. 트리거했으면 None."""
        c = self.cfg
        lead = c.drop_delay_s + c.arrive_before_s + r.t_move
        while True:
            if self._stop() or self._cancel():
                return self._leave(r, Result.CANCELED, 'STOPPED' if self._stop() else 'CANCELED')
            now = self.clock.ros_now()
            if deadline_ros > 0.0 and now >= deadline_ros:
                return self._leave(r, Result.TIMEOUT, 'DEADLINE')
            expired = self._refresh(r)
            t_fire = r.t_arrive - c.drop_delay_s
            if r.t_start is None:
                if expired:
                    return SkillResult(Result.FAILED, 'PLAN_STALE', released=False)
                if now >= r.t_arrive - lead - c.spin_s:
                    if r.t_arrive - now < lead - c.late_tol_s:
                        return SkillResult(Result.FAILED, 'TOO_LATE', {'arrive_in_s': r.t_arrive - now}, released=False)
                    if now - r.source > c.source_age_max_s:
                        return SkillResult(Result.FAILED, 'PLAN_STALE', {'source_age_s': now - r.source},
                                           released=False)
                    reason = self.t.start_move(r.target, c.v_mps, c.a_mps2)
                    if reason:
                        return self._leave(r, Result.FAILED, reason)
                    r.t_start = self.clock.steady_now()
                    self.log['arrive_in_s'] = round(r.t_arrive - now, 3)
                    continue
                self._sleep(min(c.poll_s, max(c.spin_s, r.t_arrive - lead - now)))
                continue
            remaining = t_fire - now
            if remaining <= c.spin_s:
                if r.dist > c.fire_gate_m:             # 해제점에 없다: 쥔 채로 끝낸다
                    return self._leave(r, Result.FAILED, 'NOT_AT_RELEASE')
                if not self.t.trigger_open():
                    return self._leave(r, Result.FAULT, 'TRIGGER_FAILED')
                self.fired_ros = self.clock.ros_now()
                self.log.update(fire_late_s=round(self.fired_ros - t_fire, 3), t_arrive=round(r.t_arrive, 3),
                                source_age_s=round(self.fired_ros - r.source, 3), revision=r.revision,
                                dist_at_fire_m=round(r.dist, 4))
                return None
            if remaining < c.quiet_s:
                self._quiet(True)
                self._sleep(c.spin_s)
                continue
            if not r.arrived:
                self._track_arm(r)
            self._sleep(c.poll_s)

    def _after_trigger(self, r: _Run, open_min_width_m: float) -> SkillResult:
        """높이를 유지한 채 개방을 확인하고 후퇴한다. 여기서는 cancel로 끊지 않는다(정지는 transport가 거부한다)."""
        c = self.cfg
        gate = {'gate_e_xy_m': r.dist, 'gate_t_since_obs_s': self.fired_ros - r.source}
        if not r.arrived:                              # 게이트 안이지만 도착 확인 전에 열었다
            self._feedback('APPROACH', {'plan_valid': 1.0, 'pose_error_m': r.dist}, True, r.revision)
        t0 = self.clock.steady_now()
        state, width, held = OPENING, math.nan, True
        while self.clock.steady_now() - t0 < c.open_timeout_s:
            if self._stop():
                return SkillResult(Result.CANCELED, 'STOPPED', gate, released=True)
            state, width = self.t.open_progress()
            if state == OPENED and width < open_min_width_m:
                state = OPENING
            waited = self.clock.steady_now() - t0
            if state == OPEN_FAILED:                   # 지령이 그리퍼에 닿지 않았다: 돌은 그대로 쥐고 있다
                return SkillResult(Result.FAILED, 'OPEN_FAILED', gate, released=False)
            if waited <= c.drop_delay_s + c.hold_after_s:
                pos = self.t.tcp_position()
                held = held and bool(np.linalg.norm(pos - r.target) <= c.fire_gate_m)
            elif state == OPENED:
                break
            self._sleep(c.poll_s * 5.0)
        if state != OPENED:
            return SkillResult(Result.FAILED, 'OPEN_NOT_CONFIRMED', gate, released=True)
        opened = {'open_width_m': width, 'sync_held': 1.0 if held else 0.0}
        self._feedback('RELEASE', opened, True, r.revision)
        self._feedback('RETREAT', {}, False, r.revision)
        reason, pos = self.t.retreat()
        z = float(pos[2])
        up = math.isfinite(z) and z >= self.safe_z_m - 1e-9
        metrics = {**gate, **opened, 'tcp_z_m': z, 'outside_workspace': 1.0 if up else 0.0, 'stone_in_gripper': 0.0}
        if reason or not up:
            return SkillResult(Result.FAILED, reason or 'RETREAT_FAILED', metrics, released=True)
        self._feedback('RETREAT', {k: metrics[k] for k in ('tcp_z_m', 'outside_workspace', 'stone_in_gripper')},
                       True, r.revision)
        return SkillResult(Result.OK, '', metrics, released=True)

    # ------------------------------------------------------------ 내부
    def _refresh(self, r: _Run) -> bool:
        """새 개정의 도착 예상을 쓴다. 반환 = 계획이 만료·무효가 되었는가(마지막 예상은 그대로 둔다)."""
        if r.blocked:
            return False
        sample = self._plan()
        if sample is None or sample.revision <= r.revision:
            return False
        if sample.status != 0:
            return True
        r.t_arrive, r.source, r.revision = sample.release_s, sample.source_stamp_s, sample.revision
        return False

    def _track_arm(self, r: _Run) -> None:
        r.dist = float(np.linalg.norm(self.t.tcp_position() - r.target))
        if not math.isfinite(r.dist):
            r.dist = math.inf
        r.blocked = r.blocked or r.dist <= self.cfg.block_dist_m
        if r.dist <= self.cfg.arrive_tol_m:
            r.arrived = True
            self.log['move_s'] = round(self.clock.steady_now() - r.t_start, 2)
            self._feedback('APPROACH', {'plan_valid': 1.0, 'pose_error_m': r.dist}, True, r.revision)

    def _leave(self, r: _Run, result: Result, reason: str) -> SkillResult:
        """트리거 전에 끝낸다. 출발했으면 멈추고, 정지를 확인하지 못하면 FAULT다."""
        if r.t_start is not None and not self.t.halt():
            return SkillResult(Result.FAULT, 'STOP_NOT_CONFIRMED', released=False)
        return SkillResult(result, reason, released=False)


class SimulatedInterceptTransport:
    """`backend:=fake`용. `SimulatedBackend`의 TCP를 사다리꼴 이동 시간에 맞춰 옮기고 손가락은 일정 속도로 연다."""

    def __init__(self, clock, robot, side_pos_m, travel_z_m: float, grip_width_m: float = 0.0175,
                 open_speed_mps: float = 0.014):
        self.clock, self.robot = clock, robot
        self.side_pos_m, self.travel_z_m = side_pos_m, float(travel_z_m)
        self.grip_width_m, self.open_speed_mps = float(grip_width_m), float(open_speed_mps)
        self._seg = None
        self._open = None
        self._goal_width = math.nan

    def tcp_position(self):
        if self._seg is not None:
            t0, dur, p0, p1 = self._seg
            s = min(1.0, max(0.0, (self.clock.steady_now() - t0) / max(dur, 1e-9)))
            self.robot.tcp_pos = p0 + (p1 - p0) * s
            if s >= 1.0:
                self._seg = None
        return np.asarray(self.robot.tcp_pos, dtype=float).copy()

    def check_target(self, pos_m) -> str:
        return ''

    def arm_open(self, width_m: float) -> None:
        self._goal_width, self._open = float(width_m), None

    def start_move(self, pos_m, v_mps: float, a_mps2: float) -> str:
        p0, p1 = self.tcp_position(), np.asarray(pos_m, dtype=float)
        self._seg = (self.clock.steady_now(), move_time_s(float(np.linalg.norm(p1 - p0)), v_mps, a_mps2), p0, p1)
        return ''

    def trigger_open(self) -> bool:
        self._open = self.clock.steady_now()
        return True

    def open_progress(self):
        width = min(self._goal_width, self.grip_width_m + self.open_speed_mps * (self.clock.steady_now() - self._open))
        return (OPENED if width >= self._goal_width else OPENING), width

    def halt(self) -> bool:
        self.tcp_position()
        self._seg = None
        return True

    def retreat(self):
        quat = self.robot.tcp_quat
        pos = self.tcp_position()
        for goal in ([pos[0], pos[1], self.travel_z_m], self.side_pos_m):
            if goal is None:
                continue
            out = self.robot.move_line(np.asarray(goal, dtype=float), quat)
            if not out.completed:
                return out.reason_code or 'RETREAT_FAILED', self.tcp_position()
        return '', self.tcp_position()
