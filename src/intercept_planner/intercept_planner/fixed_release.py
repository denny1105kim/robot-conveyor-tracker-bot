"""고정 해제점 계획(MODE_INTERCEPT). ROS와 무관한 순수 모듈.

해제 x는 고정하고, 뚜껑이 그 x에 오는 시각만 검출로 계속 고쳐 잡는다. 벨트를 따라가지 않으므로 계획의
`release_time`은 **뚜껑 도착 예상 시각**이고, 얼마나 먼저 출발하고 열지는 robot_controller가 정한다.
벨트 선 y·테두리 높이·평균 속도는 지난 통과에서 얻는다(`arrival.last_pass_model`). 지난 통과를 본 적이 없으면
계획하지 않는다.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from .arrival import ROLLER_END_X_M, arrival_estimate, last_pass_model
from .intercept import InterceptPlan, Plan, PlanRequest, Pose, Result, Status
from .prediction import TrackState


@dataclass(frozen=True)
class FixedReleaseParams:
    aim_x_m: float = 0.67              # 뚜껑 중심이 이 x에 올 때 돌이 떨어지게 한다
    release_x_max_m: float = 0.685     # 이보다 멀면 제어기 특이점 처리로 팔이 목표에 닿지 않는다(2026-11-14)
    x_offset_m: float = 0.005          # 해제 TCP를 겨냥점보다 하류로 옮기는 양
    y_offset_m: float = 0.0
    release_above_rim_m: float = 0.1806    # 테두리 → 해제 TCP z(투입 높이 0.1656 + 손가락 여유 0.015)
    lead_s: float = 1.9                # 도착까지 이만큼은 남아야 한다(이동 약 1.0 + 먼저 도착 0.2 + 개방 0.6 + 여유 0.1)
    pass_x_min_m: float = 0.56         # 지난 통과의 속도·벨트 선을 재는 구간
    pass_x_max_m: float = 0.76
    roller_end_x_m: float = ROLLER_END_X_M
    history_s: float = 60.0
    hold_after_arrival_s: float = 5.0  # 도착 예상 뒤 계획을 유지하는 시간
    track_gate_m: float = 0.04         # 대상 track의 예측 위치에서 이보다 먼 검출은 다른 뚜껑으로 본다

    def __post_init__(self):
        if not all(math.isfinite(float(v)) for v in self.__dict__.values()):
            raise ValueError('intercept parameters must be finite')
        if self.aim_x_m + self.x_offset_m > self.release_x_max_m:
            raise ValueError('aim_x_m + x_offset_m exceeds release_x_max_m')
        if not self.pass_x_min_m < self.pass_x_max_m or min(self.lead_s, self.history_s, self.track_gate_m) <= 0:
            raise ValueError('invalid intercept interval or duration')


class FixedReleasePlanner:
    """검출을 모으고 track 하나의 도착 시각을 계획으로 낸다. planner 노드가 하나를 계속 쓴다."""

    def __init__(self, params: FixedReleaseParams | None = None):
        self.params = params or FixedReleaseParams()
        self._caps: deque = deque()          # (stamp, x, y, z) robot_base

    def observe(self, stamp: float, caps) -> None:
        """한 프레임의 벨트 위 뚜껑 위치 (x, y, z) 열."""
        if self._caps and stamp < self._caps[-1][0]:
            return                           # 늦게 온 프레임은 버린다
        self._caps.extend((float(stamp), *(float(v) for v in c)) for c in caps)
        while self._caps and self._caps[0][0] < stamp - self.params.history_s:
            self._caps.popleft()

    def clear(self) -> None:
        self._caps.clear()

    def _of_track(self, track: TrackState, x_base: float, v_base: float):
        gate = self.params.track_gate_m
        return [c for c in self._caps if abs(c[1] - (x_base + v_base * (c[0] - track.t_state))) <= gate]

    def plan(self, track: TrackState | None, now: float, req: PlanRequest, epoch: int,
             T_base_conveyor: np.ndarray, tool_quat_xyzw, *, revising: bool = False) -> Plan:
        """revising이면 이미 받아들인 계획의 갱신이다(남은 시간이 lead_s보다 짧아도 된다)."""
        p = self.params
        if req.target_epoch != epoch or (track is not None and track.epoch != epoch):
            return Plan(Result.FAILED, 'EPOCH_MISMATCH')
        if track is None or track.track_id != req.target_track_id:
            return Plan(Result.FAILED, 'TRACK_NOT_FOUND')
        model = last_pass_model(list(self._caps), p.pass_x_min_m, p.pass_x_max_m)
        if model is None:
            return Plan(Result.FAILED, 'NO_PASS_SEEN')
        T = np.asarray(T_base_conveyor, dtype=float)
        x_base = float((T @ [track.pos[0], track.pos[1], track.z, 1.0])[0])
        v_base = float((T[:3, :3] @ [track.vel[0], track.vel[1], 0.0])[0])
        est = arrival_estimate(self._of_track(track, x_base, v_base), p.aim_x_m, model['y'], now, v_prior=model['v'],
                               roller_end_x=p.roller_end_x_m)
        if est is None:
            return Plan(Result.FAILED, 'NO_CAP_UPSTREAM')
        arrive = est['t_arrive']
        margin = arrive - now - p.lead_s
        target = np.array([p.aim_x_m + p.x_offset_m, model['y'] + p.y_offset_m, model['z'] + p.release_above_rim_m])
        late = margin < 0.0 and not revising
        status, reason = (Status.TIME_INSUFFICIENT, 'TOO_LATE') if late else (Status.OK, '')
        payload = InterceptPlan(track.track_id, track.epoch, est['t_last'], arrive, arrive + p.hold_after_arrival_s,
                                Pose(target, np.asarray(tool_quat_xyzw, dtype=float)), np.array([est['v'], 0.0, 0.0]),
                                0.0, margin, status, reason)
        return Plan(Result.FAILED if late else Result.OK, reason, payload)


class FixedReleaseSession:
    """계획 번호와 개정. `release_time`은 개정마다 새 도착 예상으로 바뀐다. 해제 위치는 첫 계획의 값으로 고정한다."""

    def __init__(self, planner: FixedReleasePlanner):
        self.planner = planner
        self.active: InterceptPlan | None = None
        self._req: PlanRequest | None = None

    def compute(self, plan_id: int, track, now, req, epoch, T, quat) -> Plan:
        reply = self.planner.plan(track, now, req, epoch, T, quat)
        self.active = None
        if reply.plan is not None:
            reply = replace(reply, plan=replace(reply.plan, plan_id=plan_id, revision=1))
            if reply.result is Result.OK:
                self.active, self._req = reply.plan, req
        return reply

    def update(self, track, now, epoch, T, quat) -> Plan | None:
        """새 검출로 도착 시각을 고친다. 고칠 근거가 없으면 None(controller는 마지막 예상을 쓴다)."""
        prev = self.active
        if prev is None:
            return None
        if now > prev.valid_until or epoch != prev.target_epoch:
            return self.expire('PLAN_EXPIRED' if now > prev.valid_until else 'EPOCH_MISMATCH')
        reply = self.planner.plan(track, now, self._req, epoch, T, quat, revising=True)
        if reply.result is not Result.OK:
            return None
        self.active = replace(reply.plan, plan_id=prev.plan_id, revision=prev.revision + 1,
                              target_tcp_pose=prev.target_tcp_pose)
        return replace(reply, plan=self.active)

    def expire(self, reason: str) -> Plan | None:
        prev, self.active = self.active, None
        if prev is None:
            return None
        return Plan(Result.FAILED, reason, replace(prev, status=Status.EXPIRED, reason=reason,
                                                   revision=prev.revision + 1))
