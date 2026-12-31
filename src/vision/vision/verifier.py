"""투입 자동 확인.

- `verify`: track으로 이어진 뚜껑에서 stone_inside가 유지되는지 본다. SUCCESS 또는 UNKNOWN만 낸다.
- `judge_passage`: 해제 뒤 그리퍼 아래를 벗어난 뚜껑의 표시를 센다(현장 30/30을 판정한 기준). vision_node의
  VerifyDrop과 tools/robot/moving_drop.py가 같이 쓴다.

ROS와 무관한 순수 모듈. 입력은 후퇴 완료 뒤 프레임별 병뚜껑 관측(track id로 연결된 검출)이고,
선택한 뚜껑에서 `stone_inside`가 `hold_time_s` 동안 끊기지 않으면 SUCCESS다. 실패 원인(튕겨 나감,
그리퍼에 붙음, 이동 중 떨어뜨림)은 관찰자가 판정한다. 시각은 영상 노출 시각 [s], 길이는 robot_base [m]이다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

SUCCESS, FAILURE, UNKNOWN = 0, 1, 2      # VerifyDrop.Response 상수와 같은 값
PASSAGE_VERDICTS = {'SUCCESS': SUCCESS, 'MISS': FAILURE, 'UNKNOWN': UNKNOWN}


@dataclass(frozen=True)
class CapObs:
    """한 프레임의 병뚜껑 하나. `stone_inside_valid=False`는 가림 등으로 판정 불가."""
    track_id: int
    stone_inside_valid: bool
    stone_inside: bool = False                              # 4.3절: 공깃돌 중심이 뚜껑 안쪽 원 안
    stone_offset_xy_m: tuple[float, float] | None = None    # 뚜껑 중심 → 안에 든 공깃돌 중심 XY


@dataclass(frozen=True)
class FrameObs:
    stamp_s: float
    caps: tuple[CapObs, ...] = ()


@dataclass(frozen=True)
class VerifyParams:
    hold_time_s: float = 1.0       # 유지 확인 시간(VerifyDrop.hold_time)
    max_gap_s: float = 0.2         # 판정 가능한 관측 사이 최대 간격. 넘으면 연속 유지가 아니다(제안값)


@dataclass(frozen=True)
class Verdict:
    verdict: int                   # SUCCESS / UNKNOWN
    reason: str                    # SUCCESS면 "", 아니면 NOT_OBSERVED / NOT_INSIDE / HOLD_SHORT
    stone_inside: bool             # 선택한 뚜껑의 마지막 판정 가능 관측
    stone_offset_m: float          # SUCCESS 구간 평균 오프셋의 크기(안착 오프셋, 기록용)
    stone_offset_valid: bool
    hold_s: float                  # 가장 긴 연속 유지 구간 [s]


def verify(frames: Sequence[FrameObs], cap_track_id: int, p: VerifyParams) -> Verdict:
    if not (math.isfinite(p.hold_time_s) and p.hold_time_s > 0 and math.isfinite(p.max_gap_s) and p.max_gap_s > 0):
        raise ValueError('hold_time_s and max_gap_s must be positive')
    obs = []                                  # (시각, 뚜껑 관측) — 선택한 뚜껑을 판정할 수 있는 프레임만
    for f in sorted(frames, key=lambda f: f.stamp_s):
        cap = next((c for c in f.caps if c.track_id == cap_track_id), None)
        if cap is not None and cap.stone_inside_valid and (not obs or f.stamp_s > obs[-1][0]):
            obs.append((f.stamp_s, cap))
    if not obs:
        return Verdict(UNKNOWN, 'NOT_OBSERVED', False, 0.0, False, 0.0)
    best, run = [], []
    for t, cap in obs:
        if not cap.stone_inside or (run and t - run[-1][0] > p.max_gap_s):
            run = []
        if cap.stone_inside:
            run.append((t, cap))
            if run[-1][0] - run[0][0] > (best[-1][0] - best[0][0] if best else -1.0):
                best = list(run)
    last_inside = obs[-1][1].stone_inside
    if not best:
        return Verdict(UNKNOWN, 'NOT_INSIDE', last_inside, 0.0, False, 0.0)
    hold = best[-1][0] - best[0][0]
    if hold < p.hold_time_s - 1e-9:
        return Verdict(UNKNOWN, 'HOLD_SHORT', last_inside, 0.0, False, hold)
    offsets = [c.stone_offset_xy_m for _, c in best if c.stone_offset_xy_m is not None]
    if offsets:
        mx = sum(o[0] for o in offsets) / len(offsets)
        my = sum(o[1] for o in offsets) / len(offsets)
        return Verdict(SUCCESS, '', last_inside, math.hypot(mx, my), True, hold)
    return Verdict(SUCCESS, '', last_inside, 0.0, False, hold)


def judge_passage(flags, t_fire: float, x_min: float, min_frames: int = 5, window_s: float = 6.0) -> dict:
    """트리거 뒤 뚜껑이 그리퍼 아래를 벗어난 구간(x > x_min)의 stone_inside 표시로 판정한다.

    flags: (stamp, x, stone_inside, stone_inside_valid). drop_analyze.py와 같은 기준:
    SUCCESS = 참 5개 이상이고 판정 가능한 프레임의 60% 이상, MISS = 거짓 5개 이상이고 참 2개 미만, 그 밖 UNKNOWN.
    트리거 뒤 window_s까지만 센다: 다음 바퀴에는 같은 뚜껑이 빈 채로 다시 지나간다(한 바퀴는 11 s 이상).
    """
    seen = [(si, sv) for t, x, si, sv in flags if t_fire < t <= t_fire + window_s and x > x_min]
    si_true = sum(1 for si, sv in seen if sv and si)
    si_false = sum(1 for si, sv in seen if sv and not si)
    if si_true >= min_frames and si_true >= 0.6 * (si_true + si_false):
        result = 'SUCCESS'
    elif si_false >= min_frames and si_true < 2:
        result = 'MISS'
    else:
        result = 'UNKNOWN'
    return {'result': result, 'si_true': si_true, 'si_false': si_false}
