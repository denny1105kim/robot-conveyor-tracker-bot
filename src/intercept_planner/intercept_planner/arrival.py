"""뚜껑이 고정 해제점에 도착하는 시각 예측. ROS와 무관한 순수 모듈.

입력은 뚜껑 검출 (stamp, x, y[, z]) 열이다(robot_base [m], 벨트 진행 방향 = +x). planner 노드(MODE_INTERCEPT)와
tools/robot/moving_drop.py가 같은 함수를 쓴다. 수치는 2026-11-14 현장 녹화로 정했다.
"""
from __future__ import annotations

import numpy as np


def crossing(samples, x_line: float):
    """(t, x, y) 표본에서 x가 x_line을 처음 넘는 시각과 그때 y를 선형 보간한다. 넘지 않으면 None."""
    s = sorted(samples)
    for (t0, x0, y0), (t1, x1, y1) in zip(s, s[1:]):
        if (x0 - x_line) * (x1 - x_line) <= 0 and x0 != x1:
            a = (x_line - x0) / (x1 - x0)
            return t0 + a * (t1 - t0), y0 + a * (y1 - y0)
    return None


ROLLER_END_X_M = 0.56     # 이보다 상류에서는 뚜껑이 롤러를 돌아 올라오는 중이라 x 속도가 약 30 mm/s로 보인다
ROLLER_V_MPS = 0.030      # (2026-11-14 통과 9회: 0.545~0.56 구간 24~32 mm/s, 그 뒤 50 mm/s)


def arrival_estimate(points, rel_x: float, rel_y: float, now: float, window_s: float = 1.0, min_points: int = 8,
                     max_age_s: float = 0.35, t_stop: float | None = None, min_span_s: float = 0.3,
                     v_prior: float | None = None,
                     roller_end_x: float = ROLLER_END_X_M):
    """뚜껑 검출 (stamp, x, y, ...)로 x = rel_x 도착 시각을 낸다.

    해제 지점 상류(x < rel_x − 3 mm)이고 벨트 선(|y − rel_y| < 20 mm)에 있는 최근 window_s의 검출만 쓴다. t_stop이
    있으면 그보다 이른 검출만 쓴다(팔이 벨트를 가리기 시작한 뒤의 검출은 중심이 밀린다). 낡았으면(max_age_s) None.

    v_prior(지난 통과 전체의 평균 속도)가 있으면 지금 위치(마지막 다섯 검출의 중앙값)에서 그 속도로 계산한다.
    통과 9회, 도착 1.15 s 전 기준: 이 방법 오차 최대 0.045 s, 최근 1 s 직선 맞춤은 최대 0.092 s였다
    (벨트 속도가 40 mm 구간마다 ±4 mm/s 맥동해서 짧은 구간의 기울기가 흔들린다). 다만 최근 검출의 기울기가
    v_prior와 12 mm/s 넘게 다르면 벨트 속도가 바뀐 것으로 보고 직선 맞춤을 쓴다. v_prior가 없으면 직선 맞춤만 쓴다
    (검출 min_points개·min_span_s 이상, 잔차 3 mm 이하, 속도 8~150 mm/s).
    """
    end = now if t_stop is None else min(now, t_stop)
    pts = [(q[0], q[1]) for q in points
           if end - window_s <= q[0] <= end and q[1] < rel_x - 0.003 and abs(q[2] - rel_y) < 0.02]
    if not pts or end - pts[-1][0] > max_age_s:
        return None
    t = np.array([q[0] for q in pts])
    x = np.array([q[1] for q in pts])
    fit = None
    past = x >= roller_end_x + 0.005
    if int(past.sum()) >= min_points and t[past][-1] - t[past][0] >= min_span_s:
        tp, xp = t[past], x[past]
        a, b = np.polyfit(tp - tp[-1], xp, 1)
        if 0.008 <= a <= 0.15 and float(np.sqrt(np.mean((xp - (a * (tp - tp[-1]) + b)) ** 2))) <= 0.003:
            fit = {'t_arrive': float(tp[-1] + (rel_x - b) / a), 'v': float(a), 'n': int(past.sum()),
                   't_last': float(t[-1]), 'x_last': float(b), 'prior': False}
    if v_prior is None:
        return fit
    if fit is not None and abs(fit['v'] - v_prior) > 0.012:
        return fit
    if len(pts) < 3:
        return None
    k = min(5, len(pts))
    t_ref, x_ref = float(np.median(t[-k:])), float(np.median(x[-k:]))
    roller = max(0.0, roller_end_x - x_ref)
    t_arrive = t_ref + roller / ROLLER_V_MPS + (rel_x - x_ref - roller) / v_prior
    return {'t_arrive': t_arrive, 'v': float(v_prior), 'n': len(pts), 't_last': float(t[-1]), 'x_last': x_ref,
            'prior': True}


def last_pass_model(points, x_lo: float = 0.56, x_hi: float = 0.76, min_points: int = 20, min_span_m: float = 0.06):
    """가장 최근에 x_lo~x_hi를 지나간 통과의 속도 v, 벨트 선 y, 테두리 높이 z. points: (stamp, x, y, z). 없으면 None."""
    pts = [q for q in points if x_lo <= q[1] <= x_hi]
    if not pts:
        return None
    clusters, cur = [], [pts[-1]]
    for q in reversed(pts[:-1]):
        if cur[-1][0] - q[0] > 1.0:
            clusters.append(cur)
            cur = [q]
        else:
            cur.append(q)
    clusters.append(cur)
    for c in clusters:                               # 최근 통과부터
        c = c[::-1]
        if len(c) < min_points or c[-1][1] - c[0][1] < min_span_m:
            continue
        t = np.array([q[0] for q in c])
        v = float(np.polyfit(t - t[0], np.array([q[1] for q in c]), 1)[0])
        if 0.008 <= v <= 0.15:
            return {'v': v, 'y': float(np.median([q[2] for q in c])), 'z': float(np.median([q[3] for q in c])),
                    'n': len(c), 't': float(c[-1][0])}
    return None
