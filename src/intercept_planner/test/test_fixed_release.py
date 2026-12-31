"""고정 해제점 계획(MODE_INTERCEPT)."""
import numpy as np
import pytest

from intercept_planner.fixed_release import FixedReleaseParams, FixedReleasePlanner, FixedReleaseSession
from intercept_planner.intercept import Mode, PlanRequest, Result, Status
from intercept_planner.prediction import TrackState

T = np.eye(4)
T[:3, 3] = [0.0, 0.09, 0.061]
QUAT = (0.0, 1.0, 0.0, 0.0)
V, HZ = 0.05, 30.0


def feed(planner, t0, x0, x1, v=V, y=0.09):
    """t0에 x0를 지나 x1까지 가는 뚜껑 한 번의 검출. 마지막 검출 시각을 돌려준다."""
    for k in range(int((x1 - x0) / v * HZ) + 1):
        planner.observe(t0 + k / HZ, [(x0 + v * k / HZ, y, 0.083)])
    return t0 + int((x1 - x0) / v * HZ) / HZ


def track(t, x, v=V, track_id=7, epoch=0):
    return TrackState(track_id, epoch, TrackState.OBSERVED, t, np.array([x, 0.0]), np.array([v, 0.0]), np.eye(4) * 1e-8,
                      t + 1.0, t, 0.022)


def request(track_id=7, epoch=0):
    return PlanRequest(track_id, epoch, Mode.INTERCEPT, float('inf'))


@pytest.fixture
def seen():
    """지난 통과를 한 번 본 planner와, 새 통과가 x 0.56까지 온 시각."""
    p = FixedReleasePlanner()
    feed(p, 100.0, 0.50, 0.80)
    now = feed(p, 112.0, 0.49, 0.56)
    return p, now


def test_release_time_is_the_arrival_at_the_aim_point(seen):
    p, now = seen
    out = p.plan(track(now, 0.56), now, request(), 0, T, QUAT)
    assert out.result is Result.OK
    # 아직 롤러 끝(0.56 m)이라 마지막 몇 mm는 30 mm/s로 센다
    assert out.plan.release_time == pytest.approx(now + (0.67 - 0.56) / V, abs=0.05)
    np.testing.assert_allclose(out.plan.target_tcp_pose.position, [0.675, 0.09, 0.083 + 0.1806], atol=1e-6)
    assert out.plan.time_margin == pytest.approx(out.plan.release_time - now - p.params.lead_s)


def test_refuses_without_a_previous_pass():
    p = FixedReleasePlanner()
    now = feed(p, 10.0, 0.49, 0.56)
    out = p.plan(track(now, 0.56), now, request(), 0, T, QUAT)
    assert (out.result, out.reason_code) == (Result.FAILED, 'NO_PASS_SEEN')


def test_too_late_is_refused_only_for_a_new_plan(seen):
    p, _ = seen
    now = feed(p, 113.5, 0.565, 0.60)                    # 도착까지 1.4 s < lead 1.9 s
    trk = track(now, 0.60)
    out = p.plan(trk, now, request(), 0, T, QUAT)
    assert (out.reason_code, out.plan.status) == ('TOO_LATE', Status.TIME_INSUFFICIENT)
    assert p.plan(trk, now, request(), 0, T, QUAT, revising=True).result is Result.OK


def test_another_cap_does_not_move_the_arrival(seen):
    p, now = seen
    alone = p.plan(track(now, 0.56), now, request(), 0, T, QUAT).plan.release_time
    p2 = FixedReleasePlanner()
    feed(p2, 100.0, 0.50, 0.80)
    for k in range(42):                                  # 100 mm 뒤에 다른 뚜껑이 따라온다
        x = 0.49 + V * k / HZ
        p2.observe(112.0 + k / HZ, [(x - 0.10, 0.09, 0.083), (x, 0.09, 0.083)])
    now2 = 112.0 + 41 / HZ
    both = p2.plan(track(now2, 0.49 + V * 41 / HZ), now2, request(), 0, T, QUAT)
    assert both.plan.release_time == pytest.approx(alone, abs=0.03)


@pytest.mark.parametrize('trk, req, reason', [
    (None, request(), 'TRACK_NOT_FOUND'), (track(0, 0.5, track_id=8), request(), 'TRACK_NOT_FOUND'),
    (track(0, 0.5), request(epoch=1), 'EPOCH_MISMATCH'), (track(0, 0.5, epoch=1), request(), 'EPOCH_MISMATCH')])
def test_wrong_target_is_refused(seen, trk, req, reason):
    assert seen[0].plan(trk, 113.0, req, 0, T, QUAT).reason_code == reason


def test_session_revises_the_time_but_not_the_place(seen):
    p, now = seen
    s = FixedReleaseSession(p)
    first = s.compute(5, track(now, 0.56), now, request(), 0, T, QUAT).plan
    later = feed(p, now + 1 / HZ, 0.56 + 0.03 / HZ, 0.59, v=0.030)      # 벨트가 느려졌다
    second = s.update(track(later, 0.59, v=0.030), later, 0, T, QUAT).plan
    assert (second.plan_id, second.revision) == (5, 2)
    assert second.release_time > first.release_time + 0.3
    np.testing.assert_array_equal(second.target_tcp_pose.position, first.target_tcp_pose.position)


def test_session_keeps_the_plan_while_the_cap_is_hidden_and_expires_it(seen):
    p, now = seen
    s = FixedReleaseSession(p)
    plan = s.compute(5, track(now, 0.56), now, request(), 0, T, QUAT).plan
    assert s.update(None, now + 1.0, 0, T, QUAT) is None and s.active is not None      # 가림: 마지막 예상 유지
    out = s.update(None, plan.valid_until + 0.01, 0, T, QUAT)
    assert (out.plan.status, out.reason_code) == (Status.EXPIRED, 'PLAN_EXPIRED') and s.active is None


def test_late_frames_and_old_history_are_dropped():
    p = FixedReleasePlanner(FixedReleaseParams(history_s=5.0))
    p.observe(10.0, [(0.5, 0.09, 0.08)])
    p.observe(9.0, [(0.6, 0.09, 0.08)])
    p.observe(20.0, [(0.7, 0.09, 0.08)])
    assert [c[0] for c in p._caps] == [20.0]


@pytest.mark.parametrize('bad', [{'aim_x_m': 0.69}, {'lead_s': 0.0}, {'pass_x_min_m': 0.8}, {'aim_x_m': float('nan')}])
def test_invalid_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        FixedReleaseParams(**bad)
