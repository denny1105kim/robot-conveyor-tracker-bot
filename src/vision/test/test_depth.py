"""depth.py 단위 시험(합성 depth). 현장 보정값(왜곡·기운 평면 포함)으로 높이 계산을 확인한다."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from synth_depth import DepthCanvas, raised
from vision.depth import (DEPTH_16U_UNIT_M, DepthBuffer, DepthParams, DepthProjector, cap_fill, decode_depth,
                          fit_plane, occluder_mask, plane_delta, stone_height)
from vision.geometry_files import load_geometry
from vision.localizer import HeightParams, Plane, pixel_to_plane

REPO = Path(__file__).resolve().parents[3]
SHAPE = (800, 1280)
RANGE = (0.25, 1.5)


@pytest.fixture(scope='module')
def site():
    p = yaml.safe_load((REPO / 'config' / 'vision_node.yaml').read_text())['vision_node']['ros__parameters']
    return load_geometry(p['calibration_file'], p['mat_plane_file'], p['belt_plane_file'],
                         HeightParams(p['h_stone_offset_m'], p['h_rim_m'], 0.0015))


@pytest.fixture(scope='module')
def projector(site):
    return DepthProjector(site.cam, site.T_base_cam, SHAPE)


# ---------------------------------------------------------------- decode_depth

def test_decode_16uc1_mm_with_row_padding_and_invalid_zero():
    raw = np.array([[0, 500, 1234], [65535, 1, 520]], np.uint16)
    padded = np.pad(raw.view(np.uint8).reshape(2, 6), ((0, 0), (0, 2)))        # step 8 > 3 * 2
    out = decode_depth(padded.tobytes(), 2, 3, 8, '16UC1')
    assert out.dtype == np.float32 and out.shape == (2, 3)
    assert np.isnan(out[0, 0])
    assert out[0, 1:] == pytest.approx([0.5, 1.234]) and out[1] == pytest.approx([65.535, 0.001, 0.52])
    assert DEPTH_16U_UNIT_M == 0.001


def test_decode_big_endian_and_32fc1():
    raw = np.array([[520, 0]], np.uint16)
    assert decode_depth(raw.astype('>u2').tobytes(), 1, 2, 4, '16UC1', True)[0, 0] == pytest.approx(0.52)
    f = np.array([[0.52, np.nan, 0.0, -1.0, np.inf]], np.float32)
    out = decode_depth(f.tobytes(), 1, 5, 20, '32FC1')
    assert out[0, 0] == pytest.approx(0.52) and np.isnan(out[0, 1:]).all()


@pytest.mark.parametrize('args, match', [
    ((b'\0' * 12, 2, 3, 6, 'bgr8'), 'encoding'),
    ((b'\0' * 12, 2, 3, 5, '16UC1'), 'stride'),
    ((b'\0' * 11, 2, 3, 6, '16UC1'), 'size'),
    ((b'', 0, 3, 6, '16UC1'), 'stride'),
])
def test_decode_rejects_bad_images(args, match):
    with pytest.raises(ValueError, match=match):
        decode_depth(*args)


# ---------------------------------------------------------------- DepthBuffer

def test_buffer_matches_nearest_within_tolerance():
    buf = DepthBuffer(tol_ns=20_000_000, capacity=3)
    assert buf.match(0) is None
    for k in range(5):                                    # 33 ms 간격, 마지막 3장만 남는다
        buf.push(k * 33_000_000, f'd{k}')
    assert len(buf) == 3
    assert buf.match(4 * 33_000_000) == 'd4'
    assert buf.match(3 * 33_000_000 + 15_000_000) == 'd3'      # 15 ms 차: 가장 가까운 것
    assert buf.match(3 * 33_000_000 + 17_000_000) == 'd4'      # 16 ms 차로 d4가 더 가깝다
    assert buf.match(33_000_000) is None                       # 버퍼에서 밀려났다
    assert buf.match(4 * 33_000_000 + 21_000_000) is None      # 허용 차 밖


def test_buffer_clears_on_stamp_backstep_and_validates():
    buf = DepthBuffer(tol_ns=0)
    buf.push(100, 'a')
    buf.push(200, 'b')
    buf.push(150, 'c')                                    # bag 되감기
    assert len(buf) == 1 and buf.match(150) == 'c' and buf.match(200) is None
    buf.clear()
    assert len(buf) == 0
    with pytest.raises(ValueError):
        DepthBuffer(-1)


# ---------------------------------------------------------------- DepthProjector

def test_height_matches_plane_intersection_with_site_calibration(site, projector):
    """pixel_to_plane(왜곡 보정 + 교차)으로 만든 점의 Z를 depth로 넣으면 그 평면 위 높이가 0이다."""
    R, o = site.T_base_cam[:3, :3], site.T_base_cam[:3, 3]
    depth = np.full(SHAPE, np.nan, np.float32)
    pixels = [(40, 30), (640, 400), (1239, 769), (200, 700), (1100, 90)]
    for u, v in pixels:
        point, _ = pixel_to_plane(u, v, site.cam, site.T_base_cam, site.belt)
        depth[v, u] = (R.T @ (point - o))[2]
    h_belt = projector.height(depth, site.belt)
    h_mat = projector.height(depth, site.mat)
    for u, v in pixels:
        assert h_belt[v, u] == pytest.approx(0.0, abs=2e-5)
        assert h_mat[v, u] == pytest.approx(0.093, abs=2e-5)          # 벨트는 매트 + 93 mm
    assert np.isnan(h_belt[0, 0])


def test_height_window_range_and_points(site, projector):
    canvas = DepthCanvas(site.cam, site.T_base_cam, SHAPE, site.belt)
    canvas.rect(600, 380, 680, 420, raised(site.belt, 0.022))
    depth = canvas.image()
    win = (300, 500, 500, 800)
    h = projector.height(depth, site.belt, win, RANGE)
    assert h.shape == (200, 300) and h.dtype == np.float32
    assert h[100, 140] == pytest.approx(0.022, abs=1e-4)              # 영상 (640, 400)
    assert h[10, 10] == pytest.approx(0.0, abs=1e-4)
    assert np.array_equal(h, projector.height(depth, site.belt)[300:500, 500:800], equal_nan=True)
    assert np.isnan(projector.height(depth, site.belt, win, (0.60, 1.5))).all()   # 작업면은 약 0.53 m
    mask = np.zeros(SHAPE, np.uint8)
    mask[100:110, 200:210] = 1
    pts = projector.points(depth, mask)
    assert pts.shape == (100, 3)
    assert np.abs(pts @ site.belt.normal - site.belt.offset).max() < 1e-4
    with pytest.raises(ValueError, match='window'):
        projector.height(depth, site.belt, (0, 801, 0, 10))
    with pytest.raises(ValueError, match='shape'):
        projector.height(depth[:400], site.belt)
    with pytest.raises(ValueError, match='horizontal'):
        projector.height(depth, Plane(np.array([1.0, 0, 0.1]), 0.5))


# ---------------------------------------------------------------- 대상물 높이·가림

def _scene(site, noise=0.0):
    """벨트 위 빈 뚜껑(640, 400), 돌이 든 뚜껑(760, 400), 벨트 위 돌(520, 400). 뚜껑 바깥 지름 38 px, 돌 17 px."""
    belt, h = site.belt, site.heights
    canvas = DepthCanvas(site.cam, site.T_base_cam, SHAPE, belt)
    for u in (640, 760):
        canvas.disk(u, 400, 38 * 0.8, raised(belt, h.floor_thickness))            # 안쪽 바닥
    canvas.disk(764, 397, 17, raised(belt, h.floor_thickness + 0.015))            # 한쪽으로 치우친 돌
    canvas.disk(520, 400, 17, raised(belt, 0.015))
    return canvas, canvas.image(noise_sigma_m=noise)


@pytest.mark.parametrize('noise', [0.0, 0.001])
def test_stone_height_and_cap_fill(site, projector, noise):
    _, depth = _scene(site, noise)
    p = DepthParams()
    win = (300, 500, 400, 900)
    h = projector.height(depth, site.belt, win, RANGE)
    origin = (400, 300)
    tol = 1e-4 if noise == 0 else 1e-3
    assert stone_height(h, origin, 520.0, 400.0, 17.0, p) == pytest.approx(0.015, abs=tol)
    args = (38.0, 0.8, site.heights.floor_thickness, site.heights.h_rim, p)
    empty = cap_fill(h, origin, 640.0, 400.0, *args)
    full = cap_fill(h, origin, 760.0, 400.0, *args)
    assert empty is not None and not empty.filled and empty.height == pytest.approx(0.0015, abs=2 * tol)
    assert full is not None and full.filled and full.height == pytest.approx(0.0165, abs=2 * tol)


def test_cap_fill_sees_small_stone_against_the_wall(site, projector):
    """안쪽 원의 1/4쯤만 올라와도 채워진 것으로 본다(중앙값이 아니라 높은 쪽 분위). 그보다 작으면 아니다."""
    belt, floor = site.belt, site.heights.floor_thickness
    args = ((400, 300), 640.0, 400.0, 38.0, 0.8, floor, site.heights.h_rim, DepthParams())
    for stone_px, expect in ((10, True), (3, False)):
        canvas = DepthCanvas(site.cam, site.T_base_cam, SHAPE, belt)
        canvas.disk(640, 400, 38 * 0.8, raised(belt, floor))
        canvas.disk(646, 400, stone_px, raised(belt, floor + 0.015))
        got = cap_fill(projector.height(canvas.image(), belt, (300, 500, 400, 900), RANGE), *args)
        assert got is not None and got.filled is expect


def test_samples_need_enough_valid_depth(site, projector):
    canvas, _ = _scene(site)
    canvas.hole(canvas.disk_mask(520, 400, 30))                     # 돌 위 depth 구멍
    canvas.hole(canvas.disk_mask(640, 400, 30) & (canvas._us < 645))     # 뚜껑 안 절반 넘게 구멍
    h = projector.height(canvas.image(), site.belt, (300, 500, 400, 900), RANGE)
    p = DepthParams()
    assert stone_height(h, (400, 300), 520.0, 400.0, 17.0, p) is None
    assert cap_fill(h, (400, 300), 640.0, 400.0, 38.0, 0.8, 0.0015, 0.022, p) is None
    assert stone_height(h, (400, 300), 2000.0, 400.0, 17.0, p) is None           # 창 밖


def test_cap_fill_refuses_when_something_is_above_the_rim(site, projector):
    """그리퍼 손끝처럼 테두리보다 높은 것이 뚜껑 위에 있으면 채움으로 보지 않고 판정을 미룬다."""
    canvas, _ = _scene(site)
    canvas.rect(630, 380, 650, 420, raised(site.belt, 0.032))       # 뚜껑 위 32 mm(가림 임계 35 mm 아래)
    h = projector.height(canvas.image(), site.belt, (300, 500, 400, 900), RANGE)
    assert cap_fill(h, (400, 300), 640.0, 400.0, 38.0, 0.8, 0.0015, 0.022, DepthParams()) is None


def test_occluder_mask_keeps_objects_and_flags_arm(site, projector):
    canvas, _ = _scene(site)
    canvas.rect(700, 300, 900, 360, raised(site.belt, 0.12))        # 팔
    canvas.z[330, 450] -= 0.2                                       # 낱개 잡음 픽셀
    canvas.hole(canvas.disk_mask(450, 450, 12))
    win = (300, 500, 400, 900)
    h = projector.height(canvas.image(), site.belt, win, RANGE)
    roi = np.zeros(SHAPE, np.uint8)
    roi[310:490, 410:860] = 1                                       # 팔의 오른쪽 끝(860~900)은 ROI 밖
    m = occluder_mask(h, roi[300:500, 400:900], DepthParams())
    assert m.dtype == np.uint8 and m.shape == h.shape
    ys, xs = np.nonzero(m)
    assert (xs + 400).min() >= 699 and (xs + 400).max() <= 860 and (ys + 300).max() <= 361
    assert m.sum() > 0.8 * 50 * 160                                 # 팔의 ROI 안 부분을 거의 다 덮는다
    assert occluder_mask(h, roi[300:500, 400:900], DepthParams(occluder_open_px=0))[30, 50] == 1   # 열림 없으면 잡음도 남는다
    assert not occluder_mask(projector.height(_scene(site)[1], site.belt, win, RANGE),
                             roi[300:500, 400:900], DepthParams()).any()       # 뚜껑·돌은 가림이 아니다


# ---------------------------------------------------------------- 평면 맞춤

def test_fit_plane_recovers_belt_through_noise_and_objects(site, projector):
    canvas, _ = _scene(site)
    canvas.rect(700, 300, 900, 360, raised(site.belt, 0.12))
    depth = canvas.image(noise_sigma_m=0.001)
    roi = np.zeros(SHAPE, np.uint8)
    roi[250:550, 350:950] = 1
    fit = fit_plane(projector.points(depth, roi, RANGE))
    dz, tilt = plane_delta(fit.plane, site.belt, 0.67, 0.0)
    assert abs(dz) < 3e-4 and tilt < 2e-3
    assert fit.plane.normal[2] > 0 and 0.0005 < fit.rms_m < 0.0015
    assert 0.85 < fit.inlier_ratio < 0.99 and fit.count > 1000
    dz_mat, _ = plane_delta(fit.plane, site.mat, 0.67, 0.0)
    assert dz_mat == pytest.approx(0.093, abs=5e-4)


def test_fit_plane_rejects_degenerate_input():
    with pytest.raises(ValueError, match='50'):
        fit_plane(np.zeros((10, 3)))
    line = np.column_stack([np.linspace(0, 1, 200), np.zeros(200), np.zeros(200)])
    with pytest.raises(ValueError, match='consistent'):
        fit_plane(line)


# ---------------------------------------------------------------- 파라미터

@pytest.mark.parametrize('kw', [
    dict(range_min_m=0.0), dict(range_min_m=2.0), dict(fill_height_m=0.0), dict(fill_min_ratio=0.0),
    dict(sample_ratio=1.5), dict(occluder_height_m=-0.01), dict(inside_fusion='depth'),
    dict(stone_height_min_m=0.01), dict(stone_height_min_m=0.02, stone_height_max_m=0.01),
    dict(range_max_m=float('nan')), dict(sample_min_count=0),
])
def test_params_reject_invalid(kw):
    with pytest.raises(ValueError):
        DepthParams(**kw)


def test_package_defaults_build_params_with_everything_optional_off():
    """vision.yaml 기본값: depth_topic이 비어 있고, 높이 게이트는 꺼져 있고, stone_inside는 색 판정 그대로다."""
    defaults = yaml.safe_load((REPO / 'src/vision/config/vision.yaml').read_text())['vision_node']['ros__parameters']
    p = DepthParams.from_parameters(defaults.__getitem__)
    assert defaults['depth_topic'] == '' and not p.stone_gate and p.inside_fusion == 'color'
    assert p == DepthParams()                             # 파일 기본값과 코드 기본값이 같다
    assert 0 <= defaults['depth_wait_s'] < 1 / 30 and defaults['depth_sync_tol_s'] > 0   # 대기는 한 프레임 주기 안


def test_params_stone_gate_flag():
    assert not DepthParams().stone_gate
    assert DepthParams(stone_height_min_m=0.008, stone_height_max_m=0.025).stone_gate
    assert DepthParams(stone_height_max_m=0.025).stone_gate
