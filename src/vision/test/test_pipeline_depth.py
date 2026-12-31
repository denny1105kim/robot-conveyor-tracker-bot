"""pipeline.process_frame의 depth 경로 시험(합성 컬러 + 합성 depth).

장면(640×400): 위 절반 매트, 아래 절반 벨트(매트보다 93 mm 높다).
  매트  : 공깃돌 A(150, 100), 공깃돌 색 스티커 S(320, 100, 높이 0)
  벨트  : 빈 뚜껑 E(120, 300), 돌이 보이는 뚜껑 F(400, 300), 색으로는 돌이 안 보이는 뚜껑 H(540, 300), 벨트 위 돌 B(250, 300)
"""
from dataclasses import replace

import numpy as np
import pytest

from synth_depth import DepthCanvas, raised
from synth_images import BELT_BGR, CAP_INNER_RATIO, CAP_OUTER_PX, MAT_BGR, STONE_BGR, STONE_FLAT_PX, H, W, Canvas
from vision.depth import FUSION_EITHER, DepthParams, DepthProjector
from vision.detector import CLASS_CAP, CLASS_STONE, REGION_BELT, REGION_MAT, ColorModel, InsideParams, Roi
from vision.localizer import CameraModel, HeightParams, Plane
from vision.pipeline import CROP_MARGIN_PX, DepthView, Geometry, SceneConfig, process_frame

STONE = ColorModel(diameter_min_px=20.0, diameter_max_px=45.0)
CAP = ColorModel(diameter_min_px=45.0, diameter_max_px=75.0, circularity_min=0.75,
                 hsv_lo=(90, 120, 70), hsv_hi=(118, 255, 255))
STONE_M, RIM_M, FLOOR_M = 0.015, 0.022, 0.0015
A, S, E, F, HID, B = (150, 100), (320, 100), (120, 300), (400, 300), (540, 300), (250, 300)


def _geom():
    K = np.array([[600.0, 0, W / 2], [0, 600.0, H / 2], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])            # 아래를 보는 카메라
    T[:3, 3] = [0.4, 0.0, 0.60]
    return Geometry('test', CameraModel(K, np.zeros(5)), T, Plane(np.array([0, 0, 1.0]), 0.0),
                    Plane(np.array([0, 0, 1.0]), 0.093), HeightParams(STONE_M, RIM_M, FLOOR_M))


def _cfg(crop=None):
    mat = Roi(REGION_MAT, ((0.0, 0.0), (W - 1.0, 0.0), (W - 1.0, H / 2 - 1), (0.0, H / 2 - 1)))
    belt = Roi(REGION_BELT, ((0.0, H / 2), (W - 1.0, H / 2), (W - 1.0, H - 1.0), (0.0, H - 1.0)))
    return SceneConfig(mat_roi=mat, belt_roi=belt, classes={CLASS_STONE: STONE, CLASS_CAP: CAP},
                       inside=InsideParams(CAP_INNER_RATIO), crop_margin_px=crop)


def _color():
    img = Canvas(MAT_BGR)
    img.big[H * 8 // 2:] = BELT_BGR
    img.octagon(*A, STONE_FLAT_PX, STONE_BGR['red'])
    img.octagon(*S, STONE_FLAT_PX, STONE_BGR['pink'])
    for c in (E, F, HID):
        img.cap(*c)
    img.octagon(F[0] + 2, F[1] - 1, STONE_FLAT_PX, STONE_BGR['yellow'])
    img.octagon(*B, STONE_FLAT_PX, STONE_BGR['pink'])
    return img.image()


def _depth_canvas(g):
    c = DepthCanvas(g.cam, g.T_base_cam, (H, W), g.mat)
    c.rect(0, H / 2, W, H, g.belt)
    c.disk(*A, STONE_FLAT_PX, raised(g.mat, STONE_M))
    for cap in (E, F, HID):
        c.disk(*cap, CAP_OUTER_PX * CAP_INNER_RATIO, raised(g.belt, FLOOR_M))
    for cap in (F, HID):                                  # H의 돌은 depth에만 있다(색으로 못 본 경우)
        c.disk(cap[0] + 2, cap[1] - 1, STONE_FLAT_PX, raised(g.belt, FLOOR_M + STONE_M))
    c.disk(*B, STONE_FLAT_PX, raised(g.belt, STONE_M))
    return c


def _view(g, depth, **kw):
    return DepthView(depth, DepthProjector(g.cam, g.T_base_cam, (H, W)), DepthParams(**kw))


def _at(dets, object_class, center):
    hit = [d for d in dets if d.object_class == object_class
           and np.hypot(d.blob.u - center[0], d.blob.v - center[1]) < 6]
    assert len(hit) == 1, (object_class, center, len(hit))
    return hit[0]


@pytest.mark.parametrize('crop', [None, CROP_MARGIN_PX])
def test_heights_and_cap_fill_reported_without_changing_color_results(crop):
    g, img = _geom(), _color()
    plain = process_frame(img, _cfg(crop), g)
    dets = process_frame(img, _cfg(crop), g, None, _view(g, _depth_canvas(g).image(noise_sigma_m=0.0005)))
    # 기본 설정에서 depth는 값을 더하기만 한다: 검출·위치·색 판정은 컬러만 쓸 때와 같다
    assert [replace(d, height=0.0, height_valid=False, depth_inside=None) for d in dets] == plain
    assert not any(d.height_valid or d.depth_inside is not None for d in plain)

    assert _at(dets, CLASS_STONE, A).height == pytest.approx(STONE_M, abs=1e-3)
    assert _at(dets, CLASS_STONE, B).height == pytest.approx(STONE_M, abs=1e-3)
    assert _at(dets, CLASS_STONE, S).height == pytest.approx(0.0, abs=1e-3)           # 평평한 스티커
    assert _at(dets, CLASS_STONE, (F[0] + 2, F[1] - 1)).height == pytest.approx(FLOOR_M + STONE_M, abs=1e-3)
    assert all(d.height_valid for d in dets)
    empty, full, hidden = (_at(dets, CLASS_CAP, c) for c in (E, F, HID))
    assert (empty.depth_inside, full.depth_inside, hidden.depth_inside) == (False, True, True)
    assert empty.height == pytest.approx(FLOOR_M, abs=1.5e-3)
    assert full.height == pytest.approx(FLOOR_M + STONE_M, abs=1.5e-3)
    # 색 판정은 그대로: 색으로 돌이 안 보이는 뚜껑은 stone_inside=False
    assert (empty.stone_inside, full.stone_inside, hidden.stone_inside) == (False, True, False)
    assert all(not d.blob.occluded_partial for d in dets)


def test_fusion_either_turns_depth_fill_into_stone_inside():
    g, img = _geom(), _color()
    dets = process_frame(img, _cfg(), g, None, _view(g, _depth_canvas(g).image(), inside_fusion=FUSION_EITHER))
    empty, full, hidden = (_at(dets, CLASS_CAP, c) for c in (E, F, HID))
    assert (hidden.stone_inside, hidden.stone_inside_valid) == (True, True)
    assert (full.stone_inside, empty.stone_inside) == (True, False)
    assert empty.stone_inside_valid


def test_stone_height_gate_drops_flat_lookalike_but_keeps_unmeasured_stone():
    g, img = _geom(), _color()
    canvas = _depth_canvas(g)
    band = dict(stone_height_min_m=0.008, stone_height_max_m=0.025)
    dets = process_frame(img, _cfg(), g, None, _view(g, canvas.image(), **band))
    stones = sorted((round(d.blob.u), d.region) for d in dets if d.object_class == CLASS_STONE)
    assert stones == [(150, REGION_MAT), (250, REGION_BELT), (402, REGION_BELT)]       # 스티커 S만 빠졌다
    assert len([d for d in dets if d.object_class == CLASS_CAP]) == 3
    canvas.hole(canvas.disk_mask(*A, 60))                 # depth 구멍: 잴 수 없는 돌은 색 결과대로 둔다
    dets = process_frame(img, _cfg(), g, None, _view(g, canvas.image(), **band))
    a = _at(dets, CLASS_STONE, A)
    assert not a.height_valid and a.position_valid


def test_depth_occluder_marks_cap_and_blocks_both_verdicts():
    g, img = _geom(), _color()
    canvas = _depth_canvas(g)
    canvas.rect(F[0] - 60, F[1] - 12, F[0] + 6, F[1] + 12, raised(g.belt, 0.10))     # 뚜껑 F 위로 들어온 팔
    depth = canvas.image()
    dets = process_frame(img, _cfg(), g, None, _view(g, depth, inside_fusion=FUSION_EITHER))
    full = _at(dets, CLASS_CAP, F)
    assert full.blob.occluded_partial
    assert (full.stone_inside_valid, full.depth_inside, full.height_valid) == (False, None, False)
    assert not _at(dets, CLASS_CAP, E).blob.occluded_partial
    assert not _at(dets, CLASS_STONE, B).blob.occluded_partial
    off = process_frame(img, _cfg(), g, None, _view(g, depth, occluder_height_m=0.0))
    assert not _at(off, CLASS_CAP, F).blob.occluded_partial
    assert _at(off, CLASS_CAP, F).depth_inside is None     # 가림 마스크를 꺼도 테두리보다 높은 것이 있으면 판정하지 않는다


def test_depth_occluder_merges_with_given_robot_mask():
    g, img = _geom(), _color()
    canvas = _depth_canvas(g)
    canvas.rect(F[0] - 60, F[1] - 12, F[0] + 6, F[1] + 12, raised(g.belt, 0.10))
    mask = np.zeros((H, W), np.uint8)
    mask[E[1] - 5:E[1] + 5, E[0] - 5:E[0] + 5] = 255      # 호출자가 준 마스크(뚜껑 E 위)
    dets = process_frame(img, _cfg(), g, mask, _view(g, canvas.image()))
    assert _at(dets, CLASS_CAP, E).blob.occluded_partial and _at(dets, CLASS_CAP, F).blob.occluded_partial
    assert not _at(dets, CLASS_CAP, HID).blob.occluded_partial
    assert _at(dets, CLASS_CAP, E).depth_inside is None    # 가려진 뚜껑은 depth로도 판정하지 않는다(빈 뚜껑이라도)
    assert _at(dets, CLASS_CAP, HID).depth_inside is True
    assert mask.max() == 255 and mask.sum() == 255 * 100   # 입력 마스크는 건드리지 않는다


def test_occluder_is_limited_to_the_roi_polygon(monkeypatch):
    """매트 창(ROI + 여유)에 걸친 벨트는 매트보다 93 mm 높지만 매트 ROI 밖이라 가림이 아니다."""
    import vision.pipeline as pipeline
    g, img = _geom(), _color()
    masks = {}
    real = pipeline._detect_in_crop

    def spy(image, roi, classes, robot_mask, *a, **k):
        masks[roi.region] = robot_mask
        return real(image, roi, classes, robot_mask, *a, **k)

    monkeypatch.setattr(pipeline, '_detect_in_crop', spy)
    process_frame(img, _cfg(CROP_MARGIN_PX), g, None, _view(g, _depth_canvas(g).image()))
    assert masks == {REGION_MAT: None, REGION_BELT: None}


def test_depth_needs_geometry_and_matching_size():
    g, img = _geom(), _color()
    depth = _depth_canvas(g).image()
    plain = process_frame(img, _cfg())
    assert process_frame(img, _cfg(), None, None, _view(g, depth)) == plain            # 보정이 없으면 depth를 쓰지 않는다
    with pytest.raises(ValueError, match='aligned'):
        process_frame(img, _cfg(), g, None, _view(g, depth[:200]))
