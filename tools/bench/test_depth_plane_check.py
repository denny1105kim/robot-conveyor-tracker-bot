"""tools/bench/depth_plane_check.py 시험(합성 depth, 현장 보정 파일). ROS 없이 돈다."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip('vision.depth')
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, str(REPO / 'src' / 'vision' / 'test'))
import depth_plane_check as dpc  # noqa: E402
from synth_depth import DepthCanvas, raised  # noqa: E402
from vision.geometry_files import load_geometry  # noqa: E402
from vision.localizer import HeightParams, Plane  # noqa: E402

SHAPE = (800, 1280)
BELT_BOX = (300, 330, 1000, 470)                 # 벨트가 보이는 영역 (u0, v0, u1, v1)
ROI = ((300, 330), (1000, 330), (1000, 470), (300, 470))
SITE = yaml.safe_load((REPO / 'config' / 'site.yaml').read_text())
NO_HEIGHTS = HeightParams(0.0, 0.0, 0.0)


@pytest.fixture(scope='module')
def geom():
    return load_geometry(SITE['calibration_file'], SITE['mat_plane_file'], SITE['belt_plane_file'], NO_HEIGHTS)


def _scene(geom, belt: Plane, noise=0.001):
    """매트 높이의 바닥 위에 belt 평면의 벨트, 그 위에 뚜껑 높이 물체와 팔."""
    c = DepthCanvas(geom.cam, geom.T_base_cam, SHAPE, geom.mat)
    c.rect(*BELT_BOX, belt)
    c.disk(640, 400, 38, raised(belt, 0.022))
    c.rect(800, 330, 900, 400, raised(belt, 0.12))
    c.hole(c.disk_mask(450, 400, 20))
    return c.image_16u(noise_sigma_m=noise)


def test_reports_offset_and_tilt_against_calibrated_plane(geom):
    """벨트가 보정 평면보다 ROI 가운데에서 3 mm 높고 y 방향(벨트 길이 방향)으로 4 mm/m 기운 경우."""
    from vision.localizer import pixel_to_plane
    ref = geom.belt
    center, _ = pixel_to_plane(650, 400, geom.cam, geom.T_base_cam, ref)
    normal = ref.normal + np.array([0.0, 0.004, 0.0])
    truth = Plane(normal, normal @ (center + np.array([0.0, 0.0, 0.003])))
    raw = _scene(geom, truth)
    depth = raw.astype(np.float32) * np.float32(0.001)
    depth[raw == 0] = np.nan
    result, fit = dpc.check_plane(depth, geom, 'belt', ROI)
    assert result['height_diff_center_m'] == pytest.approx(0.003, abs=5e-4)
    assert result['tilt_rad'] == pytest.approx(0.004, abs=1e-3)
    corners = [pixel_to_plane(u, v, geom.cam, geom.T_base_cam, truth)[0] for u, v in ((310, 400), (990, 400))]
    ends = [truth.height_at(*c[:2]) - ref.height_at(*c[:2]) for c in corners]       # ROI 양 끝의 높이 차
    assert abs(ends[1] - ends[0]) > 0.0015
    assert result['height_diff_min_m'] == pytest.approx(min(ends), abs=4e-4)
    assert result['height_diff_max_m'] == pytest.approx(max(ends), abs=4e-4)
    assert 0.75 < result['fit_inlier_ratio'] < 0.97 and result['fit_rms_m'] < 0.0015   # 뚜껑·팔이 빠졌다
    assert 0.95 < result['depth_valid_ratio'] < 1.0                      # depth 구멍만큼 모자란다
    assert result['fit_normal'][2] > 0.99 and result['calibration_id'] == geom.calibration_id
    assert fit.count == result['fit_points_count']


def test_mat_region_and_bad_inputs(geom):
    raw = _scene(geom, geom.belt, noise=0.0)
    depth = raw.astype(np.float32) * np.float32(0.001)
    mat_roi = ((100, 550), (1180, 550), (1180, 760), (100, 760))
    result, _ = dpc.check_plane(depth, geom, 'mat', mat_roi)
    assert abs(result['height_diff_center_m']) < 5e-4                   # 1 mm 양자화된 depth
    with pytest.raises(ValueError, match='region'):
        dpc.check_plane(depth, geom, 'table', ROI)
    with pytest.raises(ValueError, match='empty'):
        dpc.check_plane(depth, geom, 'belt', ((5, 5), (12, 5), (12, 12), (5, 12)))


def test_cli_finds_belt_roi_writes_json_and_candidate_plane(geom, tmp_path, capsys):
    cv2 = pytest.importorskip('cv2')
    raw = _scene(geom, raised(geom.belt, 0.002))
    color = np.full((*SHAPE, 3), (60, 60, 60), np.uint8)
    color[BELT_BOX[1]:BELT_BOX[3], BELT_BOX[0]:BELT_BOX[2]] = (90, 170, 147)   # 벨트색(BGR)
    depth_png, color_png, npy = tmp_path / 'belt-depth.png', tmp_path / 'belt.png', tmp_path / 'belt-depth.npy'
    cv2.imwrite(str(depth_png), raw)
    cv2.imwrite(str(color_png), color)
    np.save(npy, raw)
    out, plane = tmp_path / 'result.json', tmp_path / 'belt_plane_depth.yaml'
    base = ['--color', str(color_png), '--region', 'belt']
    assert dpc.main(['--depth', str(depth_png), *base, '--out', str(out), '--write-plane', str(plane)]) == 0
    result = json.loads(out.read_text())
    assert result['height_diff_center_m'] == pytest.approx(0.002, abs=5e-4)

    # 저장한 후보 평면은 보정 파일 자리에 그대로 넣을 수 있다
    saved = yaml.safe_load(plane.read_text())
    assert saved['residuals']['status'] == 'CANDIDATE_DEPTH_FIT' and saved['frame'] == 'robot_base'
    g2 = load_geometry(SITE['calibration_file'], SITE['mat_plane_file'], str(plane), NO_HEIGHTS)
    x, y = result['center_xy_m']
    assert g2.belt.height_at(x, y) - geom.belt.height_at(x, y) == pytest.approx(0.002, abs=5e-4)

    assert dpc.main(['--depth', str(npy), '--roi', '300,330,1000,330,1000,470,300,470', '--region', 'belt']) == 0
    assert json.loads(capsys.readouterr().out)['height_diff_center_m'] == pytest.approx(0.002, abs=5e-4)

    # 덮어쓰기 거부, ROI 없음, 컬러·depth 크기 불일치는 오류로 끝난다
    assert dpc.main(['--depth', str(depth_png), *base, '--write-plane', str(plane)]) == 1
    assert dpc.main(['--depth', str(depth_png), '--region', 'belt']) == 1
    cv2.imwrite(str(color_png), color[:400])
    assert dpc.main(['--depth', str(depth_png), *base]) == 1
    assert 'aligned' in capsys.readouterr().err
