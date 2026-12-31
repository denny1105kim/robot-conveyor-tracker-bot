"""geometry_files.load_geometry: 저장소 상대 경로, base_link 별칭, 누락·불일치 거부."""
from pathlib import Path

import pytest
import yaml

from vision.geometry_files import load_geometry
from vision.localizer import HeightParams

REPO = Path(__file__).resolve().parents[3]
SITE = REPO / 'config' / 'vision_node.yaml'
H = HeightParams(0.015, 0.022, 0.0015)


def _site():
    return yaml.safe_load(SITE.read_text())['vision_node']['ros__parameters']


def test_site_files_load_from_any_cwd_with_base_link_parent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = _site()
    assert not any(Path(p[k]).is_absolute() for k in ('calibration_file', 'mat_plane_file', 'belt_plane_file'))
    g = load_geometry(p['calibration_file'], p['mat_plane_file'], p['belt_plane_file'], H)
    assert g.calibration_id == 'cal-2026-11-07-handeye-01'           # 외부 변환 parent_frame은 base_link
    assert g.belt.offset - g.mat.offset == pytest.approx(0.093 * g.mat.normal[2], abs=1e-9)
    assert (p['h_stone_offset_m'], p['h_rim_m']) == (0.015, 0.022)  # 2026-11-09 실측


def test_empty_partial_missing_and_mismatched(tmp_path):
    p = _site()
    assert load_geometry('', '', '', H) is None
    assert load_geometry('', p['mat_plane_file'], p['belt_plane_file'], H) is None   # 보정만 비우면 픽셀 검출만
    with pytest.raises(ValueError, match='required'):
        load_geometry(p['calibration_file'], '', '', H)
    with pytest.raises(ValueError, match='not found'):
        load_geometry(p['calibration_file'], 'config/calib/no-such.yaml', p['belt_plane_file'], H)
    bad = yaml.safe_load((REPO / p['mat_plane_file']).read_text())
    bad['calibration_id'] = 'other'
    f = tmp_path / 'mat.yaml'
    f.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match='mismatch'):
        load_geometry(p['calibration_file'], str(f), p['belt_plane_file'], H)


def test_depth_site_file_is_site_file_plus_depth_keys():
    """config/vision_node_depth.yaml은 현장 파일과 같은 값에 depth 항목만 더한 것이고, 그 값으로 DepthParams가 선다."""
    from vision.depth import DepthParams
    base = _site()
    depth = yaml.safe_load((REPO / 'config' / 'vision_node_depth.yaml').read_text())['vision_node']['ros__parameters']
    extra = {k: v for k, v in depth.items() if k not in base}
    assert {k: v for k, v in depth.items() if k in base} == base
    assert extra and all(k.startswith('depth_') for k in extra)
    assert extra['depth_topic'].endswith('/aligned_depth_to_color/image_raw')
    defaults = yaml.safe_load((REPO / 'src/vision/config/vision.yaml').read_text())['vision_node']['ros__parameters']
    assert set(extra) <= set(defaults)                                # 노드가 선언하는 파라미터만 쓴다
    p = DepthParams.from_parameters({**defaults, **depth}.__getitem__)    # vision_node.on_configure와 같은 경로
    assert p.stone_gate and p.stone_height_min_m < base['h_stone_offset_m'] < p.stone_height_max_m
    assert p.occluder_height_m > base['h_rim_m'] + p.fill_height_m    # 뚜껑 테두리는 가림으로 잡히지 않는다
