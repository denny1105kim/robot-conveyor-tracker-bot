#!/usr/bin/env python3
"""정렬 depth 한 장으로 벨트·매트 평면을 맞춰 보정 파일의 평면과 비교한다(수치만 낸다).

`config/calib/belt_plane.yaml`은 매트 평면을 93 mm 올린 값이다(자로 잰 높이, 매트와 평행하다고 가정).
이 도구는 depth로 본 실제 면이 그 평면에서 얼마나 떨어져 있는지 잰다. 대상물·팔·가장자리는 RANSAC으로 빠진다.

입력:
  --depth  컬러에 정렬된 depth. 16비트 PNG(기본 1단위 = 1 mm) 또는 .npy(uint16이면 같은 단위, float면 m)
           `tools/bench/capture_d455.py <폴더> <이름> --depth`가 <이름>-depth.png로 저장한다.
  --color  같은 순간의 컬러 PNG. ROI를 자동으로 찾는 데 쓴다(--roi를 주면 필요 없다)
  --roi    ROI 꼭짓점 "u0,v0,u1,v1,..." (픽셀)
  --region belt | mat
  --config 보정 파일 경로가 든 YAML(기본 config/site.yaml)

출력: JSON(표준 출력 또는 --out). height_diff_*는 맞춘 평면 − 보정 평면 [m]이다.
  --write-plane <파일>을 주면 맞춘 평면을 평면 파일 형식(status: CANDIDATE_DEPTH_FIT)으로 저장한다.
  보정 파일을 덮어쓰지 않는다. 쓸지 말지는 수치를 보고 사람이 정한다.

사용 예:
  export PYTHONPATH=$PWD:$PYTHONPATH        # 워크스페이스 install을 source한 셸
  python3 tools/bench/depth_plane_check.py --depth shots/belt-depth.png --color shots/belt.png --region belt
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EDGE_MARGIN_PX = 10            # ROI 가장자리(레일·매트 끝의 depth 번짐) 제외 폭
DEPTH_RANGE_M = (0.25, 1.5)


def load_depth(path: str, unit_m: float = 0.001) -> np.ndarray:
    """depth 파일 → float32 [m], 무효 NaN."""
    if str(path).endswith('.npy'):
        raw = np.load(path)
    else:
        import cv2
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f'cannot read depth image: {path}')
    if raw.ndim != 2:
        raise ValueError(f'depth must be single channel: {raw.shape}')
    if np.issubdtype(raw.dtype, np.floating):
        out = raw.astype(np.float32)
        out[~np.isfinite(out) | (out <= 0)] = np.nan
        return out
    if raw.dtype != np.uint16:
        raise ValueError(f'integer depth must be uint16: {raw.dtype}')
    out = raw.astype(np.float32) * np.float32(unit_m)
    out[raw == 0] = np.nan
    return out


def check_plane(depth_m: np.ndarray, geom, region: str, roi_polygon, *, edge_margin_px: int = EDGE_MARGIN_PX,
                inlier_tol_m: float = 0.003) -> tuple[dict, object]:
    """ROI 안 depth 점에 평면을 맞추고 보정 평면과 비교한다. (결과 dict, PlaneFit)을 돌려준다."""
    import cv2
    from vision.depth import DepthProjector, fit_plane, plane_delta
    from vision.detector import REGION_BELT, REGION_MAT, Roi

    if region not in ('belt', 'mat'):
        raise ValueError('region must be belt or mat')
    ref = geom.belt if region == 'belt' else geom.mat
    mask = Roi(REGION_BELT if region == 'belt' else REGION_MAT, tuple(roi_polygon)).mask(depth_m.shape)
    if edge_margin_px > 0:
        k = 2 * edge_margin_px + 1
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if not mask.any():
        raise ValueError('ROI is empty after removing the edge margin')
    projector = DepthProjector(geom.cam, geom.T_base_cam, depth_m.shape)
    points = projector.points(depth_m, mask, DEPTH_RANGE_M)
    fit = fit_plane(points, inlier_tol_m=inlier_tol_m)
    x, y = (float(v) for v in points[:, :2].mean(axis=0))
    dz_center, tilt = plane_delta(fit.plane, ref, x, y)
    # ROI 전체에서 두 평면의 높이 차 범위(기울기 차가 작업면 끝에서 얼마가 되는지)
    xy = points[:: max(len(points) // 5000, 1), :2]
    n_fit, n_ref = fit.plane.normal, ref.normal
    dz = ((fit.plane.offset - xy @ n_fit[:2]) / n_fit[2]) - ((ref.offset - xy @ n_ref[:2]) / n_ref[2])
    result = {
        'region': region,
        'calibration_id': geom.calibration_id,
        'roi_pixel_count': int(mask.sum()),
        'depth_valid_ratio': float(len(points) / mask.sum()),
        'fit_points_count': fit.count,
        'fit_inlier_ratio': fit.inlier_ratio,
        'fit_rms_m': fit.rms_m,
        'fit_normal': [float(v) for v in fit.plane.normal],
        'fit_offset_m': float(fit.plane.offset),
        'reference_normal': [float(v) for v in ref.normal],
        'reference_offset_m': float(ref.offset),
        'center_xy_m': [x, y],
        'height_diff_center_m': float(dz_center),
        'height_diff_min_m': float(dz.min()),
        'height_diff_max_m': float(dz.max()),
        'tilt_rad': float(tilt),
    }
    return result, fit


def plane_file(result: dict, source: str, date: str) -> dict:
    """맞춘 평면을 config/calib 평면 파일과 같은 형식으로 만든다."""
    return {
        'calibration_id': result['calibration_id'],
        'date': date,
        'frame': 'robot_base',
        'normal': result['fit_normal'],
        'offset_m': result['fit_offset_m'],
        'residuals': {
            'status': 'CANDIDATE_DEPTH_FIT',
            'method': 'RANSAC plane fit to aligned depth inside the ROI (tools/bench/depth_plane_check.py)',
            'rms_m': result['fit_rms_m'],
            'inlier_ratio': result['fit_inlier_ratio'],
            'points_count': result['fit_points_count'],
            'height_diff_center_m': result['height_diff_center_m'],
            'source': source,
        },
    }


def _roi(args, shape):
    if args.roi:
        values = [float(v) for v in args.roi.split(',')]
        if len(values) < 6 or len(values) % 2:
            raise ValueError('--roi needs at least three u,v pairs')
        return tuple(zip(values[::2], values[1::2]))
    if not args.color:
        raise ValueError('give --color (ROI auto search) or --roi')
    import cv2
    from vision.detector import find_belt_roi, find_mat_roi
    color = cv2.imread(args.color, cv2.IMREAD_COLOR)
    if color is None:
        raise ValueError(f'cannot read color image: {args.color}')
    if color.shape[:2] != shape:
        raise ValueError(f'color {color.shape[1]}x{color.shape[0]} and depth {shape[1]}x{shape[0]} differ '
                         '(depth must be aligned to color)')
    roi = (find_belt_roi if args.region == 'belt' else find_mat_roi)(color)
    if roi is None:
        raise ValueError(f'{args.region} ROI not found in the color image; give --roi')
    return roi.polygon


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--depth', required=True)
    ap.add_argument('--color')
    ap.add_argument('--roi')
    ap.add_argument('--region', required=True, choices=['belt', 'mat'])
    ap.add_argument('--config', default=str(REPO_ROOT / 'config' / 'site.yaml'))
    ap.add_argument('--depth-unit-m', type=float, default=0.001, help='정수 depth 1단위의 길이 [m]')
    ap.add_argument('--out', help='결과 JSON 파일(생략하면 표준 출력)')
    ap.add_argument('--write-plane', help='맞춘 평면을 저장할 YAML(기존 파일이 있으면 거부)')
    a = ap.parse_args(argv)
    try:
        import yaml
        from vision.geometry_files import load_geometry
        from vision.localizer import HeightParams
    except ImportError as e:
        print(f'{e}. 워크스페이스를 build·source한 셸에서 실행하라', file=sys.stderr)
        return 1
    try:
        site = yaml.safe_load(Path(a.config).read_text())
        geom = load_geometry(site['calibration_file'], site['mat_plane_file'], site['belt_plane_file'],
                             HeightParams(0.0, 0.0, 0.0))
        if geom is None:
            raise ValueError(f'{a.config}: calibration_file is empty')
        depth_m = load_depth(a.depth, a.depth_unit_m)
        result, _ = check_plane(depth_m, geom, a.region, _roi(a, depth_m.shape))
        if a.write_plane:
            if Path(a.write_plane).exists():
                raise ValueError(f'{a.write_plane} exists; refusing to overwrite')
            Path(a.write_plane).write_text(yaml.safe_dump(
                plane_file(result, Path(a.depth).name, _dt.date.today().isoformat()), sort_keys=False))
    except (OSError, ValueError, KeyError) as e:
        print(f'오류: {e}', file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2)
    if a.out:
        Path(a.out).write_text(text + '\n')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
