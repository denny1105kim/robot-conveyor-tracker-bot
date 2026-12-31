"""컬러에 정렬된 depth로 높이·가림·평면을 잰다. ROS와 무관한 순수 모듈.

입력 depth는 컬러 영상과 크기·픽셀 격자가 같아야 한다(realsense `align_depth.enable:=true`의
`aligned_depth_to_color/image_raw`). 값은 컬러 광축 방향 거리 Z [m], 무효 픽셀은 NaN이다.

- 높이: 기준 평면(매트 또는 벨트)에서 robot_base +z 방향 이동량 [m]. `localizer.select_plane`과 같은 정의다.
- 공깃돌: 중심 원 안 높이의 중앙값 = 윗면 높이.
- 병뚜껑: 테두리 벽이 얇아 depth로 보이지 않는다. 안쪽 원에서 높은 쪽 분위 높이를 재서, 빈 뚜껑(바닥)과
  공깃돌이 든 뚜껑(돌 윗면)을 가른다.
- 가림: ROI 안에서 대상물이 가질 수 없는 높이에 있는 픽셀(팔·손·그리퍼)을 마스크로 낸다.

현장 검증 전이다. 임계값은 모두 제안값이고 합성 depth로만 시험했다.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .localizer import CameraModel, Plane

# sensor_msgs/Image depth 규약(REP 118): 16UC1은 mm 정수(0 = 무효), 32FC1은 m(NaN = 무효).
DEPTH_16U_UNIT_M = 0.001
FUSION_COLOR, FUSION_EITHER = 'color', 'either'


@dataclass(frozen=True)
class DepthParams:
    """모두 제안값(현장 확정 전). 길이는 m, 비율은 0~1."""
    range_min_m: float = 0.25            # 이보다 가까운 값은 무효로 본다(Min-Z 아래 잡음)
    range_max_m: float = 1.5             # 이보다 먼 값은 무효로 본다(작업면 밖)
    occluder_height_m: float = 0.035     # 기준 평면에서 이보다 높으면 가림물. 0이면 가림 마스크를 만들지 않는다
    occluder_open_px: int = 2            # 가림 마스크 열림 연산 반지름(낱개 잡음 픽셀 제거)
    sample_ratio: float = 0.5            # 공깃돌 높이 표본 원 지름 / 검출 지름
    interior_ratio: float = 0.7          # 뚜껑 안 표본 원 반지름 / 안쪽 반지름(벽 근처 번짐 제외)
    valid_min_ratio: float = 0.5         # 표본 원 안 유효 depth 픽셀 비율 하한
    sample_min_count: int = 12           # 표본 유효 픽셀 수 하한
    fill_height_m: float = 0.007         # 뚜껑 바닥에서 이만큼 올라온 면이 있으면 채워졌다고 본다
    fill_min_ratio: float = 0.15         # 안쪽 원에서 올라온 면이 차지해야 하는 비율(돌 면적 / 안쪽 면적 ≈ 0.3)
    foreign_max_ratio: float = 0.02      # 뚜껑 위에 테두리보다 높은 픽셀이 이 비율을 넘으면 판정하지 않는다
    stone_height_min_m: float = 0.0      # 공깃돌 높이 허용 범위. 둘 다 0이면 높이로 거르지 않는다
    stone_height_max_m: float = 0.0
    inside_fusion: str = FUSION_COLOR    # color: stone_inside는 색 판정 그대로 / either: depth가 채워졌다고 보면 True

    def __post_init__(self):
        lengths = (self.range_min_m, self.range_max_m, self.occluder_height_m, self.fill_height_m,
                   self.stone_height_min_m, self.stone_height_max_m)
        ratios = (self.sample_ratio, self.interior_ratio, self.valid_min_ratio, self.fill_min_ratio,
                  self.foreign_max_ratio)
        if not np.isfinite(lengths + ratios).all() or min(lengths) < 0:
            raise ValueError('depth parameters must be finite and nonnegative')
        if not 0 < self.range_min_m < self.range_max_m:
            raise ValueError('depth range must satisfy 0 < range_min_m < range_max_m')
        if not all(0 < r <= 1 for r in ratios[:4]) or not 0 <= self.foreign_max_ratio < 1:
            raise ValueError('depth ratios must be in (0, 1]')
        if self.fill_height_m <= 0 or self.sample_min_count < 1 or self.occluder_open_px < 0:
            raise ValueError('fill_height_m and sample_min_count must be positive')
        if self.stone_height_max_m <= self.stone_height_min_m and (self.stone_height_min_m or self.stone_height_max_m):
            raise ValueError('stone_height_max_m must exceed stone_height_min_m (both 0 disables the gate)')
        if self.inside_fusion not in (FUSION_COLOR, FUSION_EITHER):
            raise ValueError(f'inside_fusion must be {FUSION_COLOR} or {FUSION_EITHER}')

    @property
    def stone_gate(self) -> bool:
        return self.stone_height_max_m > 0

    @classmethod
    def from_parameters(cls, value) -> 'DepthParams':
        """vision.yaml의 depth_* 파라미터로 만든다. value는 파라미터 이름 → 값 함수."""
        return cls(range_min_m=value('depth_range_min_m'), range_max_m=value('depth_range_max_m'),
                   occluder_height_m=value('depth_occluder_height_m'), fill_height_m=value('depth_fill_height_m'),
                   fill_min_ratio=value('depth_fill_min_ratio'),
                   stone_height_min_m=value('depth_stone_height_min_m'),
                   stone_height_max_m=value('depth_stone_height_max_m'),
                   inside_fusion=value('depth_inside_fusion'))


def decode_depth(data, height: int, width: int, step: int, encoding: str, is_bigendian: bool = False) -> np.ndarray:
    """sensor_msgs/Image depth 본문 → float32 [m] (height, width). 무효는 NaN.

    16UC1(mono16 포함)은 mm 정수, 32FC1은 m다. 크기·행 간격이 맞지 않거나 다른 encoding이면 ValueError.
    """
    if encoding in ('16UC1', 'mono16'):
        dtype, scale = np.dtype(np.uint16), DEPTH_16U_UNIT_M
    elif encoding == '32FC1':
        dtype, scale = np.dtype(np.float32), None
    else:
        raise ValueError(f'unsupported depth encoding: {encoding}')
    row = width * dtype.itemsize
    if height <= 0 or width <= 0 or step < row:
        raise ValueError('expected depth image with valid row stride')
    if len(data) != height * step:
        raise ValueError('depth data size does not match dimensions/stride')
    rows = np.frombuffer(data, np.uint8).reshape(height, step)[:, :row]
    raw = np.ascontiguousarray(rows).view(dtype.newbyteorder('>' if is_bigendian else '<')).reshape(height, width)
    if scale is None:
        out = raw.astype(np.float32)
        out[~np.isfinite(out) | (out <= 0)] = np.nan
        return out
    out = raw.astype(np.float32) * np.float32(scale)
    out[raw == 0] = np.nan
    return out


class DepthBuffer:
    """최근 depth 프레임 몇 장을 두고 컬러 stamp와 가장 가까운 것을 찾는다. stamp는 ns 정수."""

    def __init__(self, tol_ns: int, capacity: int = 4):
        if tol_ns < 0 or capacity < 1:
            raise ValueError('tolerance must be nonnegative and capacity positive')
        self.tol_ns = int(tol_ns)
        self._items: deque[tuple[int, object]] = deque(maxlen=capacity)

    def push(self, stamp_ns: int, item) -> None:
        if self._items and stamp_ns <= self._items[-1][0]:
            self._items.clear()               # stamp 역행·반복(bag 되감기)은 버퍼를 다시 채운다
        self._items.append((int(stamp_ns), item))

    def match(self, stamp_ns: int):
        """|stamp 차| ≤ tol 가운데 가장 가까운 프레임. 없으면 None."""
        best = min(self._items, key=lambda it: abs(it[0] - stamp_ns), default=None)
        return best[1] if best is not None and abs(best[0] - stamp_ns) <= self.tol_ns else None

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


class DepthProjector:
    """픽셀별 왜곡 보정 광선을 한 번 계산해 두고 depth를 robot_base 점·평면 위 높이로 바꾼다."""

    def __init__(self, cam: CameraModel, T_base_cam: np.ndarray, shape: tuple[int, int]):
        h, w = int(shape[0]), int(shape[1])
        T = np.asarray(T_base_cam, float)
        if h <= 0 or w <= 0 or T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError('projector needs a positive image size and a finite 4x4 transform')
        us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        pixels = np.stack([us.ravel(), vs.ravel()], axis=1).reshape(-1, 1, 2)
        xy = cv2.undistortPoints(pixels, cam.K, cam.dist).reshape(h, w, 2)
        if not np.isfinite(xy).all():
            raise ValueError('undistortion produced a nonfinite ray')
        self.shape = (h, w)
        self._x = xy[..., 0].astype(np.float32)       # 정규화 좌표: 카메라 좌표 점 = Z · (x, y, 1)
        self._y = xy[..., 1].astype(np.float32)
        self._R = T[:3, :3].copy()
        self._origin = T[:3, 3].copy()

    def _window(self, window):
        h, w = self.shape
        if window is None:
            return 0, h, 0, w
        y0, y1, x0, x1 = (int(v) for v in window)
        if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
            raise ValueError(f'window {window} is outside the {w}x{h} image')
        return y0, y1, x0, x1

    def _depth(self, depth_m, win, depth_range):
        if depth_m.shape[:2] != self.shape:
            raise ValueError(f'depth shape {depth_m.shape[:2]} differs from projector {self.shape}')
        y0, y1, x0, x1 = win
        z = depth_m[y0:y1, x0:x1]
        if depth_range is not None:
            with np.errstate(invalid='ignore'):
                z = np.where((z >= depth_range[0]) & (z <= depth_range[1]), z, np.nan)
        return z

    def height(self, depth_m: np.ndarray, plane: Plane, window=None, depth_range=None) -> np.ndarray:
        """window (y0, y1, x0, x1) 안 픽셀의 평면 위 높이 [m] (float32). 무효·범위 밖 depth는 NaN.

        n·(o + Z·R·(x, y, 1)) − offset = (n·o − offset) + Z·(Rᵀn)·(x, y, 1) 을 n_z로 나눈 값이다.
        """
        if abs(plane.normal[2]) < 0.5:
            raise ValueError('height is defined for near-horizontal planes only')
        win = self._window(window)
        y0, y1, x0, x1 = win
        n_cam = self._R.T @ plane.normal
        along = n_cam[0] * self._x[y0:y1, x0:x1] + n_cam[1] * self._y[y0:y1, x0:x1] + n_cam[2]
        base = plane.normal @ self._origin - plane.offset
        return ((base + self._depth(depth_m, win, depth_range) * along) / plane.normal[2]).astype(np.float32)

    def points(self, depth_m: np.ndarray, mask: np.ndarray, depth_range=None) -> np.ndarray:
        """mask(0/1, 영상 크기)가 켜지고 depth가 유효한 픽셀의 robot_base 점 (N, 3)."""
        z = self._depth(depth_m, self._window(None), depth_range)
        keep = (mask > 0) & np.isfinite(z)
        zs = z[keep].astype(np.float64)
        cam = np.column_stack([self._x[keep] * zs, self._y[keep] * zs, zs])
        return cam @ self._R.T + self._origin


def occluder_mask(height: np.ndarray, roi_mask: np.ndarray, p: DepthParams) -> np.ndarray:
    """ROI 안에서 occluder_height_m보다 높은 픽셀(0/1). depth가 없는 픽셀은 가림으로 보지 않는다."""
    with np.errstate(invalid='ignore'):
        raised = ((height > p.occluder_height_m) & (roi_mask > 0)).astype(np.uint8)
    if p.occluder_open_px > 0 and raised.any():
        k = 2 * p.occluder_open_px + 1
        raised = cv2.morphologyEx(raised, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return raised


def _disk(height: np.ndarray, origin: tuple[int, int], u: float, v: float, radius_px: float) -> np.ndarray:
    """height(창 좌표, 창의 왼쪽 위가 영상 픽셀 origin=(x0, y0))에서 중심 (u, v) 반지름 radius_px 원 안의 값."""
    x0, y0 = origin
    h, w = height.shape
    r = max(float(radius_px), 0.5)
    c0, c1 = max(int(np.floor(u - r)) - x0, 0), min(int(np.ceil(u + r)) - x0 + 1, w)
    r0, r1 = max(int(np.floor(v - r)) - y0, 0), min(int(np.ceil(v + r)) - y0 + 1, h)
    if c1 <= c0 or r1 <= r0:
        return np.empty(0, np.float32)
    ys, xs = np.ogrid[r0:r1, c0:c1]
    inside = (xs + x0 - u) ** 2 + (ys + y0 - v) ** 2 <= r * r
    return height[r0:r1, c0:c1][inside]


def _valid(values: np.ndarray, p: DepthParams) -> np.ndarray | None:
    ok = values[np.isfinite(values)]
    if len(ok) < p.sample_min_count or len(ok) < p.valid_min_ratio * len(values):
        return None
    return ok


def stone_height(height: np.ndarray, origin: tuple[int, int], u: float, v: float, diameter_px: float,
                 p: DepthParams) -> float | None:
    """공깃돌 윗면 높이 [m]. 중심 원 안 유효 depth가 모자라면 None."""
    ok = _valid(_disk(height, origin, u, v, 0.5 * diameter_px * p.sample_ratio), p)
    return None if ok is None else float(np.median(ok))


@dataclass(frozen=True)
class CapDepth:
    height: float              # 안쪽 원의 높은 쪽 분위 높이 [m] (빈 뚜껑 ≈ 바닥, 채워진 뚜껑 ≈ 돌 윗면)
    filled: bool


def cap_fill(height: np.ndarray, origin: tuple[int, int], u: float, v: float, diameter_px: float,
             inner_diameter_ratio: float, floor_m: float, rim_m: float, p: DepthParams) -> CapDepth | None:
    """뚜껑 안이 채워졌는지 depth로 본다. height는 벨트면 기준이다.

    floor_m은 벨트 → 뚜껑 바닥 윗면, rim_m은 벨트 → 테두리 윗면. 안에 놓인 돌은 테두리보다 낮으므로
    테두리 + fill_height_m보다 높은 픽셀이 뚜껑 위에 foreign_max_ratio 넘게 있으면(그리퍼·손) None이다.
    안쪽 원의 유효 depth가 모자라도 None.
    """
    over = _disk(height, origin, u, v, 0.5 * diameter_px)
    seen = over[np.isfinite(over)]
    if len(seen) and np.count_nonzero(seen > rim_m + p.fill_height_m) > p.foreign_max_ratio * len(seen):
        return None
    ok = _valid(_disk(height, origin, u, v, 0.5 * diameter_px * inner_diameter_ratio * p.interior_ratio), p)
    if ok is None:
        return None
    raised = float(np.quantile(ok, 1.0 - p.fill_min_ratio))
    return CapDepth(raised, raised >= floor_m + p.fill_height_m)


@dataclass(frozen=True)
class PlaneFit:
    plane: Plane
    rms_m: float               # 인라이어의 평면 수직 거리 RMS
    inlier_ratio: float
    count: int                 # 맞춤에 쓴 점 수


def fit_plane(points: np.ndarray, *, inlier_tol_m: float = 0.003, iterations: int = 200,
              sample_max: int = 20000, seed: int = 0) -> PlaneFit:
    """robot_base 점 (N, 3)에 평면을 맞춘다. RANSAC으로 대상물·가장자리를 빼고 인라이어를 최소제곱한다.

    법선은 +z를 향하게 한다. 점이 모자라거나 한 직선에 놓이면 ValueError.
    """
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 50 or not np.isfinite(pts).all():
        raise ValueError('plane fit needs at least 50 finite points')
    rng = np.random.default_rng(seed)
    sub = pts if len(pts) <= sample_max else pts[rng.choice(len(pts), sample_max, replace=False)]
    best = None
    for _ in range(iterations):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        inliers = np.abs((sub - a) @ n) <= inlier_tol_m
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < 50:
        raise ValueError('plane fit found no consistent plane')
    use = sub[best]
    for _ in range(2):                              # 전체 점에서 인라이어를 다시 골라 다듬는다
        centroid = use.mean(axis=0)
        n = np.linalg.svd(use - centroid, full_matrices=False)[2][-1]
        if n[2] < 0:
            n = -n
        dist = (pts - centroid) @ n
        keep = np.abs(dist) <= inlier_tol_m
        if keep.sum() < 50:
            raise ValueError('plane fit found no consistent plane')
        use = pts[keep]
    centroid = use.mean(axis=0)
    n = np.linalg.svd(use - centroid, full_matrices=False)[2][-1]
    if n[2] < 0:
        n = -n
    resid = (use - centroid) @ n
    return PlaneFit(Plane(n, float(n @ centroid)), float(np.sqrt(np.mean(resid ** 2))),
                    float(len(use) / len(pts)), int(len(use)))


def plane_delta(fit: Plane, ref: Plane, x: float, y: float) -> tuple[float, float]:
    """(x, y)에서 높이 차 fit − ref [m], 두 법선 사이 각 [rad]."""
    cos = float(np.clip(fit.normal @ ref.normal, -1.0, 1.0))
    return fit.height_at(x, y) - ref.height_at(x, y), float(np.arccos(cos))


__all__ = ['DEPTH_16U_UNIT_M', 'FUSION_COLOR', 'FUSION_EITHER', 'DepthParams', 'decode_depth', 'DepthBuffer',
           'DepthProjector', 'occluder_mask', 'stone_height', 'CapDepth', 'cap_fill', 'PlaneFit', 'fit_plane',
           'plane_delta']
