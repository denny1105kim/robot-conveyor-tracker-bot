"""depth 시험용 합성 depth(합성 조건). 픽셀 광선과 평면의 교차로 컬러 광축 거리 Z [m]를 만든다.

`vision.depth.DepthProjector`와 따로 계산한다(광선 방향으로 평면까지 나아가는 순방향 교차).
대상물은 영상의 원·사각형 안 픽셀이 보는 면을 더 높은 평면으로 바꿔 넣는다(옆면 시차는 넣지 않는다).
"""
import cv2
import numpy as np

from vision.localizer import Plane


def raised(plane: Plane, height_m: float) -> Plane:
    """plane을 robot_base +z로 height_m 올린 평면(localizer.select_plane과 같은 정의)."""
    return Plane(plane.normal, plane.offset + plane.normal[2] * height_m)


class DepthCanvas:
    def __init__(self, cam, T_base_cam, shape, plane: Plane):
        self.h, self.w = shape
        us, vs = np.meshgrid(np.arange(self.w, dtype=np.float64), np.arange(self.h, dtype=np.float64))
        xy = cv2.undistortPoints(np.stack([us.ravel(), vs.ravel()], 1).reshape(-1, 1, 2), cam.K, cam.dist)
        rays = np.concatenate([xy.reshape(-1, 2), np.ones((self.h * self.w, 1))], axis=1)   # 카메라 좌표, z = 1
        self._dirs = rays @ np.asarray(T_base_cam)[:3, :3].T
        self._origin = np.asarray(T_base_cam)[:3, 3]
        self._us, self._vs = us, vs
        self.z = self._plane_z(plane)

    def _plane_z(self, plane: Plane) -> np.ndarray:
        scale = (plane.offset - plane.normal @ self._origin) / (self._dirs @ plane.normal)
        return scale.reshape(self.h, self.w)          # 광선의 카메라 z 성분이 1이므로 나아간 배율 = Z

    def paint(self, mask: np.ndarray, plane: Plane) -> None:
        self.z[mask] = self._plane_z(plane)[mask]

    def disk_mask(self, u, v, diameter) -> np.ndarray:
        return (self._us - u) ** 2 + (self._vs - v) ** 2 <= (0.5 * diameter) ** 2

    def disk(self, u, v, diameter, plane: Plane) -> None:
        self.paint(self.disk_mask(u, v, diameter), plane)

    def rect(self, u0, v0, u1, v1, plane: Plane) -> None:
        self.paint((self._us >= u0) & (self._us <= u1) & (self._vs >= v0) & (self._vs <= v1), plane)

    def hole(self, mask: np.ndarray) -> None:
        self.z[mask] = np.nan

    def image(self, noise_sigma_m=0.0, rng=None) -> np.ndarray:
        z = self.z.copy()
        if noise_sigma_m > 0:
            z += (rng or np.random.default_rng(0)).normal(0.0, noise_sigma_m, z.shape)
        return z.astype(np.float32)

    def image_16u(self, **kw) -> np.ndarray:
        """16UC1(mm 정수, 0 = 무효)."""
        z = self.image(**kw)
        return np.where(np.isfinite(z), np.round(z * 1e3), 0).astype(np.uint16)
