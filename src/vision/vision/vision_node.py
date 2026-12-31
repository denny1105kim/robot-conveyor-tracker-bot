"""Lifecycle/DDS wrapper around the pure frame pipeline and stable window.

Only the most recently received frame is retained while processing is busy.
Calibration and all distances remain in robot_base SI coordinates.

depth_topic을 주면 컬러에 정렬된 depth를 함께 받아 같은 노출의 컬러와 짝지어 pipeline에 넘긴다
(높이, 가림 마스크, 뚜껑 안 판정). 짝이 없거나 depth가 깨졌으면 그 프레임은 컬러만으로 처리하고
heartbeat detail에 DEPTH_UNPAIRED / DEPTH_INVALID를 남긴다. depth_topic이 비면 컬러만 쓴다.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from drop_interfaces.msg import Heartbeat, ObjectDetection, ObjectDetectionArray
from drop_interfaces.srv import DetectObjects, VerifyDrop
from geometry_msgs.msg import Point
from lifecycle_msgs.msg import State
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.event_handler import PublisherEventCallbacks, SubscriptionEventCallbacks
from rclpy.executors import MultiThreadedExecutor
from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Header

from .depth import DepthBuffer, DepthParams, DepthProjector, decode_depth
from .detector import Roi, REGION_MAT, REGION_BELT, ColorModel, DetectParams, InsideParams
from calibration.repo_paths import resolve_path

from .geometry_files import load_geometry
from .localizer import HeightParams
from .node_shutdown import ShutdownGuard
from .pipeline import CROP_MARGIN_PX, DepthView, SceneConfig, process_frame
from .stable_window import DetectionWindow, WindowParams
from .verifier import PASSAGE_VERDICTS, judge_passage

CAP_HISTORY = 3000          # 투입 판정용 뚜껑 표시. 30 Hz에서 100 s
VERIFY_WINDOW_S = 6.0       # 해제 뒤 이 시간까지 센다. 한 바퀴(11 s 이상)를 넘기면 같은 뚜껑이 다시 온다
VERIFY_ENOUGH_FRAMES = 20   # 이만큼 보였으면 창이 끝나기 전에 답한다


def qos(depth):
    return QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.VOLATILE)


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def detection_msg(index, detection):
    b = detection.blob
    return ObjectDetection(detection_id=index, region=b.region, object_class=b.object_class,
        u=b.u, v=b.v, diameter_px=b.diameter_px, confidence=b.confidence,
        center_cov_px=list(b.center_cov_px), position=Point(x=detection.position[0],
            y=detection.position[1], z=detection.position[2]),
        position_cov=list(detection.position_cov), position_valid=detection.position_valid,
        occluded_partial=b.occluded_partial, stone_inside=detection.stone_inside,
        stone_inside_valid=detection.stone_inside_valid, height_m=detection.height,
        height_valid=detection.height_valid)


class VisionNode(LifecycleNode):
    def __init__(self, **kwargs):
        super().__init__('vision_node', **kwargs)
        # Installed ROS YAML supplies defaults; CLI and launch overrides retain priority.
        config = Path(get_package_share_directory('vision')) / 'config' / 'vision.yaml'
        defaults = yaml.safe_load(config.read_text())['vision_node']['ros__parameters']
        for key, value in defaults.items():
            if key == 'detector_config_file' and not value:
                value = str(config.with_name('detector.yaml'))
            self.declare_parameter(key, value)
        self.active = False
        self.state_id = State.PRIMARY_STATE_UNCONFIGURED
        self._condition = threading.Condition()
        self._pending = None
        self._cap_flags = deque(maxlen=CAP_HISTORY)      # (stamp, x, stone_inside, stone_inside_valid)
        self._last_frame = None
        self._processing_error = ''
        self._window = DetectionWindow(self.value('window_horizon_s'))
        self._image_seq = 0
        self._heartbeat_seq = 0
        self._geometry = None
        self._generation = 0
        self._scene = SceneConfig()
        self._window_params = WindowParams()
        # depth는 구독 여부만 생성 때 정하고(image_topic과 같다) 임계값은 configure 때 읽는다
        self._depth_enabled = bool(self.value('depth_topic'))
        self._depth_buffer = DepthBuffer(0)
        self._depth_params = DepthParams()
        self._depth_wait_s = 0.
        self._depth_alive_s = 0.
        self._last_depth = None
        self._projector = None
        self._pending_at = 0.
        self._depth_status = ''
        self._steady = Clock(clock_type=ClockType.STEADY_TIME)
        self._receive_group = MutuallyExclusiveCallbackGroup()
        self._verify_group = MutuallyExclusiveCallbackGroup()
        self._service_group = MutuallyExclusiveCallbackGroup()
        self._heartbeat_group = MutuallyExclusiveCallbackGroup()
        self._depth_group = MutuallyExclusiveCallbackGroup()
        self._det_pub = self.create_publisher(ObjectDetectionArray, 'objects/detections', qos(5),
            event_callbacks=PublisherEventCallbacks(use_default_callbacks=False))
        self._hb_pub = self.create_publisher(Heartbeat, 'system/heartbeat', qos(1),
            event_callbacks=PublisherEventCallbacks(use_default_callbacks=False))
        self.create_subscription(Image, self.value('image_topic'), self._receive, qos(1),
            callback_group=self._receive_group,
            event_callbacks=SubscriptionEventCallbacks(use_default_callbacks=False))
        if self._depth_enabled:
            self.create_subscription(Image, self.value('depth_topic'), self._receive_depth, qos(1),
                callback_group=self._depth_group,
                event_callbacks=SubscriptionEventCallbacks(use_default_callbacks=False))
        self.create_service(DetectObjects, 'vision/detect_objects', self._detect,
                            callback_group=self._service_group)
        self.create_service(VerifyDrop, 'vision/verify_drop', self._verify, callback_group=self._verify_group)
        self.create_timer(.1, self._heartbeat, callback_group=self._heartbeat_group, clock=self._steady)
        # 영상 처리는 전용 스레드가 새 프레임을 기다렸다가 한다. 짧은 주기 타이머로 확인하면 executor가 쉬지 못한다
        self._closing = False
        self._worker = threading.Thread(target=self._work, name='vision_process', daemon=True)
        self._worker.start()

    def _work(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closing or self._pending is not None, timeout=.5)
                if self._closing:
                    return
                waiting = self._pending
            if waiting is None:
                continue
            try:
                self._process()
            except Exception:
                if not self.context.ok():             # 종료 중: 발행할 context가 닫혔다
                    return
                raise
            if self._pending is waiting:              # 짝이 될 depth를 기다리는 중
                time.sleep(.002)

    def destroy_node(self):
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._worker.join(timeout=2.)
        return super().destroy_node()

    def value(self, key):
        return self.get_parameter(key).value

    def on_configure(self, state):
        try:
            # 상대 경로는 저장소 루트 기준
            detector_path = resolve_path(self.value('detector_config_file')) or str(
                Path(get_package_share_directory('vision')) / 'config' / 'detector.yaml')
            detector = yaml.safe_load(Path(detector_path).read_text())
            def roi(key, region):
                coords = detector.get(key, [])
                if not coords:
                    return None
                if len(coords) < 6 or len(coords) % 2 or not np.isfinite(coords).all():
                    raise ValueError(f'{key}: expected finite polygon coordinate pairs')
                return Roi(region, tuple(zip(coords[::2], coords[1::2])))
            def color(key):
                values = dict(detector[key])
                for old, new in (('circularity_min_ratio', 'circularity_min'),
                                 ('ring_coverage_min_ratio', 'ring_coverage_min')):
                    if old in values:
                        values[new] = values.pop(old)
                for name in ('hsv_lo', 'hsv_hi'):
                    if name in values:
                        values[name] = tuple(values[name])
                return ColorModel(**values)
            self._scene = SceneConfig(mat_roi=roi('mat_roi_px', REGION_MAT),
                belt_roi=roi('belt_roi_px', REGION_BELT), classes={1: color('stone'), 2: color('cap')},
                detect=DetectParams(**detector['detect']),
                inside=InsideParams(inner_diameter_ratio=detector['inner_diameter_ratio']),
                crop_margin_px=CROP_MARGIN_PX)          # 실시간 경로만 ROI를 잘라 계산
            self._window_params = WindowParams(std_max_m=self.value('window_std_max_m'),
                std_max_px=detector['window']['std_max_px'],
                presence_min_ratio=self.value('presence_min_ratio'), gate_m=self.value('gate_m'),
                gate_px=detector['window']['gate_px'], span_tol_s=self.value('span_tol_s'))
            self._geometry = self._load_geometry()
            if self.value('frame_timeout_s') <= 0 or self.value('window_horizon_s') <= 0:
                raise ValueError('timeouts and window horizon must be positive')
            if self.value('depth_sync_tol_s') < 0 or self.value('depth_wait_s') < 0:
                raise ValueError('depth sync tolerance and wait must be nonnegative')
            self._depth_params = DepthParams.from_parameters(self.value)
            self._depth_buffer = DepthBuffer(round(self.value('depth_sync_tol_s') * 1e9))
            self._depth_wait_s = self.value('depth_wait_s')
            self._depth_alive_s = self.value('frame_timeout_s')
            self._projector = None                    # 보정이 바뀌면 광선 격자를 다시 만든다
            self._window = DetectionWindow(self.value('window_horizon_s'))
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            self.get_logger().error(f'vision configuration: {exc}')
            return TransitionCallbackReturn.FAILURE
        self.state_id = State.PRIMARY_STATE_INACTIVE
        return TransitionCallbackReturn.SUCCESS

    def _load_geometry(self):
        return load_geometry(self.value('calibration_file'), self.value('mat_plane_file'),
                             self.value('belt_plane_file'),
                             HeightParams(self.value('h_stone_offset_m'), self.value('h_rim_m'),
                                          self.value('floor_thickness_m')))

    def on_activate(self, state):
        with self._condition:
            self._generation += 1
            self._window.clear()
            self._cap_flags.clear()
            self._pending = None
            self._depth_buffer.clear()
            self._last_depth = None
            self._depth_status = ''
            self._last_frame = time.monotonic()
            self._processing_error = ''
            self.active = True
            self.state_id = State.PRIMARY_STATE_ACTIVE
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state):
        with self._condition:
            self._generation += 1
            self.active = False
            self.state_id = State.PRIMARY_STATE_INACTIVE
            self._pending = None
            self._depth_buffer.clear()
            self._window.clear()
            self._condition.notify_all()
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state):
        self.on_deactivate(state)
        self._geometry = None
        self._projector = None
        self.state_id = State.PRIMARY_STATE_UNCONFIGURED
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state):
        self.on_deactivate(state)
        self.state_id = State.PRIMARY_STATE_FINALIZED
        return TransitionCallbackReturn.SUCCESS

    def _receive(self, msg):
        with self._condition:
            if self.active:
                self._last_frame = time.monotonic()
                if self._pending is None:
                    self._pending_at = self._last_frame   # depth 대기는 처리 못 한 첫 프레임부터 센다
                self._pending = msg
                self._condition.notify_all()

    def _receive_depth(self, msg):
        with self._condition:
            if self.active:
                self._depth_buffer.push(stamp_ns(msg.header.stamp), msg)
                self._last_depth = time.monotonic()

    def _depth_view(self, depth_msg, shape):
        """짝지은 depth 메시지 → (DepthView 또는 None, 상태 문자열). depth 문제로 컬러 프레임을 버리지 않는다."""
        if not self._depth_enabled or self._geometry is None:
            return None, ''                           # 보정이 없으면 높이를 정의할 수 없다
        if depth_msg is None:
            return None, 'DEPTH_UNPAIRED'
        try:
            depth_m = decode_depth(depth_msg.data, depth_msg.height, depth_msg.width, depth_msg.step,
                                   depth_msg.encoding, bool(depth_msg.is_bigendian))
            if depth_m.shape != tuple(shape[:2]):
                raise ValueError(f'depth {depth_m.shape[1]}x{depth_m.shape[0]} is not aligned to color '
                                 f'{shape[1]}x{shape[0]}')
            if self._projector is None or self._projector.shape != depth_m.shape:
                self._projector = DepthProjector(self._geometry.cam, self._geometry.T_base_cam, depth_m.shape)
        except ValueError as exc:
            return None, f'DEPTH_INVALID: {exc}'
        return DepthView(depth_m, self._projector, self._depth_params), ''

    def _process(self):
        with self._condition:
            if not self.active or self._pending is None:
                return
            depth_msg = None
            if self._depth_enabled and self._geometry is not None:
                depth_msg = self._depth_buffer.match(stamp_ns(self._pending.header.stamp))
                now = time.monotonic()
                # depth가 오고 있을 때만 같은 노출의 depth를 잠깐 기다린다(끊긴 depth 때문에 매 프레임 늦지 않게)
                if (depth_msg is None and self._last_depth is not None
                        and now - self._last_depth < self._depth_alive_s
                        and now - self._pending_at < self._depth_wait_s):
                    return
            msg, self._pending = self._pending, None
            generation = self._generation
        try:
            if (msg.encoding not in ('bgr8', 'rgb8') or msg.height <= 0
                    or msg.width <= 0 or msg.step < msg.width * 3):
                raise ValueError('expected bgr8/rgb8 image with valid row stride')
            if len(msg.data) != msg.height * msg.step:
                raise ValueError('image data size does not match dimensions/stride')
            rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
            image = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
            if msg.encoding == 'rgb8':
                image = image[:, :, ::-1].copy()
            depth, depth_status = self._depth_view(depth_msg, image.shape)
            dets = process_frame(image, self._scene, self._geometry, None, depth)
        except (ValueError, TypeError) as exc:
            with self._condition:
                self._processing_error = f'FRAME_INVALID: {exc}'
            return
        with self._condition:
            if not self.active or generation != self._generation:
                return
            self._processing_error = ''
            self._depth_status = depth_status
            self._image_seq += 1
            self._window.add(stamp_s(msg.header.stamp), dets)
            self._cap_flags.extend(
                (stamp_s(msg.header.stamp), d.position[0], bool(d.stone_inside), bool(d.stone_inside_valid))
                for d in dets if d.blob.object_class == ObjectDetection.CLASS_CAP
                and d.blob.region == REGION_BELT and d.position_valid)
            self._det_pub.publish(ObjectDetectionArray(
                header=Header(stamp=msg.header.stamp, frame_id='robot_base'), image_seq=self._image_seq,
                calibration_id=self._geometry.calibration_id if self._geometry else '',
                detections=[detection_msg(i, d) for i, d in enumerate(dets)]))
            self._condition.notify_all()

    def _detect(self, req, res):
        deadline = stamp_s(req.deadline)
        with self._condition:
            while True:
                if not self.active:
                    res.result, res.reason_code = res.PRECONDITION, 'NODE_INACTIVE'
                    return res
                now = self.get_clock().now().nanoseconds * 1e-9
                if deadline > 0 and now >= deadline:
                    res.result, res.reason_code = res.TIMEOUT, 'DEADLINE'
                    return res
                if (not np.isfinite(req.stable_window) or req.stable_window <= 0
                        or req.stable_window > self.value('window_horizon_s') or req.min_count < 1):
                    res.result, res.reason_code = res.PRECONDITION, 'INVALID_REQUEST'
                    return res
                result = self._window.evaluate(req.region, req.object_class, req.min_count,
                                               req.stable_window, self._window_params)
                if result is not None:
                    if deadline > 0 and self.get_clock().now().nanoseconds * 1e-9 >= deadline:
                        res.result, res.reason_code = res.TIMEOUT, 'DEADLINE'
                        return res
                    res.result, res.reason_code = result.result, result.reason_code
                    res.detections = [detection_msg(i, d) for i, d in enumerate(result.detections)]
                    res.position_std = list(result.position_std)
                    return res
                # Condition sleep releases the lock; bounded for ROS clock jumps and shutdown.
                if not self.context.ok():
                    res.result, res.reason_code = res.PRECONDITION, 'NODE_INACTIVE'
                    return res
                self._condition.wait(timeout=min(.1, max(0., deadline - now)) if deadline > 0 else .1)

    def _verify(self, req, res):
        """해제 뒤 그리퍼 아래를 벗어난 뚜껑에 공깃돌이 있는지 센다. release_time이 없으면 요청을 받은 때부터 센다."""
        deadline, release = stamp_s(req.deadline), stamp_s(req.release_time)
        with self._condition:
            release = release or self.get_clock().now().nanoseconds * 1e-9
            x_min = req.x_min if req.x_min != 0. else -np.inf
            while True:
                now = self.get_clock().now().nanoseconds * 1e-9
                if not self.active or not self.context.ok():
                    res.result, res.reason_code = res.PRECONDITION, 'NODE_INACTIVE'
                    return res
                if deadline > 0 and now >= deadline:
                    res.result, res.reason_code = res.TIMEOUT, 'DEADLINE'
                    return res
                verdict = judge_passage(self._cap_flags, release, x_min, window_s=VERIFY_WINDOW_S)
                seen = verdict['si_true'] + verdict['si_false']
                end = release + VERIFY_WINDOW_S
                if deadline > 0:
                    end = min(end, deadline - .2)
                if now >= end or (verdict['result'] != 'UNKNOWN' and seen >= VERIFY_ENOUGH_FRAMES):
                    res.result, res.verdict = res.OK, PASSAGE_VERDICTS[verdict['result']]
                    res.reason_code = f"{verdict['result']} {verdict['si_true']}/{seen}"
                    res.stone_inside = verdict['result'] == 'SUCCESS'
                    return res
                self._condition.wait(timeout=.1)

    def _heartbeat(self):
        with self._condition:
            self._heartbeat_seq += 1
            detail = self._processing_error or self._depth_status
            if self.active and (self._last_frame is None or
                    time.monotonic() - self._last_frame > self.value('frame_timeout_s')):
                detail = 'FRAME_STALE'
            # allocates only 0 (normal) and 100 (robot protective stop).
            # Camera diagnostics use detail until a vision error code is allocated.
            self._hb_pub.publish(Heartbeat(header=Header(stamp=self.get_clock().now().to_msg()),
                node_name=self.get_name(), lifecycle_state=self.state_id, seq=self._heartbeat_seq,
                error_code=0, detail=detail))


def main(args=None):
    guard = ShutdownGuard()            # rclpy.init 전
    rclpy.init(args=args)
    node = VisionNode()
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    try:
        executor.spin()
    except BaseException as exc:
        if not guard.is_shutdown(exc):
            raise
    finally:
        node.on_shutdown(None)
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
        guard.close()
