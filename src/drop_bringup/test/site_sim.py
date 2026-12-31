"""현장 배치를 흉내 내는 시험용 세계: 벨트·뚜껑·매트의 공깃돌·카메라 검출, (선택) 가상 E0509 드라이버와 그리퍼.

파이프라인의 노드는 모두 실제 코드로 띄우고 이 세계만 바꿔 끼운다. 공깃돌은 손가락이 돌보다 넓게 벌어진 순간의 TCP
위치에서 떨어지고, 그때 뚜껑이 그 아래 있어야 들어간다. 벨트는 2026-11-14 현장처럼 40 mm마다 ±4 mm/s로 맥동한다.
실제 하드웨어 측정이 아니다.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), *[os.pardir] * 2, 'robot_control', 'test'))
from fakes.resident import FakeResidentController  # noqa: E402

LINE_Y, RIM_Z = 0.090, 0.083
STONE_TOP_Z = -0.0176
VIEW_X = (0.48, 0.80)
LAP_M = 0.62
STONE_PULSE, DROP_PULSE = 661, 610       # 쥔 위치, 돌이 빠지는 위치
FALL_S = 0.16
INSIDE_R_M = 0.0065                      # 뚜껑 안에 들어가는 중심 차


class Steady:
    def steady_now(self) -> float:
        return time.monotonic()


class SiteWorld:
    """시각은 모두 ROS 시각과 같은 `time.time()`이다."""

    def __init__(self, speed_mps: float = 0.045, stones=((0.62, -0.05), (0.60, 0.047), (0.66, -0.09))):
        self.v = float(speed_mps)
        self.t0 = time.time()
        self.stones = [list(s) for s in stones]     # 매트 위(가운데 것은 매트 밖 오검출)
        self.arm = np.array([0.67, 0.16, 0.2844])
        self._seg = None
        self.held: int | None = None
        self.robot_state: int | None = None         # 보호정지 등. None = 움직임에 따라 1·2
        self.drops: list[dict] = []                 # {'t', 'dx', 'dy', 'inside'}
        self.gripper = FakeResidentController(Steady(), rtt_s=0.2, write_effect_s=0.1, pulse_rate=150.0,
                                              present_pulse=600)
        self.lock = threading.RLock()

    # ------------------------------------------------------------ 벨트
    def travelled(self, t: float) -> float:
        s = self.v * (t - self.t0)
        return s + 0.004 / self.v * 0.04 / (2 * math.pi) * math.sin(2 * math.pi * s / 0.04)

    def cap(self, t: float):
        """(바퀴, x)."""
        s = self.travelled(t) + 0.10
        lap = math.floor(s / LAP_M)
        return lap, VIEW_X[0] + s - lap * LAP_M

    def cap_arrival(self, x: float, near: float) -> float:
        """near 근처에서 뚜껑 중심이 x를 지나는 시각."""
        ts = np.arange(near - 3.0, near + 3.0, 0.002)
        return float(ts[int(np.argmin([abs(self.cap(t)[1] - x) for t in ts]))])

    # ------------------------------------------------------------ 팔
    def move(self, goal, v: float, a: float) -> None:
        with self.lock:
            start = self.tcp()
            d = float(np.linalg.norm(np.asarray(goal) - start))
            dur = 2 * math.sqrt(d / a) if d <= v * v / a else d / v + v / a
            self._seg = (time.time() + 0.03, max(dur, 1e-3), start, np.asarray(goal, float), v, a, d)

    def stop(self) -> None:
        with self.lock:
            self.arm, self._seg = self.tcp(), None

    def tcp(self):
        with self.lock:
            if self._seg is None:
                return self.arm.copy()
            t0, dur, p0, p1, v, a, d = self._seg
            t = time.time() - t0
            if t >= dur:
                self.arm, self._seg = p1.copy(), None
                return self.arm.copy()
            if t <= 0 or d < 1e-9:
                return p0.copy()
            half = dur / 2
            tau = t if t <= half else dur - t
            ramp = min(v / a, half)
            s = 0.5 * a * tau * tau if tau <= ramp else 0.5 * a * ramp * ramp + v * (tau - ramp)
            return p0 + (p1 - p0) * ((s if t <= half else d - s) / d)

    @property
    def moving(self) -> bool:
        with self.lock:
            self.tcp()
            return self._seg is not None

    # ------------------------------------------------------------ 그리퍼와 공깃돌
    def step(self) -> None:
        with self.lock:
            g, tcp = self.gripper, self.tcp()
            pulse = g.pulse_at(time.monotonic())
            if self.held is None:
                near = [i for i, s in enumerate(self.stones) if math.dist(s, tcp[:2]) < 0.006
                        and abs(tcp[2] - (STONE_TOP_Z + 0.162)) < 0.004]
                g.stone_pulse = STONE_PULSE if near else None
                if near and pulse >= STONE_PULSE:
                    self.held = near[0]
            elif pulse <= DROP_PULSE:
                i, self.held = self.held, None
                g.stone_pulse = None
                t = time.time() + FALL_S
                x = self.cap(t)[1]
                over_belt = abs(tcp[1] - LINE_Y) < 0.03
                if over_belt:
                    dx, dy = tcp[0] - x, tcp[1] - LINE_Y
                    self.drops.append({'t': t, 'dx': dx, 'dy': dy, 'inside': math.hypot(dx, dy) <= INSIDE_R_M,
                                       'lap': self.cap(t)[0]})
                    self.stones[i] = [9.0, 9.0]
                else:
                    self.stones[i] = [float(tcp[0]), float(tcp[1])]

    def cap_view(self, t: float):
        """카메라에 보이는 뚜껑 (x, 공깃돌이 안에 있음) 또는 None. 그리퍼가 위에 있으면 가린다."""
        lap, x = self.cap(t)
        tcp = self.tcp()
        if not VIEW_X[0] <= x <= VIEW_X[1] or math.dist((x, LINE_Y), tcp[:2]) < 0.035:
            return None
        return x, any(d['inside'] and d['lap'] == lap and t >= d['t'] for d in self.drops)


def make_vision(world: SiteWorld, node):
    """`vision_node` 자리: objects/detections 30 Hz, heartbeat, DetectObjects, VerifyDrop(실제 판정식)."""
    from drop_interfaces.msg import Heartbeat, ObjectDetection, ObjectDetectionArray
    from drop_interfaces.srv import DetectObjects, VerifyDrop
    from geometry_msgs.msg import Point
    from lifecycle_msgs.msg import State
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    from vision.verifier import PASSAGE_VERDICTS, judge_passage
    det_pub = node.create_publisher(ObjectDetectionArray, 'objects/detections', 5)
    hb_pub = node.create_publisher(Heartbeat, 'system/heartbeat', 10)
    flags: list[tuple] = []
    rng = np.random.default_rng(3)
    D = ObjectDetection
    var = 0.0003 ** 2
    count = [0]

    def det(i, region, cls, x, y, z, inside=False):
        return D(detection_id=i, region=region, object_class=cls, confidence=0.95, position=Point(x=x, y=y, z=z),
                 position_cov=[var, 0., 0., 0., var, 0., 0., 0., 0.], position_valid=True, stone_inside=inside,
                 stone_inside_valid=cls == D.CLASS_CAP)

    def stones():
        return [det(i, D.REGION_MAT, D.CLASS_STONE, float(s[0]), float(s[1]), STONE_TOP_Z)
                for i, s in enumerate(world.stones) if i != world.held and s[0] < 1.0]

    def frame():
        now = node.get_clock().now()
        t = now.nanoseconds * 1e-9
        msg = ObjectDetectionArray(calibration_id='site-sim')
        msg.header.stamp, msg.header.frame_id = now.to_msg(), 'robot_base'
        msg.detections = stones()
        seen = world.cap_view(t)
        if seen is not None:
            n = rng.normal(0.0, 0.0003, 2)
            msg.detections.append(det(50, D.REGION_BELT, D.CLASS_CAP, seen[0] + n[0], LINE_Y + n[1], RIM_Z, seen[1]))
            flags.append((t, seen[0], seen[1], True))
        det_pub.publish(msg)

    def beat():
        count[0] += 1
        m = Heartbeat(node_name='vision_node', lifecycle_state=State.PRIMARY_STATE_ACTIVE, seq=count[0])
        m.header.stamp = node.get_clock().now().to_msg()
        hb_pub.publish(m)

    def detect(req, res):
        res.detections = stones() if req.object_class == D.CLASS_STONE else []
        res.position_std = [0.0003] * len(res.detections)
        res.result = res.OK if len(res.detections) >= req.min_count else res.FAILED
        return res

    def verify(req, res):
        t = req.release_time.sec + req.release_time.nanosec * 1e-9
        while time.time() < t + 6.0:
            time.sleep(0.05)
        out = judge_passage(flags, t, req.x_min)
        res.result, res.verdict = res.OK, PASSAGE_VERDICTS[out['result']]
        return res
    slow, beats = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
    node.create_timer(1 / 30., frame)
    node.create_timer(0.1, beat, callback_group=beats)
    node.create_service(DetectObjects, 'vision/detect_objects', detect, callback_group=slow)
    node.create_service(VerifyDrop, 'vision/verify_drop', verify, callback_group=slow)


def make_driver(world: SiteWorld, node, ns: str = '/dsr01'):
    """`doosan-robot2` 드라이버의 서비스 모양(dsr_msgs2 형식)."""
    from dsr_msgs2 import srv
    from fakes.dsr import encode_register_value
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    from std_msgs.msg import Float64MultiArray
    group = MutuallyExclusiveCallbackGroup()         # 실제 드라이버처럼 한 번에 하나씩 처리한다
    zero = [0]

    def serve(typ, name, fn):
        def cb(req, res):
            res.success = True
            fn(req, res)
            return res
        node.create_service(getattr(srv, typ), f'{ns}/{name}', cb, callback_group=group)

    def posx(_req, res):
        zero[0] += 1
        p = world.tcp() * 1000.0
        data = [0.0] * 7 if zero[0] % 40 == 0 else [*map(float, p), 0.0, 180.0, 0.0, 2.0]   # 가끔 모두 0인 응답
        res.task_pos_info = [Float64MultiArray(data=data)]

    def ikin(req, res):
        far = math.hypot(req.pos[0], req.pos[1]) > 715.0        # 멀면 팔이 펴진다
        res.conv_posj = [10.0, 20.0, 5.0 if far else 60.0, 0.0, 90.0, 0.0]

    def move_line(req, res):
        assert req.sync_type == 1 and req.ref == 0 and req.mode == 0
        world.move([v / 1000.0 for v in req.pos[:3]], req.vel[0] / 1000.0, req.acc[0] / 1000.0)

    def setr(req, res):
        world.gripper.set(int(req.address), (int(req.value) >> 24) & 255)

    def getr(req, res):
        res.value = encode_register_value(world.gripper.get(int(req.address)))
    serve('GetRobotState', 'system/get_robot_state',
          lambda _q, r: setattr(r, 'robot_state', world.robot_state or (2 if world.moving else 1)))
    serve('GetRobotMode', 'system/get_robot_mode', lambda _q, r: setattr(r, 'robot_mode', 1))
    serve('GetCurrentPosx', 'aux_control/get_current_posx', posx)
    serve('Ikin', 'motion/ikin', ikin)
    serve('MoveLine', 'motion/move_line', move_line)
    serve('MoveStop', 'motion/move_stop', lambda _q, _r: world.stop())
    serve('SetOutputRegisterInt', 'plc/set_output_register_int', setr)
    serve('GetOutputRegisterInt', 'plc/get_output_register_int', getr)
    serve('DrlStart', 'drl/drl_start', lambda q, _r: world.gripper.drl_start(q.code))
    serve('GetDrlState', 'drl/get_drl_state', lambda _q, r: setattr(r, 'drl_state', 0 if world.gripper.running else 3))


class SiteSim:
    """세계와 노드를 자기 executor 스레드에서 돌린다."""

    def __init__(self, context, world: SiteWorld, driver: bool):
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        self.world = world
        self.nodes = [rclpy.create_node('site_vision', context=context)]
        make_vision(world, self.nodes[0])
        if driver:
            self.nodes.append(rclpy.create_node('site_driver', context=context))
            make_driver(world, self.nodes[1])
        self.executor = MultiThreadedExecutor(num_threads=5, context=context)
        for n in self.nodes:
            self.executor.add_node(n)
        self._run = True
        self._threads = [threading.Thread(target=self.executor.spin, daemon=True),
                         threading.Thread(target=self._physics, daemon=True)]
        for t in self._threads:
            t.start()

    def _physics(self):
        while self._run:
            self.world.step()
            time.sleep(0.005)

    def close(self):
        self._run = False
        self.executor.shutdown(timeout_sec=1.0)
        for n in self.nodes:
            n.destroy_node()
