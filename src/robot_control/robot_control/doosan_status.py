"""로봇·그리퍼 상태를 뒤에서 읽어 두는 감시 스레드. ROS와 무관하다(client·transport는 주입).

`robot/status`와 heartbeat 타이머는 여기 저장한 마지막 값만 쓴다. 드라이버 서비스가 늦어도 heartbeat가 끊기지 않고
(감시 노드는 0.3 s 끊기면 정지시킨다), 개방 트리거 직전에는 `quiet(True)`로 읽기를 멈춰 트리거가 밀리지 않게 한다.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace

import numpy as np

from .dsr_register_io import DsrError
from .gripper_adapter import MODBUS, GripperError
from .motion_adapter import MotionError, pose_doosan_to_si

READY_STATES = frozenset({1, 2})                    # STANDBY, MOVING
# SAFE_OFF, SAFE_STOP, EMERGENCY_STOP, SAFE_STOP2, SAFE_OFF2 (dsr_msgs2/srv/GetRobotState)
PROTECTIVE_STATES = frozenset({3, 5, 6, 9, 10})
MODE_AUTONOMOUS = 1


@dataclass(frozen=True)
class DoosanStatus:
    connected: bool = False
    ready: bool = False
    protective_stop: bool = False
    position_m: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    quat_xyzw: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    gripper_alive: bool = False
    gripper_error_bits: int = 0


class DoosanStatusMonitor:
    def __init__(self, client, transport, period_s: float = 0.1, lost_s: float = 1.0, gripper_stall_s: float = 4.0,
                 clock=time.monotonic):
        self.client, self.transport = client, transport
        self.period_s, self.lost_s, self.gripper_stall_s = float(period_s), float(lost_s), float(gripper_stall_s)
        self._clock = clock
        self._status = DoosanStatus()
        self._t_ok: float | None = None
        self._counter: int | None = None
        self._t_counter: float | None = None
        self._quiet = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name='doosan_status', daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def quiet(self, on: bool) -> None:
        (self._quiet.set if on else self._quiet.clear)()

    def latest(self) -> DoosanStatus:
        s = self._status
        lost = self._t_ok is None or self._clock() - self._t_ok > self.lost_s
        return replace(s, connected=False, ready=False) if lost else s

    def poll(self) -> None:
        """한 번 읽는다. 로봇 읽기가 실패하면 마지막 값을 두고, `lost_s` 넘게 실패하면 끊긴 것으로 본다."""
        try:
            state, mode = int(self.client.robot_state()), int(self.client.robot_mode())
            pos, quat = pose_doosan_to_si(self.client.current_posx())
        except (DsrError, MotionError):
            return
        now = self._clock()
        alive, bits = False, self._status.gripper_error_bits
        try:
            counter = int(self.transport.read_loop_counter())
            bits = int(self.transport.read_register(MODBUS.hardware_error_status))
            if counter != self._counter:
                self._counter, self._t_counter = counter, now
            alive = now - self._t_counter <= self.gripper_stall_s
        except (DsrError, GripperError):
            alive = self._t_counter is not None and now - self._t_counter <= self.gripper_stall_s
        self._status = DoosanStatus(True, state in READY_STATES and mode == MODE_AUTONOMOUS, state in PROTECTIVE_STATES,
                                    np.asarray(pos, dtype=float), np.asarray(quat, dtype=float), alive, bits)
        self._t_ok = now

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            if not self._quiet.is_set():
                self.poll()
