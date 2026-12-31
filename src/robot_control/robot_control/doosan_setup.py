"""`backend:=doosan` 조립: 파라미터 → 드라이버 client·그리퍼 세션·상태 감시·backend."""
from __future__ import annotations

import time
from dataclasses import dataclass

from .doosan_backend import DoosanBackend, DoosanBackendCfg, DoosanInterceptTransport
from .doosan_status import MODE_AUTONOMOUS, DoosanStatusMonitor
from .dsr_motion_client import DsrMotionClient
from .dsr_register_io import ROBOT_STATE_STANDBY, DsrError, DsrRegisterIO, RosServiceCaller
from .gripper_adapter import GripperAdapter, GripperCfg, PulseTable
from .gripper_session import GripperSession
from .resident_transport import ResidentLoopTransport

# 노드가 선언하는 파라미터와 기본값. 음수·빈 배열은 미설정
DOOSAN_PARAMS = {
    'doosan.namespace': 'dsr01',
    'doosan.v_vertical_mps': -1.0,
    'doosan.a_vertical_mps2': -1.0,
    'doosan.reach_tol_m': 0.001,
    'doosan.workspace_min_m': [],
    'doosan.workspace_max_m': [],
    'doosan.j3_min_rad': -1.0,
    'gripper.table_pulse': [],
    'gripper.table_width_m': [],
    'gripper.current_ma': 150,
    'gripper.position_tolerance_pulse': 3,
    'gripper.grasp_stall_pulse': 3,
    'gripper.response_timeout_s': 8.0,
    'gripper.loop_timeout_s': 4.0,        # 지령을 실행하는 동안 생존 카운터가 멈춘다
    'gripper.check_firmware_version': True,
}


@dataclass
class DoosanConnection:
    backend: DoosanBackend
    transport: DoosanInterceptTransport
    session: GripperSession
    monitor: DoosanStatusMonitor
    caller: RosServiceCaller

    def close(self) -> None:
        self.monitor.close()
        self.caller.close()


def connect_doosan(param, skill_cfg, clock, side_xyz_m, cancel_requested, caller=None) -> DoosanConnection:
    """드라이버에 연결하고 그리퍼 상주 루프를 확인·기동한다. 실패하면 예외를 내고 연결을 남기지 않는다."""
    table = PulseTable.from_samples(list(zip(param('gripper.table_pulse') or [], param('gripper.table_width_m') or [])))
    if skill_cfg.travel_z_m is None:
        raise ValueError('travel_z_m 필요')
    close_pulse = int(param('close_pulse'))
    if close_pulse < 0:
        raise ValueError('close_pulse 필요')

    def positive(key):
        value = float(param(key))
        return value if value > 0.0 else None
    current = int(param('gripper.current_ma'))
    cfg = DoosanBackendCfg(
        v_mps=skill_cfg.move_v_mps, a_mps2=skill_cfg.move_a_mps2, reach_tol_m=float(param('doosan.reach_tol_m')),
        gripper_current_ma=current, v_vertical_mps=positive('doosan.v_vertical_mps'),
        a_vertical_mps2=positive('doosan.a_vertical_mps2'), j3_min_rad=positive('doosan.j3_min_rad'),
        workspace_min_m=tuple(param('doosan.workspace_min_m') or ()) or None,
        workspace_max_m=tuple(param('doosan.workspace_max_m') or ()) or None)
    ns = str(param('doosan.namespace'))
    caller = caller or RosServiceCaller()
    try:
        io = DsrRegisterIO(caller, ns)
        client = DsrMotionClient(caller, ns)
        prepare = getattr(caller, 'prepare', None)
        if prepare is not None:
            prepare({*io.services(), *client.services()})
        state, mode = client.robot_state(), client.robot_mode()
        if state != ROBOT_STATE_STANDBY or mode != MODE_AUTONOMOUS:
            raise DsrError('ROBOT_NOT_STANDBY', f'robot_state={state}, robot_mode={mode}')
        transport = ResidentLoopTransport(io, clock, time.sleep)
        adapter = GripperAdapter(transport, table, GripperCfg(
            default_current_ma=current, close_pulse=close_pulse,
            response_timeout_s=float(param('gripper.response_timeout_s')),
            loop_timeout_s=float(param('gripper.loop_timeout_s')), read_period_s=0.05,
            position_tolerance_pulse=int(param('gripper.position_tolerance_pulse')),
            grasp_stall_pulse=int(param('gripper.grasp_stall_pulse')),
            check_firmware_version=bool(param('gripper.check_firmware_version'))), clock, time.sleep)
        session = GripperSession(adapter, skill_cfg.open_width_tolerance_m or 0.001)
        backend = DoosanBackend(client, session, clock, time.sleep, cfg, cancel_requested)
        backend.start_gripper()
        monitor = DoosanStatusMonitor(client, transport)
        monitor.poll()
        monitor.start()
    except Exception:
        caller.close()
        raise
    transport = DoosanInterceptTransport(backend, skill_cfg.tool_quat_xyzw, side_xyz_m, skill_cfg.travel_z_m)
    return DoosanConnection(backend, transport, session, monitor, caller)
