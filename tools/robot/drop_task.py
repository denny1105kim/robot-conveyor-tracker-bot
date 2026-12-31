#!/usr/bin/env python3
"""파이프라인(real.launch.py)에 투입을 시킨다. 실제 로봇이면 입회 필수.

  python3 tools/robot/drop_task.py             # 한 개
  python3 tools/robot/drop_task.py --count 5   # 다섯 개. 넣지 못한 사이클이 나오면 멈춘다

Ctrl-C는 진행 중인 사이클을 취소한다: 쥔 돌을 집었던 자리에 돌려놓고 멈춘다(놓기로 한 뒤에는 끝까지 마친다).
실패로 끝나면 orchestrator가 작업자 확인을 기다린다. 현장을 확인한 뒤 --resume "사유"로 다시 시작한다.
"""
from __future__ import annotations

import argparse
import sys
import time

RESULTS = ('SUCCESS', 'FAILURE', 'UNKNOWN', 'CANCELED', 'SAFE_ABORT', 'PROTECTIVE_STOP', 'NOT_ATTEMPTED')

SETTLE_S = 2.0          # 이 노드가 접속하는 동안 다른 노드의 발행이 잠깐 밀린다. 가라앉은 뒤에 시작한다
HINTS = {
    'PROTECTIVE_STOP': '로봇이 정지 상태로 묶였습니다. 현장을 확인한 뒤 정지를 풀고 --resume으로 다시 시작하세요:\n'
                       '  ros2 param set /robot_controller_node stop_release_reason "확인한 내용"',
    'NOT_ATTEMPTED': '시작 조건이 맞지 않거나 뚜껑을 잡지 못했습니다. 확인 대기 중이면 --resume "사유"를 주세요.',
    '': '현장을 확인한 뒤 --resume "사유"로 다시 시작하세요.',
}


def summarize(results: list[tuple[str, float]]) -> str:
    done = sum(r == 'SUCCESS' for r, _ in results)
    mean = sum(t for _, t in results) / len(results) if results else 0.0
    return f'{len(results)}회 중 성공 {done}회, 평균 {mean:.1f}초'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--count', type=int, default=1, help='넣을 공깃돌 수')
    ap.add_argument('--max-passes', type=int, default=4, help='한 사이클에서 보낼 수 있는 뚜껑 통과 수')
    ap.add_argument('--timeout-s', type=float, default=180.0, help='한 사이클 제한시간')
    ap.add_argument('--max-belt-speed-mps', type=float, default=0.06)
    ap.add_argument('--resume', metavar='사유', help='작업자 확인 대기를 풀고 시작한다')
    args = ap.parse_args(argv)
    if args.count < 1:
        ap.error('--count는 1 이상')

    import rclpy
    from drop_interfaces.action import DropTask, MoveToPose
    from rcl_interfaces.srv import SetParameters
    from rclpy.action import ActionClient
    from rclpy.parameter import Parameter
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)      # Ctrl-C는 아래에서 취소로 처리한다
    node = rclpy.create_node('drop_task_client')
    results: list[tuple[str, float]] = []
    try:
        if args.resume:
            cli = node.create_client(SetParameters, '/orchestrator_node/set_parameters')
            if not cli.wait_for_service(timeout_sec=5.0):
                print('orchestrator_node가 없습니다', file=sys.stderr)
                return 2
            param = Parameter('resume_reason', value=args.resume).to_parameter_msg()
            rclpy.spin_until_future_complete(node, cli.call_async(SetParameters.Request(parameters=[param])),
                                             timeout_sec=5.0)
        client = ActionClient(node, DropTask, 'drop_task')
        if not client.wait_for_server(timeout_sec=5.0):
            print('drop_task 서버가 없습니다. real.launch.py를 먼저 띄우세요', file=sys.stderr)
            return 2
        time.sleep(SETTLE_S)
        for i in range(args.count):
            goal = DropTask.Goal(mode=DropTask.Goal.MODE_INTERCEPT, max_belt_speed=args.max_belt_speed_mps,
                                 timeout=args.timeout_s, max_passes=args.max_passes)
            sent = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(node, sent)
            handle = sent.result()
            if not handle.accepted:
                print('거절됨: 다른 사이클이 돌고 있습니다', file=sys.stderr)
                return 2
            done = handle.get_result_async()
            try:
                rclpy.spin_until_future_complete(node, done)
            except KeyboardInterrupt:
                print('취소 요청')
                handle.cancel_goal_async()
                rclpy.spin_until_future_complete(node, done, timeout_sec=60.0)
            if not done.done():
                print('결과를 받지 못했습니다', file=sys.stderr)
                return 2
            res = done.result().result
            name = RESULTS[res.result]
            results.append((name, res.cycle_time))
            print(f'[{i + 1}/{args.count}] {name} {res.reason_code} {res.cycle_time:.1f}초 '
                  f'(보낸 통과 {res.passes_skipped})', flush=True)
            if name not in ('SUCCESS', 'UNKNOWN'):
                print(HINTS.get(name, HINTS['']), file=sys.stderr)
                break
        print(summarize(results))
        if results[-1][0] in ('SUCCESS', 'UNKNOWN'):            # 돌을 쥐지 않은 채 끝났다: 원위치로
            park = ActionClient(node, MoveToPose, 'robot/move_to_pose')
            if park.wait_for_server(timeout_sec=2.0):
                sent = park.send_goal_async(MoveToPose.Goal(named_pose='safe'))
                rclpy.spin_until_future_complete(node, sent, timeout_sec=5.0)
                if sent.done() and sent.result().accepted:
                    rclpy.spin_until_future_complete(node, sent.result().get_result_async(), timeout_sec=30.0)
        return 0 if results and all(r == 'SUCCESS' for r, _ in results) else 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    sys.exit(main())
