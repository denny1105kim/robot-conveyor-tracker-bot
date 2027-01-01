<div align="center">

# Conveyor Tracker Bot

움직이는 컨베이어 위의 병뚜껑에 공깃돌을 넣는 로봇팔

![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E?style=flat-square&logo=ros&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Doosan](https://img.shields.io/badge/Doosan-E0509-005EB8?style=flat-square)
![RealSense](https://img.shields.io/badge/RealSense-D455-0071C5?style=flat-square)

| 한 사이클 (4배속) | 투입 순간 |
|:---:|:---:|
| ![한 사이클](media/cycle_4x.gif) | ![투입 순간](media/drop_closeup.gif) |

[한 개](media/one_stone.mp4) · [연속 두 개](media/two_stones_continuous.mp4) · [연속 다섯 개](media/five_stones_continuous_2x.mp4) · [조작 화면](media/gui_move_all_4x.mp4)

</div>

## 결과

| 연속 성공 | 벨트 속도 | 도착 예측 오차 | 투입 위치 오차 | 연속 투입 |
|:---:|:---:|:---:|:---:|:---:|
| **30 / 30** | 33~56 mm/s | 최대 0.1 s | 최대 4.1 mm | 개당 21~23초 |

<sub>2026-11-14 현장 측정, `moving_drop.py` 실행 기준. 투입 허용 오차 6.5 mm</sub>

## 핵심 구현

| 문제 | 해결 |
|---|---|
| 벨트에 엔코더가 없고 속도가 일정하지 않음 | 직전 바퀴의 평균 속도와 최근 검출 위치로 도착 시각을 계속 갱신 |
| 그리퍼가 열리고 돌이 떨어지는 데 0.6초 | 도착 0.6초 전에 개방, 제어기 안의 DRL 루프로 통신 지연 최소화 |
| 로봇팔이 카메라 시야를 가림 | 벨트 옆에서 대기하다가 투입 직전에 진입 |
| 투입 성공 여부 확인 | 지나간 뚜껑 안의 공깃돌을 영상으로 판정 |
| 뚜껑을 놓치거나 중단된 경우 | 다음 뚜껑을 기다리거나 공깃돌을 제자리에 반납 |

## 구조

```mermaid
flowchart LR
    CAM[RealSense D455] --> V[vision]
    V --> T[tracking] --> P[intercept_planner] --> R[robot_control]
    R --> ARM[Doosan E0509]
    R --> GR[RH-P12-RN 그리퍼]
    O[orchestrator] -.-> V & T & P & R
```

| 패키지 | 역할 |
|---|---|
| `vision` | 공깃돌·뚜껑 검출, 로봇 좌표 변환, depth 높이 측정, 투입 판정 |
| `tracking` | 칼만 필터 기반 위치·속도 추정 |
| `intercept_planner` | 도착 시각과 투입 위치 계산 |
| `robot_control` | 로봇팔·그리퍼 제어 |
| `orchestrator` | 작업 순서, 안전 감시, 기록 |
| `calibration` | 카메라·평면·hand-eye 보정 |

## 실행

Ubuntu 24.04, ROS 2 Jazzy, [doosan-robot2](https://github.com/doosan-robotics/doosan-robot2), realsense-ros

```bash
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
colcon build --symlink-install && source install/setup.bash
```

시뮬레이션

```bash
ros2 launch drop_bringup mock.launch.py
```

로봇 (비상정지 버튼을 쥔 사람과 함께 실행)

```bash
ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=real host:=<제어기 IP> model:=e0509 gui:=false
ros2 launch drop_bringup camera.launch.py enable_depth:=false
ros2 launch drop_bringup real.launch.py robot_backend:=doosan
python3 tools/robot/drop_task.py --count 3
```

<details>
<summary>버튼 화면, depth, 테스트</summary>

```bash
# 버튼 화면 (real.launch.py 대신 실행)
ros2 launch drop_bringup replay.launch.py use_sim_time:=false rviz:=true vision_params_file:=config/vision_node.yaml
tools/robot/drop_ui.sh

# depth 사용
ros2 launch drop_bringup camera.launch.py align_depth:=true
ros2 launch drop_bringup replay.launch.py use_sim_time:=false vision_params_file:=config/vision_node_depth.yaml

# 테스트
python3 -m pytest tools -m "not realtime_pc"
python3 -m pytest src/<패키지>/test -m "not realtime_pc"
```

현장 설정은 `config/`에 있습니다. 카메라나 로봇을 옮기면 다시 보정해야 합니다.

</details>

## 팀

<div align="center">
<table>
  <tr>
    <td align="center" width="25%">
      <a href="https://github.com/chhowm"><img src="media/team/hwang.png" width="130px" alt="황치영" /></a>
      <h3>황치영</h3>
      <a href="https://github.com/chhowm"><img src="https://img.shields.io/badge/@chhowm-181717?style=flat-square&logo=github&logoColor=white" /></a>
    </td>
    <td align="center" width="25%">
      <a href="https://github.com/denny1105kim"><img src="media/team/kim_jaehyun.png" width="130px" alt="김재현" /></a>
      <h3>김재현</h3>
      <sub>ROS 2 통합 · 카메라 기반 로봇 동작</sub><br />
      <a href="https://github.com/denny1105kim"><img src="https://img.shields.io/badge/@denny1105kim-181717?style=flat-square&logo=github&logoColor=white" /></a>
    </td>
    <td align="center" width="25%">
      <a href="https://github.com/konor123"><img src="media/team/joo_kwonho.png" width="130px" alt="주권호" /></a>
      <h3>주권호</h3>
      <a href="https://github.com/konor123"><img src="https://img.shields.io/badge/@konor123-181717?style=flat-square&logo=github&logoColor=white" /></a>
    </td>
    <td align="center" width="25%">
      <a href="https://github.com/fmv3654"><img src="media/team/kim_dongjun.png" width="130px" alt="김동준" /></a>
      <h3>김동준</h3>
      <a href="https://github.com/fmv3654"><img src="https://img.shields.io/badge/@fmv3654-181717?style=flat-square&logo=github&logoColor=white" /></a>
    </td>
  </tr>
</table>
</div>
