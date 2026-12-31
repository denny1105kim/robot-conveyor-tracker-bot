# conveyor-tracker-bot

컨베이어 벨트 위를 도는 병뚜껑에 로봇팔로 공깃돌을 넣습니다.

카메라 한 대로 뚜껑의 위치와 속도를 재고, 도착 시각을 예측해 그리퍼가 열리는 시간만큼 먼저 돌을 놓습니다. 벨트에 엔코더는 없고, 로봇은 벨트를 따라가지 않습니다.

- 로봇 Doosan E0509, 그리퍼 ROBOTIS RH-P12-RN(A), 카메라 Intel RealSense D455
- ROS 2 Jazzy, Python

## 시연

| 한 사이클 (4배속) | 투입 순간 (실제 속도) |
|---|---|
| ![한 사이클 4배속](media/cycle_4x.gif) | ![투입 순간](media/drop_closeup.gif) |

영상: [한 개](media/one_stone.mp4) · [연속 두 개](media/two_stones_continuous.mp4) · [연속 다섯 개 (2배속)](media/five_stones_continuous_2x.mp4)

## 결과

2026-11-14 현장에서 잰 값입니다.

| 항목 | 값 |
|---|---|
| 연속 성공 | 30개 중 30개 |
| 벨트 속도 | 33~56 mm/s |
| 도착 시각 예측 오차 | -0.10 ~ +0.07 s |
| 뚜껑 중심 대비 돌 위치 | x -3.9 ~ +1.0 mm, y -1.6 ~ +4.1 mm (허용 ±6.5 mm) |
| 돌 하나당 시간 | 한 개 약 40초, 연속 약 21~23초 |

## 동작 방식

- 파란 뚜껑과 공깃돌을 색과 모양으로 찾고, hand-eye 보정과 벨트·매트 평면으로 로봇 좌표로 바꿉니다.
- 직전 바퀴의 평균 속도와 최근 검출 위치로 뚜껑이 해제 지점에 도착하는 시각을 계산합니다.
- 그리퍼가 벌어지는 데 걸리는 시간 때문에 도착 0.6초 전에 엽니다. 그리퍼는 제어기에서 도는 DRL 루프가 Modbus로 움직이고, PC는 신호만 보냅니다.
- 팔이 카메라를 가리지 않도록 벨트 옆에서 기다리다가 해제 직전에 들어갑니다.
- 놓은 뒤 6초 동안 뚜껑 안에 돌이 보이는지로 성공을 판정합니다.

## 구조

```mermaid
flowchart LR
    CAM[D455] --> V[vision]
    V --> T[tracking] --> P[intercept_planner]
    V -->|뚜껑 검출| P
    P -->|도착 시각| R[robot_controller]
    O[orchestrator] -.->|단계 지휘| V & T & P & R
    R --> D[Doosan 드라이버] --> ARM[E0509]
    R --> L[DRL 상주 루프] -->|RS-485 Modbus| GR[그리퍼]
```

orchestrator가 검출, 파지, 대기, 계획, 투입, 판정을 차례로 지휘합니다. 실패하면 쥔 돌을 집었던 자리에 돌려놓고 멈춥니다.

위 결과는 같은 방식을 스크립트 하나로 묶은 `tools/robot/moving_drop.py`로 냈습니다. 파이프라인은 그 도착 예측, 시각, 판정 코드를 함께 쓰고, 가상 Doosan 드라이버로 전체 사이클을 시험했습니다. 실제 로봇에서는 아직 돌려 보지 않았습니다.

| 패키지 | 역할 |
|---|---|
| `vision` | 공깃돌·뚜껑 검출, 로봇 좌표 변환, 뚜껑 안 판정 |
| `tracking` | 칼만 필터로 뚜껑 위치·속도 추정 |
| `intercept_planner` | 해제 시각과 위치 계산 |
| `robot_control` | 로봇·그리퍼 지령 |
| `orchestrator` | 사이클 상태 머신, 안전 감시, 기록 |
| `calibration` | 카메라·평면·hand-eye 보정 |
| `drop_interfaces`, `drop_bringup`, `drop_mocks` | 메시지 정의, launch, 시험용 대역 |

## Depth

기본은 컬러만 씁니다. `vision_node`에 `depth_topic`을 주면 컬러에 정렬된 depth로 대상물 높이를 재고, 팔에 가린 검출을 표시하고, 뚜껑 안이 채워졌는지 확인합니다. 벨트 평면을 depth로 점검하는 도구는 `tools/bench/depth_plane_check.py`입니다.

```bash
ros2 launch drop_bringup camera.launch.py align_depth:=true
ros2 launch drop_bringup replay.launch.py use_sim_time:=false vision_params_file:=config/vision_node_depth.yaml
```

합성 depth 시험까지 했고, 실제 카메라로는 아직 검증하지 않았습니다.

## 실행

Ubuntu 24.04, ROS 2 Jazzy, [doosan-robot2](https://github.com/doosan-robotics/doosan-robot2), realsense-ros가 필요합니다.

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash   # doosan-robot2 워크스페이스
colcon build --symlink-install && source install/setup.bash

export ROS_DOMAIN_ID=40 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export FASTRTPS_DEFAULT_PROFILES_FILE=$PWD/src/drop_bringup/config/fastdds_large_shm.xml
```

실제 로봇은 비상정지 버튼을 쥔 사람이 옆에 있을 때만 실행하세요.

```bash
ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=real host:=<제어기 IP> model:=e0509 gui:=false
ros2 launch drop_bringup camera.launch.py enable_depth:=false
ros2 launch drop_bringup real.launch.py robot_backend:=doosan
python3 tools/robot/drop_task.py --count 3
```

`robot_backend`를 빼면 로봇 없이 검출과 계획만, `fake`로 주면 팔만 시뮬레이션으로 돕니다. 처음에는 이 순서로 확인하세요. 현장 값은 `config/pipeline_site.yaml`과 `config/orchestrator_site.yaml`에 있습니다.

`moving_drop.py`는 파이프라인 대신 이렇게 띄웁니다. 둘을 동시에 켜지 마세요.

```bash
ros2 launch drop_bringup replay.launch.py use_sim_time:=false rviz:=true vision_params_file:=config/vision_node.yaml
tools/robot/drop_ui.sh    # 버튼 창: 한 개 옮기기, 전부 옮기기, 원위치, 중지
```

로봇 없이 돌릴 때는 다음과 같습니다.

```bash
ros2 launch drop_bringup mock.launch.py                                   # mock으로 전체 파이프라인
ros2 launch drop_bringup replay.launch.py bag:=<bag 폴더> vision_params_file:=config/vision_node.yaml   # 녹화 재생
```

## 시험

```bash
python3 -m pytest tools -m "not realtime_pc"
for pkg in orchestrator robot_control calibration tracking intercept_planner vision static_pick_place drop_mocks drop_bringup; do
  python3 -m pytest src/$pkg/test -m "not realtime_pc"
done
```

장비 없이 돕니다. 가상 드라이버 시험(`src/drop_bringup/test/test_site_pipeline.py`)은 `dsr_msgs2`가 빌드돼 있을 때만 돌고, 실시간 시험이라 `-m realtime_pc`로 따로 돌립니다.

## 한계

- 그리퍼 pulse와 폭의 관계는 파지 위치와 여는 속도에서 낸 잠정값입니다.
- `config/calib/`의 보정값은 이 현장 배치에서 잰 값이라, 장비를 옮기면 다시 재야 합니다.
- 벨트가 약 58 mm/s보다 빠르면 접근이 늦어 그 바퀴는 건너뜁니다.
- 뚜껑이 하나라 연속 모드에서는 두 바퀴에 하나씩 놓습니다.
- 매트 위에 손이 있으면 돌이 검출되지 않고, 초록 돌은 뚜껑 안 판정이 흔들릴 수 있습니다.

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
