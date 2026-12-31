# conveyor-tracker-bot

컨베이어 벨트 위를 도는 병뚜껑 안에 로봇팔로 공깃돌을 떨어뜨리는 프로젝트입니다.

고정 카메라 한 대로 뚜껑의 위치와 속도를 재고, 뚜껑이 해제 지점에 도착하는 시각을 예측해 그리퍼가 열리는 시간만큼 앞서 돌을 놓습니다. 벨트에 엔코더는 없고, 로봇도 벨트를 따라 움직이지 않습니다.

| 구성 | 내용 |
|---|---|
| 로봇 | Doosan E0509 |
| 그리퍼 | ROBOTIS RH-P12-RN(A) |
| 카메라 | Intel RealSense D455 (벨트 위에서 내려다봄) |
| 소프트웨어 | ROS 2 Jazzy, Python. 저장소 루트가 colcon 워크스페이스입니다 |

## 시연

| 한 사이클 (4배속) | 투입 순간 (실제 속도) |
|---|---|
| ![한 사이클 4배속](media/cycle_4x.gif) | ![투입 순간](media/drop_closeup.gif) |

| 영상 | 조건 |
|---|---|
| [한 개 옮기기](media/one_stone.mp4) | 43초, 벨트 약 35 mm/s |
| [연속 모드로 두 개](media/two_stones_continuous.mp4) | 벨트 약 51 mm/s |
| [연속 모드로 다섯 개, 2배속](media/five_stones_continuous_2x.mp4) | 닿지 않는 돌 2개는 건너뜀, 벨트 약 55 mm/s |

버튼 창으로 "전부 옮기기"를 실행한 장면입니다. 실제 실행 기록을 로봇 없이 같은 시간 간격으로 다시 넣어 녹화했습니다.

![버튼 창으로 전부 옮기기](media/gui_move_all.gif)

## 현장 결과 (2026-11-14)

| 항목 | 값 |
|---|---|
| 연속 성공 | 30개 모두 뚜껑 안에 들어감 (실패 0) |
| 벨트 속도 | 33~56 mm/s |
| 도착 시각 예측 오차 | -0.10 ~ +0.07 s (녹화 분석 14회) |
| 뚜껑 중심 대비 돌 위치 | x -3.9 ~ +1.0 mm, y -1.6 ~ +4.1 mm (허용 ±6.5 mm) |
| 개방 신호 지연 | 계획 대비 3~8 ms |
| 돌 하나당 시간 | 단건 약 40초, 연속 모드 약 21~23초 |

성공 여부는 vision의 `stone_inside` 검출로 판정했고, 녹화 영상으로도 확인했습니다. 컬러 영상만 쓴 결과입니다.

## 동작 방식

1. **뚜껑 검출.** `vision_node`가 영상에서 파란 뚜껑과 공깃돌을 색·모양으로 찾고, hand-eye 보정과 벨트·매트 평면으로 `robot_base` 좌표(m)로 변환합니다.
2. **도착 시각 예측.** 직전 바퀴에서 잰 평균 속도와 최근 검출 5개의 중앙값 위치로 해제 지점 도착 시각을 계산합니다. 벨트 속도가 짧은 주기로 흔들려서 짧은 구간 직선 맞춤보다 오차가 절반 정도였습니다. 직전 바퀴와 속도가 12 mm/s 이상 달라지면 최근 1초 직선 맞춤으로 바꿉니다.
3. **미리 놓기.** 그리퍼는 제어기 RS-485에 물려 있어 PC가 직접 제어하지 못합니다. 제어기에서 도는 DRL 상주 루프가 Modbus로 움직이고, PC는 개방 목표를 레지스터에 미리 써 둔 뒤 신호 한 번으로 엽니다. 손가락이 벌어지는 시간 때문에 도착 예상 0.6초 전에 열고, 개방 목표는 450 pulse로 잡았습니다.
4. **카메라 가림 방지.** 해제 지점 위에서 기다리면 팔이 상류 벨트를 가립니다. 그래서 벨트 옆(y 0.16 m)에서 대기하다가 트리거 0.2초 전에 해제 지점에 닿도록 출발합니다. 팔이 해제 지점 50 mm 안에 들어온 뒤의 검출은 예측에 쓰지 않습니다.
5. **놓는 위치.** 해제 x는 0.675 m로 고정입니다. x > 0.685 m에서는 제어기 특이점 처리 때문에 팔이 목표에 정확히 닿지 않습니다. 뚜껑 중심이 0.670 m에 올 때 놓도록 시각을 맞춥니다.
6. **판정과 안전.** 놓은 뒤 6초 동안 `stone_inside`로 성공 여부를 봅니다. 뚜껑을 못 잡거나 중지를 누르면 쥔 돌을 집었던 자리에 내려놓고 원위치로 돌아갑니다.

## 구조

실행 경로가 두 가지 있습니다.

| 경로 | 설명 | 실제 로봇 |
|---|---|---|
| `tools/robot/` | `moving_drop.py`와 버튼 창 `drop_ui.py`. vision 검출만 받아 로봇과 그리퍼를 직접 움직임 | 위 결과를 낸 경로 |
| `src/` | orchestrator가 vision, tracking, planner, robot_controller 노드를 단계별로 지휘하는 ROS 2 파이프라인 | mock/fake로 한 사이클을 시험. Doosan backend는 있으나 노드에 아직 연결하지 않음 |

```mermaid
flowchart LR
    CAM[D455] -->|color/image_raw| V[vision_node]
    V -->|objects/detections| M[moving_drop.py]
    UI[drop_ui.py] -->|실행·중지| M
    M -->|move_line, 상태 조회| D[Doosan 드라이버]
    M -->|레지스터 쓰기| L[DRL 상주 루프]
    D --> ARM[E0509]
    L -->|RS-485 Modbus| GR[RH-P12-RN A]
```

### 패키지

| 패키지 | 역할 |
|---|---|
| `drop_interfaces` | msg, srv, action 정의 |
| `vision` | 공깃돌·뚜껑 검출, 픽셀 → 로봇 좌표 변환, 뚜껑 안 돌 판정, depth 높이·가림(선택) |
| `tracking` | 칼만 필터로 뚜껑 위치·속도 추정, 벨트 속도 변화 검출 |
| `intercept_planner` | 시간 예산과 해제 시각·위치 계산 |
| `robot_control` | 로봇·그리퍼 지령, 단위 변환, 상주 루프, Doosan backend |
| `orchestrator` | 사이클 상태 머신, 판정, 중단, 안전 감시, 기록 |
| `calibration` | ChArUco 카메라 보정, 평면·hand-eye 보정, 고정 TF 발행 |
| `static_pick_place` | 정지한 뚜껑에 넣는 CLI와 Doosan 서비스 클라이언트 |
| `drop_mocks` | 실제 노드와 같은 인터페이스의 시나리오 기반 대역 |
| `drop_bringup` | launch 파일과 통합 시험 |
| `drop_sim` | 시뮬레이션 설정 자리 |

사이클 단계는 다음 순서입니다.

```
PRECHECK → DETECT_STONE → PICK_STONE → MOVE_STANDBY → WAIT_CAP → PLAN_INTERCEPT
         → APPROACH → SYNCHRONIZE → DESCEND → RELEASE → RETREAT → VERIFY
```

단계마다 제한시간과 판정이 있고, 실패하면 중단 등급(L1~L4)에 따라 후퇴하거나 정지합니다. 판단 로직은 ROS와 무관한 순수 Python 모듈에 두고 노드는 이를 감싸기만 해서, 대부분 ROS 없이 단위 시험이 가능합니다.

### 좌표계

```
world → robot_base (= base_link)
          ├─ conveyor_frame   x축 = 벨트 진행 방향
          ├─ mat_frame
          └─ camera_link → camera_color_optical_frame   (hand-eye 보정 결과)
```

단위는 m, rad, s입니다. Doosan 단위(mm, deg, ZYZ)와 그리퍼 pulse 변환은 `robot_control/motion_adapter.py`, `gripper_adapter.py`에서만 합니다.

### 디렉터리

```
config/                 현장 설정 (site.yaml, vision_node.yaml, calib/)
src/                    ROS 2 패키지
tools/robot/            현장 투입 도구 (moving_drop, 버튼 창, 녹화·분석)
tools/bench/            장비 점검·측정 (카메라, 그리퍼, 스트림 지령, depth 평면 점검)
tools/eval/             rosbag 녹화, 사이클 시간·통계
tools/checks/           저장소 규약 검사
tools/testing/          공통 pytest 설정과 노드 계약 시험
Hand-Eye-Calibration/   ROS 없이 도는 hand-eye 보정 CLI
media/                  시연 영상
```

## Depth 활용 (선택)

`vision_node`에 `depth_topic`을 주면 컬러에 정렬된 depth를 같은 노출의 컬러와 짝지어 씁니다. 비워 두면(기본) 컬러만 씁니다.

| 쓰임 | 내용 | 결과 |
|---|---|---|
| 높이 측정 | 보정 평면(매트·벨트) 위 높이. 공깃돌은 윗면, 뚜껑은 안쪽 면 | `ObjectDetection.height_m`, `height_valid` |
| 가림 표시 | 대상물보다 높은 것(팔·손·그리퍼, 기본 35 mm 이상)과 겹친 검출 | `occluded_partial` |
| 뚜껑 안 판정 | 바닥에서 7 mm 넘게 올라온 면이 안쪽 원의 15% 이상이면 채워진 것으로 봄 | `depth_inside_fusion: either`일 때 `stone_inside`에 합침 |
| 높이로 거르기 | 색은 공깃돌인데 높이가 범위 밖인 검출을 버림 | `depth_stone_height_min_m`, `max_m`을 줄 때만 |
| 평면 점검 | depth로 벨트·매트 평면을 맞춰 보정 평면과 비교 | `tools/bench/depth_plane_check.py` |

위치(`position`)는 depth를 켜도 평면 교차로 구합니다. depth가 빠지거나 크기가 맞지 않는 프레임은 컬러만으로 처리하고 heartbeat `detail`에 `DEPTH_UNPAIRED` 또는 `DEPTH_INVALID`를 남깁니다.

```bash
# 카메라: 컬러에 정렬한 depth를 함께 발행 (depth 848x480, 컬러와 같은 stamp)
ros2 launch drop_bringup camera.launch.py align_depth:=true

# 인식: 현장 파라미터 + depth 항목
ros2 launch drop_bringup replay.launch.py use_sim_time:=false rviz:=true vision_params_file:=config/vision_node_depth.yaml

# 평면 점검: 카메라 노드를 끈 상태에서 정지 영상 한 쌍을 찍어 벨트 평면을 보정값과 비교
python3 tools/bench/capture_d455.py shots belt-ref --depth
python3 tools/bench/depth_plane_check.py --depth shots/belt-ref-depth.png --color shots/belt-ref.png --region belt
```

합성 depth 단위 시험과 노드 계약 시험까지 통과했고, 실제 D455 depth로는 아직 돌려 보지 않았습니다. 임계값은 모두 제안값입니다. 현장에서는 `depth_inside_fusion: color`로 두고 `height_m` 기록을 색 판정과 비교한 뒤 켜는 순서를 권합니다.

## 설치

| 필요한 것 | 비고 |
|---|---|
| Ubuntu 24.04, ROS 2 Jazzy | |
| [doosan-robot2](https://github.com/doosan-robotics/doosan-robot2) | jazzy, `dsr_msgs2`, `dsr_bringup2` |
| realsense-ros | 4.58 이상 |
| numpy, opencv, pyyaml | |
| 그리퍼 펌웨어 | V12 이상 (Modbus-RTU), E0509 플랜지 RS-485에 연결 |

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash   # doosan-robot2 워크스페이스
colcon build --symlink-install
source install/setup.bash
```

1280×800 영상을 받는 모든 노드와 셸은 같은 FastDDS 프로파일을 써야 합니다.

```bash
export ROS_DOMAIN_ID=40 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export FASTRTPS_DEFAULT_PROFILES_FILE=$PWD/src/drop_bringup/config/fastdds_large_shm.xml
```

## 실행

### 실제 로봇

> 실제 로봇과 그리퍼가 움직입니다. 비상정지 버튼을 쥔 사람이 옆에 있을 때만 실행하세요.

터미널마다 위의 `source`와 `export`를 먼저 합니다.

```bash
# 1. 로봇 드라이버
ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=real host:=<제어기 IP> model:=e0509 gui:=false

# 2. 카메라
ros2 launch drop_bringup camera.launch.py enable_depth:=false

# 3. 실시간 인식
ros2 launch drop_bringup replay.launch.py use_sim_time:=false rviz:=true vision_params_file:=config/vision_node.yaml

# 4. 버튼 창
tools/robot/drop_ui.sh
```

| 버튼 | 동작 |
|---|---|
| 한 개 옮기기 | 팔이 닿는 가장 가까운 돌 하나를 뚜껑에 넣고 원위치 |
| 전부 옮기기 | 매트가 빌 때까지 반복. 놓은 자리에서 바로 다음 돌로 이동 |
| 원위치로 복귀 | 이동 높이로 올린 뒤 원위치 (x 0.373, y 0, z 0.405 m) |
| 중지 | 다음 결정 지점에서 멈춤. 이미 해제 지점으로 출발했으면 그 돌까지 놓음 |

속도(1, 1.5, 2배)는 집기·이동 구간에만 적용됩니다. 녹화를 켜면 `logs/<날짜>/`에 영상과 검출, 실행 기록이 남습니다. 중지 버튼은 움직이는 팔을 즉시 세우지 않으니, 즉시 정지는 비상정지 버튼으로 하세요.

명령줄로도 실행할 수 있습니다.

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
python3 tools/robot/moving_drop.py --config config/site.yaml                       # 계획만 (로봇 지령 없음)
python3 tools/robot/moving_drop.py --config config/site.yaml --execute             # 한 개
python3 tools/robot/moving_drop.py --config config/site.yaml --execute --count 0   # 전부
python3 tools/robot/drop_analyze.py logs/run-01                                    # 녹화 판정
```

| 옵션 | 기본값 |
|---|---|
| `--drop-delay-s` | 0.6 |
| `--release-open-pulse` | 450 |
| `--x-offset-m` | 0.005 |
| `--rel-x` | 0.670 |
| `--speed-scale` | |

### 로봇 없이

```bash
# mock 세계와 mock 로봇으로 전체 파이프라인
ros2 launch drop_bringup mock.launch.py

# 녹화한 rosbag으로 인식만 재생
ros2 launch drop_bringup replay.launch.py bag:=<bag 폴더> vision_params_file:=config/vision_node.yaml rviz:=true
```

## 시험

```bash
colcon build --symlink-install && source install/setup.bash
python3 -m pytest tools -m "not realtime_pc"
for pkg in orchestrator robot_control calibration tracking intercept_planner vision static_pick_place drop_mocks drop_bringup; do
  python3 -m pytest src/$pkg/test -m "not realtime_pc"
done
```

실제 장비 없이 돕니다. ROS 노드를 띄우는 시험은 다른 실행과 섞이지 않게 `ROS_DOMAIN_ID`를 따로 주세요. `realtime_pc` 마크가 붙은 시험은 10 Hz, 100 Hz 주기에 의존해서 공유 CI에서는 참고용입니다.

## 한계와 주의

**현장 배치**
- `config/calib/`의 보정값은 이 현장 배치에서 잰 값입니다. 장비를 옮기면 `calibration` 패키지와 `Hand-Eye-Calibration/`으로 다시 잽니다.
- `tracking.yaml`의 `T_base_conveyor`는 이 현장 배치로 보정하지 않았습니다. 실시간 인식을 띄우면 tracker가 "관측 구간 밖 검출" 경고를 내지만, 현장 투입 도구는 tracker를 쓰지 않아 동작에는 영향이 없습니다.

**벨트와 검출**
- 벨트가 약 58 mm/s보다 빠르면 접근이 늦어 해당 통과를 보냅니다. 뚜껑이 처음 보인 뒤 도착까지 약 2초가 필요합니다.
- 벨트에 뚜껑이 하나뿐이라 놓는 간격은 벨트 한 바퀴의 배수입니다. 연속 모드에서는 두 바퀴에 하나씩 놓습니다.
- 매트 위에 손이 있으면 돌이 검출되지 않습니다. 매트와 벨트 사이의 빨간 LED가 돌로 잘못 잡힐 수 있어 y > 0.02 m의 매트 검출은 버립니다. 초록 돌은 뚜껑 안 판정이 흔들릴 수 있습니다.

**그리퍼**
- 파지 전류는 150 mA, 동작 범위는 0~750 pulse입니다. 펌웨어와 통신 설정(Protocol, ID, 통신 속도)은 바꾸지 않습니다.

**Depth**
- 실제 카메라로 검증하지 않았습니다.
- D455의 최소 측정 거리는 1280×720에서 약 52 cm인데 벨트면이 카메라에서 0.52~0.55 m라, depth는 848×480(`camera.launch.py` 기본값)으로 받습니다.
- 뚜껑 테두리 벽은 얇아 depth로 재지 않고, 카메라에 아주 가까운 물체는 depth가 비어 가림으로 잡히지 않습니다.
- 벨트 ROI 안에 레일처럼 35 mm보다 높은 구조물이 있으면 가림으로 잡힙니다. `depth_occluder_height_m`를 조정하거나 0.0으로 끕니다.
- `ObjectDetection.msg`에 `height_m`, `height_valid`가 추가되어, 이전 정의로 녹화한 `objects/detections`는 새 빌드에서 읽을 수 없습니다. 재생 launch는 영상 토픽만 재생하므로 영향이 없습니다.

**ROS 2 파이프라인**
- mock 시험에서 한 사이클이 전부 돌지만, 실제 로봇은 아직 이 경로로 움직이지 않았습니다. Doosan backend를 `robot_controller_node`에 연결하는 일이 남아 있습니다.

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
