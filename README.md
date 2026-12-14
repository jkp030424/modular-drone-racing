# Modular Drone Racing: 게이트 좌표 기반 RL 레이싱 정책

<p align="center"><img src="docs/assets/figure8_3d.gif" width="640" alt="figure8 트랙 비행 (gym-pybullet-drones)"></p>

자율 드론 레이싱을 **모듈형**으로 푸는 트랙입니다. 게이트 인식 → 게이트 좌표 → RL 정책 순서로 나눠서, 각 단계를 따로 바꿔 끼우며 검증합니다. 인하대학교 인공지능공학과 종합설계 프로젝트(2026 2학기)에서 제가 맡은 Track B를 정리했습니다.

> 메인 프로젝트: [world-model-e2e-drone-racing](https://github.com/jkp030424/world-model-e2e-drone-racing) (월드 모델 기반 종단 간 자율 드론 레이싱)

## 왜 모듈형인가

| | Track A | **Track B (이 레포)** |
|---|---|---|
| 접근 | 월드 모델 종단 간 (SkyDreamer 계열) | 모듈형 (인지와 제어 분리) |
| 구조 | 마스크 → 정책 | 마스크 → **게이트 좌표** → 정책 |
| 성격 | 성능 잠재력 중심 | 실기체 검증 중심 |
| 담당 | 서보성 | 전강표 |

종단 간 정책은 강력하지만, 실패했을 때 인지 문제인지 제어 문제인지 가르기 어렵습니다. Track B는 정책이 이미지 대신 **게이트 기준 좌표**를 관측해서 학습 루프에 렌더링이 필요 없습니다. 위치 추정기(MoCap, OpenVINS + PnP)만 갈아 끼우면 같은 정책을 그대로 실기체에 올릴 수 있습니다. 월드 모델이 실기체에서 동작하지 않을 때를 대비한 **fallback 정책**이기도 합니다.

### 진행 구조: 한 번에 한 축씩 교체

| | step 1 | step 2 | step 3 |
|---|---|---|---|
| 게이트 인식 | (게이트 맵 사용) | (게이트 맵 사용) | GateNet |
| 위치 추정 | MoCap | MoCap | OpenVINS + gate map PnP |
| 계획·제어 | min-snap + PX4 Position | **RL + rate controller** | **RL + rate controller** |

이 레포는 step 2의 RL 정책 학습을 다룹니다. step 1·3의 ROS 2 / PX4 통합은 [sungho2574/autonomous-drone-racing](https://github.com/sungho2574/autonomous-drone-racing)에 있고, 이 레포에서 학습한 정책이 그곳 `adr_control/policies/`에 ONNX로 들어가 있습니다.

---

## 정책 설계

- **관측 (21차원, MonoRace G&CNet 기준):** 목표 게이트 좌표계 위치·속도(6), 자세(3), 각속도(3), 직전 액션(4), 다음 게이트 상대 위치(3)·yaw(1), 카메라 업틸트(1)
- **액션 (4차원, CTBR):** collective thrust + body rate 3축. 실기체에서는 PX4 각속도 루프가 그대로 동작합니다.
- **보상 (MonoRace 7항 + 사이드슬립 벌점 `p_slip`):** progress, 게이트 통과, 각속도·중심 오차·카메라 지향·사이드슬립·액션 변화·저추력·충돌 벌점. 커리큘럼으로 한 항씩 켭니다. `p_slip`은 MonoRace에 없는 항으로, step 3에서 카메라가 게이트를 보려면 기수가 진행 방향을 향해야 해서 추가했습니다.
- **커리큘럼:** 호버링 → 단일 게이트 통과 → 중심 정밀 통과 → 선회 드릴 → 1랩 → 연속 랩 → 트랙 3종 혼합 (circle · kidney · figure8, Dream to Fly Fig. 3 기반)

---

## 결과

### 1단계: gym-pybullet-drones (Crazyflie 모델, 파이프라인 검증)

| 트랙 | 결과 |
|---|---|
| circle | 7.97랩 |
| circle_cw (역방향) | 5.06랩 |
| figure8 | **3.29랩 완주**, 19.75게이트, 추락 0 |
| kidney | 게이트 2에서 실패 (미해결) |

### 2단계: RotorPy (250급 레이싱 기체, 공칭 0.8 kg)

| 정책 | 트랙 | 성능 |
|---|---|---|
| `gate_map_main` (25M 스텝) | 실내 경기장 4게이트 (8 × 11 m, split-S) | 완주율 98.4% · 랩 5.52 s · 최고 5.69 m/s |
| `gate_map_slow` (5M 스텝) | 같은 트랙 | 완주율 100% · 랩 13.82 s, 첫 실비행 후보 |
| `B_fast` | A2RL MonoRace v5 (11게이트) | 랩 25.0 s · 평균 7.0 m/s |
| `A_slow` | A2RL MonoRace v5 | 랩 42.2 s · 평균 4.4 m/s |

실내 경기장 수치는 64기 병렬, domain randomization을 켠 2랩 평가 기준입니다. A2RL 수치는 학습 환경에서 잰 값입니다. 정책은 OpenVINS + PnP 위치 추정과 결합해 PX4 SITL에서 전체 파이프라인 비행을 검증했습니다.

> RotorPy 단계 코드는 학습용 데스크톱에 있어 아직 옮기지 못했습니다. 추후 `rotorpy/`로 추가할 예정입니다.

---

## 학습하면서 찾은 것

보상 구조의 함정과 실패 원인을 실측으로 추적한 기록이 이 트랙의 핵심입니다. 자세한 내용은 [CLAUDE.md](CLAUDE.md)(설계 결정 기록)와 [docs/](docs/)에 있습니다.

- **자살 정책:** PPO 기본 탐색 노이즈(std 1.0)에서는 액션 변화 벌점이 쌓여 충돌 벌점보다 커집니다. 그래서 바로 추락하는 게 최적해가 됐습니다. `log_std_init=-2`로 해결했습니다.
- **통과하면 손해인 종료 구조:** 마지막 게이트를 통과해도 에피소드가 끝나지 않아, 통과 경로의 총보상이 게이트 앞에서 멈추는 경로보다 낮았습니다. 성공 종료(`terminated`)를 추가해 해결했습니다.
- **제곱 vs 선형 벌점:** 중심 오차 벌점이 제곱으로 구현돼 있어 목표 근처에서 기울기가 사라졌습니다. 선형으로 바꾸자 평균 중심 오차가 0.070 → 0.015 m(79% 감소)로 줄었습니다. 이후 함수 형태를 고정하는 테스트를 추가했습니다.
- **우회 경로:** 선회 드릴에서 통과율 1.00이 나왔는데 정책은 돌지 않았습니다. 통과 판정의 허용 창이 ±90°라서 직선, 횡이동, 왕복으로도 통과가 인정됐기 때문입니다. 경로 × 기수 조합을 판정 함수에 직접 넣는 테스트(`tests/test_bypass_paths.py`)를 만들고, 역방향 통과를 실패로 규정해 막았습니다.
- **노출 부족 (5회):** 실패할 때마다 원인은 보상이 아니라 정책이 한 번도 겪지 않은 상태였습니다. 선회, 감속, 큰 뱅크, 전환 방향(거울상 트랙 `circle_cw`)을 차례로 학습 분포에 넣었습니다. figure8은 합성한 유사 상황으로는 풀리지 않았고, 정책이 실제로 지나간 상태에서 에피소드를 시작하는 **frontier reset**으로 완주했습니다. kidney는 같은 방법으로도 풀리지 않았고, 원인 분석까지만 남겨 두었습니다.
- **비교 스크립트:** 보상이나 종료 조건을 바꿀 때마다 `scripts/compare_paths.py`로 모든 경로(호버, 추락, 크립, 돌진, 학습 정책)의 누적 보상을 비교해, 목표 행동이 실제로 최적인지 먼저 확인했습니다.

---

## 구조

```
.
├── trackb/
│   ├── control/ctbr.py     CTBR 액션 레이어 (각속도 PID, 물리 단위 게인)
│   ├── envs/               GateEnv, 정책/제어 주기 분리 (48 / 240 Hz)
│   ├── reward/monorace.py  MonoRace 보상
│   ├── track/              게이트 배치 · 통과 판정
│   └── config/             보상 프리셋, 트랙 YAML
├── scripts/                학습 · 평가 · 진단 · 영상
├── tests/                  보상 형태, 통과 판정, 좌표 변환 테스트
└── docs/                   단계별 진단 기록
```

## 실행

```bash
conda env create -f environment.yml   # gym-pybullet-drones 설치 절차는 파일 주석 참고
conda activate drones
pip install -e .
python scripts/train_stage1.py --help
pytest tests -q
```

## 참고

- MonoRace (A2RL 우승 시스템): 관측·보상 구조의 기준
- SkyDreamer, arXiv:2510.14783
- Curriculum RL for Quadrotor Racing, arXiv:2602.24030
