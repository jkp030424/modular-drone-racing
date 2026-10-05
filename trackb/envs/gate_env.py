"""게이트 통과 RL 환경. CTBRAviary(액션 레이어) 위에 관측·보상·통과판정·종료조건을 얹는다.

보상은 MonoRace 7항 (trackb/reward/monorace.py). 항별 λ와 on/off는 YAML이고,
커리큘럼 단계(curriculum_stage)로 프리셋을 고른다.

관측은 MonoRace 20차원 구조에 카메라 업틸트 1차원을 더한 21차원이다. 우리 액션 공간이
[c,ωx,ωy,ωz] 라 원논문과 다르게 해석해야 하는 항이 있다. 해석은 각 필드 옆 주석에 명시한다
(미확정 사항이므로 CLAUDE.md 관례대로 "가정" 이라고 표시).

단일 드론만 지원한다 (다중 드론 레이싱은 범위 밖).
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.utils.enums import DroneModel, ObservationType, Physics

from trackb.control.ctbr import CTBRRateControl
from trackb.envs.ctbr_aviary import CTBRAviary
from trackb.reward.monorace import (
    TERM_NAMES,
    MonoRaceReward,
    RewardConfig,
    RewardContext,
    default_reward_path,
)
from trackb.track.track import Track, check_gate_pass, check_gate_reverse_pass, gate_crossing

# MonoRace 원식은 20차원. 21번째는 카메라 업틸트로, 의도적으로 추가한 Track B 전용 확장이다
# (CLAUDE.md "관측"). 업틸트를 에피소드마다 랜덤화하면서 관측에 안 넣으면 p_perc 가
# 부분관측 잡음이 된다 — 정책이 광축 방향을 알 수 없으므로.
_OBS_DIM = 21

# 프런티어 리셋(5회차 처방 1)이 저장·복원하는 상태 한 줄의 길이:
# pos(3) + quat(4) + vel(3) + ang_v(3) + gate_idx(1) + last_action(4).
# 관측(21차원)이 아니라 **물리 상태 + 복원에 필요한 에피소드 상태**다 — 관측은 여기서
# 다시 만들어진다 (업틸트처럼 이번 에피소드에서 새로 뽑는 성분이 있다).
FRONTIER_DIM = 18

# 구간 평균을 내는 상태 항. 나머지는 구간 내 1회만 발동하므로 그대로 더한다.
_MEAN_TERMS = ("p_rate", "p_perc", "p_slip", "p_u")


class InitPerturb(NamedTuple):
    """에피소드 시작 상태 교란 폭. 각 성분은 ±반경(균등 분포)이고 **램프 1.0 지점의 값**이다.

    `GateEnv.set_bank_perturb_deg` 가 0 ~ `bank` 사이로 램프를 열고, **나머지 성분도 같은
    비율로 같이 커진다.** 전부 같이 스케일하는 이유는 워밍스타트 유효 조건이다 — 램프 0 에서
    교란이 **완전히** 없어야 그 지점의 초기 분포가 교란을 안 쓴 이전 단계(5c, `perturb_init:
    false`)와 수치적으로 같아진다 (CLAUDE.md "워밍스타트가 유효한 조건": 판정 기준은 보상 항
    목록이 아니라 **초기 분포의 보상**이다). 4단계 방위각 램프가 β_max=0 에서 3단계 트랙과
    같아지도록 설계한 것과 같은 장치다.

    `bank` 는 **총 뱅크각**이다 (롤·피치 각각이 아니다 — `_perturb_initial_state` 주석).
    `z_bump` 는 그 뱅크에서 고도를 회복하는 데 필요한 여유고, 근거는 같은 함수의 주석.
    """

    pos: float = 0.5  # [m] 수평(xy) ±반경
    # [m] 수직 ±반경. **기본 0 이다** — 고도 변동은 `z_bump` 가 뱅크에 비례해 공급하고,
    # 둘을 같이 쓰면 상향 이탈이 0.5+0.6 로 관측 상한(0.674)을 넘는다. 과거 교란 실험
    # (`replay_policy.py --pos/--deg`, CLAUDE.md 의 ±0.5m·±20° 성적)을 그대로 재현할 때만 쓴다.
    pos_z: float = 0.0
    bank: float = np.deg2rad(60.0)  # [rad] 총 뱅크각 ±반경 — P1 드릴의 램프 대상
    yaw: float = np.deg2rad(20.0)  # [rad]
    # [rad] **전방위 베어링 드릴**의 요 범위 상한 (4회차 노출 처방 B). 위 `yaw` 와 더해져
    # 실제 요 교란 폭이 되고, π 로 클립된다. `GateEnv.set_yaw_drill_deg` 가 0 에서부터
    # 램프하는 **별도 축**이다 — 뱅크 램프(`frac`)와 곱해지지 않는다. 기본 0 이라
    # 이 값을 주지 않는 기존 호출 경로(P1 bank_drill 등)는 수치적으로 전과 같다.
    yaw_drill: float = 0.0
    vel: float = 0.5  # [m/s]
    ang_vel: float = 1.0  # [rad/s]
    z_bump: float = 0.6  # [m] 뱅크 상한에서의 시작 고도 가산 (회복 여유)


def default_track_path() -> Path:
    return Path(__file__).resolve().parent.parent / "config" / "tracks" / "single_gate.yaml"


def _resolve_track(track: str | Path | Track | None) -> tuple[Track, str]:
    """트랙 인자를 (Track, 이름) 으로 푼다.

    이름은 YAML 파일 stem 이다 — 5c 트랙 혼합에서 **지표를 트랙별로 쪼개는 키**로 쓴다.
    전체 평균은 circle 이 가려 버려서(에피소드가 14배 길고 성공률이 1.00) 새 트랙의 신호가
    안 보인다. Track 객체를 직접 준 경로(테스트·스크립트)는 파일명이 없으므로 "custom".
    """
    if isinstance(track, Track):
        return track, "custom"
    path = Path(track or default_track_path())
    return Track.from_yaml(path), path.stem


class GateEnv(CTBRAviary):
    """게이트 트랙을 도는 RL 환경. 정책 주기 분리는 PolicyRepeatWrapper로 바깥에서 씌운다."""

    def __init__(
        self,
        drone_model: DroneModel = DroneModel.CF2X,
        physics: Physics = Physics.PYB,
        pyb_freq: int | None = None,
        ctrl_freq: int | None = None,
        gui: bool = False,
        record: bool = False,
        ctbr_config=None,
        track: str | Path | Track | None = None,
        reward: str | Path | RewardConfig | None = None,
        curriculum_stage: int = 1,
        init_perturb: InitPerturb | None = None,
    ):
        # _addObstacles (게이트 바디 생성)가 super().__init__ 안에서 호출되므로 그 전에 있어야 한다.
        self.TRACK, self.TRACK_NAME = _resolve_track(track)
        # set_track 이 예약해 둔 트랙. 다음 reset 경계에서만 적용한다 (set_track 주석).
        self._pending_track: str | Path | Track | None = None
        self._gate_body_ids: list[int] = []
        self.INIT_PERTURB = init_perturb
        # super().__init__ 안에서 _computeObs 가 불리므로 종료 플래그가 미리 있어야 한다.
        self._collided = False
        self._out_of_bounds = False
        self._reverse_pass = False
        self._succeeded = False
        self._laps = 0

        self.REWARD_CONFIG = (
            reward
            if isinstance(reward, RewardConfig)
            else RewardConfig.from_yaml(reward or default_reward_path(), stage=curriculum_stage)
        )
        self.reward_fn = MonoRaceReward(self.REWARD_CONFIG)

        # 게이트 방위각 랜덤화 (4단계 선회 드릴). 트랙 YAML 의 값이 **상한**이고, 학습 중에는
        # 콜백이 set_bearing_max_deg 로 0 에서부터 넓힌다. 콜백이 없는 평가·재생 경로에서는
        # 상한 그대로 쓴다 (최종 난이도). None 인 트랙(나머지 전부)은 랜덤화하지 않는다.
        self.BEARING_CEIL_DEG = self.TRACK.bearing_max_deg
        self._bearing_max_deg = 0.0 if self.BEARING_CEIL_DEG is None else float(self.BEARING_CEIL_DEG)
        self._gate_bearing = 0.0
        self._base_track = self.TRACK

        # 초기 뱅크 교란 램프 (P1). 방위각 램프와 **같은 규약**이다: InitPerturb.bank 가
        # 상한이고 학습 중에는 콜백이 0 에서부터 넓힌다. 콜백이 없는 평가·재생 경로에서는
        # 상한 그대로 쓴다 (= 최종 난이도). 교란이 꺼져 있으면 0 이고 setter 는 무해하다.
        self.BANK_CEIL_DEG = 0.0 if init_perturb is None else float(np.rad2deg(init_perturb.bank))
        self._bank_perturb_deg = self.BANK_CEIL_DEG

        # 전방위 베어링 드릴 램프 (4회차 처방 B). 뱅크 램프와 **독립된 축**이다 — 요는
        # cos φ 에 안 들어가므로 복구 가능성을 바꾸지 않고(아래 _perturb_initial_state 주석),
        # 둘을 곱하면 "뱅크가 열려야 베어링도 열린다" 는 없는 종속이 생긴다.
        self.YAW_DRILL_CEIL_DEG = (
            0.0 if init_perturb is None else float(np.rad2deg(init_perturb.yaw_drill))
        )
        self._yaw_drill_deg = self.YAW_DRILL_CEIL_DEG

        # 프런티어 리셋 (5회차 처방 1). 트랙 이름 -> 저장된 상태 행렬. 콜백이
        # set_frontier_bank 로 넣어 주기 전까지는 비어 있고, 비어 있으면 reset 경로가
        # 교란 전용 경로와 **수치적으로 같다** (난수 호출도 늘지 않는다).
        self._frontier_bank: dict[str, np.ndarray] = {}
        self._frontier_prob = 0.0
        # super().__init__ 안에서 _computeInfo 가 불리므로 미리 있어야 한다.
        self._frontier_start = False

        # 카메라 업틸트 범위 [rad]. YAML 은 스칼라(고정)도 [lo, hi](랜덤화)도 받는다.
        raw = self.REWARD_CONFIG.terms["p_perc"].params["camera_uptilt_deg"]
        lo, hi = (raw, raw) if np.isscalar(raw) else (float(raw[0]), float(raw[1]))
        self.CAMERA_UPTILT_RANGE = (np.deg2rad(float(lo)), np.deg2rad(float(hi)))
        # super().__init__ 안에서 _computeObs 가 불리므로 미리 값이 있어야 한다. reset 에서 다시 뽑는다.
        self._camera_uptilt = float(np.mean(self.CAMERA_UPTILT_RANGE))

        start_xyz = self.TRACK.start_position.reshape(1, 3)
        start_rpy = np.array([[0.0, 0.0, self.TRACK.start_yaw]])

        super().__init__(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=start_xyz,
            initial_rpys=start_rpy,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=ObservationType.KIN,
            ctbr_config=ctbr_config,
        )
        # 보상은 각속도 루프(240Hz)가 아니라 정책 주기(48Hz)로 한 번 내보낸다. 이 값이 그 경계다.
        # PolicyRepeatWrapper 가 자기 repeat 으로 덮어쓴다 (래퍼는 repeat 오버라이드를 허용하므로
        # 양쪽이 각자 config 를 읽으면 불일치가 조용히 생긴다 — 단일 출처로 둔다).
        self.policy_step_substeps = self.CTBR_CONFIG.policy_repeat

    # ------------------------------------------------------------------ world

    def _addObstacles(self):
        """트랙의 게이트를 PyBullet 바디로 생성한다.

        p.resetSimulation()이 매 reset()마다 월드를 통째로 지우므로(BaseAviary), 이 메서드는
        매 에피소드 새로 불린다 — 별도 정리 없이 다시 만들기만 하면 된다.
        """
        self._gate_body_ids = [self._build_gate_body(gate) for gate in self.TRACK.gates]

    def _build_gate_body(self, gate) -> int:
        """정사각 프레임을 4개 박스(상/하/좌/우)로 이루어진 정적 compound body로 만든다.

        박스 로컬 프레임: x=진행 방향(깊이), y/z=게이트 평면. 상/하 바는 외곽 폭(outer)
        전체를 덮고, 좌/우 바는 내경(inner) 높이만 채워 모서리에서 겹치지 않게 한다.

        깊이(frame_depth)와 정면 폭(frame_width)은 별개다. 정면 폭 0.3m 는 CLAUDE.md 확정
        규격이지만 그걸 깊이에도 쓰면 게이트가 0.3m 두께의 터널이 돼서, 비스듬히 통과할 때
        실물이라면 안 닿을 각도에서 프레임에 걸린다. 깊이는 얇게 따로 둔다.
        """
        outer, inner, fw = self.TRACK.gate_outer, self.TRACK.gate_inner, self.TRACK.gate_frame_width
        half_outer, half_inner, half_fw = outer / 2.0, inner / 2.0, fw / 2.0
        half_depth = self.TRACK.gate_frame_depth / 2.0

        half_extents = [
            [half_depth, half_outer, half_fw],  # 상
            [half_depth, half_outer, half_fw],  # 하
            [half_depth, half_fw, half_inner],  # 좌
            [half_depth, half_fw, half_inner],  # 우
        ]
        offsets = [
            [0.0, 0.0, half_inner + half_fw],
            [0.0, 0.0, -(half_inner + half_fw)],
            [0.0, -(half_inner + half_fw), 0.0],
            [0.0, half_inner + half_fw, 0.0],
        ]
        colors = [self.TRACK.gate_color] * 4

        collision_id = p.createCollisionShapeArray(
            shapeTypes=[p.GEOM_BOX] * 4,
            halfExtents=half_extents,
            collisionFramePositions=offsets,
            physicsClientId=self.CLIENT,
        )
        visual_id = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX] * 4,
            halfExtents=half_extents,
            visualFramePositions=offsets,
            rgbaColors=colors,
            physicsClientId=self.CLIENT,
        )
        quat = p.getQuaternionFromEuler([gate.roll, gate.pitch, gate.yaw])
        return p.createMultiBody(
            baseMass=0.0,  # 정적 바디
            baseCollisionShapeIndex=collision_id,
            baseVisualShapeIndex=visual_id,
            basePosition=gate.position,
            baseOrientation=quat,
            physicsClientId=self.CLIENT,
        )

    # ------------------------------------------------------------------ episode state

    def set_track(self, track: str | Path | Track) -> None:
        """다음 에피소드부터 다른 트랙을 쓴다 (5c 트랙 혼합 커리큘럼 콜백이 env_method 로 호출).

        **즉시가 아니라 reset 경계에서 적용한다.** 콜백은 롤아웃 도중(에피소드 중간)에 불리는데,
        거기서 트랙을 갈면 그 에피소드의 r_prog 기준·게이트 인덱스·이탈 경계가 한 스텝 만에
        전부 바뀌어 **진행 중인 에피소드가 오염**된다 (_resample_gate_bearing 이 reset 안에서만
        불리는 것과 같은 이유). 예약해 두면 그 에피소드는 원래 트랙으로 정상 종료하고,
        통계도 그 트랙으로 집계된다.
        """
        self._pending_track = track

    def _apply_track(self, track: str | Path | Track) -> None:
        """트랙 교체의 실제 적용. reset 맨 앞(= super().reset() 전)에서만 부른다.

        게이트 바디는 건드리지 않는다 — p.resetSimulation 이 월드를 지우고 _housekeeping 이
        _addObstacles 를 다시 부르므로, self.TRACK 만 바꿔 두면 새 트랙의 게이트로 만들어진다.
        **INIT_XYZS/INIT_RPYS 를 같이 갱신해야 한다**: BaseAviary._housekeeping 이 드론을 그
        값으로 되돌리므로, 안 바꾸면 기체만 이전 트랙의 시작점에 남는다 (게이트는 새 트랙 —
        조용히 어긋난다).
        """
        self.TRACK, self.TRACK_NAME = _resolve_track(track)
        self._base_track = self.TRACK
        # 방위각 랜덤화는 트랙 속성이다 (4단계 선회 드릴 트랙에만 있다). 트랙이 바뀌면
        # 상한도 같이 바뀌고, 범위는 __init__ 과 같은 규칙으로 다시 잡는다.
        self.BEARING_CEIL_DEG = self.TRACK.bearing_max_deg
        self._bearing_max_deg = 0.0 if self.BEARING_CEIL_DEG is None else float(self.BEARING_CEIL_DEG)
        self._gate_bearing = 0.0
        self.INIT_XYZS = self.TRACK.start_position.reshape(1, 3).copy()
        self.INIT_RPYS = np.array([[0.0, 0.0, self.TRACK.start_yaw]])

    def reset(self, seed=None, options=None):
        if self._pending_track is not None:
            self._apply_track(self._pending_track)
            self._pending_track = None
        self._gate_idx = 0
        self._progress_delta = 0.0
        self._last_pass = False
        self._pass_offset = 0.0
        self._pass_slip = 0.0
        self._pass_gate_idx = 0
        self._crashed = False
        self._collided = False
        self._out_of_bounds = False
        self._reverse_pass = False
        self._succeeded = False
        self._laps = 0
        self._prev_action = None
        self._delta_action = np.zeros(4)
        self._episode_over = False
        self._substep = 0
        self._acc_progress = 0.0
        self._acc_terms = dict.fromkeys(TERM_NAMES, 0.0)
        self._last_reward_terms: dict[str, float] = {}
        # yaw 누적 회전량 [rad]. 4단계 성공 지표다 — 통과율만 보면 "기수를 안 돌린 채
        # 횡이동으로 지나간" 정책과 "선회한" 정책이 같은 숫자로 보인다. 쿼드로터는 전자가
        # 가능하고, 그게 5a 를 정체시킨 yaw-lock 이다. wrap 을 풀어 부호까지 누적한다.
        self._yaw_prev = self.TRACK.start_yaw
        self._yaw_rotation = 0.0
        self._frontier_start = False
        # super().reset() 안에서 _computeObs → _advance_gate_progress 가 불리므로 먼저 있어야 한다.
        self._prev_pos = self.TRACK.start_position.copy()
        self._prev_dist = float(np.linalg.norm(self.TRACK.gates[0].position - self._prev_pos))

        obs, info = super().reset(seed=seed, options=options)

        # 업틸트·게이트 방위각은 super().reset() 이 np_random 을 시드한 **뒤**에 뽑아야 시드
        # 재현성이 있다. 둘 다 관측을 바꾸므로 뽑고 나서 obs 를 다시 만든다 (교란 경로는
        # 어차피 다시 만든다).
        lo, hi = self.CAMERA_UPTILT_RANGE
        self._camera_uptilt = float(self.np_random.uniform(lo, hi)) if hi > lo else float(lo)
        if self.BEARING_CEIL_DEG is not None:
            self._resample_gate_bearing()
        obs = self._build_observation().reshape(1, _OBS_DIM).astype(np.float32)

        if self.INIT_PERTURB is not None:
            obs = self._perturb_initial_state()
            # 진행량 기준을 교란이 끝난 "실제" 시작 위치로 다시 잡는다. 트랙 시작점 그대로 두면
            # 첫 스텝 r_prog 에 교란량만큼의 가짜 점프가 실린다.
            self._prev_pos = self.pos[0, :].copy()
            self._prev_dist = float(np.linalg.norm(self.TRACK.gates[0].position - self._prev_pos))
            # yaw 누적 기준도 교란 후 실제 기수로 다시 잡는다. 안 그러면 첫 스텝에 교란량이
            # 그대로 "회전했다"고 적산된다 — 전방위 드릴에서는 그게 최대 π 라 yaw_follow
            # 지표가 통째로 망가진다 (±20° 교란일 때는 작아서 안 보였다).
            self._yaw_prev = float(self.rpy[0, 2])

        # 프런티어 리셋은 **교란 뒤**에 온다. 저장된 상태가 위치·자세·속도를 전부 덮으므로
        # 교란 결과는 버려진다 (그 상태는 실제 비행에서 나온 것이라 교란을 더할 대상이
        # 아니다). 뽑기를 교란보다 **뒤에** 두는 이유는 난수 수열이다 — 뱅크가 비어 있으면
        # 호출 자체가 없어 이전 단계와 수치적으로 같고, 있으면 교란의 난수 소비가
        # 뱅크 유무와 무관하게 동일하다.
        states = self._frontier_bank.get(self.TRACK_NAME)
        if states is not None and len(states) > 0 and self._frontier_prob > 0.0:
            if float(self.np_random.random()) < self._frontier_prob:
                obs = self._restore_frontier_state(states)
                self._frontier_start = True
                # `info` 는 super().reset() 이 **복원 전에** 떠낸 스냅샷이다. 다시 만들지
                # 않으면 `frontier_start` 가 False 로 남고 `gate_idx` 도 0 으로 남는다 —
                # 둘 다 콜백의 게이팅 입력이라, 프런티어 에피소드가 "교란 없는 정상 시작"
                # 으로 집계되어 램프가 거짓 근거로 열린다. 예외가 안 나는 종류다.
                info = self._computeInfo()
        return obs, info

    def set_bearing_max_deg(self, value: float) -> None:
        """방위각 랜덤화 범위를 넓힌다 (학습 콜백이 SubprocVecEnv.env_method 로 호출).

        트랙 YAML 의 상한을 넘지 않는다. 상한이 없는 트랙에서는 아무 일도 하지 않으므로
        콜백이 트랙 종류를 몰라도 무해하게 부를 수 있다.
        """
        if self.BEARING_CEIL_DEG is None:
            return
        self._bearing_max_deg = float(np.clip(value, 0.0, self.BEARING_CEIL_DEG))

    def set_bank_perturb_deg(self, value: float) -> None:
        """초기 뱅크 교란 범위를 넓힌다 (P1 드릴. 학습 콜백이 env_method 로 호출).

        `set_bearing_max_deg` 와 같은 규약 — 상한(`InitPerturb.bank`)을 넘지 않고, 교란이
        꺼진 env 에서는 아무 일도 하지 않으므로 콜백이 설정을 몰라도 무해하게 부를 수 있다.
        """
        if self.INIT_PERTURB is None or self.BANK_CEIL_DEG <= 0.0:
            return
        self._bank_perturb_deg = float(np.clip(value, 0.0, self.BANK_CEIL_DEG))

    def set_yaw_drill_deg(self, value: float) -> None:
        """전방위 베어링 드릴 범위를 넓힌다 (4회차 처방 B. 학습 콜백이 env_method 로 호출).

        `set_bank_perturb_deg`·`set_bearing_max_deg` 와 같은 규약 — 상한
        (`InitPerturb.yaw_drill`)을 넘지 않고, 드릴이 꺼진 env 에서는 아무 일도 하지 않는다.
        """
        if self.INIT_PERTURB is None or self.YAW_DRILL_CEIL_DEG <= 0.0:
            return
        self._yaw_drill_deg = float(np.clip(value, 0.0, self.YAW_DRILL_CEIL_DEG))

    def set_frontier_bank(self, bank: dict[str, np.ndarray] | None, prob: float) -> None:
        """프런티어 리셋 분포를 넣는다 (5회차 처방 1. 학습 콜백이 env_method 로 호출).

        `bank` 는 **트랙 이름 -> (N, FRONTIER_DIM) 행렬**이다. 스칼라 배열 하나가 아니라
        트랙별 사전인 이유는 혼합 커리큘럼이 **같은 env 슬롯의 트랙을 바꾸기 때문**이다
        (`set_track`). 슬롯에 kidney 상태를 꽂아 둔 채 그 슬롯이 circle 로 재배정되면
        circle 에서 kidney 좌표로 시작하게 되고, 예외가 아니라 **조용히 어긋난다**.
        트랙 이름으로 찾으면 그 트랙의 상태만 쓰이고, 사전에 없는 트랙
        (circle·circle_cw)은 **아무 영향도 받지 않는다** — "circle·circle_cw 는 변경 없음"
        이 조건문이 아니라 자료 구조로 보장된다.
        """
        self._frontier_bank = (
            {
                str(name): np.asarray(rows, dtype=np.float32).reshape(-1, FRONTIER_DIM)
                for name, rows in bank.items()
            }
            if bank
            else {}
        )
        self._frontier_prob = float(np.clip(prob, 0.0, 1.0))

    def _restore_frontier_state(self, states: np.ndarray) -> np.ndarray:
        """저장된 상태 하나에서 에피소드를 시작한다 (5회차 처방 1의 본체).

        ── 왜 "유사 상황" 이 아니라 상태 자체인가 ────────────────────────────────────
        4회차(거울상 트랙 + 전방위 요 드릴)는 **전환 부호**를 노출했고 그 축에서는
        작동했다 (circle_cw 0 → 4.25랩). 그런데 죽던 두 전환(kidney g1→g2 ·
        figure8 g2→g3)에는 전이되지 않았다. `diag_frontier_gap.py` 로 재 보니 이유가
        분명하다 — 드릴 초기 분포와 실제 사망 상태가 **속도·거리 축에서 전혀 겹치지
        않는다**: 드릴은 속도 0.23~0.69 m/s · 게이트 거리 2.4~3.4m 인데, kidney 전환
        직후는 2.96~3.90 m/s · 11.45~11.59m 이고 figure8 은 5.65~6.93 m/s · 6.6~9.5m 다
        (겹침 0%). 방위는 100%/76% 겹쳤는데도 전이가 0% 였다 — **같은 방위를 거의 멈춰
        서서 겪는 것은 3~7 m/s 로 긴 간격을 건너는 것과 다른 과제**다.
        그래서 유사 상황을 합성하지 않고 **그 상태를 그대로 초기 분포에 넣는다.**

        ── 왜 critic 쪽에서도 필요한가 ──────────────────────────────────────────────
        그 구간에서 `V` 는 −10 으로 평탄하다 (CLAUDE.md "critic 이 이미 손실 처리한
        구간엔 벌점 추가가 흡수된다"). 평탄의 처방은 둘뿐이고 — 분포에 넣어 "여기서도
        회복 가능" 을 학습하게 하거나, 회복 행동을 노이즈 반경 안에 넣는 것 — 이것이
        전자다. 에피소드가 **그 상태에서 시작**하면 그 뒤 전부가 새 리턴 표본이 되므로
        critic 이 다시 추정할 수밖에 없다.

        ── 복원해야 하는 것 (빠뜨리면 조용히 어긋난다) ──────────────────────────────
        위치·자세·속도만 되돌리면 안 된다. 같이 맞춰야 하는 것 넷:
          - **`_gate_idx`** — 목표 게이트가 처음 게이트로 남아 있으면 관측 0~2항이
            엉뚱한 게이트 기준이 되어 그 상태가 아예 다른 상태가 된다.
          - **`action_buffer`** (관측 12~15 = 마지막 CTBR 액션) — 0 으로 두면 "방금
            아무 명령도 안 줬는데 6 m/s 로 날고 있다" 는, 비행 중에는 존재하지 않는
            관측이 된다. `_prev_action` 도 같이 맞춰 첫 스텝 `p_Δu` 가 그 액션 기준이
            되게 한다 (관측이 말하는 마지막 액션과 벌점 기준이 달라지면 안 된다).
          - **`_prev_pos`/`_prev_dist`** — 트랙 시작점 기준으로 남으면 첫 스텝
            `r_prog` 에 수 m 짜리 가짜 점프가 실린다 (`_perturb_initial_state` 와 같은 함정).
          - **`_yaw_prev`** — 안 맞추면 첫 스텝에 시작 기수와의 차이가 통째로 "회전했다"
            고 적산된다.
        복원하지 **않는** 것은 업틸트다 — 에피소드 속성(장착각)이라 이번 reset 에서 뽑은
        값을 그대로 쓴다. 상태 저장 시점의 값에 묶으면 랜덤화가 그만큼 좁아진다.

        **`_laps` 는 0 에서 시작한다** — 중간 게이트에서 출발하므로 첫 랩은 부분 랩이다.
        그래서 프런티어 에피소드는 `info["frontier_start"]` 로 표시하고, 랩·게이트 기반
        게이팅(트랙 혼합·요 드릴)에서 **제외**한다. 안 하면 `gate_idx >= 1` 이 시작부터
        참이라 요 드릴 램프가 거짓 근거로 열린다.
        """
        row = states[int(self.np_random.integers(len(states)))]
        pos = np.asarray(row[0:3], dtype=float)
        quat = np.asarray(row[3:7], dtype=float)
        self._gate_idx = int(round(float(row[13]))) % len(self.TRACK.gates)
        action = np.asarray(row[14:18], dtype=float)

        p.resetBasePositionAndOrientation(
            self.DRONE_IDS[0], pos, quat, physicsClientId=self.CLIENT
        )
        p.resetBaseVelocity(
            self.DRONE_IDS[0],
            linearVelocity=np.asarray(row[7:10], dtype=float),
            angularVelocity=np.asarray(row[10:13], dtype=float),
            physicsClientId=self.CLIENT,
        )
        self._updateAndStoreKinematicInformation()

        for _ in range(self.ACTION_BUFFER_SIZE):
            self.action_buffer.append(np.tile(action, (self.NUM_DRONES, 1)))
        self._prev_action = action.copy()
        self._prev_pos = self.pos[0, :].copy()
        self._prev_dist = float(
            np.linalg.norm(self.TRACK.gates[self._gate_idx].position - self._prev_pos)
        )
        self._yaw_prev = float(self.rpy[0, 2])
        return self._build_observation().reshape(1, _OBS_DIM).astype(np.float32)

    def frontier_state(self, action: np.ndarray) -> np.ndarray:
        """현재 상태를 프런티어 뱅크 한 줄로 떠낸다 (수집 경로가 매 스텝 부른다).

        복원 쪽(`_restore_frontier_state`)과 **같은 파일에 두는 것이 요점**이다 — 열 순서가
        어긋나면 속도가 각속도로 들어가는 식으로 조용히 깨진다. 각속도는 `self.ang_v`
        (= 월드 기준) 이고 `resetBaseVelocity` 도 월드 기준이라 변환이 필요 없다
        (CTBR 쪽의 동체 각속도와 혼동하지 말 것 — CLAUDE.md "좌표계").
        """
        return np.concatenate(
            [
                self.pos[0, :],
                self.quat[0, :],
                self.vel[0, :],
                self.ang_v[0, :],
                [float(self._gate_idx)],
                np.asarray(action, dtype=float).reshape(4),
            ]
        ).astype(np.float32)

    def _resample_gate_bearing(self) -> None:
        """게이트를 U(-β_max, +β_max) 에서 뽑은 방위각으로 옮긴다.

        PyBullet 바디는 resetSimulation 이후 _addObstacles 가 **이전** 트랙으로 이미 만들어
        놓았으므로 지우고 다시 만든다. 목표 게이트가 옮겨졌으니 r_prog 의 거리 기준도 다시
        잡는다 — 안 그러면 첫 스텝에 게이트 이동량만큼의 가짜 점프가 실린다.
        """
        limit = np.deg2rad(self._bearing_max_deg)
        self._gate_bearing = float(self.np_random.uniform(-limit, limit)) if limit > 0.0 else 0.0
        self.TRACK = self._base_track.with_bearing(self._gate_bearing)

        for body_id in self._gate_body_ids:
            p.removeBody(body_id, physicsClientId=self.CLIENT)
        self._addObstacles()

        self._prev_pos = self.pos[0, :].copy()
        self._prev_dist = float(np.linalg.norm(self.TRACK.gates[0].position - self._prev_pos))

    def _perturb_initial_state(self) -> np.ndarray:
        """에피소드 시작 상태를 교란한다 (Domain Randomization의 초기 조건 축).

        정지 호버에서만 출발하면 정책이 그 한 점 주변만 배운다. 게이트를 향해 기동하다 보면
        기울어진 자세·속도를 갖고 다음 구간에 들어가므로, 학습 분포가 그 상태를 포함해야 한다.
        실기체에서도 시작 자세·위치가 매번 정확할 수 없다.

        super().reset() 이 끝난 뒤(= PyBullet 월드가 초기화된 뒤) 바디 상태만 덮어쓰고
        캐시와 관측을 다시 만든다. BaseAviary 의 INIT_XYZS 를 건드리지 않으므로 교란이
        에피소드 간에 누적되지 않는다.

        ── P1 뱅크 드릴: 이 교란이 **고도 손실 처방의 본체**다 ──────────────────────
        5c 정책은 뱅크 30~50° 한 점의 트림만 외웠고, 그 밖(40~90°)에서는 명령 추력이
        필요값과 **부호가 반대**였다 (kidney 50-60° 에서 c=−0.555, 필요 +0.572). 원인은
        보상도 관측도 아니라 **그 구간이 커리큘럼에 한 번도 안 나온 것**이다 — circle 은
        94.4% 의 스텝이 30~50° 안에 있고 50° 초과가 0.1% 다. 그래서 처방은 λ 가 아니라
        **노출**이고, 그 노출을 가장 싸게 주는 지점이 에피소드 시작 상태다
        (CLAUDE.md "실패 구간이 미방문 구간이면 보상이 아니라 노출이 처방").

        **롤·피치를 독립으로 뽑으면 안 된다.** cos φ = cos(pitch)·cos(roll) 이므로 각각
        60° 면 총 뱅크가 75.5° 이고 천장 t2w·cos φ = 2.25·0.25 = 0.56 < 1 — 어떤 추력을
        줘도 고도를 못 버티는 (B) 영역이라 드릴이 아니라 그냥 사망이다. 총 뱅크 크기와
        기울임 방향을 뽑아 역산한다 (body-z = (sp·cr, −sr, cp·cr) 를 목표 방향에 맞춘다).
        이러면 총 뱅크가 정확히 `tilt` 라 상한 60° 의 천장이 1.125 > 1 로 **항상 복구 가능**
        하다 (전출력 수직가속 +1.23 m/s²).

        **z_bump 근거 — 60° 에서 복구에 필요한 고도.** "추력을 안 올린다"(= 지금 정책의
        실제 행동) 를 가정한 보수 모델:
          1. 반응 지연 0.25s (정책 12스텝) 동안 호버 추력 유지 → a_z = g(cos60°−1)
             = −4.91 m/s² → 낙하 0.153m, v_z −1.23 m/s
          2. ω_max 10 rad/s 로 60°(1.047 rad) 수평 복귀 = 0.105s. 그 구간 평균 cos φ
             ≈ cos30° → a_z −1.31 m/s² → 낙하 0.136m, v_z −1.36 m/s
          3. 수평에서 전출력 제동 a_z = g(t2w−1) = +12.3 m/s² → 낙하 1.36²/24.5 = 0.076m
          합계 **0.365m**. 여기에 초기 v_z 교란 −0.5 m/s 가 0.355s 동안 더해져 ≈0.18m,
          제동 거리도 늘어 **총 ≈0.55m**. → **z_bump 0.6m** (게이트 높이 1.05 → 시작 1.65).
        낙하량이 1−cos(tilt) 에 거의 비례하므로 가산도 **뽑힌 뱅크에 비례**해서 준다
        (램프 비율이 아니다 — 같은 램프 안에서도 얕은 뱅크는 여유가 덜 필요하다).

        **상한은 관측 분포가 정한다.** 더 올리면 노출 구멍을 메우려다 **새 분포 이동**을
        만든다 (CLAUDE.md "이전 단계에서 상수였는데 다음 단계에서 변하는 관측 차원"):
        5b circle 의 관측 2번(`p_gi.z`) 실측 범위가 [0.000, 0.674] 이라 게이트 높이 기준
        +0.674m 가 학습된 상한이다. 0.6m 는 그 안쪽(여유 0.074m)이고, 위 물리 요구값
        0.55m 가 마침 거기 들어맞는다 — 우연이지만 들어맞지 않았다면 램프 상한을
        60° 보다 낮춰야 했다.

        **나머지 교란도 같은 비율로 스케일한다.** 램프 0 에서 교란이 완전히 0 이어야
        5c 체크포인트의 초기 분포와 같아져 워밍스타트가 성립한다 (InitPerturb 주석).

        ── 4회차 처방 B: 전방위 베어링 드릴 ───────────────────────────────────────
        단일 circle 은 **반시계만** 돌아서 "게이트 i 중심을 게이트 i+1 로컬로 변환한"
        벡터가 4개 전환 전부 (−6, +6) = **앞-왼쪽 한 점**이다. 정책은 그 한 점만 배웠고,
        부호가 다른 전환(kidney g1→g2 = 뒤-왼쪽, figure8 g2→g3 = 앞-오른쪽)에서 무너졌다.
        거울상 트랙(`circle_cw`)이 좌/우를 열지만 **앞/뒤는 트랙 기하로 열 수 없다** —
        3종 통틀어 "뒤" 전환은 kidney g1→g2 단 하나이고, 트랙 기하는 안 바꾸는 것이
        이 처방의 전제다. 그래서 같은 **상태 부류**(목표 게이트가 기수 뒤에 있다)를
        시작 요로 공급한다: 요를 ±180° 까지 뽑으면 목표 게이트가 드론 기준 임의 방위
        (뒤쪽 포함)에 놓인다. 트랙을 안 건드리고 **모든 트랙에** 그 노출이 깔린다.

        **요는 복구 가능성을 바꾸지 않는다 — 그래서 z_bump 를 안 올린다.**
        천장은 `t2w·cos φ` 이고 `cos φ = R[2,2] = cos(pitch)·cos(roll)` 이라 **요와
        무관**하다 (회전 행렬의 요는 월드 z 축을 축으로 하는 회전이라 body-z 의 z 성분을
        안 건드린다). 따라서 뱅크 60° × 요 180° 조합도 천장이 1.125 > 1 로 그대로
        복구 가능이고, z_bump 근거인 3단 낙하 모델의 입력(tilt)도 바뀌지 않는다.
        테스트로 고정: `test_yaw_drill_does_not_change_the_recoverable_cone`.
        (요가 바꾸는 것은 "어느 쪽으로 가속하게 되는가" 뿐이고, 그건 정확히 이 드릴이
        노출시키려는 것이다.)

        **뱅크 램프와 곱하지 않는다.** `frac` 에 걸면 "뱅크가 열려야 베어링이 열린다" 는
        없는 종속이 생긴다. 대신 **뽑는 횟수는 그대로 1회**다 (`rng.uniform` 호출을
        늘리면 같은 시드의 이후 난수열이 전부 밀려 이전 실행 재현이 깨진다) — 폭만
        더한다. 두 램프가 다 0 이면 폭이 정확히 0 이라 교란 없는 시작과 수치적으로 같다.
        """
        cfg = self.INIT_PERTURB
        rng = self.np_random
        # 램프 비율. 상한이 0(= 뱅크 드릴을 안 쓰는 호출 경로)이면 교란을 전부 그대로 쓴다.
        frac = (
            1.0
            if self.BANK_CEIL_DEG <= 0.0
            else float(np.clip(self._bank_perturb_deg / self.BANK_CEIL_DEG, 0.0, 1.0))
        )
        pos_r, vel_r, ang_r = cfg.pos * frac, cfg.vel * frac, cfg.ang_vel * frac
        bank_r, yaw_r = cfg.bank * frac, cfg.yaw * frac

        # 자세를 먼저 뽑는다 — 고도 가산이 **뽑힌 뱅크에 비례**하기 때문이다 (아래).
        tilt = float(rng.uniform(0.0, bank_r))
        azim = float(rng.uniform(-np.pi, np.pi))
        roll = float(-np.arcsin(np.sin(tilt) * np.sin(azim)))
        pitch = float(np.arctan2(np.sin(tilt) * np.cos(azim), np.cos(tilt)))
        # 요 폭 = (뱅크 램프에 묶인 기존 교란) + (독립 램프인 전방위 드릴). π 로 클립 —
        # 그 이상은 wrap 되어 같은 방위를 두 번 세는 것뿐이다.
        yaw_spread = float(min(yaw_r + np.deg2rad(self._yaw_drill_deg), np.pi))
        rpy = np.array([roll, pitch, self.TRACK.start_yaw + rng.uniform(-yaw_spread, yaw_spread)])

        # 고도 가산은 램프 비율이 아니라 **이 에피소드에 실제로 뽑힌 뱅크**에 비례한다.
        # 램프 비율에 걸면 같은 램프 안의 얕은 뱅크 에피소드가 쓸데없이 높이 떠서 관측
        # 상한(+0.674m)을 그만큼 더 먹고, 반대로 깊은 뱅크가 낮은 고도에서 시작하는
        # 조합(= 복구 불가)이 남는다. 비례로 묶으면 "필요한 만큼만" 올라가고 그 조합이
        # 구조적으로 안 나온다. `cfg.bank` 로 나누므로 상한 뱅크에서 정확히 z_bump 다.
        z_offset = cfg.z_bump * (tilt / cfg.bank) if cfg.bank > 0 else 0.0
        pos = self.TRACK.start_position + np.array(
            [
                rng.uniform(-pos_r, pos_r),
                rng.uniform(-pos_r, pos_r),
                # 수직 교란은 **별도 반경**이고 기본 0 이다 (InitPerturb.pos_z 주석) —
                # z_bump 와 더해지면 상향 이탈이 관측 상한을 넘는다.
                rng.uniform(-cfg.pos_z * frac, cfg.pos_z * frac) + z_offset,
            ]
        )
        pos[2] = max(pos[2], 0.1)  # 시작하자마자 지면에 박히면 교란이 아니라 그냥 실패다

        p.resetBasePositionAndOrientation(
            self.DRONE_IDS[0], pos, p.getQuaternionFromEuler(rpy), physicsClientId=self.CLIENT
        )
        p.resetBaseVelocity(
            self.DRONE_IDS[0],
            linearVelocity=rng.uniform(-vel_r, vel_r, 3),
            angularVelocity=rng.uniform(-ang_r, ang_r, 3),
            physicsClientId=self.CLIENT,
        )
        self._updateAndStoreKinematicInformation()
        return self._build_observation().reshape(1, _OBS_DIM).astype(np.float32)

    def _preprocessAction(self, action):
        """p_Δu용 액션 변화량을 여기서 잡는다.

        스텝당 정확히 한 번 불리는 지점이라 중복 계산이 없고, BaseRLAviary의 action_buffer가
        에피소드 경계에서 비워지지 않는 문제(이전 에피소드 액션이 남는다)도 피할 수 있다.
        PolicyRepeatWrapper 반복 구간에서는 액션이 그대로라 Δu=0 — 정책 스텝에서만 값이 생긴다.
        """
        curr = np.asarray(action, dtype=float).reshape(self.NUM_DRONES, 4)[0, :]
        self._delta_action = np.zeros(4) if self._prev_action is None else curr - self._prev_action
        self._prev_action = curr.copy()
        return super()._preprocessAction(action)

    def _advance_gate_progress(self) -> None:
        yaw = float(self.rpy[0, 2])
        self._yaw_rotation += _wrap_to_pi(yaw - self._yaw_prev)
        self._yaw_prev = yaw

        curr_pos = self.pos[0, :].copy()
        gate = self.TRACK.gates[self._gate_idx]

        dist = float(np.linalg.norm(gate.position - curr_pos))
        self._progress_delta = self._prev_dist - dist

        self._last_pass = check_gate_pass(gate, self._prev_pos, curr_pos, self.TRACK.gate_inner)
        crossing = gate_crossing(gate, self._prev_pos, curr_pos) if self._last_pass else None
        self._pass_offset = float(np.hypot(*crossing)) if crossing is not None else 0.0

        if self._last_pass:
            # 통과 시점의 사이드슬립 β_body [rad]. 통과율로는 "기수를 돌려 선회한" 정책과
            # "기수 고정하고 횡이동으로 지나간" 정책이 **같은 1.00** 으로 보이므로, 4단계
            # 2차 진단에서 그 둘을 가른 지표를 게이트별로 남긴다 (CLAUDE.md "우회 경로는
            # 하나만 넣어보면 안 된다" 표의 β_body 열). 0 = 기수 방향 전진, π/2 = 순수 횡이동.
            #
            # p_slip 과 달리 min_speed 게이트를 걸지 않는다 — 벌점이 아니라 진단값이고,
            # 게이트 통과 순간의 속력은 정지 근처가 아니다. 또 여기서만 구하므로 통과하지
            # 않은 스텝의 값은 직전 통과 값이 남는다 → gate_passed 인 스텝만 집계할 것.
            rot = np.array(p.getMatrixFromQuaternion(self.quat[0, :])).reshape(3, 3)
            v_body = rot.T @ self.vel[0, :]
            self._pass_slip = abs(float(np.arctan2(v_body[1], v_body[0])))
            # 인덱스는 **전진 전** 값이다. 아래에서 _gate_idx 가 올라가므로 여기서 잡아둔다 —
            # info 의 gate_idx 로 집계하면 "다음 목표" 기준이 되어 한 칸씩 밀린다.
            self._pass_gate_idx = self._gate_idx

        # 목표 게이트를 역방향으로 지나면 실패다 (실물 레이싱의 순서 규칙). **목표 게이트만**
        # 본다 — 이미 지나온 게이트로 되돌아 들어가는 건 r_prog 손실로 알아서 벌받고,
        # 전 게이트를 다 보면 랩 중 흔들림이 거짓 실패를 만든다. 목표만 보면 규칙이 관측
        # (상대 좌표)만으로 판정 가능해 마르코프성도 유지된다.
        if not self._last_pass and check_gate_reverse_pass(
            gate, self._prev_pos, curr_pos, self.TRACK.gate_inner
        ):
            self._reverse_pass = True

        if self._last_pass:
            if self._gate_idx < len(self.TRACK.gates) - 1:
                self._gate_idx += 1
            elif self.TRACK.loop:
                # 순환 코스: 목표가 첫 게이트로 돌아가고 비행이 계속된다.
                self._gate_idx = 0
                self._laps += 1
            else:
                # 마지막 게이트 통과 = 과제 완료. 여기서 끝내지 않으면 목표가 사라진 채로
                # 에피소드가 계속되고, r_prog 가 방금 지나온 게이트를 계속 가리켜 전진에
                # 벌점을 준다 — 결국 코스 이탈 p_crash 가 성공 경로에만 확정으로 붙는다.
                # (실측: 통과 +7.83 → 통과 후 -11.97. 호버가 통과를 이겨서 정책이 통과를
                #  학습했다가 다시 잊었다.)
                self._succeeded = True
            # 목표가 바뀌면 거리 기준도 새 게이트로 옮긴다. 안 그러면 다음 스텝 r_prog 에
            # 게이트 간 거리만큼의 가짜 점프가 실린다.
            dist = float(np.linalg.norm(self.TRACK.gates[self._gate_idx].position - curr_pos))

        self._prev_dist = dist
        self._prev_pos = curr_pos

    # ------------------------------------------------------------------ observation

    def _observationSpace(self):
        low = -np.inf * np.ones((1, _OBS_DIM))
        high = np.inf * np.ones((1, _OBS_DIM))
        return spaces.Box(low=low, high=high, dtype=np.float32)

    def _computeObs(self):
        # BaseAviary.step()이 obs -> reward -> terminated 순으로 부르므로, 스텝당 한 번만
        # 필요한 상태(진행량·통과·충돌)를 여기서 갱신해두고 나머지는 읽기만 한다.
        self._advance_gate_progress()
        # 코스 이탈도 충돌과 똑같이 p_crash 대상이다. 벌점 없이 에피소드를 끝내는 탈출구가
        # 되면 경계 밖으로 나가는 게 최적 정책이 된다.
        self._collided = self._check_collision()
        self._out_of_bounds = self._check_course_departure()
        # 역방향 통과도 p_crash 대상이다. 벌점 없이 끝내면 노이즈 바닥을 피하는 탈출구가 되고
        # (코스 이탈을 p_crash 에 넣은 것과 같은 이유), 무효 처리만 하면 애초에 막지 못한다 —
        # 점수를 받는 쪽은 되돌아오는 교차이기 때문이다. λ 를 새로 두지 않고 p_crash 를
        # 재사용하는 이유: 같은 종류의 종료(과제 위반으로 에피소드 끝)이고, 새 항을 두면
        # 이전 단계 체크포인트의 보상 스케일이 바뀐다.
        self._crashed = self._collided or self._out_of_bounds or self._reverse_pass
        # 에피소드가 끝나면 구간 중간이라도 보상을 내보내야 한다 (안 그러면 마지막 구간, 특히
        # p_crash 나 r_gate 가 통째로 버려진다). _computeReward 가 _computeTerminated 보다
        # 먼저 불리므로 여기서 미리 판정해둔다. _succeeded 도 포함해야 성공 스텝의 r_gate 가
        # 구간 중간에 끊겨도 살아남는다.
        self._episode_over = self._crashed or self._succeeded or self._computeTruncated()
        return self._build_observation().reshape(1, _OBS_DIM).astype(np.float32)

    def _build_observation(self) -> np.ndarray:
        """21차원: MonoRace 20차원 + 업틸트(1).

        [p_gi(3), v_gi(3), Φ(3), Ω(3), ω(4), p_gi,gi+1(3), ψ_gi,gi+1(1), θ_uptilt(1)]

        Φ(3) = [롤, 피치, **목표 게이트 기준 상대 요**]. 롤·피치는 월드(중력) 기준 그대로다.
        게이트가 roll=pitch=0 인 수직 프레임이라 게이트 좌표계의 z 축이 월드 z 와 같고,
        따라서 요만 게이트 기준으로 다시 잡아도 축이 섞이지 않는다. 그 결과 관측 앞 9차원
        (p_gi · v_gi · Φ)이 모두 같은 기준계가 된다.

        **한때 월드 절대 요를 그대로 실었고, 그게 4->5 워밍스타트 붕괴의 원인이었다.**
        실측(runs/stage4_sliprev120, logs/warmstart_*): 1~3단계 트랙은 게이트 yaw=0 이라
        상대 = 절대(무변화)이고, 4단계는 절대 요 [-128°, +100°] 만 봤는데 circle 한 랩은
        요를 360° 쓸며 ±180° 를 넘는다 — 그 넘는 지점이 마침 게이트 2->3 사이다. 즉 절대
        요는 랩 트랙에서 영구히 분포 밖이다. 정보 손실은 없다: 4단계 트랙에서 이 차원을
        0 으로 가려도 성공률 1.00 -> 0.92 뿐이라, 상대화로 잃는 것보다 얻는 불변성이 크다.

        가정(미확정, 실측/설계 확정 시 교체):
          - ω(4): 실제 모터 RPM이 아니라 정책이 낸 마지막 CTBR 정규화 액션 [c,ωx,ωy,ωz].
            CLAUDE.md 지침대로, 우리 액션 공간이 4모터 명령이 아니므로 p_u 보상항과
            달리 관측에서는 "정책이 실제로 낸 값"을 그대로 노출한다.
        """
        state = self._getDroneStateVector(0)
        pos_world, quat, rpy = state[0:3], state[3:7], state[7:10]
        vel_world, ang_vel_world = state[10:13], state[13:16]

        gate = self.TRACK.gates[self._gate_idx]
        p_gi = gate.to_local(pos_world)
        v_gi = gate.rotation().T @ vel_world
        phi = np.array([rpy[0], rpy[1], _wrap_to_pi(float(rpy[2]) - gate.yaw)])
        rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        omega_body = CTBRRateControl.world_to_body_rates(ang_vel_world, rot)
        last_action = self.action_buffer[-1][0, :] if len(self.action_buffer) > 0 else np.zeros(4)

        # **순환 트랙에서는 마지막 게이트의 다음이 0번 게이트다.** 되감지 않으면 마지막
        # 게이트를 목표로 하는 동안 16~19 번이 0 으로 고정되는데, 그 0 은 `loop: false` 에서
        # "여기가 결승선" 을 뜻하던 값이다 — 계속 날아야 하는 코스에서 정반대 신호가 된다.
        # 실측(5a 정책 · circle · 8시드): 랩은 완주하는데 되감기 직후 65~72 스텝에 전부
        # 추락했고, 그 구간 진입 속도가 5.2~5.6 m/s 로 5a 가 게이트 출구에서 본 최대(4.1)를
        # 52% 넘었다 — 마지막 게이트를 결승선으로 알고 전력 가속한 결과다.
        # 5a→5b 워밍스타트에 대해 이 변경은 **분포 밖으로 나가지 않는다**: circle 은 게이트
        # 간격이 90° 로 균일해서 되감은 값 (6, 6, 0, π/2) 이 0~2 번 게이트에서 이미 보던
        # 값과 정확히 같다. 그래서 `--zero-obs-dims` 가 필요 없고, 오히려 쓰면 안 된다 —
        # 그 열은 상수 잔여값이 아니라 **이미 학습된 가중치**다 (4→5 때와 다른 점).
        next_idx = self._gate_idx + 1
        if next_idx >= len(self.TRACK.gates):
            next_idx = 0 if self.TRACK.loop else -1
        if next_idx >= 0 and next_idx != self._gate_idx:
            next_gate = self.TRACK.gates[next_idx]
            p_next = gate.to_local(next_gate.position)
            psi_next = np.array([_wrap_to_pi(next_gate.yaw - gate.yaw)])
        else:
            # 다음 게이트가 없다 — 마지막 게이트(loop: false)이거나 게이트가 하나뿐인 트랙.
            # 후자에서 되감으면 자기 자신을 가리켜 항상 0 이 되므로 결과는 같지만, 의미가
            # "다음 게이트 없음" 인 쪽이 맞다.
            p_next = np.zeros(3)
            psi_next = np.zeros(1)

        # 21번째: 카메라 업틸트 [rad]. 에피소드 내내 상수이고 에피소드마다 바뀐다.
        # 단위를 rad 로 두어 Φ(오일러각)와 같은 스케일을 유지한다.
        uptilt = np.array([self._camera_uptilt])

        return np.concatenate([p_gi, v_gi, phi, omega_body, last_action, p_next, psi_next, uptilt])

    # ------------------------------------------------------------------ reward / termination

    def _computeReward(self):
        """보상은 정책 스텝(1/48s)당 한 번만 나온다. 그 사이 스텝은 0을 반환한다.

        GateEnv.step()은 각속도 루프 주기(240Hz)로 도는데, 매 스텝 보상을 계산해 래퍼가
        더하면 상태 항이 policy_repeat 배로 들어가고 λ가 rate_loop_hz에 묶인다
        (240→480으로 바꾸면 조용히 2배). 그래서 구간 동안 모아두었다가 경계에서 합산한다.

          - 상태 항(p_rate, p_perc, p_u): 구간 평균. 합이 아니라 평균이라 λ가 주기와 무관해지고,
            끝점 샘플링과 달리 구간 중간의 급격한 기동도 놓치지 않는다.
          - 이벤트 항(r_gate, p_offset, p_crash)과 p_Δu: 구간 내 1회만 발동하므로 그대로 합.
            끝점 샘플링이면 구간 중간의 게이트 통과를 통째로 놓친다.
          - r_prog: 거리차를 구간 내내 더해뒀다가 경계에서 한 번 클리핑한다.
            CLAUDE.md 명세대로 Δt=1/48s 기준이 되고, 게이트 전환 시 재기준도 자동으로 따라온다.
        """
        state = self._getDroneStateVector(0)
        rot = np.array(p.getMatrixFromQuaternion(state[3:7])).reshape(3, 3)

        self._substep += 1
        self._acc_progress += self._progress_delta
        boundary = self._substep >= self.policy_step_substeps or self._episode_over

        ctx = RewardContext(
            progress_delta=self._acc_progress if boundary else 0.0,
            passed=self._last_pass,
            pass_offset=self._pass_offset,
            body_rates=CTBRRateControl.world_to_body_rates(state[13:16], rot),
            theta_cam=self._camera_angle_to_gate(state[0:3], rot),
            # p_slip: 각도는 동체계 속도로 재고(표준 사이드슬립), 저속 게이트는 월드 수평
            # 속력에 건다. rot 은 동체->월드이므로 전치가 월드->동체다.
            vel_body=rot.T @ state[10:13],
            speed_xy=float(np.linalg.norm(state[10:12])),
            delta_action=self._delta_action,
            # p_u 는 각속도 채널이 아니라 CTBR 레이어가 실제로 낸 RPM에 건다 (CLAUDE.md).
            # last_clipped_action 이 _preprocessAction 의 출력(RPM)이다.
            motor_norm=self.last_clipped_action[0, :] / self.ctbr_ctrl[0].MAX_RPM,
            crashed=self._crashed,
        )
        _, terms = self.reward_fn.compute(ctx)
        for name, value in terms.items():
            self._acc_terms[name] += value

        if not boundary:
            self._last_reward_terms = dict.fromkeys(TERM_NAMES, 0.0)
            return 0.0

        for name in _MEAN_TERMS:
            self._acc_terms[name] /= self._substep
        self._last_reward_terms = self._acc_terms
        total = float(sum(self._acc_terms.values()))

        self._substep = 0
        self._acc_progress = 0.0
        self._acc_terms = dict.fromkeys(TERM_NAMES, 0.0)
        return total

    def _camera_angle_to_gate(self, pos_world: np.ndarray, rot_body_to_world: np.ndarray) -> float:
        """카메라 광축과 목표 게이트 방향 사이 각 θ_cam [rad] (p_perc 용).

        광축은 동체 x축(전방)을 업틸트만큼 위로 젖힌 방향. 업틸트는 에피소드마다 뽑히며
        (reset), 관측 21번째 차원으로 정책에도 알려준다 — 안 알려주면 같은 상태에 다른 벌점이
        붙어 p_perc 가 부분관측 잡음이 된다. (기체 스펙 미확정 — 실측 후 범위를 좁힌다.)
        """
        uptilt = self._camera_uptilt
        axis_world = rot_body_to_world @ np.array([np.cos(uptilt), 0.0, np.sin(uptilt)])

        to_gate = self.TRACK.gates[self._gate_idx].position - pos_world
        distance = float(np.linalg.norm(to_gate))
        if distance < 1e-9:  # 게이트 중심과 겹치면 방향이 정의되지 않는다
            return 0.0
        return float(np.arccos(np.clip(np.dot(axis_world, to_gate / distance), -1.0, 1.0)))

    def _computeTerminated(self):
        """성공도 terminated 다 — truncated 가 아니다.

        SB3(및 gymnasium 규약)에서 truncated 는 "더 갈 수 있었는데 잘랐다"라 부트스트랩
        V(s_T) 를 더하고, terminated 는 V(s_T)=0 으로 둔다. 마지막 게이트 통과는 과제가
        실제로 끝난 상태라 이후 가치가 없다. 여기서 truncated 를 쓰면 비평자가 추정한
        잔여 가치가 유령처럼 얹혀 성공 상태를 과대평가한다.
        """
        return self._crashed or self._succeeded

    def _computeTruncated(self):
        elapsed_sec = self.step_counter / self.PYB_FREQ
        return elapsed_sec >= self.TRACK.max_duration_sec

    def _termination_reason(self) -> str | None:
        """종료 사유. 아직 안 끝났으면 None.

        순서가 의미를 갖는다: 성공을 먼저 본다. 게이트를 통과하는 순간 프레임을 스쳐
        충돌로도 잡히는 경우가 있는데, 내경 안으로 정방향 통과했다면 그건 성공이다.
        """
        if self._succeeded:
            return "success"
        if self._collided:
            return "crash"
        if self._out_of_bounds:
            return "out_of_bounds"
        # 별도 사유로 내보낸다. crash 에 합치면 이 규칙이 에피소드를 얼마나 먹는지 안 보인다 —
        # 탐색 피해를 감시할 수 있어야 한다 (termination/reverse_pass).
        if self._reverse_pass:
            return "reverse_pass"
        if self._computeTruncated():
            return "timeout"
        return None

    def _computeInfo(self):
        info = {
            # 5c 트랙 혼합의 **집계 키**. 전체 평균은 circle 이 가린다 (에피소드가 14배 길고
            # 성공률 1.00) — 지표는 전부 이 키로 쪼개서 봐야 한다.
            "track": self.TRACK_NAME,
            # 속력 [m/s]. 5c 의 감시 대상이다 — 과속이 kidney·figure8 절벽의 원인이고
            # (r_min 1.80m 에서 8 m/s 는 뱅크 74.9° 요구, 절대 한계 63.6° 밖), 그게 줄어드는지는
            # 보상·통과율이 아니라 이 값으로만 보인다.
            "speed": float(np.linalg.norm(self.vel[0, :])),
            "gate_idx": self._gate_idx,
            "gate_passed": self._last_pass,
            # 통과 시점의 게이트 중심 오차(m). 3단계 성공 지표다 — 통과율은 2단계에서 이미
            # 1.00 이라 더 오르지 않고, p_offset 이 실제로 듣는지는 이 값으로만 보인다.
            # 통과하지 않은 스텝에서는 0.0 이므로 gate_passed 가 True 인 스텝만 집계할 것.
            "pass_offset": self._pass_offset,
            # 통과 시점 사이드슬립과 **그 통과의 게이트 인덱스**(전진 전). 둘 다 gate_passed
            # 가 True 인 스텝에서만 의미가 있다 (_advance_gate_progress 주석 참고).
            "pass_slip": self._pass_slip,
            "pass_gate_idx": self._pass_gate_idx,
            "laps": self._laps,
            # 4단계(선회) 지표 한 쌍. 필요한 꺾임은 2·bearing 이고 yaw_rotation 이 그걸 따라가야
            # 선회를 배운 것이다. 하나만 보면 안 된다 — 둘의 **비**가 지표다.
            "gate_bearing": self._gate_bearing,
            "yaw_rotation": self._yaw_rotation,
            "reward_terms": dict(self._last_reward_terms),  # 학습 곡선 로깅용 항별 분해
            # 이 에피소드가 프런티어 리셋으로 시작했는가 (5회차 처방 1). **게이팅에서 빼기
            # 위한 플래그다** — 중간 게이트에서 출발하므로 `gate_idx >= 1` 이 시작부터
            # 참이고 `laps` 는 부분 랩이다. 안 빼면 요 드릴 램프가 거짓 근거로 열리고
            # 트랙 혼합 비중이 통과하지 않은 트랙에서 올라간다.
            "frontier_start": self._frontier_start,
        }
        reason = self._termination_reason()
        if reason is not None:
            info["termination"] = reason
        return info

    def _check_collision(self) -> bool:
        """getContactPoints 가 아니라 getClosestPoints 를 쓴다.

        getContactPoints 는 직전 stepSimulation 시작 시점에 계산된 접촉을 돌려주므로,
        한 스텝 안에 지면·프레임을 파고드는 빠른 기체는 그 스텝에서 0이 나와 한 박자 늦는다.
        실제로 지면 추락 시 z=-0.0007 인 스텝에서 contact=0 / closest=1 이었고,
        그 스텝에 코스 이탈로 먼저 종료돼 p_crash 가 발동하지 못했다.
        getClosestPoints 는 현재 위치에서 즉시 계산하므로 지연이 없다.
        """
        drone_id = self.DRONE_IDS[0]
        targets = [self.PLANE_ID, *self._gate_body_ids]
        return any(
            len(
                p.getClosestPoints(
                    bodyA=drone_id, bodyB=body_id, distance=0.0, physicsClientId=self.CLIENT
                )
            )
            > 0
            for body_id in targets
        )

    def _check_course_departure(self) -> bool:
        pos = self.pos[0, :]
        # 중심은 시작점이 아니라 **트랙 중심**이다 (Track.bounds_center_xy 주석 참고).
        # 시작점 기준이면 circle 의 반대편 게이트가 경계 밖이라 한 바퀴를 못 돈다.
        dxy = pos[0:2] - self.TRACK.bounds_center_xy
        if np.linalg.norm(dxy) > self.TRACK.bounds_xy_radius:
            return True
        return not (self.TRACK.bounds_z_min <= pos[2] <= self.TRACK.bounds_z_max)


def _wrap_to_pi(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)
