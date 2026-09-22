"""CTBR 액션 타입을 쓰는 RL aviary.

gym-pybullet-drones의 ActionType enum에는 body-rate 입력이 없다. enum을 수정하는 대신
BaseRLAviary를 상속해 액션 해석만 교체한다 — 클론한 upstream 저장소를 건드리지 않아야
이후 upstream 갱신 시 충돌이 없다.

ActionType.RPM 으로 super()를 초기화하는 이유:
BaseRLAviary는 ACT_TYPE으로 (1) 액션 공간 크기, (2) 관측에 붙는 액션 버퍼 폭,
(3) DSLPIDControl 인스턴스 생성 여부를 결정한다. RPM은 크기 4에 부가 컨트롤러를
만들지 않으므로 CTBR과 배선이 정확히 일치한다. 실제 액션 해석은 _preprocessAction
오버라이드에서 전부 대체되므로 RPM 의미는 남지 않는다.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics

from trackb.control.ctbr import CTBRConfig, CTBRRateControl, default_config_path

# 각속도 루프 이산 안정성 경계. alpha_des = kp·e 는 연속계에서 시간상수 1/kp 인
# 1차 지연이지만, 전진 오일러로 이산화하면 kp·dt >= 2 에서 발산하고 1 부근에서 진동한다.
# 여유를 두고 0.3 을 초과하면 경고한다.
_KP_DT_WARN = 0.3
_KP_DT_ERROR = 1.0


class CTBRAviary(BaseRLAviary):
    """정책 출력 [c, wx, wy, wz] (각 [-1,1])를 각속도 PID로 모터 RPM까지 변환하는 환경."""

    def __init__(
        self,
        drone_model: DroneModel = DroneModel.CF2X,
        num_drones: int = 1,
        neighbourhood_radius: float = np.inf,
        initial_xyzs=None,
        initial_rpys=None,
        physics: Physics = Physics.PYB,
        pyb_freq: int | None = None,
        ctrl_freq: int | None = None,
        gui: bool = False,
        record: bool = False,
        obs: ObservationType = ObservationType.KIN,
        ctbr_config: str | Path | CTBRConfig | None = None,
    ):
        if isinstance(ctbr_config, CTBRConfig):
            self.CTBR_CONFIG = ctbr_config
        else:
            self.CTBR_CONFIG = CTBRConfig.from_yaml(ctbr_config or default_config_path())

        # 각속도 루프 주기(=이 환경의 ctrl_freq)는 정책 주기와 분리되어 있다.
        # 정책은 PolicyRepeatWrapper로 이 환경을 감싸 policy_hz로 명령을 낸다.
        # 미지정 시 config의 rate_loop_hz를 쓴다 — 주기를 코드에 하드코딩하지 않는다.
        ctrl_freq = ctrl_freq if ctrl_freq is not None else self.CTBR_CONFIG.rate_loop_hz
        pyb_freq = pyb_freq if pyb_freq is not None else self.CTBR_CONFIG.rate_loop_hz

        self.ctbr_ctrl = [
            CTBRRateControl(drone_model_value=drone_model.value, config=self.CTBR_CONFIG)
            for _ in range(num_drones)
        ]

        self._check_rate_loop_sampling(ctrl_freq)

        super().__init__(
            drone_model=drone_model,
            num_drones=num_drones,
            neighbourhood_radius=neighbourhood_radius,
            initial_xyzs=initial_xyzs,
            initial_rpys=initial_rpys,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=obs,
            act=ActionType.RPM,  # 배선용. 해석은 _preprocessAction 에서 전부 대체된다.
        )

    # ------------------------------------------------------------------ guards

    def _check_rate_loop_sampling(self, ctrl_freq: int) -> None:
        """각속도 루프는 ctrl_freq로 돌기 때문에 ctrl_freq가 낮으면 발산한다.

        BaseAviary.step()은 _preprocessAction()을 스텝당 한 번만 부르고 결과 RPM을
        PYB_STEPS_PER_CTRL 번 그대로 적용한다. 즉 각속도 루프 샘플링 주파수 = ctrl_freq 다.
        HoverAviary 기본값인 ctrl_freq=30 에서는 kp·dt = 1.0 이 되어 못 쓴다.

        실기체에서는 PX4 각속도 루프가 ~1 kHz로 정책(50~100 Hz)과 무관하게 돈다.
        시뮬에서 이를 흉내내려면 ctrl_freq를 pyb_freq(240)와 같게 두는 것이 가장 가깝다.
        정책을 더 낮은 주기로 돌리고 싶으면 action repeat 래퍼를 쓸 것.
        """
        kp_dt = float(np.max(self.CTBR_CONFIG.kp)) / ctrl_freq
        msg = (
            f"CTBR 각속도 루프가 ctrl_freq={ctrl_freq} Hz 로 샘플링된다 "
            f"(max kp·dt = {kp_dt:.3f}). "
            f"ctrl_freq 를 {int(np.ceil(np.max(self.CTBR_CONFIG.kp) / _KP_DT_WARN))} Hz 이상으로 "
            "올리거나 config의 kp 를 낮출 것."
        )
        if kp_dt >= _KP_DT_ERROR:
            raise ValueError("[CTBR] 각속도 루프가 발산한다. " + msg)
        if kp_dt > _KP_DT_WARN:
            warnings.warn("[CTBR] 각속도 루프 샘플링이 빠듯하다. " + msg, RuntimeWarning, stacklevel=3)

    # ------------------------------------------------------------------ core

    def _preprocessAction(self, action):
        """(NUM_DRONES, 4) CTBR 액션 → (NUM_DRONES, 4) 모터 RPM.

        BaseRLAviary와 동일하게 액션 버퍼에 원본 정규화 액션을 넣는다.
        관측에 들어가는 것은 RPM이 아니라 정책이 실제로 출력한 [-1,1] 값이어야
        보상항 p_Δu(액션 변화율 페널티) 계산과 일관된다.
        """
        action = np.asarray(action, dtype=float).reshape(self.NUM_DRONES, 4)
        self.action_buffer.append(action)

        rpm = np.zeros((self.NUM_DRONES, 4))
        for k in range(self.NUM_DRONES):
            state = self._getDroneStateVector(k)
            rot = np.array(p.getMatrixFromQuaternion(state[3:7])).reshape(3, 3)
            rpm[k, :] = self.ctbr_ctrl[k].compute_rpm(
                action=action[k, :],
                cur_ang_vel_world=state[13:16],  # BaseAviary는 월드 좌표계로 준다
                rot_body_to_world=rot,
                dt=self.CTRL_TIMESTEP,
            )
        return rpm

    def reset(self, seed=None, options=None):
        """에피소드 경계에서 PID 적분기/미분 상태를 비운다.

        안 하면 이전 에피소드에서 쌓인 적분값이 새 에피소드 첫 스텝에 토크로 튀어나와
        리셋 직후 거동이 에피소드 순서에 의존하게 된다 (학습 재현성이 깨진다).
        """
        for ctrl in self.ctbr_ctrl:
            ctrl.reset()
        return super().reset(seed=seed, options=options)

    # ------------------------------------------------------------------ utils

    def hover_action(self) -> np.ndarray:
        """호버 집합추력 + 각속도 0 에 해당하는 정규화 액션. 테스트/디버깅용."""
        ctrl = self.ctbr_ctrl[0]
        c = 2.0 * ctrl.WEIGHT / ctrl.MAX_COLLECTIVE_THRUST - 1.0
        return np.tile(np.array([c, 0.0, 0.0, 0.0]), (self.NUM_DRONES, 1))
