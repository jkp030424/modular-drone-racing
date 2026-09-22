"""정책 주기와 각속도 루프 주기 분리.

CTBRAviary.step()은 각속도 루프 주기(config의 rate_loop_hz)로 돈다. 정책이 매 스텝
새 명령을 내면 정책 주기가 곧 각속도 루프 주기가 되어 실기체(PX4 rate loop ~1kHz,
정책 수십 Hz)와 어긋난다. 이 래퍼는 정책이 낸 [c, wx, wy, wz]를 policy_repeat 번
그대로 유지하면서 CTBRAviary.step()을 반복 호출한다 — RPM을 고정하는 게 아니라,
매 반복마다 최신 각속도 피드백으로 PID를 다시 계산한다는 점이 중요하다
(CTBRAviary._preprocessAction이 매 호출마다 재계산하기 때문에 자동으로 그렇게 된다).
"""

from __future__ import annotations

import gymnasium as gym

from trackb.control.ctbr import CTBRConfig


class PolicyRepeatWrapper(gym.Wrapper):
    """정책 액션을 policy_repeat 번 반복 적용하는 action-repeat 래퍼."""

    def __init__(self, env: gym.Env, repeat: int | None = None):
        super().__init__(env)
        cfg: CTBRConfig = env.unwrapped.CTBR_CONFIG
        self.repeat = repeat if repeat is not None else cfg.policy_repeat
        if self.repeat < 1:
            raise ValueError(f"repeat 은 1 이상이어야 한다. got {self.repeat}")
        # 보상 적산 경계를 실제 반복 횟수에 맞춘다. repeat 오버라이드를 허용하므로 환경이
        # 따로 config 를 읽으면 불일치가 조용히 생긴다 — 래퍼를 단일 출처로 둔다.
        env.unwrapped.policy_step_substeps = self.repeat

    def step(self, action):
        total_reward = 0.0
        terms_sum: dict[str, float] = {}
        gate_passed = False
        pass_offset = 0.0
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            # 보상도 항별 분해도 반복 구간 전체를 합쳐야 한다. 마지막 내부 스텝의 info만
            # 돌려주면 첫 스텝에만 발동하는 항(p_delta_u)이 통째로 사라져서
            # info["reward_terms"] 합이 반환 보상과 어긋난다.
            for name, value in info.get("reward_terms", {}).items():
                terms_sum[name] = terms_sum.get(name, 0.0) + value
            if info.get("gate_passed", False):
                # 통과는 반복 구간 안쪽 스텝에서 일어날 수 있다. 마지막 내부 스텝의 info 만
                # 돌려주면 오프셋이 0 으로 덮여 3단계 지표가 통째로 사라진다.
                gate_passed = True
                pass_offset = info.get("pass_offset", 0.0)
            if terminated or truncated:
                break
        info = {**info, "reward_terms": terms_sum, "gate_passed": gate_passed, "pass_offset": pass_offset}
        return obs, total_reward, terminated, truncated, info
