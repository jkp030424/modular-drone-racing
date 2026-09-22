"""정책 주기(policy_hz) / 각속도 루프 주기(rate_loop_hz) 분리 검증."""

import numpy as np
import pytest

from trackb.control.ctbr import CTBRConfig, default_config_path
from trackb.envs.policy_repeat import PolicyRepeatWrapper

from tests.test_ctbr import _BareCTBRAviary


def test_policy_repeat_computed_from_config():
    cfg = CTBRConfig.from_yaml(default_config_path())
    assert cfg.rate_loop_hz == 240 and cfg.policy_hz == 48
    assert cfg.policy_repeat == 5


def test_indivisible_frequencies_rejected():
    cfg = CTBRConfig.from_yaml(default_config_path())
    with pytest.raises(ValueError, match="나누어떨어져야"):
        CTBRConfig(**{**cfg.__dict__, "policy_hz": 50}).validate()


def test_wrapper_calls_rate_loop_repeat_times_per_policy_step():
    """정책 1스텝 = 각속도 루프 repeat번. 매번 최신 각속도로 재계산되므로
    RPM을 고정한 채 반복하는 것과 다르다 (rate_loop_hz == pyb_freq이므로
    PYB_STEPS_PER_CTRL=1 -> step_counter 증가량 = repeat)."""
    env = PolicyRepeatWrapper(_BareCTBRAviary())
    env.reset(seed=0)
    assert env.unwrapped.PYB_STEPS_PER_CTRL == 1

    env.step(env.unwrapped.hover_action())
    assert env.unwrapped.step_counter == env.repeat == 5


def test_wrapper_stops_early_on_termination():
    # BaseAviary.step()은 terminated 계산 "후" step_counter를 증가시키므로
    # step_counter>=2 조건은 3번째 내부 호출(카운터 0,1,2)에서 True가 되고,
    # 그 호출의 증가분까지 반영되어 최종 카운터는 3이 된다.
    class _TerminatesAfterThreeCalls(_BareCTBRAviary):
        def _computeTerminated(self):
            return self.step_counter >= 2

    env = PolicyRepeatWrapper(_TerminatesAfterThreeCalls())
    env.reset(seed=0)
    _, _, terminated, _, _ = env.step(env.unwrapped.hover_action())

    assert terminated is True
    assert env.unwrapped.step_counter == 3  # repeat=5 였다면 5까지 갔어야 한다


def test_explicit_repeat_overrides_config():
    env = PolicyRepeatWrapper(_BareCTBRAviary(), repeat=2)
    assert env.repeat == 2
    with pytest.raises(ValueError):
        PolicyRepeatWrapper(_BareCTBRAviary(), repeat=0)


def test_tracks_target_rate_through_wrapper():
    """policy_hz=48 로 명령해도(=5스텝마다 갱신) 각속도 루프는 매 스텝 재계산되어
    240Hz 단독 실행과 동일한 정상상태 오차로 수렴해야 한다."""
    from scipy.spatial.transform import Rotation

    env = PolicyRepeatWrapper(
        _BareCTBRAviary(initial_xyzs=np.array([[0, 0, 2.0]]))
    )
    env.reset(seed=0)
    action = env.unwrapped.hover_action()
    action[0, 1] = 0.5  # roll rate 0.5 -> 5 rad/s
    target = 0.5 * env.unwrapped.CTBR_CONFIG.max_body_rate[0]

    for _ in range(int(0.4 * env.unwrapped.CTBR_CONFIG.rate_loop_hz / env.repeat)):
        env.step(action)

    state = env.unwrapped._getDroneStateVector(0)
    measured = Rotation.from_quat(state[3:7]).as_matrix().T @ state[13:16]
    env.close()
    assert measured[0] == pytest.approx(target, rel=0.05)
