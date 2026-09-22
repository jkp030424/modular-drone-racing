"""GateEnv 핵심 검증: 관측 차원과 보상 적산 주기."""

import numpy as np
import pybullet as p
import pytest

from trackb.envs.gate_env import GateEnv, InitPerturb, default_track_path
from trackb.envs.policy_repeat import PolicyRepeatWrapper


def test_observation_is_21_dim_and_finite():
    """MonoRace 20차원 + 카메라 업틸트 1차원 (Track B 전용 확장)."""
    env = GateEnv(gui=False)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (1, 21)
    assert np.all(np.isfinite(obs))
    env.close()


def test_camera_uptilt_randomizes_per_episode_and_is_observable():
    """업틸트는 에피소드마다 바뀌고 관측 마지막 차원에 그대로 실린다.

    관측에 안 실리면 같은 상태에 다른 p_perc 가 붙어 부분관측 잡음이 된다.
    """
    env = GateEnv(gui=False, curriculum_stage=4)
    lo, hi = env.CAMERA_UPTILT_RANGE
    seen = []
    for seed in range(4):
        obs, _ = env.reset(seed=seed)
        assert obs[0, -1] == pytest.approx(env._camera_uptilt)
        assert lo <= env._camera_uptilt <= hi
        seen.append(env._camera_uptilt)
    assert len(set(seen)) > 1  # 고정값이면 랜덤화가 안 먹은 것
    env.close()


def test_reward_emitted_once_per_policy_step():
    """보상은 각속도 루프 스텝(240Hz)이 아니라 정책 스텝(48Hz)마다 한 번만 나온다."""
    env = GateEnv(gui=False, curriculum_stage=1)
    env.reset(seed=0)
    spin = np.array([[0.0, 3.0, 0.0, 0.0]])  # 벌점이 확실히 걸리는 액션

    rewards = [env.step(spin)[1] for _ in range(env.policy_step_substeps)]
    assert rewards[:-1] == [0.0] * (env.policy_step_substeps - 1)
    assert rewards[-1] < 0
    env.close()


def test_init_perturb_varies_start_and_does_not_leak_progress():
    """교란은 에피소드마다 달라야 하고, 교란량이 첫 스텝 r_prog 에 가짜 점프로 실리면 안 된다."""
    env = GateEnv(gui=False, curriculum_stage=2, init_perturb=InitPerturb())
    starts = []
    for seed in range(3):
        env.reset(seed=seed)
        starts.append(env.pos[0, :].copy())
        # 진행량 기준이 교란 후 위치로 다시 잡혔는가 (아니면 여기서 0.5m 급 점프가 보인다)
        assert env._prev_dist == pytest.approx(
            float(np.linalg.norm(env.TRACK.gates[0].position - env.pos[0, :]))
        )
    assert not np.allclose(starts[0], starts[1])
    env.close()


def _teleport_through_gate(env, gate_idx=0):
    """게이트 앞 -> 뒤로 순간이동시켜 통과를 한 스텝에 성립시킨다."""
    gate = env.TRACK.gates[gate_idx]
    fwd = gate.rotation()[:, 0]
    env._prev_pos = gate.position - 0.3 * fwd
    p.resetBasePositionAndOrientation(
        env.DRONE_IDS[0], gate.position + 0.3 * fwd, [0, 0, 0, 1], physicsClientId=env.CLIENT
    )
    env._updateAndStoreKinematicInformation()
    env._advance_gate_progress()


def test_last_gate_pass_terminates_as_success():
    """마지막 게이트 통과는 terminated(성공)다. truncated 면 가치 부트스트랩이 얹힌다."""
    env = GateEnv(gui=False, curriculum_stage=2)  # single_gate = 1게이트, loop=False
    env.reset(seed=0)
    _teleport_through_gate(env)

    assert env._succeeded
    assert env._computeTerminated() is True
    assert env._computeTruncated() is False
    assert env._computeInfo()["termination"] == "success"
    env.close()


def test_loop_track_wraps_gate_index_instead_of_terminating():
    """순환 코스는 마지막 게이트를 지나도 안 끝나고 목표가 첫 게이트로 돌아간다."""
    track = default_track_path().parent / "skydreamer_ellipse.yaml"
    env = GateEnv(gui=False, curriculum_stage=2, track=track)
    env.reset(seed=0)
    for i in range(len(env.TRACK.gates)):
        _teleport_through_gate(env, gate_idx=i)

    assert env._gate_idx == 0  # 한 바퀴 돌아 첫 게이트로
    assert env._laps == 1
    assert not env._succeeded
    assert env._computeTerminated() is False
    env.close()


def test_progress_does_not_invert_after_passing_last_gate():
    """통과 직후 전진이 r_prog 벌점이 되면 안 된다 — 성공 경로에만 벌점이 붙던 구조 버그."""
    env = GateEnv(gui=False, curriculum_stage=2)
    env.reset(seed=0)
    _teleport_through_gate(env)
    # 통과 후에도 계속 전진시켜 본다. 목표가 지나온 게이트로 남아 있으면 여기서 음수가 된다.
    gate = env.TRACK.gates[0]
    fwd = gate.rotation()[:, 0]
    p.resetBasePositionAndOrientation(
        env.DRONE_IDS[0], gate.position + 0.6 * fwd, [0, 0, 0, 1], physicsClientId=env.CLIENT
    )
    env._updateAndStoreKinematicInformation()
    env._advance_gate_progress()

    # 성공으로 이미 끝난 에피소드라 전진 벌점이 실릴 여지 자체가 없어야 한다.
    assert env._succeeded and env._computeTerminated() is True
    env.close()


def test_stage1_reward_only_has_stage1_terms():
    """환경 배선 확인 — 1단계에서 게이트 항은 0이고 항별 분해 합이 반환 보상과 맞는다."""
    env = PolicyRepeatWrapper(GateEnv(gui=False, curriculum_stage=1))
    env.reset(seed=0)
    _, reward, _, _, info = env.step(env.unwrapped.hover_action())

    terms = info["reward_terms"]
    assert terms["r_prog"] == terms["r_gate"] == terms["p_offset"] == 0.0
    assert reward == pytest.approx(sum(terms.values()))
    env.close()
