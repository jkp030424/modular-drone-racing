"""GateEnv 핵심 검증: 관측 차원과 보상 적산 주기."""

from pathlib import Path

import numpy as np
import pybullet as p
import pytest

from trackb.envs.gate_env import GateEnv, InitPerturb, default_track_path
from trackb.envs.policy_repeat import PolicyRepeatWrapper
from trackb.track.track import Track


def test_observation_is_21_dim_and_finite():
    """MonoRace 20차원 + 카메라 업틸트 1차원 (Track B 전용 확장)."""
    env = GateEnv(gui=False)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (1, 21)
    assert np.all(np.isfinite(obs))
    env.close()


def test_observation_yaw_is_relative_to_the_target_gate():
    """Φ 의 요는 월드 절대각이 아니라 **목표 게이트 기준 상대각**이다.

    월드 절대 요를 실으면 관측이 트랙 방위에 따라 달라져, 같은 상대 기하가 트랙마다 다른
    입력이 된다. 실제로 4->5 워밍스타트가 그래서 붕괴했다 (circle 한 랩은 요를 360° 쓸며
    ±180° 를 넘는데 4단계는 [-128°,+100°] 만 봤다). GateEnv._build_observation 주석 참고.

    같이 고정하는 두 성질:
      - 게이트 yaw=0 인 트랙(1~3단계 single_gate)에서는 상대 = 절대라 **무변화**여야 한다.
        그래야 3단계 체크포인트가 이 변경 뒤에도 그대로 워밍스타트에 쓰인다.
      - 롤·피치는 월드(중력) 기준 그대로. 게이트가 수직 프레임(roll=pitch=0)이라 게이트
        좌표계 z 축이 월드 z 와 같아서, 요만 다시 잡아도 축이 섞이지 않는다.
    """
    env = GateEnv(gui=False, curriculum_stage=2)
    assert env.TRACK.gates[0].yaw == pytest.approx(0.0), "이 테스트는 yaw=0 게이트 트랙 기준이다"
    obs, _ = env.reset(seed=0)
    for yaw in (0.0, 0.7, -2.6, 3.0):
        rpy = np.array([0.15, -0.2, yaw])
        p.resetBasePositionAndOrientation(
            env.DRONE_IDS[0], env.pos[0, :], p.getQuaternionFromEuler(rpy), physicsClientId=env.CLIENT
        )
        env._updateAndStoreKinematicInformation()
        obs = env._build_observation()
        assert obs[6] == pytest.approx(rpy[0], abs=1e-6)  # 롤 — 월드 기준 그대로
        assert obs[7] == pytest.approx(rpy[1], abs=1e-6)  # 피치 — 월드 기준 그대로
        assert obs[8] == pytest.approx(yaw, abs=1e-6)  # 게이트 yaw=0 이라 무변화
    env.close()

    # 게이트가 돌아간 트랙에서는 차이가 실제로 나야 한다 (위 무변화가 "상대화를 안 한 것"이
    # 아니라 "이 트랙에서 상대 = 절대" 라서임을 구분한다).
    env = GateEnv(gui=False, curriculum_stage=4, track=Path("trackb/config/tracks/single_gate_turn.yaml"))
    env.reset(seed=3)
    gate_yaw = env.TRACK.gates[0].yaw
    assert abs(gate_yaw) > 0.1, "방위각 랜덤화가 안 걸린 시드 — 테스트 전제가 깨졌다"
    obs = env._build_observation()
    expected = (float(env.rpy[0, 2]) - gate_yaw + np.pi) % (2 * np.pi) - np.pi
    assert obs[8] == pytest.approx(expected, abs=1e-6)
    assert abs(obs[8] - float(env.rpy[0, 2])) > 0.05  # 절대각을 그대로 실었으면 여기서 걸린다
    env.close()


def test_next_gate_block_wraps_only_on_loop_tracks():
    """관측 16~19(다음 게이트)는 **순환 트랙의 마지막 게이트에서 0번으로 되감긴다.**

    되감지 않으면 마지막 게이트를 목표로 하는 동안 이 블록이 0 으로 고정되는데, 그 0 은
    `loop: false` 에서 "다음 게이트 없음 = 여기가 결승선" 을 뜻하던 값이다. 계속 날아야
    하는 코스에서 정반대 신호가 되고, 실측(5a 정책 · circle · 8시드)으로 랩은 완주하되
    되감기 직후 65~72 스텝에 전부 추락했다 — 마지막 게이트를 결승선으로 알고 5.2~5.6 m/s
    로 전력 가속한 뒤 90° 호에 진입한 결과다.

    같이 고정하는 두 성질 — 둘 다 **기존 체크포인트를 지키는 조건**이다:
      - `loop: false` 트랙에서는 무변화. 1~5a 단계가 전부 여기 해당하므로 이 변경은
        그 체크포인트들에 대해 정확히 no-op 이다.
      - 게이트가 하나뿐인 트랙에서 되감으면 자기 자신을 가리켜 0 이 나온다. 값은 같지만
        의미는 "다음 게이트 없음" 이어야 하므로 되감지 않는 것으로 고정한다.
    """
    tracks = Path("trackb/config/tracks")

    # circle: 게이트 4개가 90° 간격으로 균일 -> 되감은 값이 다른 게이트와 **같아야** 한다.
    # 그래서 5a->5b 워밍스타트에서 이 차원이 분포 밖으로 나가지 않고, --zero-obs-dims 가
    # 필요 없다 (오히려 쓰면 학습된 가중치를 지운다 — 4->5 때와 다른 점).
    env = GateEnv(gui=False, curriculum_stage=5, track=tracks / "circle.yaml")
    env.reset(seed=0)
    assert env.TRACK.loop
    blocks = []
    for idx in range(len(env.TRACK.gates)):
        env._gate_idx = idx
        blocks.append(env._build_observation()[16:20].copy())
    last = blocks[-1]
    assert np.linalg.norm(last) > 1.0, "순환 트랙의 마지막 게이트가 0 으로 남았다 (되감기 안 됨)"
    for i, block in enumerate(blocks[:-1]):
        assert np.allclose(block, last, atol=1e-6), f"게이트 {i} 와 되감은 값이 다르다: {block} vs {last}"
    env.close()

    # circle_lap: 기하는 circle 과 같고 loop 만 false -> 마지막 게이트에서 0 이어야 한다.
    env = GateEnv(gui=False, curriculum_stage=5, track=tracks / "circle_lap.yaml")
    env.reset(seed=0)
    assert not env.TRACK.loop
    env._gate_idx = len(env.TRACK.gates) - 1
    assert np.allclose(env._build_observation()[16:20], 0.0)
    env.close()

    # 단일 게이트 트랙: 되감으면 자기 자신이라 0 이지만, 의미상으로도 0 이어야 한다.
    env = GateEnv(gui=False, curriculum_stage=2)
    env.reset(seed=0)
    assert len(env.TRACK.gates) == 1
    assert np.allclose(env._build_observation()[16:20], 0.0)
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


def test_bank_perturb_ramp_zero_reproduces_the_unperturbed_start():
    """램프 0 에서 교란이 **완전히** 0 이어야 한다 — 워밍스타트 유효 조건이다.

    5c 체크포인트는 `perturb_init: false` 로 학습됐다. 램프 0 지점의 초기 분포가 그것과
    같지 않으면 첫 에피소드부터 off-distribution 이고, 그게 4->5 를 무너뜨린 −10 절벽과
    같은 종류의 실패다 (CLAUDE.md "워밍스타트가 유효한 조건": 판정 기준은 보상 항 목록이
    아니라 초기 분포의 보상). 그래서 뱅크뿐 아니라 위치·속도·요·고도까지 같이 0 이 된다.
    """
    plain = GateEnv(gui=False, curriculum_stage=2)
    plain.reset(seed=7)
    base_pos, base_rpy = plain.pos[0, :].copy(), plain.rpy[0, :].copy()
    base_vel, base_ang = plain.vel[0, :].copy(), plain.ang_v[0, :].copy()
    plain.close()

    env = GateEnv(gui=False, curriculum_stage=2, init_perturb=InitPerturb())
    env.set_bank_perturb_deg(0.0)
    env.reset(seed=7)
    assert env.pos[0, :] == pytest.approx(base_pos, abs=1e-9)
    assert env.rpy[0, :] == pytest.approx(base_rpy, abs=1e-9)
    assert env.vel[0, :] == pytest.approx(base_vel, abs=1e-9)
    assert env.ang_v[0, :] == pytest.approx(base_ang, abs=1e-9)
    env.close()


def test_bank_perturb_total_tilt_stays_inside_the_recoverable_cone():
    """**총** 뱅크각이 반경을 넘으면 안 된다 (롤·피치 독립 샘플링의 함정).

    cos φ = cos(pitch)·cos(roll) 이므로 둘을 독립으로 ±60° 뽑으면 총 뱅크가 75.5° 까지
    가고, 거기서는 천장 t2w·cos φ = 0.56 < 1 이라 **어떤 추력을 줘도 고도를 못 버틴다**.
    그건 드릴이 아니라 (B) 영역의 즉사라 노출로서 아무 값이 없다. 상한 60° 의 천장은
    1.125 > 1 이므로 "항상 복구 가능" 이 이 드릴의 전제다.

    고도 가산도 같이 고정한다 — 5b circle 의 관측 2번(`p_gi.z`) 실측 상한 0.674m 를
    넘으면 노출 구멍을 메우려다 **새 관측 분포 이동**을 만든다.
    """
    ceil_deg = 60.0
    env = GateEnv(
        gui=False, curriculum_stage=2, init_perturb=InitPerturb(bank=np.deg2rad(ceil_deg))
    )
    gate_z = float(env.TRACK.gates[0].position[2])
    tilts = []
    for seed in range(25):
        env.reset(seed=seed)
        roll, pitch = env.rpy[0, 0], env.rpy[0, 1]
        tilts.append(np.degrees(np.arccos(np.cos(roll) * np.cos(pitch))))
        assert env.pos[0, 2] - gate_z <= 0.674
    assert max(tilts) <= ceil_deg + 1e-6
    assert max(tilts) > 0.5 * ceil_deg, "상한 근처가 한 번도 안 나오면 드릴이 성립하지 않는다"
    env.close()


def test_bank_perturb_scales_everything_with_the_ramp():
    """램프 중간값에서는 **모든** 성분이 비례해 줄어든다 (뱅크만 줄면 절벽이 남는다)."""
    env = GateEnv(gui=False, curriculum_stage=2, init_perturb=InitPerturb())
    gate_z = float(env.TRACK.gates[0].position[2])

    def spread(deg: float) -> tuple[float, float]:
        env.set_bank_perturb_deg(deg)
        tilt, bump = [], []
        for seed in range(12):
            env.reset(seed=seed)
            tilt.append(np.arccos(np.cos(env.rpy[0, 0]) * np.cos(env.rpy[0, 1])))
            bump.append(env.pos[0, 2] - gate_z)
        return float(np.max(tilt)), float(np.mean(bump))

    half_tilt, half_bump = spread(30.0)
    full_tilt, full_bump = spread(60.0)
    assert half_tilt < full_tilt
    assert half_bump < full_bump
    # 상한을 넘겨 주면 상한으로 클립된다 (콜백 버그가 조용히 분포를 넓히지 않게).
    env.set_bank_perturb_deg(500.0)
    assert env._bank_perturb_deg == pytest.approx(60.0)
    env.close()


def test_set_bank_perturb_is_harmless_without_perturbation():
    """교란이 꺼진 env 에서도 무해해야 한다 — 콜백이 트랙·설정을 몰라도 부를 수 있어야 한다
    (`set_bearing_max_deg` 와 같은 규약)."""
    env = GateEnv(gui=False, curriculum_stage=2)
    env.set_bank_perturb_deg(60.0)
    env.reset(seed=0)
    assert env.pos[0, :] == pytest.approx(env.TRACK.start_position, abs=1e-9)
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


def test_pass_slip_is_body_frame_and_indexed_before_advance():
    """통과 시점 β_body 와 **전진 전** 게이트 인덱스를 info 로 내보내는 것을 고정한다.

    통과율은 "기수를 돌려 선회한" 정책과 "기수 고정하고 횡이동으로 지나간" 정책을 구분하지
    못한다 — 4단계 2차 진단에서 통과율 1.00 뒤에 β_body 86° 가 숨어 있었다. 5단계 순환
    트랙에서 그걸 게이트별로 보려면 두 값이 다 필요하다.

    인덱스가 전진 전 값이어야 하는 이유: info["gate_idx"] 는 통과 직후 **다음 목표**라
    그걸로 집계하면 β_body 가 한 칸씩 밀려 엉뚱한 게이트에 붙는다.
    """
    track = default_track_path().parent / "circle_lap.yaml"
    env = GateEnv(gui=False, curriculum_stage=5, track=track)
    env.reset(seed=0)

    gate = env.TRACK.gates[0]
    fwd = gate.rotation()[:, 0]
    env._prev_pos = gate.position - 0.3 * fwd
    p.resetBasePositionAndOrientation(
        env.DRONE_IDS[0], gate.position + 0.3 * fwd, [0, 0, 0, 1], physicsClientId=env.CLIENT
    )
    # 기수 +x(단위 쿼터니언), 월드 속도는 +y 뿐 -> 동체계 속도 (0, v, 0) -> β_body = 90°.
    # 순수 횡이동이고, 이 값이 우리가 감시하려는 실패 모드 그 자체다.
    p.resetBaseVelocity(
        env.DRONE_IDS[0], linearVelocity=[0.0, 3.0, 0.0], physicsClientId=env.CLIENT
    )
    env._updateAndStoreKinematicInformation()
    env._advance_gate_progress()

    info = env._computeInfo()
    assert info["gate_passed"]
    assert info["pass_gate_idx"] == 0, "통과한 게이트가 아니라 다음 목표로 집계되고 있다"
    assert info["gate_idx"] == 1, "인덱스는 정상 전진해야 한다"
    assert np.isclose(info["pass_slip"], np.pi / 2, atol=1e-6)

    # 기수를 진행 방향으로 돌리면 β_body -> 0. 부호가 아니라 **크기**를 재는 것도 같이 고정.
    env.reset(seed=0)
    env._prev_pos = gate.position - 0.3 * fwd
    yaw90 = p.getQuaternionFromEuler([0.0, 0.0, np.pi / 2])
    p.resetBasePositionAndOrientation(
        env.DRONE_IDS[0], gate.position + 0.3 * fwd, yaw90, physicsClientId=env.CLIENT
    )
    p.resetBaseVelocity(
        env.DRONE_IDS[0], linearVelocity=[0.0, 3.0, 0.0], physicsClientId=env.CLIENT
    )
    env._updateAndStoreKinematicInformation()
    env._advance_gate_progress()
    assert env._computeInfo()["pass_slip"] < 1e-6
    env.close()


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


def _teleport_reverse_through_gate(env, gate_idx=0):
    """게이트 뒤 -> 앞으로 순간이동시켜 **역방향** 교차를 한 스텝에 성립시킨다."""
    gate = env.TRACK.gates[gate_idx]
    fwd = gate.rotation()[:, 0]
    env._prev_pos = gate.position + 0.3 * fwd
    p.resetBasePositionAndOrientation(
        env.DRONE_IDS[0], gate.position - 0.3 * fwd, [0, 0, 0, 1], physicsClientId=env.CLIENT
    )
    env._updateAndStoreKinematicInformation()
    env._computeObs()  # _advance_gate_progress + _crashed 갱신이 여기서 일어난다


def test_reverse_gate_crossing_ends_the_episode_with_p_crash():
    """역방향 교차는 실패다 — 무효 처리만으로는 3차 우회(왕복)를 막지 못한다.

    "인정 안 됨" 이었을 때는 개구부를 역방향으로 지나는 것이 **무료**였고, 되돌아 나오는
    교차가 정방향으로 인정돼서 선회 없이 통과가 성립했다 (CLAUDE.md 3회차 항목). 그래서
    역방향 교차 자체를 종료 사유로 만들고 `p_crash` 를 물린다 — 벌점 없이 끝나면 노이즈
    바닥을 피하는 탈출구가 되는 것은 코스 이탈과 같다.

    사유를 `crash` 에 합치지 않고 따로 내보내는 것도 같이 고정한다. 이 규칙이 에피소드를
    얼마나 먹는지 안 보이면 탐색 피해를 감시할 수 없다 (`termination/reverse_pass`).
    """
    env = GateEnv(gui=False, curriculum_stage=4)
    env.reset(seed=0)
    _teleport_reverse_through_gate(env)

    assert env._reverse_pass
    assert not env._last_pass  # 정방향으로 세어지지 않는다
    assert env._gate_idx == 0  # 인덱스도 전진하지 않는다
    assert not env._succeeded
    assert env._crashed  # p_crash 대상
    assert env._computeTerminated() is True
    assert env._computeTruncated() is False
    assert env._computeInfo()["termination"] == "reverse_pass"

    # 종료 스텝이라 구간 중간이어도 보상이 나와야 한다 (_episode_over → boundary).
    env._computeReward()
    assert env._last_reward_terms["p_crash"] < 0.0, "역통과에 p_crash 가 안 걸린다"
    env.close()


def test_forward_pass_is_never_flagged_as_reverse():
    """거짓 양성 검사 — 정상 통과가 역통과로 잡히면 과제가 불가능해진다."""
    env = GateEnv(gui=False, curriculum_stage=4)
    env.reset(seed=0)
    _teleport_through_gate(env)

    assert env._last_pass and env._succeeded
    assert not env._reverse_pass
    assert env._computeInfo()["termination"] == "success"
    env.close()


def test_loop_track_wraps_gate_index_instead_of_terminating():
    """순환 코스는 마지막 게이트를 지나도 안 끝나고 목표가 첫 게이트로 돌아간다."""
    track = default_track_path().parent / "circle.yaml"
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


# --- 4단계 선회 드릴 -----------------------------------------------------------

_TURN_TRACK = Path(__file__).resolve().parents[1] / "trackb/config/tracks/single_gate_turn.yaml"


def test_gate_bearing_randomizes_per_episode_within_the_current_limit():
    """방위각은 에피소드마다 U(-limit, +limit) 에서 뽑히고, 콜백이 limit 을 넓힌다.

    limit=0 이면 β=0 고정이라 트랙이 single_gate 와 같아진다 — 워밍스타트에 절벽이 없는 근거.
    """
    env = GateEnv(gui=False, curriculum_stage=4, track=_TURN_TRACK)

    env.set_bearing_max_deg(0.0)
    for seed in range(3):
        env.reset(seed=seed)
        assert env._gate_bearing == pytest.approx(0.0)

    env.set_bearing_max_deg(60.0)
    seen = []
    for seed in range(8):
        env.reset(seed=seed)
        assert abs(env._gate_bearing) <= np.deg2rad(60.0) + 1e-9
        seen.append(env._gate_bearing)
    assert len(set(seen)) > 1  # 고정값이면 랜덤화가 안 먹은 것
    assert min(seen) < 0.0 < max(seen)  # 좌우가 같이 나와야 한쪽으로만 도는 정책을 막는다
    env.close()


def test_set_bearing_max_deg_clips_to_the_track_ceiling():
    """상한은 트랙 YAML 이 단일 출처다. 콜백이 넘겨도 그 위로는 안 올라간다."""
    env = GateEnv(gui=False, curriculum_stage=4, track=_TURN_TRACK)
    env.set_bearing_max_deg(1000.0)
    assert env._bearing_max_deg == pytest.approx(env.BEARING_CEIL_DEG)
    env.set_bearing_max_deg(-10.0)
    assert env._bearing_max_deg == pytest.approx(0.0)
    env.close()


def test_bearing_resample_reanchors_progress_and_gate_bodies():
    """게이트를 옮겼으면 r_prog 기준 거리와 PyBullet 바디도 같이 옮겨야 한다.

    거리를 다시 잡지 않으면 첫 스텝에 옛 게이트 기준 progress 가 튀고, 바디를 안 지우면
    이전 에피소드의 게이트가 남아 충돌 판정이 엉킨다 (resetSimulation 과 별개 — 한 에피소드
    안에서 _addObstacles 를 다시 부르기 때문).
    """
    env = GateEnv(gui=False, curriculum_stage=4, track=_TURN_TRACK)
    env.set_bearing_max_deg(90.0)
    for seed in range(4):
        env.reset(seed=seed)
        gate = env.TRACK.gates[0].position
        expected = float(np.linalg.norm(gate - env.pos[0, :]))
        assert env._prev_dist == pytest.approx(expected)
        assert len(env._gate_body_ids) == len(env.TRACK.gates)
    env.close()


def test_yaw_rotation_accumulates_unwrapped():
    """yaw 총 회전량은 ±π 랩어라운드를 풀어서 누적해야 한다.

    선회 학습 여부는 통과율로는 안 보인다 — 쿼드로터는 기수를 고정한 채 횡이동으로도
    비스듬한 게이트를 지날 수 있다. 그래서 이 값이 성공 지표다 (rollout/yaw_follow_ratio).
    """
    env = GateEnv(gui=False, curriculum_stage=4, track=_TURN_TRACK)
    env.reset(seed=0)
    assert env._yaw_rotation == pytest.approx(0.0)
    # 요 각속도만 계속 주면 누적량이 단조 증가하고 π 를 넘어서도 끊기지 않는다.
    action = np.array([[-0.111, 0.0, 0.0, 1.0]], dtype=np.float32)
    prev = 0.0
    for _ in range(300):  # cf2x 요 권한이 낮아 실측 0.93 rad/s — π 를 넘으려면 이만큼 필요하다
        _, _, term, trunc, info = env.step(action)
        assert info["yaw_rotation"] >= prev - 1e-6
        prev = info["yaw_rotation"]
        if term or trunc:
            break
    assert prev > np.pi  # 랩어라운드에서 끊기면 여기서 못 넘는다
    env.close()


# ── 4회차 노출 처방 (A): circle 거울상 트랙 ────────────────────────────────────
#
# `circle` 은 반시계만 돈다. 그래서 "게이트 i 중심을 게이트 i+1 로컬로 변환한" 벡터가
# 4개 전환 전부 (−6, +6) = **앞-왼쪽 한 점**이고, 5c 혼합에서 비중 6/8 이었던 그 한 점에
# 정책이 과적합됐다 (kidney g1→g2 = 뒤-왼쪽, figure8 g2→g3 = 앞-오른쪽 에서 붕괴).
# `circle_cw` 는 그 트랙의 x축 대칭이라 같은 벡터가 (−6, −6) = 앞-오른쪽으로 뒤집힌다.

_CIRCLE = default_track_path().parent / "circle.yaml"
_CIRCLE_CW = default_track_path().parent / "circle_cw.yaml"


def _transition_local(track, i: int) -> np.ndarray:
    """게이트 i 중심을 게이트 i+1 의 로컬 좌표로. 전환의 '부호' 가 이 벡터다.

    x>0 = 다음 게이트 평면의 **뒤쪽**에서 출발, y>0 = **왼쪽**.
    """
    gates = track.gates
    nxt = gates[(i + 1) % len(gates)]
    return nxt.rotation().T @ (gates[i].position - nxt.position)


def test_circle_cw_is_the_exact_mirror_and_flips_the_transition_side():
    """거울상이 **정확히** 거울상이어야 하고, 그 결과 전환 부호가 좌→우로 뒤집혀야 한다.

    둘 다 필요하다. 거울상 정확성만 보면 "새 기하를 안 들였다" 만 보장하고, 이 트랙을
    만든 이유(부호 칸을 연다)는 확인되지 않는다. 반대로 부호만 보면 반지름·간격이
    조용히 달라져 `circle` 앵커와 비교가 안 되는 트랙이 될 수 있다.
    """
    ccw, cw = Track.from_yaml(_CIRCLE), Track.from_yaml(_CIRCLE_CW)
    assert len(cw.gates) == len(ccw.gates)

    def mirror(v):
        return np.array([v[0], -v[1], v[2]])

    assert cw.start_position == pytest.approx(mirror(ccw.start_position))
    assert cw.start_yaw == pytest.approx(-ccw.start_yaw)
    for a, b in zip(ccw.gates, cw.gates):
        assert b.position == pytest.approx(mirror(a.position))
        # yaw 는 거울상에서 부호가 뒤집힌다 (±180° 는 같은 각이라 wrap 해서 본다).
        assert np.cos(b.yaw + a.yaw) == pytest.approx(1.0, abs=1e-6)
        assert (b.pitch, b.roll) == (a.pitch, a.roll) == (0.0, 0.0)

    # 본론 — 전환 부호. ccw 는 4개 전부 앞-왼쪽, cw 는 4개 전부 앞-오른쪽이어야 한다.
    for i in range(len(ccw.gates)):
        a, b = _transition_local(ccw, i), _transition_local(cw, i)
        assert a[0] < 0 and a[1] > 0, f"ccw g{i} 가 앞-왼쪽이 아니다: {a}"
        assert b[0] < 0 and b[1] < 0, f"cw g{i} 가 앞-오른쪽이 아니다: {b}"
        # 정확히 좌우 반전. 허용 오차 1e-3 은 YAML 이 라디안을 소수 4자리로 적어 둔 탓이다
        # (1.5708 ≠ π/2, 그리고 ±180° 를 둘 다 +3.1416 으로 쓴다) — 실측 편차 0.09mm.
        assert b[:2] == pytest.approx([a[0], -a[1]], abs=1e-3)


@pytest.mark.parametrize("track", [_CIRCLE, _CIRCLE_CW], ids=["ccw", "cw"])
def test_pass_and_reverse_judgments_hold_in_both_rotation_directions(track):
    """통과·역통과 판정이 **양방향 트랙 전부**에서, **모든 게이트**에서 정상이어야 한다.

    거울상 트랙은 게이트 법선이 전부 뒤집힌다. 판정이 월드 축 부호에 의존하는 구석이
    남아 있으면 한쪽 방향에서만 맞고 반대 방향에서 정방향↔역방향이 뒤바뀐다 — 그러면
    정상 통과가 `reverse_pass` 로 즉시 종료돼서 그 트랙은 **구조적으로 완주 불가**가
    되고(이탈 원통 중심을 시작점으로 잡았을 때와 같은 종류의 조용한 실패), 학습이
    "안 붙는" 것으로만 보인다. 그래서 혼합에 넣기 전에 게이트별로 직접 넣어 본다.
    """
    env = GateEnv(gui=False, curriculum_stage=5, track=track)
    n = len(Track.from_yaml(track).gates)

    for i in range(n):
        # 정방향: 그 게이트 자신의 법선 방향으로 앞→뒤.
        env.reset(seed=0)
        for j in range(i):
            _teleport_through_gate(env, gate_idx=j)
        assert env._gate_idx == i
        _teleport_through_gate(env, gate_idx=i)
        assert env._last_pass, f"g{i} 정방향 통과가 안 세어진다"
        assert not env._reverse_pass, f"g{i} 정방향이 역통과로 잡힌다"
        assert env._gate_idx == (i + 1) % n, f"g{i} 통과 후 인덱스가 안 넘어간다"

        # 역방향: 같은 게이트를 뒤→앞. 배타적이어야 한다 (둘 다 참이면 규칙이 무의미).
        env.reset(seed=0)
        for j in range(i):
            _teleport_through_gate(env, gate_idx=j)
        _teleport_reverse_through_gate(env, gate_idx=i)
        assert env._reverse_pass, f"g{i} 역통과가 안 잡힌다"
        assert not env._last_pass
        assert env._gate_idx == i  # 인덱스 전진 없음
        assert env._computeInfo()["termination"] == "reverse_pass"
    env.close()


@pytest.mark.parametrize("track", [_CIRCLE, _CIRCLE_CW], ids=["ccw", "cw"])
def test_lap_wraps_in_both_rotation_directions(track):
    """한 바퀴를 돌면 양방향 모두 목표가 첫 게이트로 돌아가고 랩이 1 올라간다."""
    env = GateEnv(gui=False, curriculum_stage=5, track=track)
    env.reset(seed=0)
    for i in range(len(env.TRACK.gates)):
        _teleport_through_gate(env, gate_idx=i)
    assert env._gate_idx == 0
    assert env._laps == 1
    assert not env._succeeded and env._computeTerminated() is False
    env.close()


# ── 4회차 노출 처방 (B): 전방위 베어링 드릴 ────────────────────────────────────


def test_yaw_drill_ramp_zero_reproduces_the_bank_only_start():
    """드릴 램프 0 에서 초기 분포가 **P1(뱅크 드릴) 과 수치적으로 같아야** 한다.

    워밍스타트 유효 조건이다 (CLAUDE.md). 폭을 더하는 구현이라 `rng.uniform` **호출
    횟수가 그대로**인 것도 같이 고정한다 — 호출을 늘리면 같은 시드의 이후 난수열이 전부
    밀려서, 램프 0 인데도 위치·속도 교란이 달라진다 (요 폭만 보면 안 걸리는 종류).
    """
    base = GateEnv(gui=False, curriculum_stage=2, init_perturb=InitPerturb())
    base.set_bank_perturb_deg(30.0)
    states = []
    for seed in range(4):
        base.reset(seed=seed)
        states.append((base.pos[0, :].copy(), base.rpy[0, :].copy(), base.vel[0, :].copy()))
    base.close()

    env = GateEnv(
        gui=False, curriculum_stage=2, init_perturb=InitPerturb(yaw_drill=np.pi)
    )
    env.set_bank_perturb_deg(30.0)
    env.set_yaw_drill_deg(0.0)
    for seed, (pos, rpy, vel) in enumerate(states):
        env.reset(seed=seed)
        assert env.pos[0, :] == pytest.approx(pos, abs=1e-9)
        assert env.rpy[0, :] == pytest.approx(rpy, abs=1e-9)
        assert env.vel[0, :] == pytest.approx(vel, abs=1e-9)
    env.close()


def test_yaw_drill_puts_the_target_gate_at_any_bearing_including_behind():
    """드릴 상한에서 목표 게이트가 기수 기준 **전방위**(뒤쪽 포함)에 나타나야 한다.

    이 드릴의 존재 이유다. 3종 트랙 통틀어 "다음 게이트가 평면 뒤쪽" 전환은 kidney
    g1→g2 **하나**이고, 트랙 기하를 안 바꾸는 것이 이 처방의 전제라 그 칸을 기하로는
    못 채운다. 같은 **상태 부류**(목표가 기수 뒤)를 시작 요로 모든 트랙에 깔아 준다.
    """
    env = GateEnv(
        gui=False,
        curriculum_stage=5,
        track=_CIRCLE,
        init_perturb=InitPerturb(yaw_drill=np.pi),
    )
    bearings = []
    for seed in range(40):
        env.reset(seed=seed)
        to_gate = env.TRACK.gates[0].position - env.pos[0, :]
        heading = float(env.rpy[0, 2])
        bearings.append(
            (np.arctan2(to_gate[1], to_gate[0]) - heading + np.pi) % (2 * np.pi) - np.pi
        )
    deg = np.degrees(np.abs(bearings))
    assert deg.max() > 150.0, "뒤쪽(>150°)이 한 번도 안 나오면 드릴이 성립하지 않는다"
    assert np.mean(deg > 90.0) > 0.2, f"뒤쪽 비중이 너무 낮다: {np.mean(deg > 90.0):.2f}"
    assert np.mean(deg < 45.0) > 0.1, "정면 근처도 계속 나와야 한다 (기존 분포 유지)"
    env.close()


def test_yaw_drill_does_not_change_the_recoverable_cone():
    """요는 복구 가능성을 **바꾸지 않는다** — 그래서 z_bump 를 올리지 않는다.

    뱅크 교란의 상한 근거는 천장 `t2w·cos φ > 1` 이고, `cos φ = R[2,2] =
    cos(pitch)·cos(roll)` 는 요와 **무관**하다 (요는 월드 z 축 회전이라 body-z 의 z
    성분을 안 건드린다). 두 드릴을 동시에 켰을 때 복구 불가 조합이 생기지 않는지를
    그 등식으로 직접 확인한다 — 롤·피치를 독립으로 뽑았을 때처럼 조용히 천장이 1 아래로
    내려가는 종류의 실패를 막는 검사다.

    같이 고정: 고도 가산도 요와 무관하므로 관측 상한(+0.674m) 안쪽에 그대로 남는다.
    """
    t2w = 2.25  # cf2x URDF. 이 값이 바뀌면 상한 60° 자체를 재검토해야 한다.
    env = GateEnv(
        gui=False,
        curriculum_stage=2,
        init_perturb=InitPerturb(bank=np.deg2rad(60.0), yaw_drill=np.pi),
    )
    gate_z = float(env.TRACK.gates[0].position[2])
    tilts, saw_back = [], False
    for seed in range(30):
        env.reset(seed=seed)
        roll, pitch, yaw = (float(v) for v in env.rpy[0, :])
        rot = np.array(p.getMatrixFromQuaternion(p.getQuaternionFromEuler([roll, pitch, yaw]))).reshape(3, 3)
        cos_phi = np.cos(pitch) * np.cos(roll)
        assert rot[2, 2] == pytest.approx(cos_phi, abs=1e-9)  # 요가 cos φ 에 안 들어온다
        assert t2w * cos_phi > 1.0, f"복구 불가 조합이 나왔다: cos φ={cos_phi:.3f}"
        tilts.append(np.degrees(np.arccos(cos_phi)))
        assert env.pos[0, 2] - gate_z <= 0.674  # 관측 분포 상한
        saw_back |= abs((yaw - env.TRACK.start_yaw + np.pi) % (2 * np.pi) - np.pi) > np.pi / 2
    assert max(tilts) <= 60.0 + 1e-6
    assert max(tilts) > 30.0, "깊은 뱅크가 안 나오면 이 검사가 빈 검사다"
    assert saw_back, "요가 뒤쪽까지 안 갔으면 조합을 검사한 게 아니다"
    env.close()


def test_set_yaw_drill_clips_and_is_harmless_without_perturbation():
    """상한 클립 + 드릴이 꺼진 env 에서 무해 (`set_bank_perturb_deg` 와 같은 규약).

    콜백은 트랙·설정을 모르는 채 모든 env 에 밀어넣으므로, 꺼진 쪽에서 조용히 분포를
    넓히거나 예외를 내면 안 된다.
    """
    env = GateEnv(gui=False, curriculum_stage=2, init_perturb=InitPerturb(yaw_drill=np.pi))
    env.set_yaw_drill_deg(500.0)
    assert env._yaw_drill_deg == pytest.approx(180.0)
    env.set_yaw_drill_deg(-5.0)
    assert env._yaw_drill_deg == pytest.approx(0.0)
    env.close()

    plain = GateEnv(gui=False, curriculum_stage=2, init_perturb=InitPerturb())
    plain.set_yaw_drill_deg(180.0)  # yaw_drill 기본 0 -> 무시돼야 한다
    assert plain._yaw_drill_deg == pytest.approx(0.0)
    plain.set_bank_perturb_deg(0.0)
    plain.reset(seed=0)
    assert plain.rpy[0, 2] == pytest.approx(plain.TRACK.start_yaw, abs=1e-9)
    plain.close()

    off = GateEnv(gui=False, curriculum_stage=2)  # 교란 자체가 꺼진 env
    off.set_yaw_drill_deg(180.0)
    off.reset(seed=0)
    assert off.pos[0, :] == pytest.approx(off.TRACK.start_position, abs=1e-9)
    off.close()
