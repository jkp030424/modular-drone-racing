"""MonoRace 7항 — 항별 부호와 발동 조건만 확인한다. λ 값 자체는 검증 대상이 아니다(임시값)."""

import numpy as np
import pytest

from trackb.reward.monorace import (
    TERM_NAMES,
    MonoRaceReward,
    RewardConfig,
    RewardContext,
    default_reward_path,
)


@pytest.fixture
def reward():
    """5단계 = 전 항 on."""
    return MonoRaceReward(RewardConfig.from_yaml(default_reward_path(), stage=5))


def _params(reward, name):
    return reward.cfg.terms[name].params


def _slip_ctx(angle, speed=3.0):
    """동체계 속도 방향이 기수에서 `angle` [rad] 벌어진 컨텍스트 (p_slip 용)."""
    return RewardContext(
        vel_body=np.array([speed * np.cos(angle), speed * np.sin(angle), 0.0]),
        speed_xy=speed,
    )


# ------------------------------------------------------------------ 커리큘럼


def test_curriculum_stages_are_cumulative():
    stage1 = RewardConfig.from_yaml(default_reward_path(), stage=1)
    stage2 = RewardConfig.from_yaml(default_reward_path(), stage=2)
    stage5 = RewardConfig.from_yaml(default_reward_path(), stage=5)

    # p_crash 는 단계별 추가 항이 아니라 전 단계 공통이다.
    # 1단계가 벌점만 있으면 즉시 추락해 에피소드를 끝내는 게 최적해가 된다(자살 정책).
    stage1_terms = {"p_rate", "p_u", "p_delta_u", "p_crash"}
    assert set(stage1.enabled_terms()) == stage1_terms
    assert set(stage2.enabled_terms()) == stage1_terms | {"r_prog", "r_gate"}
    assert set(stage5.enabled_terms()) == set(TERM_NAMES)


def test_unknown_stage_rejected():
    with pytest.raises(ValueError, match="커리큘럼에 없는 단계"):
        RewardConfig.from_yaml(default_reward_path(), stage=9)


# ------------------------------------------------------------------ 항별


def test_neutral_context_gives_zero(reward):
    """정지 호버(각속도 0, 액션 변화 0, 모터 충분, 충돌·통과 없음)에서는 전 항이 0이어야 한다."""
    total, terms = reward.compute(RewardContext())
    assert total == 0.0
    assert all(v == 0.0 for v in terms.values())


def test_r_prog_positive_when_approaching_and_clipped(reward):
    clip = _params(reward, "r_prog")["clip"]
    assert reward.compute(RewardContext(progress_delta=0.01))[1]["r_prog"] > 0
    assert reward.compute(RewardContext(progress_delta=-0.01))[1]["r_prog"] < 0
    # 비현실적 점프는 잘린다
    huge = reward.compute(RewardContext(progress_delta=100.0))[1]["r_prog"]
    assert huge == pytest.approx(reward.cfg.terms["r_prog"].weight * clip)


def test_r_gate_fires_only_on_pass(reward):
    assert reward.compute(RewardContext(passed=False))[1]["r_gate"] == 0.0
    assert reward.compute(RewardContext(passed=True))[1]["r_gate"] > 0


def test_p_rate_penalizes_body_rates(reward):
    assert reward.compute(RewardContext(body_rates=np.zeros(3)))[1]["p_rate"] == 0.0
    assert reward.compute(RewardContext(body_rates=np.array([3.0, 0, 0])))[1]["p_rate"] < 0


def test_p_offset_fires_only_on_pass_and_grows_with_offset(reward):
    assert reward.compute(RewardContext(passed=False, pass_offset=0.5))[1]["p_offset"] == 0.0
    near = reward.compute(RewardContext(passed=True, pass_offset=0.1))[1]["p_offset"]
    far = reward.compute(RewardContext(passed=True, pass_offset=0.7))[1]["p_offset"]
    assert far < near < 0


def test_term_shapes_match_original_formulation(reward):
    """제곱은 p_rate 하나뿐 — 나머지는 선형이다.

    부호·단조성만 보는 테스트는 제곱/선형을 구분하지 못해서, p_offset 이 제곱으로
    구현돼 있던 걸 놓쳤다. 중심 근처에서 기울기가 사라져 3단계 학습 신호가 묻힌다.
    입력을 2배 했을 때 값이 2배면 선형, 4배면 제곱.
    """
    def ratio(name, make, a, b):
        # 항 이름을 명시해야 한다 — passed=True 는 r_gate(상수)도 같이 켜므로
        # "0이 아닌 첫 항"을 집으면 r_gate 를 잡아 비율이 항상 1로 나온다.
        return reward.compute(make(b))[1][name] / reward.compute(make(a))[1][name]

    # 선형: 2배 입력 -> 2배
    assert ratio("p_offset", lambda d: RewardContext(passed=True, pass_offset=d), 0.1, 0.2) == pytest.approx(2.0)

    # p_slip 도 선형이다 — 이 항의 존재 이유가 형태다. 계단인 p_perc 가 θ_max 아래에서
    # 기울기 0 이라 부분 개선(86°->70°)에 값을 주지 못하는 걸 메우는 항이라, 제곱이나
    # 초과분 형태로 구현하면 그 목적이 그대로 사라진다.
    assert ratio("p_slip", _slip_ctx, 0.2, 0.4) == pytest.approx(2.0)

    # 제곱: 2배 입력 -> 4배
    assert ratio("p_rate", lambda w: RewardContext(body_rates=np.array([w, 0, 0])), 1.0, 2.0) == pytest.approx(4.0)


def test_p_perc_is_a_step_on_the_full_angle(reward):
    """원식은 θ > θ_max 일 때 λ·θ — **전체 각도**다. 초과분(θ−θ_max)이 아니다.

    초과분 형태면 경계 바로 위가 사실상 공짜라(60°→61°) 정책이 임계에 눌러앉는다.
    p_offset 이 제곱이었을 때와 같은 실패 모드 — 목표를 살짝 벗어난 상태에 벌점이 안 걸린다.
    """
    lam = reward.cfg.terms["p_perc"].weight
    theta_max = np.deg2rad(_params(reward, "p_perc")["theta_max_deg"])

    def perc(theta):
        return reward.compute(RewardContext(theta_cam=theta))[1]["p_perc"]

    # 경계에서 λ·θ_max 만큼의 계단 (초과분 형태라면 여기서 0 에 수렴한다)
    assert perc(theta_max - 1e-6) == 0.0
    assert perc(theta_max + 1e-6) == pytest.approx(-lam * theta_max, abs=1e-6)
    # 경계 위에서는 초과분이 아니라 전체 각도에 비례
    assert perc(2 * theta_max) == pytest.approx(-lam * 2 * theta_max)


def test_p_perc_fires_only_beyond_theta_max(reward):
    theta_max = np.deg2rad(_params(reward, "p_perc")["theta_max_deg"])
    assert reward.compute(RewardContext(theta_cam=theta_max - 0.1))[1]["p_perc"] == 0.0
    assert reward.compute(RewardContext(theta_cam=theta_max + 0.1))[1]["p_perc"] < 0


def test_p_slip_penalizes_the_angle_between_nose_and_travel(reward):
    """β_body = 0 이 진짜 선회, π/2 가 순수 횡이동, π 가 후진 — 단조 증가해야 한다.

    4단계에서 측정된 β_body 는 31~86° 였다. 통과율 1.00 인데 기수가 안 돌아간 것이
    이 각도에 그대로 나타난다 (docs/stage4_turn_findings.md 2차 진단).
    """
    def slip(angle):
        return reward.compute(_slip_ctx(angle))[1]["p_slip"]

    assert slip(0.0) == 0.0  # 기수 방향 전진 — 벌점 없음
    forward, lateral, backward = slip(0.3), slip(np.pi / 2), slip(np.pi - 1e-9)
    assert backward < lateral < forward < 0 or backward < lateral < forward == 0.0
    assert lateral == pytest.approx(-reward.cfg.terms["p_slip"].weight * np.pi / 2)
    # 좌우 대칭 — 한쪽으로만 도는 정책이 나오면 안 된다
    assert slip(-0.8) == pytest.approx(slip(0.8))


def test_p_slip_low_speed_gate_blocks_undefined_angle(reward):
    """|v_xy| -> 0 에서 β_body 는 정의되지 않는다.

    게이트가 없으면 1단계 호버가 수치 잡음의 방향을 각도로 읽어 상수 벌점을 먹는다 —
    각도는 속력과 무관하므로 벌점이 줄지 않고, 호버가 영구 적자가 된다.
    """
    min_speed = _params(reward, "p_slip")["min_speed"]
    assert reward.compute(_slip_ctx(np.pi / 2, speed=min_speed - 1e-6))[1]["p_slip"] == 0.0
    assert reward.compute(_slip_ctx(np.pi / 2, speed=min_speed + 1e-6))[1]["p_slip"] < 0
    # 게이트 위에서는 속력이 아니라 각도만 본다 (속도 자체를 벌하는 항이 아니다)
    slow = reward.compute(_slip_ctx(1.0, speed=1.0))[1]["p_slip"]
    fast = reward.compute(_slip_ctx(1.0, speed=5.0))[1]["p_slip"]
    assert slow == pytest.approx(fast)


def test_p_slip_ignores_vertical_velocity(reward):
    """수직 성분은 사이드슬립이 아니다 — 상승·하강이 횡이동으로 읽히면 안 된다."""
    ctx = _slip_ctx(0.0)
    ctx.vel_body = np.array([ctx.vel_body[0], ctx.vel_body[1], 3.0])
    assert reward.compute(ctx)[1]["p_slip"] == 0.0


def test_p_delta_u_fires_only_beyond_per_component_threshold(reward):
    thresh = np.asarray(_params(reward, "p_delta_u")["thresh"], dtype=float)
    assert reward.compute(RewardContext(delta_action=0.9 * thresh))[1]["p_delta_u"] == 0.0
    assert reward.compute(RewardContext(delta_action=2.0 * thresh))[1]["p_delta_u"] < 0
    # 성분별 임계라 추력(빡빡한 쪽)이 같은 변화량에서 먼저 걸린다
    delta = np.full(4, thresh[0] + 1e-3)
    terms = reward.compute(RewardContext(delta_action=delta))[1]
    assert terms["p_delta_u"] < 0
    assert thresh[0] < thresh[1]


def test_p_u_fires_only_below_min_ratio(reward):
    min_ratio = _params(reward, "p_u")["min_ratio"]
    assert reward.compute(RewardContext(motor_norm=np.full(4, min_ratio + 0.1)))[1]["p_u"] == 0.0
    assert reward.compute(RewardContext(motor_norm=np.zeros(4)))[1]["p_u"] < 0


def test_p_crash_fires_only_on_crash(reward):
    assert reward.compute(RewardContext(crashed=False))[1]["p_crash"] == 0.0
    assert reward.compute(RewardContext(crashed=True))[1]["p_crash"] < 0


def test_disabled_terms_stay_zero():
    """1단계에서는 게이트 관련 항이 조건을 만족해도 나오면 안 된다. p_crash 는 예외로 켜져 있다."""
    reward = MonoRaceReward(RewardConfig.from_yaml(default_reward_path(), stage=1))
    _, terms = reward.compute(RewardContext(passed=True, pass_offset=0.5, progress_delta=0.01, crashed=True))
    assert terms["r_gate"] == terms["r_prog"] == terms["p_offset"] == 0.0
    assert terms["p_crash"] < 0
