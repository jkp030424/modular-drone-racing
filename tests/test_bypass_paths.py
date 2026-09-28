"""우회 경로 검사 — "의도한 행동이 성공의 유일한 길인가" (CLAUDE.md 동명 절).

**이 파일이 있는 이유.** 같은 실패를 두 번 했다. 1차에는 통과 판정이 직선 우회를 인정해서
6M 스텝을 헛돌았고, 2차에는 직선을 막았더니(β_max 120°) **횡이동** 우회가 나와서 또 6M
스텝을 헛돌았다. 두 번 다 원인은 같다 — 우회 경로를 **하나만** 판정에 넣어봤다.

쿼드로터는 기수 방향(yaw)이 병진과 **독립**이라 우회 경로의 집합이 "병진 경로 × 기수 방향"
의 **곱**이다. 그중 한 점(직선 × 기수정렬)만 넣는 것은 그 곱을 본 것이 아니다. 그래서 여기서는
격자 전체를 넣는다.

**두 축은 서로 다른 장치가 막는다 — 그게 이 파일의 결론이다.**
  - 병진 경로: 통과 판정(기하). `check_gate_pass` 가 막는다.
  - 기수 방향: **판정으로는 막을 수 없다.** `check_gate_pass` 는 위치 두 점만 받으므로
    기수를 아예 보지 않는다. 보상(`p_slip`)이 맡는다.
축을 헷갈리면 처방도 틀린다 — 1차 때 "판정을 강화하자(A안)" 로 갔다가 기각한 이유다
(실물 게이트 기준으로 횡이동 통과도 진짜 통과다).
"""

from pathlib import Path

import numpy as np
import pytest

from trackb.reward.monorace import (
    MonoRaceReward,
    RewardConfig,
    RewardContext,
    default_reward_path,
)
from trackb.track.track import Track, check_gate_pass

_TURN_TRACK = Path(__file__).resolve().parents[1] / "trackb/config/tracks/single_gate_turn.yaml"
_STEP = 0.4  # 판정에 넣을 두 점의 게이트 평면 전후 간격 [m]


@pytest.fixture(scope="module")
def track():
    return Track.from_yaml(_TURN_TRACK)


@pytest.fixture(scope="module")
def reward():
    """4단계 = p_perc · p_slip 이 켜진 첫 단계."""
    return MonoRaceReward(RewardConfig.from_yaml(default_reward_path(), stage=4))


def _courses(track, beta_deg):
    """게이트를 지나는 **병진 경로** 후보. 값은 진행 방향 단위벡터다."""
    gate = track.with_bearing(np.deg2rad(beta_deg)).gates[0]
    axis = gate.rotation() @ np.array([1.0, 0.0, 0.0])  # 게이트 법선 (정방향)
    chord = gate.position - track.start_position
    chord = chord / np.linalg.norm(chord)
    in_plane = gate.rotation() @ np.array([0.0, 1.0, 0.0])  # 게이트 평면 안 (스쳐 지나기)
    return gate, {
        "법선(의도)": axis,
        "직선(코드)": chord,
        "후진": -axis,
        "직선역주": -chord,
        "평면활주": in_plane,
    }


def _headings(course, gate, start_yaw):
    """같은 병진 경로를 날면서 취할 수 있는 **기수 방향** 후보 [rad]."""
    return {
        "진행방향정렬": float(np.arctan2(course[1], course[0])),
        "게이트법선": gate.yaw,
        "시작고정": start_yaw,
    }


def _slip(reward, course, yaw, speed=3.0):
    """기수 yaw 로 course 방향을 speed 로 날 때의 p_slip [보상 단위]."""
    vel_world = speed * np.asarray(course, dtype=float)
    rot = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    ctx = RewardContext(
        vel_body=rot.T @ vel_world,
        speed_xy=float(np.linalg.norm(vel_world[0:2])),
    )
    return reward.compute(ctx)[1]["p_slip"]


# ------------------------------------------------------------------ 축 1: 병진 경로 (판정)


@pytest.mark.parametrize("beta_deg", [15.0, 45.0, 75.0, 89.0, 91.0, 105.0, 120.0])
def test_pass_verdict_ignores_heading_entirely(track, beta_deg):
    """**판정은 기수를 보지 않는다.** 그래서 기수 축은 판정으로 막을 수 없다.

    `check_gate_pass` 의 인자는 위치 두 점뿐이다 — 이 테스트는 그 사실을 성질로 고정한다.
    같은 병진 경로를 어떤 기수로 날아도 판정이 같으므로, "기수를 돌려라" 를 판정에 기대면
    안 된다. 1차 진단에서 A안(판정 강화)을 검토했다가 기각한 근거가 이것이다.
    """
    gate, courses = _courses(track, beta_deg)
    for name, course in courses.items():
        verdicts = {
            check_gate_pass(
                gate, gate.position - _STEP * course, gate.position + _STEP * course, track.gate_inner
            )
            for _ in _headings(course, gate, track.start_yaw)
        }
        assert len(verdicts) == 1, f"β={beta_deg}° {name}: 판정이 기수에 의존한다 — 전제가 바뀌었다"


@pytest.mark.parametrize("beta_deg", [15.0, 45.0, 75.0, 89.0, 91.0, 105.0, 120.0])
def test_reverse_normal_course_never_passes(track, beta_deg):
    """게이트 법선 역방향은 전 β 에서 막혀야 한다 — 앞뒤 왕복으로 보상 긁기 방지."""
    course = _courses(track, beta_deg)[1]["후진"]
    gate = _courses(track, beta_deg)[0]
    assert (
        check_gate_pass(
            gate, gate.position - _STEP * course, gate.position + _STEP * course, track.gate_inner
        )
        is False
    ), f"β={beta_deg}°: 역방향이 통과로 인정된다"


@pytest.mark.parametrize("beta_deg", [15.0, 45.0, 75.0, 89.0, 91.0, 105.0, 120.0])
def test_in_plane_slide_only_crosses_by_float_noise(track, beta_deg):
    """평면 활주(스쳐 지나기)는 실제로 평면을 넘지 않는다 — 넘어 보이면 부동소수 잡음이다.

    대칭으로 놓은 두 점의 로컬 x 가 ∓1e-17 로 갈리면 부호 검사가 통과한다. β=90° 가
    수치적 퇴화점인 것과 **같은 현상**이고(CLAUDE.md), 물리적 우회 경로가 아니다.
    여기서는 숨기지 않고 "잡음 규모인지" 를 직접 고정한다 — 규모가 커지면 그때는 진짜다.
    """
    gate, courses = _courses(track, beta_deg)
    course = courses["평면활주"]
    local_x = abs(float(gate.to_local(gate.position + _STEP * course)[0]))
    assert local_x < 1e-12, f"β={beta_deg}°: 평면 활주가 잡음이 아닌 규모로 평면을 넘는다 ({local_x:.2e})"


@pytest.mark.parametrize("beta_deg", [91.0, 100.0, 105.0, 120.0])
def test_straight_line_is_only_blocked_outbound_the_return_leg_still_counts(track, beta_deg):
    """**미해결 구멍 — 3차 발견.** β>90° 는 직선을 막은 게 아니라 **왕복으로 만든** 것뿐이다.

    β_max 를 120° 로 넓힌 근거는 "직선 침로가 법선과 β 만큼 벌어지므로 β>90° 면 판정이
    막는다" 였다. 맞다 — 하지만 막히는 것은 **나가는 방향의 교차**뿐이다. 그 교차는 벌점도
    종료도 아니고 그냥 안 세어진다. 그래서 개구부를 그대로 통과했다가 **되돌아 나오면**
    역방향 침로가 법선과 180°−β < 90° 를 이루므로 **정방향 통과로 인정된다.**

    비용도 싸다. r_prog 는 목표까지 거리의 감소량이라 왕복 구간이 −Δ +Δ 로 상쇄되고,
    필요한 yaw 회전은 2β 가 아니라 **침로 β 에 정렬하는 것뿐**이다.

    p_slip 이 이 경로를 완전히 막지는 못한다 — 기수를 진행 방향에 맞추면 나가는 구간은
    무벌점이다(대신 그 정렬이 β 만큼의 회전이라 step 3 카메라 요구는 충족한다). 되돌아오는
    구간만 p_perc(기수가 게이트 반대) 또는 p_slip(기수는 게이트, 후진) 중 하나를 문다.
    **판정으로 닫을지 받아들일지는 팀 결정 사항이다** (docs/stage4_turn_findings.md 3차 진단).
    이 테스트는 현재 성질을 고정해 둔다 — 고치면 여기가 먼저 깨진다.
    """
    gate, courses = _courses(track, beta_deg)
    chord = courses["직선(코드)"]
    outbound = gate.position - _STEP * chord, gate.position + _STEP * chord
    assert check_gate_pass(gate, *outbound, track.gate_inner) is False  # 나가는 길: 막힘
    assert check_gate_pass(gate, outbound[1], outbound[0], track.gate_inner) is True  # 돌아오는 길: 인정


@pytest.mark.parametrize("beta_deg", [15.0, 45.0, 75.0, 89.0, 91.0, 105.0, 120.0])
def test_intended_course_always_passes(track, beta_deg):
    """의도한 경로(게이트 법선 방향)는 전 β 에서 통과해야 한다 — 아니면 과제가 불가능하다."""
    gate, courses = _courses(track, beta_deg)
    course = courses["법선(의도)"]
    assert check_gate_pass(
        gate, gate.position - _STEP * course, gate.position + _STEP * course, track.gate_inner
    ) is True


# ------------------------------------------------------------------ 축 2: 기수 방향 (보상)


@pytest.mark.parametrize("beta_deg", [15.0, 45.0, 75.0, 105.0, 120.0])
def test_p_slip_is_the_only_thing_separating_headings(track, reward, beta_deg):
    """통과하는 경로 안에서 기수를 가르는 것은 `p_slip` 뿐이다.

    2차 진단의 실패를 그대로 재현한다: β>90° 에서 직선은 막히지만 **기수를 고정한 채
    법선 방향으로 횡이동**하면 통과율 1.00 이 나온다 (실측 β_body 86°). 판정은 그 둘을
    구분하지 못하므로, 구분하는 유일한 신호가 p_slip 이어야 한다.
    """
    gate, courses = _courses(track, beta_deg)
    course = courses["법선(의도)"]
    passes = check_gate_pass(
        gate, gate.position - _STEP * course, gate.position + _STEP * course, track.gate_inner
    )
    assert passes is True  # 판정은 통과 — 아래 기수 3종이 전부 이 판정을 공유한다

    slips = {
        name: _slip(reward, course, yaw)
        for name, yaw in _headings(course, gate, track.start_yaw).items()
    }
    # 진행 방향에 정렬된 기수만 무벌점이다 (= 진짜 선회)
    assert slips["진행방향정렬"] == pytest.approx(0.0)
    assert slips["게이트법선"] == pytest.approx(0.0)  # 법선 경로에서는 이 둘이 같은 방향이다
    # 시작 기수를 고정한 채 날면(= 2차 진단의 정책) 벌점이 β 와 함께 커진다
    assert slips["시작고정"] < 0.0, f"β={beta_deg}°: 기수를 안 돌려도 공짜다 — p_slip 이 안 걸린다"


def test_p_slip_has_no_dead_zone_and_saturates_at_pi(track, reward):
    """사각지대가 없고(전 β 에서 발동) 최대는 β=90°(2β=180°)다 — π 에서 포화한다.

    앞쪽 절반이 이 항의 존재 이유다. 계단형이면(p_perc 처럼) 임계 아래가 전부 공짜라
    |β|<60 의 사각지대가 생긴다 — 실측 θ_cam 52° < θ_max 60° 로 발동률 3.2% 였고 λ 로는
    못 넘겼다(필요 0.108 vs 5단계 예산 상한 0.04).

    뒤쪽 절반(포화)은 의도한 성질이다. |β_body| ∈ [0, π] 라 β=120° 의 기수 오차 240° 는
    120° 로 읽힌다. **정렬까지의 최단 회전**을 재는 것이므로 맞다 — 굳이 긴 쪽으로 돌라고
    요구하지 않는다. 그래서 벌점은 β 에 단조가 아니다 (β=90° 가 최대).
    """
    penalties = {}
    for beta_deg in (15.0, 45.0, 75.0, 90.0, 105.0, 120.0):
        gate, courses = _courses(track, beta_deg)
        penalties[beta_deg] = _slip(reward, courses["법선(의도)"], track.start_yaw)

    assert all(v < 0.0 for v in penalties.values()), f"사각지대가 있다: {penalties}"
    # 90° 까지는 단조 증가 (돌아야 할 각도 2β 가 그대로 커진다)
    rising = [penalties[b] for b in (15.0, 45.0, 75.0, 90.0)]
    assert all(b < a for a, b in zip(rising, rising[1:])), f"90° 아래에서 단조가 아니다: {rising}"
    # 최대는 β=90° (2β=180°), 그 위는 최단 회전이 줄어들므로 벌점도 줄어든다
    assert penalties[90.0] == min(penalties.values())
    assert penalties[90.0] == pytest.approx(-reward.cfg.terms["p_slip"].weight * np.pi, abs=1e-6)


def test_p_slip_is_off_before_stage_four():
    """1~3단계에서는 꺼져 있어야 한다 — 그 단계 체크포인트의 보상 스케일이 바뀌면 안 된다.

    정면 게이트라 발동할 기하가 없긴 하지만(β_body≈0), 켜져 있으면 1단계 호버가 저속
    게이트 경계에서 잡음을 먹는다. 4단계가 이 항이 처음 필요한 단계다.
    """
    for stage in (1, 2, 3):
        cfg = RewardConfig.from_yaml(default_reward_path(), stage=stage)
        assert "p_slip" not in cfg.enabled_terms()
    for stage in (4, 5):
        cfg = RewardConfig.from_yaml(default_reward_path(), stage=stage)
        assert "p_slip" in cfg.enabled_terms()
