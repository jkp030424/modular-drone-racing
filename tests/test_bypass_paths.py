"""우회 경로 검사 — "의도한 행동이 성공의 유일한 길인가" (CLAUDE.md 동명 절).

**이 파일이 있는 이유.** 같은 실패를 두 번 했다. 1차에는 통과 판정이 직선 우회를 인정해서
6M 스텝을 헛돌았고, 2차에는 직선을 막았더니(β_max 120°) **횡이동** 우회가 나와서 또 6M
스텝을 헛돌았다. 두 번 다 원인은 같다 — 우회 경로를 **하나만** 판정에 넣어봤다.

쿼드로터는 기수 방향(yaw)이 병진과 **독립**이라 우회 경로의 집합이 "병진 경로 × 기수 방향"
의 **곱**이다. 그중 한 점(직선 × 기수정렬)만 넣는 것은 그 곱을 본 것이 아니다. 그래서 여기서는
격자 전체를 넣는다.

**세 축은 서로 다른 장치가 막는다 — 그게 이 파일의 결론이다.**
  - 병진 경로: 통과 판정(기하). `check_gate_pass` 가 막는다.
  - 기수 방향: **판정으로는 막을 수 없다.** `check_gate_pass` 는 위치 두 점만 받으므로
    기수를 아예 보지 않는다. 보상(`p_slip`)이 맡는다.
  - **통과 순서: 과제 규칙.** 3차에 나온 왕복 우회(개구부를 역방향으로 지나쳐 되돌아
    나오면 복귀 교차가 인정된다)는 위 둘 중 어느 것도 막지 못한다 — 침로도 기수도
    합법이고 틀린 건 **순서**뿐이다. 그래서 역방향 교차를 실패로 규정했다
    (`check_gate_reverse_pass` + `GateEnv._reverse_pass` → `p_crash` 로 즉시 종료).
축을 헷갈리면 처방도 틀린다 — 1차 때 "판정을 강화하자(A안)" 로 갔다가 기각한 이유다
(실물 게이트 기준으로 횡이동 통과도 진짜 통과다). 반대로 3차의 순서 규칙은 침로에
조건을 걸지 않으므로 그 기각 근거에 걸리지 않는다.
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
from trackb.track.track import Track, check_gate_pass, check_gate_reverse_pass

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
def test_reverse_normal_course_is_not_merely_uncredited_but_a_failure(track, beta_deg):
    """게이트 법선 역방향은 전 β 에서 **실패**여야 한다 — 인정 안 되는 것만으로는 부족하다.

    "인정 안 됨" 과 "실패" 의 차이가 3차 구멍의 전부였다. 인정만 막으면 개구부를 역방향으로
    지나는 것이 **무료**이고, 되돌아 나오는 교차가 점수를 받는다. 그래서 역방향 교차 자체를
    종료 사유로 만들었다 (`GateEnv._reverse_pass` → `p_crash`).
    """
    gate, courses = _courses(track, beta_deg)
    course = courses["후진"]
    two_points = gate.position - _STEP * course, gate.position + _STEP * course
    assert (
        check_gate_pass(gate, *two_points, track.gate_inner) is False
    ), f"β={beta_deg}°: 역방향이 통과로 인정된다"
    assert (
        check_gate_reverse_pass(gate, *two_points, track.gate_inner) is True
    ), f"β={beta_deg}°: 역방향 교차가 실패로 잡히지 않는다 — 무료 통과가 남는다"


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
def test_straight_line_out_and_back_is_closed_by_the_ordering_rule(track, beta_deg):
    """**3차 구멍과 그 처방.** β>90° 는 직선을 막은 게 아니라 **왕복으로 만든** 것뿐이었다.

    β_max 를 120° 로 넓힌 근거는 "직선 침로가 법선과 β 만큼 벌어지므로 β>90° 면 판정이
    막는다" 였다. 맞다 — 하지만 막히던 것은 **나가는 방향의 교차**뿐이었고, 그 교차는 벌점도
    종료도 아니고 그냥 안 세어졌다. 그래서 개구부를 그대로 지나쳤다가 **되돌아 나오면**
    역방향 침로가 법선과 180°−β < 90° 를 이루므로 정방향 통과로 인정됐다. 비용도 쌌다 —
    r_prog 는 왕복 구간이 −Δ +Δ 로 상쇄되고, 필요한 yaw 회전은 2β 가 아니라 침로 β 뿐이다.

    **처방은 (ii) 역방향 교차를 실패로 처리하는 것이다** (팀 확정). 실물 레이싱에서도 게이트
    역통과는 무효이고, 침로가 아니라 **순서**에 대한 규칙이라 sim2real 격차를 만들지 않는다.
    아래가 그 규칙이 왕복을 끊는다는 증명이다: **나가는 구간이 이미 역방향 교차**이므로
    에피소드가 거기서 끝나고 (`p_crash`), 점수를 받던 복귀 구간에 도달하지 못한다.

    복귀 구간 자체는 여전히 정방향 통과로 인정된다는 점도 같이 고정한다 — 규칙이 닫는 것은
    복귀 교차의 **판정**이 아니라 그 앞의 **진입**이다. 이 구분이 흐려지면 "판정을 좁히는"
    (i) 안과 혼동된다.
    """
    gate, courses = _courses(track, beta_deg)
    chord = courses["직선(코드)"]
    outbound = gate.position - _STEP * chord, gate.position + _STEP * chord

    # 나가는 길: 정방향으로 인정되지 않고, 이제 **실패**로 잡힌다 → 여기서 에피소드가 끝난다
    assert check_gate_pass(gate, *outbound, track.gate_inner) is False
    assert (
        check_gate_reverse_pass(gate, *outbound, track.gate_inner) is True
    ), f"β={beta_deg}°: 왕복의 진입 구간이 실패로 잡히지 않는다 — 3차 구멍이 열려 있다"

    # 돌아오는 길의 판정은 그대로다 (규칙이 막는 것은 진입이다). 도달할 수 없을 뿐이다.
    assert check_gate_pass(gate, outbound[1], outbound[0], track.gate_inner) is True


@pytest.mark.parametrize("beta_deg", [15.0, 45.0, 75.0, 89.0, 91.0, 105.0, 120.0])
def test_ordering_rule_never_fires_on_the_intended_course(track, beta_deg):
    """**거짓 양성 검사.** 의도한 경로(법선 정방향)가 역통과로 오판되면 과제가 불가능해진다.

    정방향과 역방향은 전 β 에서 **서로 배타**여야 한다 — 부호 조건이 여집합이므로 구조적으로
    그래야 하고, 여기서 그 성질을 고정한다. 새 실패 모드를 넣을 때 가장 무서운 건 벌점이
    약한 게 아니라 정답 경로에 걸리는 것이다 (그러면 탐색이 아니라 과제가 망가진다).
    """
    gate, courses = _courses(track, beta_deg)
    for name, course in courses.items():
        two_points = gate.position - _STEP * course, gate.position + _STEP * course
        fwd = check_gate_pass(gate, *two_points, track.gate_inner)
        rev = check_gate_reverse_pass(gate, *two_points, track.gate_inner)
        assert not (fwd and rev), f"β={beta_deg}° {name}: 정방향·역방향이 동시에 참이다"

    intended = gate.position - _STEP * courses["법선(의도)"], gate.position + _STEP * courses["법선(의도)"]
    assert (
        check_gate_reverse_pass(gate, *intended, track.gate_inner) is False
    ), f"β={beta_deg}°: 의도한 경로가 역통과로 오판된다"


@pytest.mark.parametrize("beta_deg", [91.0, 105.0, 120.0])
def test_ordering_rule_does_not_fire_outside_the_aperture(track, beta_deg):
    """규칙은 **개구부 안**에서만 발동한다 — 프레임을 우회해 뒤로 가는 건 실패가 아니다.

    이게 이 규칙의 탐색 피해가 작은 이유다. β>90° 면 시작점이 이미 게이트 평면 **뒤쪽**인데
    (로컬 x = −d·cos β > 0), 개구부에서 d·sin β ≈ 2.9m 벗어나 있어 반폭 0.75m 밖이다.
    즉 정상 접근(프레임 밖으로 돌아 앞으로 나오는 것)은 규칙에 걸리지 않고, 걸리려면
    **구멍 안으로** 뒤에서 앞으로 들어가야 한다. 어차피 올바른 쪽에서 접근해야 하는
    일방통행 문이라, 평평한 구간(기울기 0)을 새로 만들지 않는다.
    """
    gate, courses = _courses(track, beta_deg)
    chord = courses["직선(코드)"]
    start_local = gate.to_local(track.start_position)
    assert start_local[0] > 0.0, "β>90° 면 시작점이 게이트 평면 뒤쪽이어야 한다 — 전제가 바뀌었다"
    assert abs(start_local[1]) > track.gate_inner / 2.0, "시작점이 개구부 밖이어야 한다"

    # 개구부에서 벗어난 평행 왕복(프레임 우회)은 정방향도 역방향도 아니다
    offset = (track.gate_inner / 2.0 + 0.5) * (gate.rotation() @ np.array([0.0, 1.0, 0.0]))
    detour = gate.position + offset - _STEP * chord, gate.position + offset + _STEP * chord
    assert check_gate_pass(gate, *detour, track.gate_inner) is False
    assert (
        check_gate_reverse_pass(gate, *detour, track.gate_inner) is False
    ), f"β={beta_deg}°: 개구부 밖 우회가 실패로 잡힌다 — 규칙이 너무 넓다"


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
