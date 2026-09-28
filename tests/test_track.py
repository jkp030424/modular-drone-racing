"""게이트 통과 판정 검증. 시뮬레이터 없이 순수 기하 계산만 확인한다."""

from pathlib import Path

import numpy as np
import pytest

from trackb.track.track import Gate, Track, check_gate_pass

_GATE = Gate(position=np.array([5.0, 2.0, 1.0]), yaw=0.0, pitch=0.0, roll=0.0)
_INNER = 1.5


def test_forward_pass_through_center_is_valid():
    prev = _GATE.position + np.array([-1.0, 0.0, 0.0])
    curr = _GATE.position + np.array([1.0, 0.0, 0.0])
    assert check_gate_pass(_GATE, prev, curr, _INNER) is True


def test_backward_pass_is_invalid():
    prev = _GATE.position + np.array([1.0, 0.0, 0.0])
    curr = _GATE.position + np.array([-1.0, 0.0, 0.0])
    assert check_gate_pass(_GATE, prev, curr, _INNER) is False


def test_forward_pass_outside_inner_bound_is_invalid():
    prev = _GATE.position + np.array([-1.0, 1.0, 0.0])  # |y|=1.0 > inner/2=0.75
    curr = _GATE.position + np.array([1.0, 1.0, 0.0])
    assert check_gate_pass(_GATE, prev, curr, _INNER) is False


# --- 4단계 선회 드릴: 방위각 랜덤화 (Track.with_bearing) -----------------------
# 게이트 yaw 를 2β 로 주는 것이 단일 원호의 조건이다. yaw=β 로 두면 게이트가 코드 방향을
# 향해 "직선으로 가로지르기"가 정답이 되고, 쿼드로터는 기수를 안 돌린 채 횡이동만으로
# 그걸 해낸다 — 선회를 학습하지 않는다. 그래서 형태(2β)를 테스트로 고정한다.

_TURN_TRACK = Path(__file__).resolve().parents[1] / "trackb/config/tracks/single_gate_turn.yaml"
_FLAT_TRACK = Path(__file__).resolve().parents[1] / "trackb/config/tracks/single_gate.yaml"


def test_bearing_zero_reproduces_flat_single_gate_track():
    """β=0 에서 두 트랙이 같아야 3단계 정책의 워밍스타트가 유효하다.

    다르면 첫 에피소드부터 이탈 벌점을 맞고 4->5 때처럼 호버로 붕괴한다.
    """
    turned = Track.from_yaml(_TURN_TRACK).with_bearing(0.0)
    flat = Track.from_yaml(_FLAT_TRACK)
    assert np.allclose(turned.start_position, flat.start_position)
    assert turned.start_yaw == flat.start_yaw
    assert np.allclose(turned.gates[0].position, flat.gates[0].position)
    assert turned.gates[0].yaw == flat.gates[0].yaw
    assert turned.max_duration_sec == flat.max_duration_sec
    assert turned.bounds_xy_radius == flat.bounds_xy_radius


def test_bearing_gate_yaw_is_twice_the_bearing():
    """게이트 yaw = start_yaw + 2β. β 배가 아니라 2β 배인지 직접 본다."""
    track = Track.from_yaml(_TURN_TRACK)
    for beta_deg in (15.0, 30.0, 60.0, 90.0, 105.0, 120.0):
        beta = np.deg2rad(beta_deg)
        gate = track.with_bearing(beta).gates[0]
        assert gate.yaw == pytest.approx(track.start_yaw + 2.0 * beta)
        assert gate.pitch == 0.0 and gate.roll == 0.0  # 게이트는 수직 고정 (팀 확정)


def test_bearing_preserves_distance_and_height():
    """β 는 게이트를 시작점 주위로 **돌리기만** 한다 — 거리 d 와 높이는 불변."""
    track = Track.from_yaml(_TURN_TRACK)
    base = track.gates[0]
    d0 = float(np.linalg.norm(base.position[0:2] - track.start_position[0:2]))
    for beta_deg in (-120.0, -90.0, -30.0, 0.0, 45.0, 90.0, 120.0):
        gate = track.with_bearing(np.deg2rad(beta_deg)).gates[0]
        d = float(np.linalg.norm(gate.position[0:2] - track.start_position[0:2]))
        assert d == pytest.approx(d0)
        assert gate.position[2] == pytest.approx(base.position[2])


def test_bearing_geometry_is_a_single_arc():
    """시작 접선 start_yaw · 도착 접선 게이트 yaw 인 원호가 게이트를 정확히 지나는가.

    반경 R = d / (2 sin β) 로 예측한 원의 중심에서 게이트까지 거리가 R 이어야 한다.
    2β 가 아니면 이 등식이 깨진다 — 그게 이 테스트의 요지다.
    """
    track = Track.from_yaml(_TURN_TRACK)
    for beta_deg in (15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0, 120.0):
        beta = np.deg2rad(beta_deg)
        gate = track.with_bearing(beta).gates[0]
        d = float(np.linalg.norm(gate.position[0:2] - track.start_position[0:2]))
        radius = d / (2.0 * np.sin(beta))
        # 원 중심은 시작 접선의 법선 위, 선회 방향 쪽으로 R 만큼.
        normal = np.array([-np.sin(track.start_yaw), np.cos(track.start_yaw)]) * np.sign(beta)
        center = track.start_position[0:2] + radius * normal
        assert float(np.linalg.norm(gate.position[0:2] - center)) == pytest.approx(radius)


def test_straight_line_bypass_is_blocked_only_past_ninety_degrees():
    """**의도한 행동(선회)이 성공의 유일한 길인가** — 우회 경로를 판정 함수에 직접 넣는다.

    이 검사를 빠뜨려서 4단계 선회 드릴이 6M 스텝을 헛돌았다. 발동률(p_perc 45.5%)은
    정상이었는데, 정작 **직선으로 가도 통과가 인정돼서** 선회가 최적해가 아니었다.

    원인: check_gate_pass 는 게이트 평면을 앞->뒤로 지나는지(반평면 부호)만 보므로 허용
    창이 법선 기준 **±90°** 다. 직선 침로는 β, 게이트 법선은 2β -> 둘 사이 각이 정확히 β
    라서 β<90° 면 항상 통과다. β>90° 부터 막힌다 — 그래서 상한이 120° 다.

    β=90° 는 직선 침로가 게이트 평면과 정확히 평행한 수치적 퇴화점이라 제외한다.
    """
    track = Track.from_yaml(_TURN_TRACK)
    start = track.start_position

    for beta_deg in (15.0, 30.0, 45.0, 60.0, 75.0, 85.0, 89.0):
        gate = track.with_bearing(np.deg2rad(beta_deg)).gates[0]
        step = gate.position - start
        step /= np.linalg.norm(step)
        assert check_gate_pass(gate, gate.position - 0.4 * step, gate.position + 0.4 * step,
                               track.gate_inner) is True, (
            f"β={beta_deg}°: 직선이 막혔다면 이 트랙의 램프 분석(직진 정책 성공률 상한)이 "
            f"전부 틀린 것이다"
        )

    for beta_deg in (91.0, 95.0, 100.0, 110.0, 120.0):
        gate = track.with_bearing(np.deg2rad(beta_deg)).gates[0]
        step = gate.position - start
        step /= np.linalg.norm(step)
        assert check_gate_pass(gate, gate.position - 0.4 * step, gate.position + 0.4 * step,
                               track.gate_inner) is False, (
            f"β={beta_deg}°: 직선이 통과된다 — 선회를 강제하는 근거가 사라졌으니 "
            f"gate_bearing_max_deg 상한을 다시 정해야 한다"
        )


def test_bearing_ceiling_blocks_a_quarter_of_episodes():
    """상한이 120° 여야 |β|>90° 에피소드가 25% 나온다 — 램프 게이트(0.8)를 넘는 값.

    β ~ U(-β_max, β_max) 이므로 직선이 막히는 비율은 (β_max-90)/β_max 다.
    110° 면 18.2% 라 직진 정책도 0.818 로 게이트 0.8 을 통과해 버린다(여유 0.018).
    120° 에서 0.75 로 내려가 처음으로 정체가 강제된다. 상한을 낮추면 이 성질이 깨진다.
    """
    ceiling = Track.from_yaml(_TURN_TRACK).bearing_max_deg
    assert ceiling == pytest.approx(120.0)
    blocked = (ceiling - 90.0) / ceiling
    assert blocked == pytest.approx(0.25)
    assert 1.0 - blocked < 0.8  # 직진 정책은 램프 게이트를 통과하지 못한다
