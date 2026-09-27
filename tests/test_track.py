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
    for beta_deg in (15.0, 30.0, 60.0, 90.0):
        beta = np.deg2rad(beta_deg)
        gate = track.with_bearing(beta).gates[0]
        assert gate.yaw == pytest.approx(track.start_yaw + 2.0 * beta)
        assert gate.pitch == 0.0 and gate.roll == 0.0  # 게이트는 수직 고정 (팀 확정)


def test_bearing_preserves_distance_and_height():
    """β 는 게이트를 시작점 주위로 **돌리기만** 한다 — 거리 d 와 높이는 불변."""
    track = Track.from_yaml(_TURN_TRACK)
    base = track.gates[0]
    d0 = float(np.linalg.norm(base.position[0:2] - track.start_position[0:2]))
    for beta_deg in (-90.0, -30.0, 0.0, 45.0, 90.0):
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
    for beta_deg in (15.0, 30.0, 45.0, 60.0, 75.0, 90.0):
        beta = np.deg2rad(beta_deg)
        gate = track.with_bearing(beta).gates[0]
        d = float(np.linalg.norm(gate.position[0:2] - track.start_position[0:2]))
        radius = d / (2.0 * np.sin(beta))
        # 원 중심은 시작 접선의 법선 위, 선회 방향 쪽으로 R 만큼.
        normal = np.array([-np.sin(track.start_yaw), np.cos(track.start_yaw)]) * np.sign(beta)
        center = track.start_position[0:2] + radius * normal
        assert float(np.linalg.norm(gate.position[0:2] - center)) == pytest.approx(radius)
