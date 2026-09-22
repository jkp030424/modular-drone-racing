"""게이트 통과 판정 검증. 시뮬레이터 없이 순수 기하 계산만 확인한다."""

import numpy as np

from trackb.track.track import Gate, check_gate_pass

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
