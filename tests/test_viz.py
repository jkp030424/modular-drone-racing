"""발표 영상용 카메라 프레이밍 검증 — 시뮬레이터 없이 투영 행렬 계산만 확인한다.

`track_view_defaults` 는 닫힌 식이 아니라 **수치 맞춤**이다 (원근 때문에 닫힌 식이 틀린다 —
`trackb/viz.py` 주석). 수치 반복은 조용히 망가지는 방식이 두 가지 있었고 둘 다 실제로 났다:

1. **발산** — 처음 거리가 가까우면 트랙 일부가 카메라 뒤로 가고, 그 점들의 NDC 부호가
   뒤집혀 타깃이 엉뚱한 곳으로 끌려간다 (kidney 실측: NDC x 가 −10 까지).
2. **왕복 진동** — 한 스텝에 다 움직이면 2-주기에 갇힌다 (figure8 실측: 47 → 7.4 → 13.1 → 7.2).

둘 다 예외를 내지 않고 "그럴듯한 숫자" 를 돌려주므로, 결과를 **다시 투영해서** 확인하는
테스트가 아니면 못 잡는다. 그래서 반환값을 그대로 투영 행렬에 넣어 화면 안인지 본다.
"""

from dataclasses import dataclass

import numpy as np
import pytest

from trackb.envs.gate_env import default_track_path
from trackb.track.track import Track
from trackb.viz import _project_ndc, _track_corner_points, track_view_defaults

_TRACKS = ["single_gate", "single_gate_turn", "circle", "circle_lap", "kidney", "figure8"]
_ASPECT = 4.0 / 3.0  # PyBullet 기본 GUI 창 1024×768


@dataclass
class _StubEnv:
    """`track_view_defaults` 가 보는 면만 흉내낸다 — 물리 클라이언트를 띄우지 않기 위해서다.

    `CLIENT = -1` 이면 `_viewport_aspect` 가 창 크기를 못 읽고 기본 4:3 으로 떨어진다.
    """

    TRACK: Track
    CLIENT: int = -1


def _load(name: str) -> _StubEnv:
    return _StubEnv(TRACK=Track.from_yaml(default_track_path().parent / f"{name}.yaml"))


@pytest.mark.parametrize("name", _TRACKS)
def test_default_camera_frames_the_whole_track(name):
    """게이트 외곽 모서리와 시작점이 **전부** 화면 안이어야 한다 (|NDC| ≤ 1)."""
    env = _load(name)
    cam = track_view_defaults(env)
    points = _track_corner_points(env.TRACK)
    ndc = _project_ndc(points, cam["target"], cam["distance"], cam["yaw"], cam["pitch"], _ASPECT)

    assert ndc[:, 2].min() > 0.0, "카메라 뒤로 넘어간 점이 있다 (부호가 뒤집혀 프레이밍이 거짓이 된다)"
    assert np.abs(ndc[:, :2]).max() <= 1.0


@pytest.mark.parametrize("name", _TRACKS)
def test_default_camera_leaves_no_more_than_the_requested_margin(name):
    """여백이 `margin` 보다 크면 안 된다 — 그만큼 게이트가 작아진다.

    "화면 안" 만 보면 거리를 무한히 늘려도 통과하므로, **상한도 같이** 건다. `frame_track` 의
    3D 대각 방식이 여기서 걸린다 (circle_lap 22.6m → NDC 최대 0.48, 게이트가 몇 픽셀).
    """
    env = _load(name)
    cam = track_view_defaults(env, margin=1.08)
    points = _track_corner_points(env.TRACK)
    ndc = _project_ndc(points, cam["target"], cam["distance"], cam["yaw"], cam["pitch"], _ASPECT)

    # margin 1.08 이면 NDC 가 1/1.08 = 0.926 까지는 차야 한다 (수치 맞춤 허용 오차 0.02).
    assert np.abs(ndc[:, :2]).max() >= 1.0 / 1.08 - 0.02


@pytest.mark.parametrize("name", _TRACKS)
def test_default_camera_centers_the_track(name):
    """바운딩박스 중심을 그냥 보면 원근 때문에 화면 중앙에 안 온다 (실측 y ∈ [−1.08, +0.49])."""
    env = _load(name)
    cam = track_view_defaults(env)
    points = _track_corner_points(env.TRACK)
    ndc = _project_ndc(points, cam["target"], cam["distance"], cam["yaw"], cam["pitch"], _ASPECT)

    center = (ndc[:, :2].min(axis=0) + ndc[:, :2].max(axis=0)) / 2.0
    assert np.abs(center).max() < 0.02


def test_gate_corners_follow_gate_yaw():
    """모서리를 중심 ± 반폭으로 잡으면(축정렬 상자) yaw 가 붙은 게이트에서 틀린다."""
    env = _load("circle_lap")
    corners = _track_corner_points(env.TRACK)[1:]  # 0번은 시작점
    half = env.TRACK.gate_outer / 2.0
    for i, gate in enumerate(env.TRACK.gates):
        block = corners[4 * i : 4 * (i + 1)]
        # 네 모서리는 게이트 중심에서 전부 반대각 거리에 있고, 게이트 평면 위에 있다.
        assert np.allclose(np.linalg.norm(block - gate.position, axis=1), half * np.sqrt(2.0))
        normal = gate.rotation()[:, 0]
        assert np.allclose((block - gate.position) @ normal, 0.0, atol=1e-9)
