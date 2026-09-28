"""발표 영상용 카메라 프레이밍 검증 — 시뮬레이터 없이 투영 행렬 계산만 확인한다.

`track_view_defaults` 는 닫힌 식이 아니라 **수치 맞춤**이다 (원근 때문에 닫힌 식이 틀린다 —
`trackb/viz.py` 주석). 수치 반복은 조용히 망가지는 방식이 두 가지 있었고 둘 다 실제로 났다:

1. **발산** — 처음 거리가 가까우면 트랙 일부가 카메라 뒤로 가고, 그 점들의 NDC 부호가
   뒤집혀 타깃이 엉뚱한 곳으로 끌려간다 (kidney 실측: NDC x 가 −10 까지).
2. **왕복 진동** — 한 스텝에 다 움직이면 2-주기에 갇힌다 (figure8 실측: 47 → 7.4 → 13.1 → 7.2).

둘 다 예외를 내지 않고 "그럴듯한 숫자" 를 돌려주므로, 결과를 **다시 투영해서** 확인하는
테스트가 아니면 못 잡는다. 그래서 반환값을 그대로 투영 행렬에 넣어 화면 안인지 본다.
"""

from dataclasses import dataclass, field

import numpy as np
import pybullet as p
import pytest

from trackb.envs.gate_env import default_track_path
from trackb.track.track import Track
from trackb.viz import AttitudeAxes, _project_ndc, _track_corner_points, track_view_defaults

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


# ---------------------------------------------------------------------------
# 자세 축 (발표 영상용) — 시뮬레이터를 띄우지 않고 그려지는 선의 **좌표**를 직접 본다.
#
# 눈으로 확인하는 기능이라 테스트가 없기 쉬운데, 조용히 틀리는 방식이 둘 있다:
#   1. 축 방향 — 회전 행렬을 전치해서 쓰면 호버 자세(R=I)에서는 **차이가 안 보인다**
#      (CLAUDE.md "좌표계" 의 Rᵀ 함정과 같은 자리다). 기울어진 자세로만 드러난다.
#   2. 항목 누적 — `replaceItemUniqueId` 를 안 넘기면 매 스텝 새 선이 생겨 10초에
#      1,920개가 쌓이고 GUI 가 실시간 재생을 못 맞춘다. 개수로만 잡힌다.


@dataclass
class _StubDrone:
    """`AttitudeAxes` 가 읽는 면만 흉내낸다 (pos/quat/vel/GUI/CLIENT)."""

    quat: np.ndarray
    vel: np.ndarray
    pos: np.ndarray = field(default_factory=lambda: np.array([[1.0, 2.0, 3.0]]))
    GUI: bool = True
    CLIENT: int = -1


class _LineRecorder:
    """`p.addUserDebugLine` 을 가로채 호출 인자를 모은다. id 는 순번으로 돌려준다."""

    def __init__(self):
        self.calls = []

    def __call__(self, start, end, **kwargs):
        self.calls.append({"start": np.array(start), "end": np.array(end), **kwargs})
        # 덮어쓰기 요청이면 같은 id 를, 새로 만들면 다음 번호를 준다 (PyBullet 과 같은 규약).
        return kwargs.get("replaceItemUniqueId", len(self.calls) - 1)


def _axes_run(monkeypatch, quat, vel, **kw):
    rec = _LineRecorder()
    monkeypatch.setattr(p, "addUserDebugLine", rec)
    env = _StubDrone(quat=np.array([quat]), vel=np.array([vel]))
    return rec, AttitudeAxes(env, **kw)


def test_body_axes_follow_attitude_not_the_world_frame(monkeypatch):
    """기울어진 자세에서 축이 **동체** 방향이어야 한다 — 호버(R=I)에서는 안 드러나는 오류다."""
    yaw = np.pi / 2  # +x(전방)가 월드 +y 를 향한다
    quat = p.getQuaternionFromEuler([0.0, 0.0, yaw])
    rec, axes = _axes_run(monkeypatch, quat, [0.0, 0.0, 0.0], length=0.5, show_velocity=False)
    axes.update()

    pos = np.array([1.0, 2.0, 3.0])
    expected = {
        0: np.array([0.0, 1.0, 0.0]),   # 동체 x(전방) -> 월드 +y
        1: np.array([-1.0, 0.0, 0.0]),  # 동체 y(좌)   -> 월드 -x
        2: np.array([0.0, 0.0, 1.0]),   # 동체 z(상)   -> 월드 +z
    }
    assert len(rec.calls) == 3
    for slot, direction in expected.items():
        call = rec.calls[slot]
        assert np.allclose(call["start"], pos)
        assert np.allclose(call["end"], pos + 0.5 * direction, atol=1e-9)

    # 색 관례: x=빨강 · y=초록 · z=파랑 (가장 큰 성분이 각각 R·G·B).
    for slot, channel in enumerate((0, 1, 2)):
        assert int(np.argmax(rec.calls[slot]["lineColorRGB"])) == channel


def test_velocity_line_is_speed_times_seconds_and_reveals_sideslip(monkeypatch):
    """속도 선은 월드 속도 × `vel_seconds`. 기수 축과의 벌어짐이 β_body 로 읽혀야 한다."""
    quat = p.getQuaternionFromEuler([0.0, 0.0, 0.0])  # 기수 +x
    rec, axes = _axes_run(monkeypatch, quat, [3.0, 3.0, 0.0], length=0.5, vel_seconds=0.2)
    axes.update()

    pos = np.array([1.0, 2.0, 3.0])
    vel_call = rec.calls[3]
    assert np.allclose(vel_call["end"] - pos, np.array([0.6, 0.6, 0.0]))

    # 기수 축(0번)과 속도 선 사이 각 = 45°. p_slip 이 벌하는 것이 이 각이다.
    nose = rec.calls[0]["end"] - pos
    v = vel_call["end"] - pos
    angle = np.arccos(nose @ v / (np.linalg.norm(nose) * np.linalg.norm(v)))
    assert np.isclose(np.degrees(angle), 45.0)


def test_lines_are_overwritten_each_step_and_reset_only_after_clear(monkeypatch):
    """항목 개수가 4로 고정돼야 한다 — 안 그러면 48Hz 재생에서 GUI 가 밀린다."""
    quat = p.getQuaternionFromEuler([0.0, 0.0, 0.0])
    rec, axes = _axes_run(monkeypatch, quat, [1.0, 0.0, 0.0])

    for _ in range(10):
        axes.update()
    assert len(rec.calls) == 40  # 호출 자체는 매번 나간다
    created = [c for c in rec.calls if "replaceItemUniqueId" not in c]
    assert len(created) == 4, "첫 4개만 새로 만들고 나머지는 덮어써야 한다"
    assert sorted(axes._ids) == [0, 1, 2, 3]

    # 리셋(= p.resetSimulation) 뒤에는 id 가 무효다. clear() 하면 다시 새로 만든다.
    axes.clear()
    axes.update()
    assert "replaceItemUniqueId" not in rec.calls[40]


def test_axes_are_skipped_without_gui(monkeypatch):
    """학습은 DIRECT 다 — GUI 가 아니면 한 줄도 그리지 않는다 (CLAUDE.md "렌더링")."""
    quat = p.getQuaternionFromEuler([0.0, 0.0, 0.0])
    rec, axes = _axes_run(monkeypatch, quat, [1.0, 0.0, 0.0])
    axes.env.GUI = False
    axes.update()
    assert rec.calls == []
