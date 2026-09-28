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


# ---------------------------------------------------------------------------
# 1인칭 카메라 — step 3 에서 GateNet 입력이 될 화면. 시뮬레이터 없이 **행렬만** 본다.
#
# 여기도 조용히 틀리는 방식이 셋이다:
#   1. 광축이 `p_perc` 와 어긋남 — 업틸트 부호(동체 +y 가 **좌**라 +y 둘레 회전은 기수를
#      내린다)나 Rᵀ. 호버(R=I)에서는 부호를 뒤집어도 화면이 위아래로 갈릴 뿐이라 안 보이고,
#      "화면은 A 를 보는데 벌점은 B" 가 되면 이 기능의 목적 자체가 깨진다.
#   2. FOV 축 혼동 — PyBullet 은 **수직**을 받는데 카메라 규격은 수평이다. 90 을 그대로
#      넣으면 수평이 112.6° 가 되어 게이트가 실제보다 작게·많이 들어온다.
#   3. `every` 가 안 먹음 — 느려지는 것으로만 드러나서 지표가 없다. 호출 수로만 잡힌다.

from types import SimpleNamespace  # noqa: E402

from trackb.envs.gate_env import GateEnv  # noqa: E402
import trackb.viz as viz  # noqa: E402
from trackb.viz import FPVCamera, optical_axis, overlay_inset  # noqa: E402


def _fpv(monkeypatch, quat, **kw):
    """`getCameraImage` · `resetDebugVisualizerCamera` 를 가로채고 FPVCamera 를 만든다."""
    shots, cams = [], []
    monkeypatch.setattr(p, "getCameraImage", lambda *a, **k: shots.append((a, k)))
    monkeypatch.setattr(p, "resetDebugVisualizerCamera", lambda **k: cams.append(k))
    env = SimpleNamespace(pos=np.array([[1.0, 2.0, 3.0]]), quat=np.array([quat]), GUI=True, CLIENT=-1)
    return shots, cams, FPVCamera(env, **kw)


def test_optical_axis_matches_the_p_perc_formula_at_a_tilted_attitude():
    """광축이 `GateEnv._camera_angle_to_gate` 와 **같은 벡터**여야 한다.

    두 구현이 갈리면 화면과 벌점이 다른 것을 보게 된다. 기울어진 자세로 확인한다 —
    호버(R=I)에서는 Rᵀ 실수가 안 드러난다 (CLAUDE.md "좌표계" 와 같은 자리).
    바운드 메서드가 아니라 스텁으로 부르는 이유는 물리 클라이언트를 안 띄우기 위해서다.
    """
    uptilt = np.deg2rad(35.0)
    quat = p.getQuaternionFromEuler([np.deg2rad(20.0), np.deg2rad(-15.0), np.deg2rad(70.0)])
    rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
    pos = np.array([1.0, 2.0, 3.0])
    gate = np.array([5.0, 4.0, 1.05])

    stub = SimpleNamespace(
        _camera_uptilt=uptilt,
        _gate_idx=0,
        TRACK=SimpleNamespace(gates=[SimpleNamespace(position=gate)]),
    )
    expected = GateEnv._camera_angle_to_gate(stub, pos, rot)

    axis = optical_axis(rot, uptilt)
    to_gate = (gate - pos) / np.linalg.norm(gate - pos)
    assert np.isclose(np.arccos(np.clip(axis @ to_gate, -1.0, 1.0)), expected, atol=1e-12)

    # 부호: 업틸트는 기수를 **위로** 젖힌다. 수평 자세에서 광축 z 가 양수여야 한다.
    assert optical_axis(np.eye(3), uptilt)[2] > 0.0


def test_fov_is_taken_as_horizontal_and_converted_to_pybullets_vertical(monkeypatch):
    """수평 90° 를 그대로 넘기면 안 된다 — PyBullet 의 fov 인자는 수직이다."""
    _, _, fpv = _fpv(monkeypatch, [0, 0, 0, 1], fov_deg=90.0, width=256, height=192)
    assert np.isclose(fpv.vertical_fov(), 73.74, atol=0.01)  # 4:3

    # 실제 투영 행렬의 **수평** 반각이 요청한 90° 의 절반이어야 한다 (P00 = 1/tan(h/2)).
    proj = np.array(
        p.computeProjectionMatrixFOV(fpv.vertical_fov(), 4.0 / 3.0, 0.05, 120.0)
    ).reshape(4, 4, order="F")
    assert np.isclose(np.degrees(np.arctan(1.0 / proj[0, 0])) * 2.0, 90.0, atol=1e-6)


def test_camera_sits_on_the_nose_not_at_the_center_of_mass(monkeypatch):
    """장착 오프셋은 **동체 +x**(기수)다 — 젖혀진 광축 방향이 아니다 (실물 마운트와 같다)."""
    uptilt = np.deg2rad(40.0)
    quat = p.getQuaternionFromEuler([0.0, 0.0, np.pi / 2])  # 기수가 월드 +y
    _, _, fpv = _fpv(monkeypatch, quat, nose_offset=0.06)
    eye, forward, up = fpv.eye_and_axes(uptilt)

    # 기수가 +y 이므로 눈은 +y 로 0.06m. z 는 그대로(광축을 따라가면 여기서 올라간다).
    assert np.allclose(eye, [1.0, 2.06, 3.0], atol=1e-9)
    assert np.isclose(forward @ up, 0.0, atol=1e-9)  # 상방은 광축과 직교
    assert up[2] > 0.0  # 화면이 뒤집히지 않는다


def test_fullscreen_yaw_pitch_round_trip_to_the_same_optical_axis(monkeypatch):
    """전체 화면은 시선에서 yaw/pitch 를 역산한다 — 되돌려 넣어 같은 축이 나와야 한다."""
    uptilt = np.deg2rad(30.0)
    quat = p.getQuaternionFromEuler([np.deg2rad(10.0), np.deg2rad(-20.0), np.deg2rad(-110.0)])
    shots, cams, fpv = _fpv(monkeypatch, quat, fullscreen=True)
    fpv.update(uptilt)

    assert shots == [], "전체 화면은 렌더를 새로 돌지 않는다 (메인 카메라만 옮긴다)"
    assert len(cams) == 1
    view = np.array(
        p.computeViewMatrixFromYawPitchRoll(
            cams[0]["cameraTargetPosition"], cams[0]["cameraDistance"],
            cams[0]["cameraYaw"], cams[0]["cameraPitch"], 0.0, 2,
        )
    ).reshape(4, 4, order="F")
    forward = -view[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    _, expected, _ = fpv.eye_and_axes(uptilt)
    # PyBullet 의 행렬은 float32 라 왕복 오차가 1e-5 수준이다 (실측 1.2e-5). 1e-6 으로
    # 조이면 규약이 맞는데도 깨지므로 정밀도 한계 위에서 본다 — 부호 실수는 이 허용치로도
    # 전부 잡힌다 (틀리면 성분 부호가 통째로 바뀐다).
    assert np.allclose(forward, expected, atol=1e-4)


def test_every_skips_frames_without_dropping_the_first(monkeypatch):
    """`--fpv-every 3` 은 0·3·6·9 스텝에서만 카메라를 옮긴다 (첫 프레임은 항상 건다)."""
    _, cams, fpv = _fpv(monkeypatch, [0, 0, 0, 1], every=3, fullscreen=True)
    for _ in range(10):
        fpv.update(np.deg2rad(30.0))
    assert len(cams) == 4

    _, cams2, fpv2 = _fpv(monkeypatch, [0, 0, 0, 1], every=1, fullscreen=True)
    for _ in range(10):
        fpv2.update(np.deg2rad(30.0))
    assert len(cams2) == 10


def test_fpv_is_skipped_without_gui(monkeypatch):
    """학습은 DIRECT 다 — 여기서 렌더가 돌면 CLAUDE.md "렌더링" 의 전제가 깨진다."""
    shots, cams, fpv = _fpv(monkeypatch, [0, 0, 0, 1], fullscreen=True)
    fpv.env.GUI = False
    fpv.update(np.deg2rad(30.0))
    assert shots == [] and cams == []


def test_update_never_renders_when_it_cannot_be_displayed(monkeypatch):
    """PiP 모드의 `update()` 는 **아무것도 하지 않아야 한다.**

    PyBullet 에는 픽셀 배열을 GUI 창에 겹치는 API 가 없다 (RGB 미리보기 타일로 될 것으로
    보고 만들었다가 화면에 안 떠서 폐기). 그런데도 `getCameraImage` 를 돌면 **보이지도
    않는 화면에 스텝당 수백 ms** 를 태운다 — 이 테스트가 그 회귀를 막는다.
    1인칭을 겹쳐 보려면 `FrameRecorder`(오프라인 합성)를 쓴다.
    """
    shots, cams, fpv = _fpv(monkeypatch, [0, 0, 0, 1], fullscreen=False)
    for _ in range(10):
        fpv.update(np.deg2rad(30.0))
    assert shots == [] and cams == []


def test_view_proj_preserves_the_horizontal_fov_across_aspect_ratios(monkeypatch):
    """녹화 인셋은 해상도가 달라진다 — 그때도 **수평** FOV 가 그대로여야 한다.

    수직 FOV 를 고정한 채 비만 바꾸면 수평이 조용히 따라 움직여서, "게이트가 화면에
    들어오는가" 의 기준이 해상도에 따라 달라진다.
    """
    _, _, fpv = _fpv(monkeypatch, [0, 0, 0, 1], fov_deg=90.0)
    for w, h in ((256, 192), (640, 480), (320, 320), (800, 450)):
        _, proj = fpv.view_proj(np.deg2rad(30.0), w, h)
        m = np.array(proj).reshape(4, 4, order="F")
        assert np.isclose(np.degrees(np.arctan(1.0 / m[0, 0])) * 2.0, 90.0, atol=1e-4)


def test_overlay_inset_writes_only_inside_its_own_corner():
    """PiP 합성은 인셋 + 테두리 바깥의 본 화면을 **한 픽셀도** 건드리면 안 된다."""
    main = np.full((480, 640, 3), 30, dtype=np.uint8)
    inset = np.full((120, 160, 3), 200, dtype=np.uint8)
    out = overlay_inset(main, inset, margin=16, border=2, corner="br")

    assert np.array_equal(out[120:180, 120:180], main[120:180, 120:180])  # 반대쪽 모서리
    # 인셋은 우하단 여백 16 + 테두리 2 안쪽에 정확히 놓인다.
    assert np.array_equal(out[480 - 18 - 120 : 480 - 18, 640 - 18 - 160 : 640 - 18], inset)
    assert main[0, 0, 0] == 30  # 원본을 제자리에서 고치지 않는다


def test_overlay_inset_refuses_an_inset_that_does_not_fit():
    """조용히 잘라내면 발표 영상에서야 발견한다 — 그 자리에서 실패시킨다."""
    with pytest.raises(ValueError, match="안 들어간다"):
        overlay_inset(np.zeros((100, 100, 3), np.uint8), np.zeros((99, 99, 3), np.uint8))


def test_recorder_writes_one_png_per_kept_step_and_composites_the_inset(tmp_path, monkeypatch):
    """녹화 경로 전체 — 솎기 · 파일 이름 · PiP 합성 크기까지 한 번에 고정한다.

    렌더는 스텁으로 갈음한다 (물리 클라이언트 없이 도는 것이 요점이다 — 헤드리스에서
    돌아야 하는 기능이라 테스트도 헤드리스여야 한다).
    """
    env = SimpleNamespace(pos=np.array([[1.0, 2.0, 3.0]]), quat=np.array([[0, 0, 0, 1.0]]),
                          GUI=False, CLIENT=-1)
    fpv = FPVCamera(env, fov_deg=90.0)
    monkeypatch.setattr(
        viz, "render_rgb",
        lambda e, v, pr, w, h, shadow=True: np.full((h, w, 3), 77, dtype=np.uint8),
    )
    rec = viz.FrameRecorder(env, tmp_path / "v", fpv, width=320, height=240,
                            every=3, cam={"distance": 5.0, "yaw": 0.0, "pitch": -30.0,
                                          "target": (0.0, 0.0, 1.0)})
    for _ in range(10):
        rec.capture(np.deg2rad(30.0))

    files = sorted((tmp_path / "v").glob("frame_*.png"))
    assert [f.name for f in files] == [f"frame_{i:05d}.png" for i in range(4)]

    from PIL import Image

    frame = np.asarray(Image.open(files[0]).convert("RGB"))
    assert frame.shape == (240, 320, 3)
    # 인셋 가로 = 320 × 0.30 = 96 (짝수로 내림), 세로는 4:3 유지 -> 72. 테두리(흰색)가
    # 있어야 인셋 경계가 보인다 — 두 화면의 하늘이 같은 색이라 없으면 구분이 안 된다.
    assert (frame == 255).any(), "인셋 테두리가 없다"

    info = rec.finish(mp4=False)
    assert info["frames"] == 4 and info["fps"] == 16.0  # 48Hz / every=3


def test_recorder_encodes_an_mp4_from_the_written_frames(tmp_path, monkeypatch):
    """`imageio-ffmpeg` 배선 확인 — 번들 바이너리가 실제로 불려 파일이 나오는지.

    프레임이 색만 바뀌는 4장이라 인코딩이 1초 안에 끝난다. 이 테스트가 잡는 것은 화질이
    아니라 **의존성과 경로**다 (번들 ffmpeg 가 없거나 `%05d` 패턴이 어긋나면 여기서 터진다).
    """
    pytest.importorskip("imageio_ffmpeg")
    env = SimpleNamespace(pos=np.array([[0.0, 0.0, 1.0]]), quat=np.array([[0, 0, 0, 1.0]]),
                          GUI=False, CLIENT=-1)
    shade = {"v": 0}

    def _stub(e, v, pr, w, h, shadow=True):
        shade["v"] += 40
        return np.full((h, w, 3), shade["v"] % 256, dtype=np.uint8)

    monkeypatch.setattr(viz, "render_rgb", _stub)
    rec = viz.FrameRecorder(env, tmp_path / "clip", FPVCamera(env), width=64, height=48,
                            layout="chase", cam={"distance": 5.0, "yaw": 0.0, "pitch": -30.0,
                                                 "target": (0.0, 0.0, 1.0)})
    for _ in range(4):
        rec.capture(np.deg2rad(30.0))
    info = rec.finish(mp4=True)
    assert "mp4_error" not in info, info.get("mp4_error")
    assert (tmp_path / "clip.mp4").stat().st_size > 0


def test_axes_are_drawn_into_the_frame_because_debug_lines_are_invisible_offline(monkeypatch):
    """녹화 축은 후처리 래스터라이즈여야 한다 — `addUserDebugLine` 은 오프라인 렌더에
    한 픽셀도 남기지 않는다 (실측 확인). 여기서는 그 후처리가 실제로 픽셀을 칠하는지 본다."""
    view = viz.orbit_view((0.0, 0.0, 1.0), 4.0, 0.0, -20.0)
    proj = p.computeProjectionMatrixFOV(60.0, 4 / 3, 0.1, 1000.0)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    # 속도를 축과 어긋나게 준다 — 동체 x 와 나란하면 노랑이 빨강을 덮어 두 색을 같이
    # 확인할 수 없다 (그 겹침 자체는 의도된 동작이다, `body_axis_segments` 주석).
    env = SimpleNamespace(pos=np.array([[0.0, 0.0, 1.0]]), quat=np.array([[0, 0, 0, 1.0]]),
                          vel=np.array([[2.0, -2.0, 0.5]]))
    segs, cols = viz.body_axis_segments(env, length=0.5, vel_seconds=0.2)
    assert len(segs) == 4  # x·y·z + 속도
    viz.draw_segments(frame, view, proj, segs, cols, width=3)
    painted = {tuple(c) for c in frame.reshape(-1, 3) if tuple(c) != (0, 0, 0)}
    # 축 색 규약이 `AttitudeAxes` 와 같아야 GUI 로 보던 것과 녹화본이 어긋나지 않는다.
    assert (255, 25, 25) in painted and (255, 229, 0) in painted


def test_draw_segments_clips_at_the_near_plane_instead_of_flipping_the_line(monkeypatch):
    """카메라 뒤 끝점은 `clip.w < 0` 이라 나눗셈에서 부호가 뒤집힌다 — 자르지 않으면
    선이 화면 반대편으로 튄다. 완전히 뒤에 있는 선분은 아예 안 그려져야 한다."""
    view = viz.orbit_view((0.0, 0.0, 0.0), 2.0, 0.0, 0.0)
    proj = p.computeProjectionMatrixFOV(60.0, 4 / 3, 0.1, 1000.0)
    # `orbit_view(yaw=0, pitch=0)` 는 y=-2 에서 +y 를 본다 (실측: (0,9,0) 의 w=+11) —
    # 따라서 눈보다 더 -y 쪽이 카메라 뒤다.
    behind = np.zeros((60, 80, 3), dtype=np.uint8)
    viz.draw_segments(behind, view, proj,
                      [((0.0, -5.0, 0.0), (0.0, -9.0, 0.0))], [(255, 0, 0)], width=3)
    assert behind.sum() == 0, "카메라 뒤 선분이 그려졌다"

    straddle = np.zeros((60, 80, 3), dtype=np.uint8)
    viz.draw_segments(straddle, view, proj,
                      [((0.0, -9.0, 0.0), (0.0, 1.0, 0.0))], [(255, 0, 0)], width=3)
    assert straddle.sum() > 0, "앞쪽 구간이 잘려 나갔다"


def test_axes_are_skipped_for_the_fpv_layout():
    """1인칭은 시점이 기체 자신이라 축이 화면 중앙 한 점에서 뻗어 시야만 가린다."""
    env = SimpleNamespace(pos=np.array([[0.0, 0.0, 1.0]]), quat=np.array([[0, 0, 0, 1.0]]),
                          GUI=False, CLIENT=-1)
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        assert viz.FrameRecorder(env, d, FPVCamera(env), layout="fpv", axes=True).axes is False
        assert viz.FrameRecorder(env, d, FPVCamera(env), layout="chase", axes=True).axes is True
