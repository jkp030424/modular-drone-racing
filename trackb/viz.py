"""GUI 카메라 유틸 — 육안 확인·발표 자료용. 학습 루프는 DIRECT 라 여기를 타지 않는다.

view_gate_track.py 와 replay_policy.py 가 공유한다. 스크립트끼리 임포트하면 sys.path 에
의존하게 되므로 패키지 안에 둔다.
"""

from __future__ import annotations

import math

import numpy as np
import pybullet as p

# PyBullet 기본 수직 시야각. resetDebugVisualizerCamera 에 fov 인자가 없어서 거리로 환산할 때 쓴다.
_FOV_DEG = 60.0


def hide_debug_panels(env, keep_rgb_preview: bool = False) -> None:
    """좌우 디버그 패널(RGB/depth/segmentation 미리보기 + 파라미터 GUI)을 끈다.

    끄는 이유는 두 가지다. 화면 폭을 되찾아 기체가 커 보이고, 매 프레임 돌던 보조 렌더가
    사라져 GUI 재생이 실제 속도에 가까워진다. 학습에는 영향이 없다 (DIRECT 모드).

    `keep_rgb_preview=True` 는 RGB 타일 **하나만** 남긴다 — `FPVCamera` 의 PiP 가 그
    타일을 쓰기 때문이다 (그 클래스 주석). depth·segmentation 은 그대로 끄므로 보조 렌더
    비용은 3분의 1 이다.
    """
    if not getattr(env, "GUI", False):
        return
    flags = [
        p.COV_ENABLE_GUI,  # 좌측 파라미터 패널
        p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
        p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW,
    ]
    for flag in flags:
        p.configureDebugVisualizer(flag, 0, physicsClientId=env.CLIENT)
    p.configureDebugVisualizer(
        p.COV_ENABLE_RGB_BUFFER_PREVIEW, 1 if keep_rgb_preview else 0, physicsClientId=env.CLIENT
    )


def set_camera(
    env,
    distance: float,
    yaw: float = -50.0,
    pitch: float = -35.0,
    target: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """카메라를 명시한 값으로 잡는다 (자동 프레이밍을 쓰지 않는 발표 영상용).

    **에피소드마다 다시 부르지 말 것.** `BaseAviary.reset()` 의 `p.resetSimulation()` 은
    디버그 라인은 지우지만 **카메라는 건드리지 않는다** (실측: reset 2초 뒤까지 거리·yaw·
    pitch·타깃이 그대로다). 그래서 매 리셋 뒤에 다시 거는 것은 복구가 아니라 덮어쓰기이고,
    사용자가 마우스로 잡아둔 시점을 스크립트가 도로 뺏는다.

    `p.getDebugVisualizerCamera` 의 반환값은 **한 프레임 늦는다** — 방금 건 값이 바로
    읽히지 않으므로, 이걸로 "리셋이 카메라를 지웠는지" 를 판정하면 틀린 결론이 나온다.
    """
    p.resetDebugVisualizerCamera(
        cameraDistance=distance,
        cameraYaw=yaw,
        cameraPitch=pitch,
        cameraTargetPosition=list(target),
        physicsClientId=env.CLIENT,
    )


def _track_corner_points(track) -> np.ndarray:
    """화면에 들어와야 하는 점들 — 게이트 **외곽 네 모서리** + 시작점.

    중심점에 반폭을 더하는 식(`frame_track`)은 축정렬 상자를 가정하므로, yaw 가 붙은
    게이트에서 실제 모서리와 다르다. 모서리를 직접 쓰면 트랙 회전과 무관하게 정확하다.
    """
    half = track.gate_outer / 2.0
    pts = [np.asarray(track.start_position, dtype=float)]
    for g in track.gates:
        rot, center = g.rotation(), np.asarray(g.position, dtype=float)
        for sy in (-half, half):
            for sz in (-half, half):
                pts.append(center + rot[:, 1] * sy + rot[:, 2] * sz)
    return np.array(pts)


def _viewport_aspect(env, default: float = 4.0 / 3.0) -> float:
    """실제 GUI 창의 가로/세로 비. 못 읽으면 PyBullet 기본 창(1024×768)으로 본다."""
    try:
        w, h = p.getDebugVisualizerCamera(physicsClientId=env.CLIENT)[:2]
        if w > 0 and h > 0:
            return float(w) / float(h)
    except Exception:  # DIRECT 모드 등
        pass
    return default


def _project_ndc(points: np.ndarray, target, distance, yaw, pitch, aspect) -> np.ndarray:
    """PyBullet 의 뷰·투영 행렬을 그대로 써서 [x, y, w] 를 낸다 (|x|,|y| ≤ 1 이면 화면 안).

    `w` 는 카메라 앞쪽 깊이다. **음수면 그 점은 카메라 뒤에 있고 x·y 의 부호가 뒤집힌다** —
    프레이밍을 수치로 맞출 때 이 값을 안 보면 뒤에 있는 점을 "화면 중앙" 으로 읽는다.
    """
    view = np.array(
        p.computeViewMatrixFromYawPitchRoll(list(target), distance, yaw, pitch, 0.0, 2)
    ).reshape(4, 4, order="F")
    proj = np.array(
        p.computeProjectionMatrixFOV(_FOV_DEG, aspect, 0.1, 1000.0)
    ).reshape(4, 4, order="F")
    homo = np.column_stack([points, np.ones(len(points))])
    clip = homo @ (proj @ view).T
    return np.column_stack([clip[:, :2] / clip[:, 3:4], clip[:, 3]])


def track_view_defaults(env, margin: float = 1.08, yaw: float = -50.0, pitch: float = -35.0) -> dict:
    """트랙 전체가 들어오는 카메라 값 한 벌 — `set_camera` 에 그대로 넘길 수 있다.

    `frame_track` 은 3D 대각을 시야각으로 나눈 **닫힌 식**이라 거리가 과하게 나온다
    (circle_lap 22.6m → 게이트가 몇 픽셀짜리 점). 원인은 대각이 화면에 그대로 투영되지
    않는다는 것이다 — 내려다보는 시점에서 지면 방향 길이는 눌려 보인다.

    그렇다고 sin|pitch| 로 눌린 길이를 쓰는 근사도 틀렸다. **원근** 때문에 카메라에 가까운
    쪽이 크게 잡히고, yaw 가 45°쯤이면 화면 가로를 먹는 것은 변 길이가 아니라 대각이다.
    실측으로 NDC 가 ±1.2 까지 삐져나갔다. 그래서 닫힌 식을 버리고 **PyBullet 의 뷰·투영
    행렬에 직접 넣어** 거리와 타깃을 수치로 맞춘다 — 트랙 모양·회전·창 비율과 무관하게
    맞고, 카메라 한 번 잡는 비용이라 속도는 문제가 되지 않는다.

    타깃도 같이 옮긴다. 바운딩박스 중심을 보면 원근 때문에 화면 중앙에 오지 않아, 위가
    남고 아래가 잘린다 (실측 y ∈ [−1.08, +0.49]).
    """
    track = env.TRACK
    points = _track_corner_points(track)
    aspect = _viewport_aspect(env)

    target = (points.min(axis=0) + points.max(axis=0)) / 2.0
    span = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    # 넉넉히 멀리서 시작해 **당긴다**. 가까이서 시작하면 트랙 일부가 카메라 뒤로 가고,
    # 그 점들의 NDC 부호가 뒤집혀 반복이 엉뚱한 곳으로 발산한다 (kidney·figure8 실측).
    distance = max(3.0 * span, 1.0)

    # 카메라의 화면 가로·세로 축(월드). 뷰 행렬 첫 두 행이 각각 right·up 이다.
    view = np.array(
        p.computeViewMatrixFromYawPitchRoll(list(target), distance, yaw, pitch, 0.0, 2)
    ).reshape(4, 4, order="F")
    right, up = view[0, :3], view[1, :3]

    tan_half = math.tan(math.radians(_FOV_DEG) / 2.0)
    for _ in range(200):
        ndc = _project_ndc(points, target, distance, yaw, pitch, aspect)
        if ndc[:, 2].min() <= 0.1:  # 카메라 뒤(또는 near 안쪽)로 들어간 점이 있다
            distance *= 2.0
            continue
        lo, hi = ndc[:, :2].min(axis=0), ndc[:, :2].max(axis=0)
        center, half = (lo + hi) / 2.0, (hi - lo) / 2.0
        scale = max(half[0], half[1]) * margin
        if abs(scale - 1.0) < 1e-4 and float(np.abs(center).max()) < 1e-4:
            break
        # NDC 중심 어긋남을 타깃 평면에서의 월드 길이로 환산해 그만큼 타깃을 민다.
        target = target + 0.5 * (
            right * (center[0] * distance * tan_half * aspect)
            + up * (center[1] * distance * tan_half)
        )
        # NDC 크기는 거리에 **거의** 반비례한다 — 트랙 깊이가 거리에 맞먹으면 원근 때문에
        # 그 근사가 깨지고, 한 번에 다 움직이면 왕복 진동에 빠진다 (figure8 실측: 47 → 7.4
        # → 13.1 → 7.2 … 2-주기). 그래서 한 스텝 변화폭을 묶고 여러 번 나눠 수렴시킨다.
        distance *= float(np.clip(scale, 0.8, 1.25))

    return {
        "distance": max(float(distance), 1.0),
        "yaw": yaw,
        "pitch": pitch,
        "target": tuple(float(v) for v in target),
    }


class Trail:
    """드론이 지나간 경로를 선으로 남긴다 (논문 Figure 처럼 궤적이 보이게).

    `addUserDebugLine` 을 쓴다. `draw_gate_path` 가 원기둥을 쓰는 것과 반대인데, 이유는
    개수다 — 궤적은 에피소드당 수백 점이라 그만큼의 강체를 만들면 GUI 가 느려지고
    (발표 영상은 실시간 재생이 필요하다) 물리 엔진에도 얹힌다. 디버그 라인은 GUI 창
    화면에는 그대로 나오므로 **화면 녹화** 용도에는 문제가 없다.
    (`getCameraImage` 캡처에는 안 잡힌다 — 스틸컷이 필요하면 `draw_gate_path` 쪽을 쓸 것.)

    리셋 때마다 `p.resetSimulation()` 이 라인을 지우므로(카메라와 달리 **이쪽은 실제로
    지워진다** — 리셋 뒤 새 라인 id 가 0 부터 다시 나온다) `clear()` 로 내부 상태도 같이
    비운다. 안 비우면 다음 에피소드 첫 선이 이전 에피소드 끝점에서 그어진다.
    """

    def __init__(
        self,
        env,
        color: tuple = (1.0, 0.25, 0.0),
        width: float = 2.5,
        min_dist: float = 0.02,
    ):
        self.env = env
        self.color = list(color)
        self.width = width
        # 너무 촘촘한 점은 선이 두꺼워 보이기만 하고 개수만 늘린다. 48Hz · 5m/s 면
        # 스텝당 0.10m 라 기본값 0.02m 는 사실상 전부 그리되 호버 구간만 뭉갠다.
        self.min_dist = min_dist
        self._prev: np.ndarray | None = None

    def clear(self) -> None:
        self._prev = None

    def add(self, pos) -> None:
        pos = np.asarray(pos, dtype=float)
        if self._prev is None:
            self._prev = pos.copy()
            return
        if float(np.linalg.norm(pos - self._prev)) < self.min_dist:
            return
        p.addUserDebugLine(
            self._prev.tolist(),
            pos.tolist(),
            lineColorRGB=self.color,
            lineWidth=self.width,
            lifeTime=0,  # 영구 — 에피소드가 끝날 때까지 남는다
            physicsClientId=self.env.CLIENT,
        )
        self._prev = pos.copy()


class AttitudeAxes:
    """드론 동체 좌표축(+ 속도 벡터)을 매 스텝 갱신하며 그린다 — 발표 영상용.

    **왜 필요한가.** Crazyflie 는 대각 0.09m 라 트랙 전체를 담는 시점에서 기체가 몇
    픽셀짜리 점이 되고, 자세는 아예 안 보인다. 축을 기체 크기로 그리면 같은 문제라
    길이를 **따로** 준다 (`length`, 기본 0.5m — 게이트 내경 1.5m 대비 1/3).

    **기수 축(빨강)과 속도 벡터(노랑) 사이 각이 곧 사이드슬립 β_body 다.** `p_slip` 이
    벌하는 것이 정확히 이 벌어짐이고(CLAUDE.md "8번째 항 p_slip"), 두 선을 같이 띄우면
    "게이트는 보는데 옆으로 난다" 가 화면에서 한눈에 보인다 — 4단계 2차 진단에서 표의
    β_body 86° 로만 읽던 것이다.

    엄밀히는 `p_slip` 의 β_body = `atan2(v_by, v_bx)` 로 **동체 xy 평면에 투영한** 각이고,
    화면의 두 선 사이 각은 3D 각이라 수직 성분이 클 때 더 크게 보인다. 눈으로 보는
    용도이므로 그대로 두되, 숫자가 필요하면 `info["pass_slip"]` 을 본다.

    **`replaceItemUniqueId` 로 같은 선을 덮어쓴다.** 매 스텝 새로 만들면 48Hz × 4선이라
    10초에 1,920개의 디버그 항목이 쌓여 GUI 가 실시간 재생 속도를 못 맞춘다. 덮어쓰면
    항목 수가 4개로 고정된다.

    **리셋 뒤에는 `clear()` 가 필요하다.** `BaseAviary.reset()` 의 `p.resetSimulation()`
    이 디버그 항목을 실제로 지우므로(`Trail` 주석과 같은 이유) 들고 있던 id 는 무효가
    된다. 무효 id 로 덮어쓰면 그 호출이 조용히 새 항목을 만들어 개수가 다시 늘어난다.
    """

    # 관례: x(전방)=빨강, y(좌)=초록, z(상)=파랑. 속도는 축과 구분되게 노랑.
    _AXIS_COLORS = ((1.0, 0.1, 0.1), (0.1, 0.9, 0.1), (0.2, 0.4, 1.0))
    _VEL_COLOR = (1.0, 0.9, 0.0)

    def __init__(
        self,
        env,
        length: float = 0.5,
        width: float = 3.0,
        show_velocity: bool = True,
        # 속도는 길이가 아니라 **시간**으로 환산한다 — 선 끝이 "이 속도로 0.2초 뒤 위치"라
        # 눈금 없이도 빠르기가 읽힌다. 4m/s 면 0.8m 로 축(0.5m)보다 길게 나온다.
        vel_seconds: float = 0.2,
    ):
        self.env = env
        self.length = length
        self.width = width
        self.show_velocity = show_velocity
        self.vel_seconds = vel_seconds
        self._ids: list[int] = []

    def clear(self) -> None:
        """리셋으로 디버그 항목이 지워진 뒤 호출한다 (id 를 버리고 다음 호출에서 새로 만든다)."""
        self._ids = []

    def _line(self, slot: int, start, end, color) -> None:
        kwargs = {}
        if slot < len(self._ids):
            kwargs["replaceItemUniqueId"] = self._ids[slot]
        uid = p.addUserDebugLine(
            list(start),
            list(end),
            lineColorRGB=list(color),
            lineWidth=self.width,
            lifeTime=0,
            physicsClientId=self.env.CLIENT,
            **kwargs,
        )
        if slot < len(self._ids):
            self._ids[slot] = uid
        else:
            self._ids.append(uid)

    def update(self) -> None:
        """현재 자세·속도로 선을 갱신한다. 매 스텝 호출."""
        if not getattr(self.env, "GUI", False):
            return
        pos = np.asarray(self.env.pos[0, :], dtype=float)
        # quat -> 3×3. 열이 각각 동체 x·y·z 축의 월드 표현이다 (`GateEnv` 가 쓰는 것과 동일).
        rot = np.array(p.getMatrixFromQuaternion(self.env.quat[0, :])).reshape(3, 3)
        for axis in range(3):
            self._line(axis, pos, pos + rot[:, axis] * self.length, self._AXIS_COLORS[axis])
        if self.show_velocity:
            # 정지 상태에서는 길이 0 인 선이 되어 화면에서 사라진다 — 그리기를 건너뛰면
            # 이전 프레임 선이 남으므로(덮어쓰기가 안 돌아서) 길이 0 으로라도 갱신한다.
            vel = np.asarray(self.env.vel[0, :], dtype=float)
            self._line(3, pos, pos + vel * self.vel_seconds, self._VEL_COLOR)


def optical_axis(rot_body_to_world: np.ndarray, uptilt: float) -> np.ndarray:
    """카메라 광축(월드) — 동체 x축을 업틸트만큼 **위로** 젖힌 방향.

    `GateEnv._camera_angle_to_gate` 가 `p_perc` 를 계산할 때 쓰는 식과 **글자 그대로 같아야
    한다.** 여기가 어긋나면 화면은 A 를 보는데 벌점은 B 로 매겨지고, "게이트가 시야에
    들어오는가" 를 눈으로 확인하는 목적 자체가 깨진다.

    부호 함정: 동체 +y 는 **좌**이므로 +y 축 둘레의 오른손 회전은 기수를 **내린다**.
    위로 젖히려면 −y 둘레라 `(cos θ, 0, +sin θ)` 다. 호버(R=I)에서는 업틸트 부호를
    뒤집어도 화면이 위아래로만 갈려서 틀린 줄 모르기 쉽다.
    """
    return rot_body_to_world @ np.array([math.cos(uptilt), 0.0, math.sin(uptilt)])


class FPVCamera:
    """기체에 붙은 1인칭 카메라 — step 3 에서 GateNet 입력이 될 화면을 미리 본다.

    **업틸트를 인자로 받는 이유.** 에피소드마다 20~50° 로 랜덤화되는 값이라(CLAUDE.md
    "관측") 상수로 박으면 화면과 학습 조건이 어긋난다. 호출부가 **관측 21번째 차원의 값을
    그대로** 넘기므로, 정책이 들은 각도와 화면에 그려지는 각도가 정의상 같다 —
    `env._camera_uptilt` 를 직접 읽는 것보다 이쪽이 인코딩이 바뀌어도 안 깨진다.

    **FOV 는 수평각으로 받는다.** PyBullet 의 `computeProjectionMatrixFOV` 는 **수직**
    시야각을 받지만(실측: `P[1][1] = 1/tan(fov/2)`), 카메라 규격은 수평·대각으로 적히고
    "옆으로 꺾인 게이트가 화면에 들어오는가" 를 정하는 것도 수평이다. 그래서 수평으로
    받아 내부에서 환산한다: 4:3 에서 **수평 90° = 수직 73.7°**.
    실기체 FPV 카메라(예: Caddx 계열)는 대각 150° 급이라 수평으로는 110~120° 쯤 되는데,
    기본값을 90° 로 두는 이유는 (a) 광각일수록 게이트가 작게 찍혀 GateNet 입력으로는
    불리하고, (b) 왜곡 보정 후 실제로 쓰는 화각이 그보다 좁기 때문이다. **실기체 렌즈가
    확정되면 이 기본값을 실측으로 교체한다** (CLAUDE.md "미확정 사항" 의 카메라 항목).

    **표시 방식 — GUI 안에서 PiP 는 불가능하다 (실측으로 폐기).**
    `getCameraImage` 는 픽셀 배열만 돌려주고, PyBullet 에는 그 배열을 GUI 창 위에 겹쳐
    그리는 API 가 없다. 한때 `COV_ENABLE_RGB_BUFFER_PREVIEW` 타일에 뜰 것으로 보고
    PiP 라고 불렀으나 **화면에 나타나지 않는다** (macOS 실사용 확인). 렌더 자체는 정상이다 —
    GUI/하드웨어 렌더가 고유색 1353 을 내므로(TinyRenderer 는 90) 픽셀은 진짜 GPU 출력이고,
    문제는 **표시 경로**뿐이다. 그래서 1인칭을 화면에 겹쳐 보려면 아래 둘 중 하나다:

    - 전체 화면(`fullscreen=True`): 메인 GUI 카메라를 기체 눈 위치로 옮긴다. 렌더를 새로
      돌리지 않아 **공짜**지만, `resetDebugVisualizerCamera` 에는 FOV 인자가 없어
      **수직 60° 고정**이다 (`_FOV_DEG`). `--fpv-fov` 가 무시되는 것이 버그가 아니라
      PyBullet 의 제약이다. 실시간으로 봐야 할 때는 이쪽.
    - **오프라인 녹화(`FrameRecorder`)**: 3인칭과 1인칭을 각각 렌더해 **우리가 직접 합성**
      한다. PyBullet 이 못 겹쳐 주는 것을 numpy 로 겹치는 것이라 진짜 PiP 가 나오고, GUI 가
      아예 필요 없어 헤드리스·원격에서도 돈다. 발표 영상은 이쪽이 정답이다.

    **GUI 렌더 속도는 신뢰할 수 없다.** 같은 호출이 창이 앞에 있을 때와 뒤에 있을 때
    10배 갈린다 (아래 표의 17.83 ms/스텝 vs 직접 측정 196.82 ms/호출). macOS 가 비활성
    창의 렌더 루프를 조이기 때문으로 보이며, `getCameraImage` 가 그 루프와 동기화된다.
    **녹화가 목적이면 GUI 를 쓰지 말 것** — DIRECT/TinyRenderer 는 640×480 에서 53 ms 로
    일정하다.

    **`every` 로 프레임을 건너뛴다.** 건너뛰어도 타일에는 마지막 이미지가 그대로 남으므로
    화면이 깜빡이지 않고 갱신만 느려진다. 기본값 2 는 **실측**이다 (M1 · circle · GUI,
    `logs/fpv_bench.txt`. 실시간 기준선은 정책 48Hz = 20.83 ms/스텝):

    | 설정 | ms/스텝 | 실시간 배속 |
    |---|---|---|
    | 1인칭 없음 | 1.73 | 12.06× |
    | PiP 256×192 `every=1` | 17.83 | **1.17×** |
    | PiP 256×192 `every=2` | 9.07 | 2.30× |
    | PiP 256×192 `every=4` | 5.83 | 3.57× |
    | PiP 128×96 `every=1` | 12.49 | 1.67× |
    | 전체 화면 | 1.89 | 11.02× |

    `every=1` 은 여유가 17% 뿐이라 `--trail` 로 선이 쌓이거나 게이트가 많은 트랙이면
    그대로 밀린다. 그래서 기본을 2(=24Hz 갱신, 영상용으로 충분)로 둔다.
    **해상도를 줄여서 고치려 하지 말 것** — 128×96 으로 4분의 1을 줄여도 12.49ms 라,
    비용은 픽셀 수가 아니라 **호출당 GPU 왕복**이 지배한다. 줄일 것은 호출 수다.

    **카메라는 무게중심이 아니라 기수 앞에 둔다** (`nose_offset`). CoM 에 두면 near 평면
    안쪽에 자기 프레임·프로펠러가 들어와 화면 가장자리를 먹는다. 실기체도 카메라는 기수에
    달리므로 이쪽이 오히려 실제와 가깝다. 젖히는 것은 광축뿐이고 **장착 위치 오프셋은
    동체 +x(기수) 방향**이다 — 실물 마운트와 같다.
    """

    def __init__(
        self,
        env,
        fov_deg: float = 90.0,  # **수평** 시야각
        width: int = 256,
        height: int = 192,  # 4:3 — GUI 기본 창과 같은 비율
        every: int = 2,  # 실측 기반 (위 표) — 1 은 실시간 여유가 17% 뿐이다

        fullscreen: bool = False,
        nose_offset: float = 0.06,  # Crazyflie 반경 0.045m 바로 바깥
        near: float = 0.05,
        far: float = 120.0,
    ):
        self.env = env
        self.fov_deg = fov_deg
        self.width = width
        self.height = height
        self.every = max(1, int(every))
        self.fullscreen = fullscreen
        self.nose_offset = nose_offset
        self.near = near
        self.far = far
        self._calls = 0

    def vertical_fov(self) -> float:
        """수평 FOV -> PyBullet 이 받는 수직 FOV [deg]."""
        aspect = self.width / self.height
        return 2.0 * math.degrees(math.atan(math.tan(math.radians(self.fov_deg) / 2.0) / aspect))

    def eye_and_axes(self, uptilt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(눈 위치, 광축, 상방) — 전부 월드 좌표."""
        pos = np.asarray(self.env.pos[0, :], dtype=float)
        rot = np.array(p.getMatrixFromQuaternion(self.env.quat[0, :])).reshape(3, 3)
        forward = optical_axis(rot, uptilt)
        # 광축에 수직인 상방. 동체 z 를 같은 각만큼 젖힌 것이라 롤이 화면에 그대로 반영된다.
        up = rot @ np.array([-math.sin(uptilt), 0.0, math.cos(uptilt)])
        eye = pos + rot[:, 0] * self.nose_offset  # 장착 위치는 기수(동체 +x)
        return eye, forward, up

    def view_proj(self, uptilt: float, width: int | None = None, height: int | None = None):
        """(뷰 행렬, 투영 행렬) — 오프라인 렌더(`FrameRecorder`)가 쓴다.

        해상도를 인자로 받는 이유는 **종횡비가 투영에 들어가기 때문**이다. 녹화 인셋은
        `self.width/height` 보다 크게 뽑는 일이 많은데, 비를 유지하지 않으면 수평 FOV 가
        조용히 달라져 "화면에 들어오는가" 의 기준이 바뀐다.
        """
        w = self.width if width is None else width
        h = self.height if height is None else height
        eye, forward, up = self.eye_and_axes(uptilt)
        view = p.computeViewMatrix(
            cameraEyePosition=eye.tolist(),
            cameraTargetPosition=(eye + forward).tolist(),
            cameraUpVector=up.tolist(),
        )
        # 수직 FOV 는 **가로:세로 비가 같을 때만** 그대로 쓸 수 있다. 비가 달라지면
        # 수평각을 보존하도록 다시 환산한다 (수평이 우리가 고정하려는 규격이다).
        aspect = w / h
        vfov = 2.0 * math.degrees(
            math.atan(math.tan(math.radians(self.fov_deg) / 2.0) / aspect)
        )
        proj = p.computeProjectionMatrixFOV(vfov, aspect, self.near, self.far)
        return view, proj

    def render(
        self, uptilt: float, width: int | None = None, height: int | None = None, shadow: bool = True
    ) -> np.ndarray:
        """1인칭 RGB 배열 (h, w, 3) uint8. **GUI 여부와 무관하게 돈다.**

        렌더러는 연결 모드가 정한다 — DIRECT 에는 GL 컨텍스트가 없어
        `ER_BULLET_HARDWARE_OPENGL` 을 줘도 TinyRenderer 로 조용히 떨어진다(실측: 두
        렌더러의 출력·시간이 완전히 같다). 그러니 DIRECT 에서는 처음부터 TinyRenderer 를
        명시해 "하드웨어로 도는 줄 알았다" 는 오해를 없앤다.
        """
        w = self.width if width is None else width
        h = self.height if height is None else height
        view, proj = self.view_proj(uptilt, w, h)
        return render_rgb(self.env, view, proj, w, h, shadow=shadow)

    def update(self, uptilt: float):
        """전체 화면 모드에서 메인 GUI 카메라를 기체에 붙인다. 매 정책 스텝 호출.

        `fullscreen=False` 면 **아무것도 하지 않는다** — GUI 위에 1인칭을 겹치는 경로가
        PyBullet 에 없기 때문이다(클래스 주석). 그 경우 1인칭은 `FrameRecorder` 로 녹화해서
        본다. 여기서 조용히 `getCameraImage` 를 돌리면 화면에는 아무 변화 없이 스텝당
        수백 ms 만 태운다 — 그게 이전 구현이었다.
        """
        if not getattr(self.env, "GUI", False) or not self.fullscreen:
            return None
        skip = self._calls % self.every
        self._calls += 1
        if skip:
            return None

        eye, forward, _ = self.eye_and_axes(uptilt)
        # 디버그 카메라는 (타깃, 거리, yaw, pitch) 로만 잡히므로 시선에서 역산한다.
        # 규약은 실측으로 고정: fwd = (−sin yaw·cos pitch, cos yaw·cos pitch, sin pitch).
        pitch = math.degrees(math.asin(float(np.clip(forward[2], -1.0, 1.0))))
        yaw = math.degrees(math.atan2(-forward[0], forward[1]))
        d = 1e-3  # 0 을 주면 시점이 정의되지 않는다. 눈 위치를 사실상 기체에 붙인다.
        p.resetDebugVisualizerCamera(
            cameraDistance=d,
            cameraYaw=yaw,
            cameraPitch=pitch,
            cameraTargetPosition=(eye + forward * d).tolist(),
            physicsClientId=self.env.CLIENT,
        )
        return None


def render_rgb(env, view, proj, width: int, height: int, shadow: bool = True) -> np.ndarray:
    """`getCameraImage` 한 장 -> (h, w, 3) uint8.

    **렌더러를 연결 모드로 고른다.** DIRECT 에는 GL 컨텍스트가 없어 하드웨어 렌더를 줘도
    TinyRenderer 로 떨어진다 (실측: DIRECT 에서 두 렌더러가 5.67 / 5.76 ms 에 픽셀까지
    동일). GUI 에서는 하드웨어가 실제로 돌지만 **창이 앞에 있는지에 따라 10배 느려지므로**
    녹화에는 DIRECT 를 쓴다.

    세그멘테이션 마스크는 끈다 — 안 쓰는데 한 장 더 렌더하는 비용이다. (step 3 에서
    GateNet 학습용 마스크가 필요해지면 그때 켠다. 그건 이 함수가 아니라 별도 경로다.)
    """
    renderer = p.ER_BULLET_HARDWARE_OPENGL if getattr(env, "GUI", False) else p.ER_TINY_RENDERER
    img = p.getCameraImage(
        width,
        height,
        viewMatrix=view,
        projectionMatrix=proj,
        renderer=renderer,
        shadow=1 if shadow else 0,
        flags=p.ER_NO_SEGMENTATION_MASK,
        physicsClientId=env.CLIENT,
    )
    # img[2] 는 빌드에 따라 평평한 리스트이거나 (h, w, 4) 배열이다. reshape 로 통일한다.
    return np.reshape(np.asarray(img[2], dtype=np.uint8), (height, width, 4))[:, :, :3]


def orbit_view(target, distance: float, yaw: float, pitch: float):
    """`set_camera` 와 **같은 규약**의 3인칭 뷰 행렬 (오프라인 렌더용).

    GUI 디버그 카메라와 같은 `computeViewMatrixFromYawPitchRoll(upAxisIndex=2)` 를 쓰므로,
    `track_view_defaults` 가 낸 값을 그대로 넣으면 GUI 에서 보던 구도가 그대로 나온다 —
    녹화본과 화면이 어긋나지 않는 것이 요점이다.
    """
    return p.computeViewMatrixFromYawPitchRoll(list(target), distance, yaw, pitch, 0.0, 2)


def overlay_inset(
    main: np.ndarray,
    inset: np.ndarray,
    margin: int = 16,
    border: int = 2,
    corner: str = "br",
    border_color: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """PiP 합성 — `main` 위에 `inset` 을 모서리에 얹는다. PyBullet 이 못 하는 그 일이다.

    테두리를 두르는 이유는 1인칭 화면의 하늘(흰색)과 3인칭 화면의 하늘이 같은 색이라,
    경계가 없으면 **인셋이 어디까지인지 안 보이기** 때문이다. 발표 영상에서 특히 그렇다.
    """
    out = main.copy()
    h, w = inset.shape[:2]
    H, W = out.shape[:2]
    if h + 2 * (margin + border) > H or w + 2 * (margin + border) > W:
        raise ValueError(f"인셋 {w}×{h} 이 본 화면 {W}×{H} 에 안 들어간다 — 비율을 줄여라")
    top = margin + border if corner[0] == "t" else H - margin - border - h
    left = margin + border if corner[1] == "l" else W - margin - border - w
    out[top - border : top + h + border, left - border : left + w + border] = border_color
    out[top : top + h, left : left + w] = inset
    return out


def draw_segments(frame, view, proj, segments, colors, width: int = 3) -> np.ndarray:
    """3D 선분을 이미지에 **직접 래스터라이즈**한다. `frame` 을 제자리에서 고친다.

    **왜 `AttitudeAxes`(디버그 선)를 못 쓰는가.** `addUserDebugLine` 은 GUI 창에만 그려지고
    `getCameraImage` 출력에는 **한 픽셀도 들어오지 않는다** (실측: 선을 두 개 추가해도
    달라진 픽셀 0). 녹화는 오프라인 렌더라 디버그 항목이 원천적으로 안 보인다.

    대안이 둘 있었는데 이쪽을 골랐다. 다른 하나는 얇은 상자를 **실제 바디로** 띄우는 것인데,
    시뮬레이션에 바디를 추가하게 되고(충돌 없음이라도 리셋마다 재생성이 필요하다) 녹화가
    물리에 손대지 않는다는 성질이 깨진다. 투영은 순수 후처리라 그 위험이 없다 —
    `capture` 가 물리 상태를 **읽기만** 한다는 불변식이 유지된다.

    near 평면 클리핑을 한다. 한 끝이 카메라 뒤로 가면 `clip.w < 0` 이라 나눗셈에서 부호가
    뒤집혀 **선이 화면 반대편으로 튄다** — 추적 카메라에서 기체가 카메라를 스칠 때 실제로
    일어난다. 두 끝이 다 뒤면 버리고, 하나만 뒤면 앞쪽 구간으로 잘라 그린다.
    """
    h, w = frame.shape[:2]
    mat = np.array(proj).reshape(4, 4, order="F") @ np.array(view).reshape(4, 4, order="F")
    near = 1e-3

    def to_clip(pt):
        return mat @ np.array([pt[0], pt[1], pt[2], 1.0])

    for (a, b), color in zip(segments, colors):
        ca, cb = to_clip(a), to_clip(b)
        if ca[3] <= near and cb[3] <= near:
            continue
        if ca[3] <= near or cb[3] <= near:
            # w 는 t 에 대해 선형이라 near 를 지나는 지점을 닫힌 식으로 구할 수 있다.
            t = (near - ca[3]) / (cb[3] - ca[3])
            if ca[3] <= near:
                ca = ca + t * (cb - ca)
            else:
                cb = ca + t * (cb - ca)
        pts = []
        for c in (ca, cb):
            ndc = c[:2] / c[3]
            pts.append((( ndc[0] + 1.0) * 0.5 * w, (1.0 - ndc[1]) * 0.5 * h))
        (x0, y0), (x1, y1) = pts
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        n = min(n, 4 * max(w, h))  # 화면 밖으로 길게 뻗은 선에서 표본 수가 폭주하지 않게
        xs = np.round(np.linspace(x0, x1, n)).astype(int)
        ys = np.round(np.linspace(y0, y1, n)).astype(int)
        r = max(1, width) // 2
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                px, py = xs + dx, ys + dy
                ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
                frame[py[ok], px[ok]] = color
    return frame


def body_axis_segments(env, length: float = 0.5, vel_seconds: float = 0.2, velocity: bool = True):
    """`AttitudeAxes` 와 **같은 기하**의 선분 목록 — 녹화용. (segments, colors) 를 돌려준다.

    색 규약도 같다 (x 빨강 · y 초록 · z 파랑 · 속도 노랑). GUI 로 보던 것과 녹화본이
    달라 보이면 안 되므로 상수를 `AttitudeAxes` 에서 그대로 가져온다.

    **속도를 마지막에 둔다 — 겹칠 때 노랑이 위로 오게.** 사이드슬립이 0 이면 속도 벡터가
    동체 x 축과 같은 방향이라 두 선이 포개진다. 그때 노랑이 빨강을 덮는 것이 읽기 좋다
    ("축과 속도가 하나로 보이면 정렬") — 반대로 그리면 빨강 0.5m 가 노랑을 가려서
    정렬됐는지 속도가 0 인지 구분이 안 된다.
    """
    pos = np.asarray(env.pos[0, :], dtype=float)
    rot = np.array(p.getMatrixFromQuaternion(env.quat[0, :])).reshape(3, 3)
    segments = [(pos, pos + rot[:, i] * length) for i in range(3)]
    colors = [tuple(int(255 * c) for c in col) for col in AttitudeAxes._AXIS_COLORS]
    if velocity:
        vel = np.asarray(env.vel[0, :], dtype=float)
        segments.append((pos, pos + vel * vel_seconds))
        colors.append(tuple(int(255 * c) for c in AttitudeAxes._VEL_COLOR))
    return segments, colors


class FrameRecorder:
    """에피소드를 PNG 연속 프레임으로 녹화한다 — **GUI 없이** 돈다.

    **왜 GUI 가 아니라 이쪽인가.** 목적이 "게이트가 시야에 얼마나 들어오는지 눈으로 확인"
    과 발표 영상이라 실시간일 필요가 없다. 그리고 GUI 경로에는 두 가지 결함이 있다:
    (a) PyBullet 에 픽셀 배열을 창 위에 겹치는 API 가 없어 PiP 가 원천적으로 불가능하고,
    (b) GUI 렌더 시간이 창의 포커스 상태에 따라 10배 흔들린다 (`FPVCamera` 주석).
    DIRECT 로 내려오면 둘 다 사라진다 — 합성은 우리가 numpy 로 하고, 640×480 렌더가
    53 ms 로 일정하다. 헤드리스 서버에서도 그대로 돈다는 것은 덤이다
    (CLAUDE.md "렌더링" 의 OpenGL 블로커가 Track B 에 없는 이유와 같은 성질).

    **레이아웃 3종.** `pip` 는 3인칭 본화면 + 1인칭 인셋(기본), `fpv` 는 1인칭 전체,
    `chase` 는 3인칭만이다. GateNet 입력을 볼 때는 `fpv`, 발표에는 `pip` 가 낫다.

    **비용 (실측, M1 · circle · DIRECT/TinyRenderer, 그림자 켬):**

    | 해상도 | ms/프레임 |
    |---|---|
    | 256×192 | 8.9 |
    | 640×480 | 53.4 (그림자 끄면 50.9) |
    | 960×720 | 124.4 |

    기본 640×480 · 1441 스텝(5b 한 랩 세트)이면 3인칭+인셋 합쳐 **1분 30초쯤** 걸린다.
    960×720 은 2.4배다. `every` 로 솎으면 그만큼 줄지만 **영상이 끊겨 보이므로**
    (48Hz 정책에서 every=2 면 24fps) 화질보다 프레임률을 먼저 지키는 쪽을 권한다.

    **PNG 를 먼저 쓰고 나중에 합친다 — 스트리밍 인코딩이 아니다.** `imageio-ffmpeg` 로
    mp4 를 바로 쓸 수도 있지만 그러면 (a) 인코더가 죽으면 그때까지의 녹화가 통째로 날아가고
    (수 분짜리 롤아웃이다), (b) 코덱·프레임률을 바꾸려면 시뮬을 다시 돌려야 한다.
    PNG 는 무손실이라 같은 프레임으로 몇 번이고 다시 합칠 수 있다.
    `finish(mp4=True)` 가 `imageio-ffmpeg` 번들 바이너리로 합치고, 확인용 GIF 는 PIL 로
    굽는다 (`gif=True`). 발표에는 mp4, 채팅에 붙여 볼 때만 GIF 다.
    """

    def __init__(
        self,
        env,
        out_dir,
        fpv: "FPVCamera",
        width: int = 640,
        height: int = 480,
        layout: str = "pip",
        inset_frac: float = 0.30,
        every: int = 1,
        shadow: bool = True,
        follow: float | None = None,
        cam: dict | None = None,
        fps: int = 48,
        axes: bool = False,
        axes_length: float = 0.5,
        axes_width: int = 3,
        vel_seconds: float = 0.2,
    ):
        from pathlib import Path

        if layout not in ("pip", "fpv", "chase"):
            raise ValueError(f"layout 은 pip|fpv|chase — 받은 값 {layout!r}")
        self.env = env
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fpv = fpv
        self.width, self.height = width, height
        self.layout = layout
        self.every = max(1, int(every))
        self.shadow = shadow
        self.follow = follow
        self.cam = cam
        self.fps = fps
        # 축은 3인칭 화면에만 그린다. 1인칭은 시점이 기체 자신이라 축 세 개가 화면 중앙
        # 한 점에서 뻗어 나와 시야만 가린다 (속도 벡터도 거의 정면 한 점이다).
        self.axes = axes and layout in ("pip", "chase")
        self.axes_length = axes_length
        self.axes_width = axes_width
        self.vel_seconds = vel_seconds
        # 인셋도 4:3 을 지킨다 — 비가 바뀌면 수평 FOV 가 조용히 달라진다(`view_proj`).
        self.inset_w = int(width * inset_frac) // 2 * 2
        self.inset_h = self.inset_w * 3 // 4
        self._calls = 0
        self._written = 0
        self._paths: list = []
        self._frozen_view = None

    def _chase_view(self):
        """3인칭 뷰 — 추적이면 기체를 따라가고, 아니면 트랙 전체 고정 구도."""
        # 에필로그는 시점을 종료 순간에 못 박는다 (아래 `epilogue` 주석).
        if self._frozen_view is not None:
            return self._frozen_view
        cam = self.cam if self.cam is not None else track_view_defaults(self.env)
        if self.follow is not None:
            target = np.asarray(self.env.pos[0, :], dtype=float)
            return orbit_view(target, self.follow, cam["yaw"], cam["pitch"])
        return orbit_view(cam["target"], cam["distance"], cam["yaw"], cam["pitch"])

    def capture(self, uptilt: float, force: bool = False) -> None:
        """현재 상태를 한 프레임 저장한다. 매 정책 스텝 호출 (내부에서 `every` 로 솎는다).

        `force` 는 솎기를 건너뛴다 (에필로그는 호출 쪽에서 이미 간격을 맞춰 부른다).
        """
        skip = self._calls % self.every
        self._calls += 1
        if skip and not force:
            return

        if self.layout == "fpv":
            frame = self.fpv.render(uptilt, self.width, self.height, shadow=self.shadow)
        else:
            proj = p.computeProjectionMatrixFOV(
                _FOV_DEG, self.width / self.height, 0.1, 1000.0
            )
            view = self._chase_view()
            frame = render_rgb(
                self.env, view, proj, self.width, self.height, shadow=self.shadow
            )
            if self.axes:
                segs, cols = body_axis_segments(
                    self.env, self.axes_length, self.vel_seconds
                )
                draw_segments(frame, view, proj, segs, cols, self.axes_width)
            if self.layout == "pip":
                inset = self.fpv.render(
                    uptilt, self.inset_w, self.inset_h, shadow=self.shadow
                )
                frame = overlay_inset(frame, inset)

        from PIL import Image

        path = self.dir / f"frame_{self._written:05d}.png"
        Image.fromarray(frame).save(path)
        self._paths.append(path)
        self._written += 1

    def epilogue(
        self,
        uptilt: float,
        seconds: float = 2.5,
        freeze_seconds: float = 0.8,
        ease_seconds: float = 0.6,
        zoom: float = 1.8,
        ground_pitch: float = -24.0,
    ) -> int:
        """에피소드 종료 **이후** 물리만 계속 돌리며 더 녹화한다. 저장한 프레임 수를 돌려준다.

        **왜 `env.step()` 이 아닌가.** `step` 은 관측·보상·종료 판정을 다시 돌린다 —
        이미 끝난 에피소드에 대해 그걸 돌리면 게이트 인덱스가 움직이거나 종료가 다시
        발동할 수 있고, 무엇보다 정책 액션이 필요하다. 여기서 보고 싶은 것은
        **추력이 끊긴 기체가 지면에 닿는 장면**이므로 `p.stepSimulation` 만 돌린다.
        모터 힘을 안 걸므로 자유낙하 → 지면 충돌 → 안정 순서로 간다.

        **프레임당 물리 스텝 수는 정책 스텝과 같게 맞춘다** (`PYB_STEPS_PER_CTRL ×
        policy_step_substeps`). 안 맞추면 본편과 에필로그의 재생 속도가 달라져서,
        느려지거나 빨라지는 것이 "충돌 연출" 처럼 보인다.

        마지막에 `freeze_seconds` 만큼 끝 프레임을 복제한다 (정지 화면 — 발표에서
        화면을 멈추고 설명할 시간을 준다).

        **종료 표시(테두리 플래시·라벨)는 일부러 넣지 않는다.** 물리를 계속 돌려서
        기체가 지면에 부딪히고 미끄러지는 것까지 보여주면 충돌은 그 자체로 읽힌다.
        화면에 덧그린 표시는 영상을 설명하는 게 아니라 **가린다**.

        **`ground_pitch` 로 시점을 수평 가까이 내리는 것이 이 함수에서 가장 중요한 한 줄이다.**
        기본 3인칭은 위에서 −35° 로 내려다보는데, 그 각도에서는 **고도를 읽을 수 없다** —
        지면에 누운 기체와 낮게 나는 기체가 똑같아 보인다. Crazyflie 는 팔 길이 4cm 라
        몇 픽셀짜리 점이고 그림자도 체커 바닥에 묻혀서 접지 판단에 쓸 수 없다.
        수평 쪽으로(−24°) 내려가면 지평선이 화면에 들어와 "바닥에 붙어 있다" 가 한눈에 읽힌다.

        **더 내리면 안 된다 — 게이트가 시야를 막는다.** 게이트는 높이 2.1m 로 바닥에
        서 있어서, 시점을 −9° 까지 내리면 카메라 눈높이가 게이트 중심(1.05m)과 같아져
        프레임이 화면을 가로막는다 (kidney 103 실측: 주황 기둥이 화면 절반). −18° 도
        게이트 윗변이 기체와 겹친다. −24° 가 지평선을 보여주면서 게이트를 화면 아래
        가장자리로 밀어내는 값이다.
        """
        env = self.env
        sub = int(getattr(env, "PYB_STEPS_PER_CTRL", 1)) * int(
            getattr(env, "policy_step_substeps", 1)
        )
        out_fps = self.fps / self.every

        # **시점을 종료 순간에 못 박는다 — 이게 없으면 에필로그가 헛수고다.**
        # 추적 카메라(`--follow`)는 기체를 화면 중앙에 붙잡아 두므로, 충돌 후 기체가
        # 튕기고 미끄러져도 화면에서는 제자리에 있는 것처럼 보인다 (움직이는 건 배경뿐).
        # 실측: kidney 103 은 접지 후 2.5초 동안 **3.6m 를 미끄러진다** — 고정 시점에서만
        # 그게 읽힌다. 거리를 `zoom` 배 물리는 이유도 그 3.6m 를 화면 안에 담기 위해서다.
        cam = self.cam if self.cam is not None else track_view_defaults(env)
        impact = np.asarray(env.pos[0, :], dtype=float)
        d0 = self.follow if self.follow is not None else cam["distance"]
        d1 = d0 * zoom

        # **겨냥은 충돌 지점이 아니라 미끄러질 구간의 중간이다.** 충돌 지점에 맞추면
        # 기체가 화면 중앙에서 출발해 한쪽 끝으로 빠져나가므로, 같은 화각으로 담으려면
        # 카메라를 훨씬 더 빼야 하고 그러면 기체가 점만 해진다. 수평 속도 방향으로
        # 미리 겨냥해 두면 기체가 화면을 가로질러 중앙 부근에서 멈춘다.
        # 계수 0.2 는 실측에서 나온 값이다 — kidney 103 은 |v_xy|=3.25 로 접지해
        # 2.5초에 3.6m 를 미끄러지는데, 0.2·2.5·3.25 = 1.63m 가 그 중점(1.8m)과 맞는다.
        target = impact.copy()
        target[:2] += np.asarray(env.vel[0, :2], dtype=float) * 0.2 * seconds
        self._frozen_view = orbit_view(impact, d0, cam["yaw"], cam["pitch"])

        n_frames = int(round(seconds * out_fps))
        # 거리는 한 프레임에 갈아타지 않고 `ease_seconds` 동안 서서히 뺀다. 즉시 바꾸면
        # 종료 프레임에서 화면이 툭 튀어 **컷 편집 실수처럼** 보인다 (시점을 못 박는 것
        # 자체는 위 이유로 필요하므로, 튀는 것만 없앤다).
        ramp = max(1, int(round(ease_seconds * out_fps)))
        written0 = self._written

        for k in range(n_frames):
            for _ in range(sub * self.every):
                p.stepSimulation(physicsClientId=env.CLIENT)
            # `pos`/`quat`/`vel` 은 캐시라 물리만 돌리면 갱신되지 않는다. 안 부르면
            # 축이 종료 시점에 얼어붙은 채로 남는다 (배경만 움직인다).
            env._updateAndStoreKinematicInformation()
            t = min(1.0, (k + 1) / ramp)
            ease = t * t * (3.0 - 2.0 * t)  # smoothstep — 시작·끝 속도가 0이라 부드럽다
            self._frozen_view = orbit_view(
                impact + (target - impact) * ease,
                d0 + (d1 - d0) * ease,
                cam["yaw"],
                cam["pitch"] + (ground_pitch - cam["pitch"]) * ease,
            )
            self.capture(uptilt, force=True)

        # 정지 화면은 물리를 안 돌리고 **마지막 PNG 를 복사**한다. 다시 렌더하면
        # 같은 장면을 수십 번 그리느라 960×720 에서 프레임당 124ms 를 버린다.
        if freeze_seconds > 0 and self._paths:
            import shutil

            last = self._paths[-1]
            for _ in range(int(round(freeze_seconds * out_fps))):
                path = self.dir / f"frame_{self._written:05d}.png"
                shutil.copyfile(last, path)
                self._paths.append(path)
                self._written += 1

        return self._written - written0

    def finish(
        self,
        mp4: bool = True,
        gif: bool = False,
        gif_width: int = 480,
        gif_max_frames: int = 600,
        crf: int = 18,
    ) -> dict:
        """녹화를 마무리하고 요약을 돌려준다. mp4 로 합치고, `gif=True` 면 확인용 GIF 도 굽는다.

        GIF 는 **확인용이지 발표용이 아니다** — 256색 팔레트라 체커 바닥에 밴딩이 생기고,
        프레임이 많으면 수십 MB 가 된다. 그래서 가로를 줄이고 프레임 수에 상한을 둔다.

        `-pix_fmt yuv420p` 는 취향이 아니라 **호환성**이다. libx264 기본값(yuv444p)은
        QuickTime·PowerPoint·슬라이드 임베드에서 재생되지 않는다. 발표에 쓸 파일이라
        이쪽이 기본값이어야 한다.
        """
        out_fps = self.fps / self.every
        info = {
            "frames": self._written,
            "dir": str(self.dir),
            "fps": out_fps,
        }
        if mp4 and self._written:
            import subprocess

            from imageio_ffmpeg import get_ffmpeg_exe

            mp4_path = self.dir.with_suffix(".mp4")
            cmd = [
                get_ffmpeg_exe(), "-y",
                "-framerate", f"{out_fps:g}",
                "-i", str(self.dir / "frame_%05d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
                str(mp4_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                # 죽이지 않는다 — PNG 는 이미 다 있으니 명령줄만 주면 사람이 다시 합칠 수 있다.
                info["mp4_error"] = proc.stderr.strip().splitlines()[-1:] or ["(stderr 비어 있음)"]
                info["ffmpeg"] = " ".join(cmd)
            else:
                info["mp4"] = str(mp4_path)
                info["mp4_mb"] = round(mp4_path.stat().st_size / 1e6, 1)
        if gif and self._paths:
            from PIL import Image

            step = max(1, len(self._paths) // gif_max_frames)
            picks = self._paths[::step]
            imgs = []
            for pth in picks:
                im = Image.open(pth).convert("RGB")
                if im.width != gif_width:
                    im = im.resize((gif_width, im.height * gif_width // im.width), Image.BILINEAR)
                imgs.append(im)
            gif_path = self.dir.with_suffix(".gif")
            imgs[0].save(
                gif_path,
                save_all=True,
                append_images=imgs[1:],
                duration=int(1000 / out_fps * step),
                loop=0,
                optimize=True,
            )
            info["gif"] = str(gif_path)
            info["gif_frames"] = len(imgs)
        return info


def frame_track(env, yaw: float = -50.0, pitch: float = -35.0) -> None:
    """게이트와 시작점을 모두 담도록 카메라 거리·타깃을 잡는다 (고정 카메라).

    게이트 외곽 반폭을 각 점에 더해 프레임 자체가 잘리지 않게 하고, 시야각에서 필요한
    거리를 역산한다. 트랙이 바뀌어도 손댈 필요가 없다.
    """
    track = env.TRACK
    points = np.array([g.position for g in track.gates] + [track.start_position])
    margin = track.gate_outer / 2.0
    lo, hi = points.min(axis=0) - margin, points.max(axis=0) + margin
    target = (lo + hi) / 2.0

    extent = float(np.linalg.norm(hi - lo))
    distance = 1.3 * extent / (2.0 * math.tan(math.radians(_FOV_DEG) / 2.0))  # 1.3 = 여백

    p.resetDebugVisualizerCamera(
        cameraDistance=max(distance, 1.0),
        cameraYaw=yaw,
        cameraPitch=pitch,
        cameraTargetPosition=target.tolist(),
        physicsClientId=env.CLIENT,
    )


def frame_track_front(env, pitch: float = -12.0) -> None:
    """정면(-y 쪽)에서 약간 위로 내려다보는 카메라. 목표 그림과 같은 시점이다.

    PyBullet 은 cameraYaw=0 일 때 카메라가 -y 에 서서 +y 를 본다. 트랙 장축이 x 라
    이 시점에서 x 가 화면 가로, y 가 깊이가 된다 — 좌우 로브의 게이트 쌍이 앞뒤로
    겹쳐 보이는 것도 이 시점에서만 확인할 수 있다 (위에서 내려다보면 그냥 떨어져 보인다).
    """
    frame_track(env, yaw=0.0, pitch=pitch)


def draw_gate_path(env, color: tuple = (0.55, 0.15, 0.55), radius: float = 0.035) -> list[int]:
    """게이트 중심을 통과 순서대로 잇는 경로 선. 시작점 -> 1번, 순환 코스면 마지막 -> 1번도 잇는다.

    디버그 라인(addUserDebugLine)이 아니라 충돌 없는 가는 원기둥을 쓴다. 디버그 라인은
    GUI 창에서만 보이고 getCameraImage 캡처에는 안 잡혀서, 그림과 나란히 비교할
    스크린샷을 뽑을 수 없기 때문이다.

    실제 비행 궤적이 아니라 직선 연결이다 — 게이트 배치·순서·통과 방향을 눈으로
    확인하는 용도다.
    """
    track = env.TRACK
    points = [track.start_position] + [g.position for g in track.gates]
    if track.loop:
        points.append(track.gates[0].position)

    ids = []
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        seg = b - a
        length = float(np.linalg.norm(seg))
        if length < 1e-6:
            continue
        # 원기둥 기본 축은 +z 다. +z 를 seg 방향으로 보내는 최소 회전을 축-각으로 만든다.
        axis = np.cross([0.0, 0.0, 1.0], seg / length)
        sin_a, cos_a = float(np.linalg.norm(axis)), float(seg[2] / length)
        if sin_a < 1e-9:  # 이미 ±z 방향
            quat = [0.0, 0.0, 0.0, 1.0] if cos_a > 0 else [1.0, 0.0, 0.0, 0.0]
        else:
            angle = math.atan2(sin_a, cos_a)
            axis = axis / sin_a
            quat = [*(axis * math.sin(angle / 2.0)), math.cos(angle / 2.0)]
        shape = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=radius,
            length=length,
            rgbaColor=(*color, 1.0),
            physicsClientId=env.CLIENT,
        )
        ids.append(
            p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=shape,
                basePosition=((a + b) / 2.0).tolist(),
                baseOrientation=quat,
                physicsClientId=env.CLIENT,
            )
        )
    return ids


def follow_drone(env, distance: float = 2.5, yaw: float = -50.0, pitch: float = -25.0) -> None:
    """드론을 따라다니는 카메라. 매 스텝 호출한다.

    Crazyflie 는 대각 0.04m 라 트랙 전체를 담는 고정 카메라에서는 몇 픽셀짜리 점이 된다.
    게이트 통과를 눈으로 확인하려면 따라붙어야 한다. 기본 거리 2.5m 는 내경 1.5m 게이트가
    화면에 같이 들어오는 값 — 드론만 크게 보면 게이트와의 상대 위치를 알 수 없다.

    카메라 각도는 고정이다. 드론 yaw 를 따라 돌리면 기체가 회전할 때 배경이 휩쓸려서
    오히려 보기 어렵다.
    """
    p.resetDebugVisualizerCamera(
        cameraDistance=distance,
        cameraYaw=yaw,
        cameraPitch=pitch,
        cameraTargetPosition=env.pos[0, :].tolist(),
        physicsClientId=env.CLIENT,
    )
