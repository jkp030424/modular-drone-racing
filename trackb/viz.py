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


def hide_debug_panels(env) -> None:
    """좌우 디버그 패널(RGB/depth/segmentation 미리보기 + 파라미터 GUI)을 끈다.

    끄는 이유는 두 가지다. 화면 폭을 되찾아 기체가 커 보이고, 매 프레임 돌던 보조 렌더가
    사라져 GUI 재생이 실제 속도에 가까워진다. 학습에는 영향이 없다 (DIRECT 모드).
    """
    if not getattr(env, "GUI", False):
        return
    for flag in (
        p.COV_ENABLE_GUI,  # 좌측 파라미터 패널
        p.COV_ENABLE_RGB_BUFFER_PREVIEW,
        p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
        p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW,
    ):
        p.configureDebugVisualizer(flag, 0, physicsClientId=env.CLIENT)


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
