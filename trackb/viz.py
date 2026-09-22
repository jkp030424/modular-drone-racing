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
