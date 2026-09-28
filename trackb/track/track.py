"""게이트 · 트랙 정의 및 통과 판정.

게이트 로컬 좌표계: yaw=pitch=roll=0 일 때 로컬 +x = 월드 +x (진행 방향).
즉 게이트 평면은 로컬 y-z 평면이고, 드론은 로컬 x가 음수 -> 양수로 지나가야 "정방향
통과"다. 회전 행렬은 CTBRAviary/BaseAviary와 같은 관례(p.getQuaternionFromEuler([roll,
pitch,yaw]))를 그대로 써서 트랙 YAML의 각도 표기가 드론 자세 표기와 일치하게 한다.

PyBullet 유틸(getQuaternionFromEuler/getMatrixFromQuaternion)은 물리 클라이언트 연결 없이
동작하므로, 이 모듈은 시뮬레이터 없이도 임포트·테스트 가능하다.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pybullet as p
import yaml


@dataclass(frozen=True)
class Gate:
    """게이트 하나의 자세. 위치는 월드 좌표계 미터, 각도는 라디안."""

    position: np.ndarray  # (3,)
    yaw: float
    pitch: float
    roll: float

    def rotation(self) -> np.ndarray:
        """로컬->월드 회전행렬."""
        quat = p.getQuaternionFromEuler([self.roll, self.pitch, self.yaw])
        return np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)

    def to_local(self, point_world: np.ndarray) -> np.ndarray:
        """월드 좌표 점 -> 이 게이트의 로컬 좌표."""
        return self.rotation().T @ (np.asarray(point_world, dtype=float) - self.position)


def gate_crossing(
    gate: Gate, prev_pos_world: np.ndarray, curr_pos_world: np.ndarray
) -> tuple[float, float] | None:
    """정방향으로 게이트 평면을 지났으면 교차점의 평면 좌표 (y, z)를, 아니면 None.

    로컬 x부호가 음->양으로 바뀐 경우만 정방향으로 본다 (양->음, 즉 역방향은 무효 —
    앞뒤 왕복으로 보상을 긁는 정책 방지). 교차점은 두 점 사이에서 선형보간한다.
    내경 판정은 하지 않는다 — 통과 여부는 check_gate_pass, 중심 오차(p_offset)는 이 값으로.
    """
    prev_local = gate.to_local(prev_pos_world)
    curr_local = gate.to_local(curr_pos_world)
    if not (prev_local[0] < 0.0 <= curr_local[0]):
        return None

    t = -prev_local[0] / (curr_local[0] - prev_local[0])
    cross_y = prev_local[1] + t * (curr_local[1] - prev_local[1])
    cross_z = prev_local[2] + t * (curr_local[2] - prev_local[2])
    return float(cross_y), float(cross_z)


def check_gate_pass(gate: Gate, prev_pos_world: np.ndarray, curr_pos_world: np.ndarray, inner_size: float) -> bool:
    """한 스텝 사이 드론이 게이트를 정방향으로, 내경 안으로 지났는지 판정한다.

    현재 점만 보지 않고 교차점을 보간하는 이유: 스텝 폭이 넓으면 코너 부근에서 오판정한다.
    """
    crossing = gate_crossing(gate, prev_pos_world, curr_pos_world)
    if crossing is None:
        return False

    half = inner_size / 2.0
    return bool(abs(crossing[0]) <= half and abs(crossing[1]) <= half)


def check_gate_reverse_pass(
    gate: Gate, prev_pos_world: np.ndarray, curr_pos_world: np.ndarray, inner_size: float
) -> bool:
    """내경 안으로 **역방향**(뒤 -> 앞) 지났는지. 실물 레이싱과 같이 무효 통과이고 실패다.

    두 점을 바꿔 넣으면 정방향 판정과 정확히 같은 계산이다 (부호 조건이 서로의 여집합이고
    보간은 대칭이다). 정방향 판정과 동시에 참이 되는 일은 없다.

    이 판정이 필요한 이유 — **β_max=120° 는 직선의 '나가는 길'만 막았다.** 게이트 구멍을
    역방향으로 지나쳐 되돌아 나오면 그 복귀 교차가 정방향으로 인정돼서(역주 침로와 법선
    사이 각이 180−β < 90°) 선회 없이 통과가 성립했다. 역방향 교차를 무시하기만 하면
    아무것도 막지 못한다 — 어차피 점수를 받는 쪽은 복귀 교차이기 때문이다.
    CLAUDE.md "우회 경로는 하나만 넣어보면 안 된다" 3회차 항목.
    """
    return check_gate_pass(gate, curr_pos_world, prev_pos_world, inner_size)


@dataclass(frozen=True)
class Track:
    """단일/다중 게이트 트랙. 게이트 물리 규격(gate_geometry)은 scale 대상이 아니다 —
    CLAUDE.md에 확정된 실물 게이트 규격이라 공간만 줄이고 늘릴 뿐 게이트 자체는 그대로다.
    """

    start_position: np.ndarray  # (3,)
    start_yaw: float
    gates: list[Gate]
    gate_outer: float
    gate_inner: float
    gate_frame_width: float
    gate_frame_depth: float
    gate_color: tuple[float, float, float, float]
    bounds_xy_radius: float
    bounds_z_min: float
    bounds_z_max: float
    max_duration_sec: float
    # 닫힌 순환 코스인가. True 면 마지막 게이트를 통과해도 목표가 첫 게이트로 돌아가고
    # 에피소드는 계속된다 (5단계 연속 비행). False 면 마지막 게이트 통과 = 과제 완료 종료.
    loop: bool = False
    # 이탈 판정 원통의 중심(xy). **시작점이 아니라 트랙 중심이다.** 기본값 원점.
    # 시작점 기준으로 재면 순환 코스에서 반대편 게이트가 경계 밖으로 나간다 — circle 은
    # 3번 게이트가 시작점에서 11.59m 인데 R=8.0 이라, 한 바퀴를 돌기 전에 p_crash 를 맞아
    # 학습 자체가 불가능해진다. 단일 게이트 트랙은 시작점이 원점이라 둘이 같아서 안 드러났다.
    # 트랙 YAML 의 bounds 주석이 전부 "원점에서 가장 먼 경로점" 기준으로 쓰여 있는 것과 맞춘다.
    bounds_center_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    # 게이트 방위각 랜덤화 상한 [deg]. None 이면 YAML 에 적힌 게이트를 그대로 쓴다.
    # 4단계(선회) 전용 — with_bearing() 참고.
    bearing_max_deg: float | None = None

    def with_bearing(self, bearing_rad: float) -> "Track":
        """0번 게이트를 시작점 기준 방위각 `bearing_rad` 로 돌린 트랙을 돌려준다.

        기체 정면(start_yaw)에서 β 만큼 벌어진 곳에 게이트를 놓고, **게이트 yaw 를 2β 로**
        준다. 2β 인 이유는 그게 단일 원호의 조건이기 때문이다 (`scripts/turn_radius.py`):
        시작 접선이 start_yaw, 코드가 β 만큼 벌어져 있으면 그 호에서 방향은 2β 꺾이고
        도착 접선이 start_yaw+2β 가 된다. 게이트 yaw 를 그 값으로 두면 게이트 평면이
        경로 접선과 수직이 되어 반경 `R = d / (2 sin β)` 의 원호 하나로 통과할 수 있다.

        **yaw 를 β 로 두면 안 된다.** 그러면 게이트가 코드 방향을 향해서 "시작점에서 게이트로
        직선으로 가로지르기" 가 정답이 되고, 쿼드로터는 기수를 안 돌린 채 횡이동만으로
        그걸 해낸다 — 선회를 학습하지 않는다.
        """
        base = self.gates[0]
        d = float(np.linalg.norm(base.position[0:2] - self.start_position[0:2]))
        heading = self.start_yaw + bearing_rad
        pos = np.array(
            [
                self.start_position[0] + d * np.cos(heading),
                self.start_position[1] + d * np.sin(heading),
                base.position[2],
            ]
        )
        turned = Gate(position=pos, yaw=self.start_yaw + 2.0 * bearing_rad, pitch=base.pitch, roll=base.roll)
        return replace(self, gates=[turned, *self.gates[1:]])

    @staticmethod
    def from_yaml(path: str | Path) -> "Track":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)

        scale = float(raw.get("scale", 1.0))
        start = raw["start"]
        geo = raw["gate_geometry"]
        bounds = raw["bounds"]

        gates = [
            Gate(
                position=scale * np.asarray(g["position"], dtype=float),
                yaw=float(g["yaw"]),
                pitch=float(g["pitch"]),
                roll=float(g["roll"]),
            )
            for g in raw["gates"]
        ]
        if not gates:
            raise ValueError("트랙에 게이트가 하나 이상 있어야 한다.")

        return Track(
            start_position=scale * np.asarray(start["position"], dtype=float),
            start_yaw=float(start["yaw"]),
            gates=gates,
            gate_outer=float(geo["outer"]),
            gate_inner=float(geo["inner"]),
            gate_frame_width=float(geo["frame_width"]),
            # 통과 방향 깊이. 정면 폭(frame_width)과 달리 통과 판정에는 안 쓰이고 충돌 체적만
            # 정한다. 실물 재료 미정 — 얇은 각재 가정. (실측 후 교체)
            gate_frame_depth=float(geo.get("frame_depth", 0.05)),
            gate_color=tuple(geo["color"]),
            bounds_xy_radius=scale * float(bounds["xy_radius"]),
            bounds_z_min=float(bounds["z_min"]),
            bounds_z_max=scale * float(bounds["z_max"]),
            max_duration_sec=float(raw["episode"]["max_duration_sec"]),
            loop=bool(raw["episode"].get("loop", False)),
            # 기본 원점. 트랙 3종 모두 원점 대칭으로 설계됐고 bounds 주석도 원점 기준이다.
            bounds_center_xy=scale * np.asarray(bounds.get("center", [0.0, 0.0]), dtype=float),
            bearing_max_deg=(
                None if raw.get("gate_bearing_max_deg") is None else float(raw["gate_bearing_max_deg"])
            ),
        )
