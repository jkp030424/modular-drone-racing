"""MonoRace 7항 보상 + Track B 8번째 항 `p_slip`.

    r = r_prog + r_gate − p_rate − p_offset − p_perc − p_slip − p_Δu − p_u − p_crash

벌점 항은 계산 단계에서 이미 음수로 만들어 둔다 (total = sum(terms.values())).
항별 λ와 on/off는 전부 YAML에서 온다 (config/reward_monorace.yaml).

`p_slip` 은 MonoRace 원식에 없다 — 근거는 CLAUDE.md "8번째 항 p_slip" 절. 요지는
MonoRace 가 카메라 없는 좌표 정책이라 사이드슬립을 벌할 이유가 없었다는 것이다.

환경·PyBullet에 의존하지 않는다. GateEnv가 RewardContext를 채워 넘기고 이 모듈은 숫자만
다루므로, 항별 부호·발동 조건을 시뮬레이터 없이 검증할 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

TERM_NAMES = (
    "r_prog",
    "r_gate",
    "p_rate",
    "p_offset",
    "p_perc",
    "p_slip",
    "p_delta_u",
    "p_u",
    "p_crash",
)


def default_reward_path() -> Path:
    return Path(__file__).resolve().parent.parent / "config" / "reward_monorace.yaml"


@dataclass(frozen=True)
class RewardTerm:
    enabled: bool
    weight: float  # λ
    params: dict


@dataclass(frozen=True)
class RewardConfig:
    """커리큘럼 단계 하나에 대응하는 보상 설정."""

    stage: int
    terms: dict[str, RewardTerm]

    @staticmethod
    def from_yaml(path: str | Path, stage: int) -> "RewardConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)

        specs, curriculum = raw["terms"], {int(k): v for k, v in raw["curriculum"].items()}

        unknown = set(specs) - set(TERM_NAMES)
        missing = set(TERM_NAMES) - set(specs)
        if unknown or missing:
            raise ValueError(f"terms 항목이 맞지 않는다. 모르는 항: {unknown}, 빠진 항: {missing}")
        if stage not in curriculum:
            raise ValueError(f"커리큘럼에 없는 단계: {stage}. 가능한 단계: {sorted(curriculum)}")

        # 커리큘럼은 단계별 "추가분"이므로 1..stage 를 누적한다.
        enabled: set[str] = set()
        for s in range(1, stage + 1):
            for name in curriculum[s]:
                if name not in TERM_NAMES:
                    raise ValueError(f"커리큘럼 {s}단계에 모르는 항: {name}")
                enabled.add(name)

        terms = {
            name: RewardTerm(
                enabled=name in enabled,
                weight=float(specs[name]["lambda"]),
                params={k: v for k, v in specs[name].items() if k != "lambda"},
            )
            for name in TERM_NAMES
        }
        return RewardConfig(stage=stage, terms=terms)

    def enabled_terms(self) -> list[str]:
        return [name for name in TERM_NAMES if self.terms[name].enabled]


@dataclass
class RewardContext:
    """한 스텝의 보상 계산에 필요한 값 전부. GateEnv가 채운다."""

    progress_delta: float = 0.0  # 목표 게이트까지 줄어든 거리 [m] (음수면 멀어짐)
    passed: bool = False  # 이번 스텝에 게이트를 정방향 통과했는가
    pass_offset: float = 0.0  # 통과 시점 게이트 중심 오차 [m]
    body_rates: np.ndarray = field(default_factory=lambda: np.zeros(3))  # 동체 각속도 [rad/s]
    theta_cam: float = 0.0  # 카메라 광축 ↔ 목표 게이트 방향 각 [rad]
    vel_body: np.ndarray = field(default_factory=lambda: np.zeros(3))  # 동체계 속도 [m/s]
    speed_xy: float = 0.0  # 월드 수평 속력 |v_xy| [m/s] — p_slip 의 저속 게이트용
    delta_action: np.ndarray = field(default_factory=lambda: np.zeros(4))  # 정규화 액션 변화량
    motor_norm: np.ndarray = field(default_factory=lambda: np.ones(4))  # 모터 RPM / MAX_RPM
    crashed: bool = False  # 충돌 또는 코스 이탈 — 둘 다 p_crash 대상이다


class MonoRaceReward:
    """RewardConfig대로 7항을 계산한다. 상태를 갖지 않는다 (진행량은 GateEnv가 관리)."""

    def __init__(self, config: RewardConfig):
        self.cfg = config

    def compute(self, ctx: RewardContext) -> tuple[float, dict[str, float]]:
        """(총 보상, 항별 기여) — 항별 값은 로깅·디버깅용으로 info에 실린다."""
        t = self.cfg.terms
        out = {name: 0.0 for name in TERM_NAMES}

        if t["r_prog"].enabled:
            clip = float(t["r_prog"].params["clip"])
            out["r_prog"] = t["r_prog"].weight * float(np.clip(ctx.progress_delta, -clip, clip))

        if t["r_gate"].enabled and ctx.passed:
            out["r_gate"] = t["r_gate"].weight

        if t["p_rate"].enabled:
            out["p_rate"] = -t["p_rate"].weight * float(np.sum(np.square(ctx.body_rates)))

        if t["p_offset"].enabled and ctx.passed:
            # 원식은 λ‖p − p_g‖ — **선형**이다. 제곱으로 쓰면 중심 근처에서 기울기가 0으로
            # 수렴해 "이미 어느 정도 중심에 가까운" 정책에 개선 압력이 안 걸린다.
            # 실측: 2단계 정책의 평균 오차 0.070m 에서 제곱은 −0.014(에피소드 보상 잡음 ±0.29의
            # 5%)라 학습 신호가 묻힌다. 선형은 −0.14 로 10배.
            out["p_offset"] = -t["p_offset"].weight * abs(float(ctx.pass_offset))

        if t["p_perc"].enabled:
            theta_max = np.deg2rad(float(t["p_perc"].params["theta_max_deg"]))
            # 원식은 θ > θ_max 일 때 λ·θ — **전체 각도**다. θ_max 에서 λ·θ_max 만큼의
            # 계단이 생긴다. 초과분(θ−θ_max)만 걸면 경계 바로 위가 사실상 공짜라
            # (60°→61° 에서 0.0017/스텝) 정책이 임계에 눌러앉는다. p_offset 이 제곱이었을 때와
            # 같은 실패 모드 — "목표를 살짝 벗어난 상태"에 벌점이 안 걸리는 것.
            # 계단이므로 λ 는 초과분 형태보다 작아야 한다 (CLAUDE.md "보상 항의 함수 형태").
            theta = float(ctx.theta_cam)
            out["p_perc"] = -t["p_perc"].weight * theta if theta > theta_max else 0.0

        if t["p_slip"].enabled:
            # λ·|β_body| — 기수와 **진행 방향** 사이 각(사이드슬립)에 **선형**.
            # β_body = atan2(v_by, v_bx): 0 = 기수 방향 전진(진짜 선회), π/2 = 순수 횡이동,
            # π = 후진. 표준 항공 사이드슬립 정의와 같고, 조화 선회(v_by≈0)는 벌하지 않는다.
            #
            # 선형인 이유가 이 항의 존재 이유다. p_perc(계단)는 θ_max 아래에서 기울기가 0이라
            # 86° -> 70° 같은 **부분 개선에 값을 주지 않는다.** 탐색이 닫힌 뒤에는 그 구간을
            # 건널 수 없다 (CLAUDE.md "기울기가 0인 구간을 만드는 보상 형태").
            #
            # 저속 게이트: |v_xy| -> 0 에서 β_body 는 정의되지 않는다. 게이트가 없으면
            # 1단계 호버가 수치 잡음의 방향을 각도로 읽어 상수 벌점을 먹는다.
            min_speed = float(t["p_slip"].params["min_speed"])
            if float(ctx.speed_xy) > min_speed:
                v_body = np.asarray(ctx.vel_body, dtype=float)
                slip = abs(float(np.arctan2(v_body[1], v_body[0])))
                out["p_slip"] = -t["p_slip"].weight * slip

        if t["p_delta_u"].enabled:
            thresh = np.asarray(t["p_delta_u"].params["thresh"], dtype=float)
            excess = np.maximum(np.abs(np.asarray(ctx.delta_action, dtype=float)) - thresh, 0.0)
            out["p_delta_u"] = -t["p_delta_u"].weight * float(np.sum(excess))

        if t["p_u"].enabled:
            min_ratio = float(t["p_u"].params["min_ratio"])
            shortfall = np.maximum(min_ratio - np.asarray(ctx.motor_norm, dtype=float), 0.0)
            out["p_u"] = -t["p_u"].weight * float(np.sum(shortfall))

        if t["p_crash"].enabled and ctx.crashed:
            out["p_crash"] = -t["p_crash"].weight

        return float(sum(out.values())), out
