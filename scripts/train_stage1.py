"""커리큘럼 단계별 PPO 학습 (기본 1단계 = 자세 제어·호버링).

CLAUDE.md "실험 관리" 규칙을 지킨다.
  - 시드 고정 (SB3 + 환경 + 벡터 env 인덱스별)
  - 실행마다 설정 스냅샷 저장 (runs/<run>/config/ 에 YAML 원본 + args + git commit)
  - 커리큘럼 단계별 체크포인트 분리 저장 (runs/ 이름에 stage 포함)
  - 텐서보드 로깅 — 학습 곡선은 발표 자료로 쓴다

렌더링 없음(DIRECT). 관측이 좌표 숫자라 이미지가 필요 없고, 이 성질이 원격 GPU에서
OpenGL 없이 돌 수 있는 근거다 (CLAUDE.md "렌더링").

사용:
    caffeinate -i python scripts/train_stage1.py --timesteps 30000 --run-name smoke \
        > logs/smoke.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv

from trackb.control.ctbr import default_config_path
from trackb.envs.gate_env import GateEnv, InitPerturb, default_track_path
from trackb.envs.policy_repeat import PolicyRepeatWrapper
from trackb.reward.monorace import default_reward_path
from trackb.track.track import Track

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from frontier_collect import collect_bank  # noqa: E402


def make_env(stage: int, track: Path, perturb: InitPerturb | None):
    """정책 주기(48Hz)로 보이는 환경 하나. 보상 적산 경계는 래퍼가 정한다.

    Monitor(ep_rew_mean/ep_len_mean 집계)와 인덱스별 시드는 make_vec_env 가 붙인다.
    """

    def _init():
        return PolicyRepeatWrapper(
            GateEnv(gui=False, curriculum_stage=stage, track=track, init_perturb=perturb)
        )

    return _init


def _is_frontier(info: dict) -> bool:
    """프런티어 리셋으로 시작한 에피소드인가 (5회차 처방 1).

    **램프·트랙별 지표에서 전부 빼야 한다.** 그 에피소드는 트랙 중간 상태에서 출발하므로
    세 게이팅 지표가 모두 거짓 신호를 낸다:

      - `YawDrillCurriculumCallback` — `gate_idx >= 1` 이 **t=0 에 이미 참**이다. 통과를
        한 번도 안 해도 성공으로 세어져 램프가 거짓 근거로 열린다.
      - `BankPerturbCurriculumCallback` — 교란이 저장 상태에 덮여 **애초에 안 걸린다**.
        거기서 1초 생존한 것은 뱅크 회복의 증거가 아니다.
      - `TrackMixCurriculumCallback` — 랩이 **부분 랩**이다 (`laps` 는 0 에서 시작하지만
        남은 거리가 1랩이 아니다). 비중이 실력과 무관하게 흔들린다.
      - `PerTrackStatsCallback` — 통과 수·속도 분포가 시작점에 따라 달라져 **추세를 못
        읽는다**. 5회차의 판정 지표(kidney 게이트 2 초과 등)는 정상 시작 기준이다.

    네 경우 모두 예외가 안 나고 조용히 어긋난다. 그래서 집계 입구에서 한 번 거른다.
    """
    return bool(info.get("frontier_start", False))


class RewardTermsCallback(BaseCallback):
    """항별 보상 기여와 게이트 통과율을 텐서보드에 남긴다.

    항별 분해가 있어야 어느 항이 학습을 끌고 있는지 곡선으로 확인할 수 있다.
    통과율은 2단계 이후의 실질 성공 지표다 — ep_rew_mean 은 벌점 감소만으로도 올라가서
    "게이트를 실제로 지났는가" 를 구분하지 못한다. 실제로 2단계 첫 실험에서 통과율이
    1.00 -> 0.12 로 무너지는 동안 ep_rew_mean 은 -4.44 -> +0.50 으로 올랐다.

    종료 사유별 비율(success/crash/out_of_bounds/reverse_pass/timeout)도 같이 남긴다. 통과율만 보면
    "왜 실패했는가" 가 안 보인다 — 추락과 코스 이탈은 원인도 처방도 다르다.

    5단계(순환 트랙)에서 지표 세 개가 추가로 필요하다:
      - `rollout/gate_pass_rate` (통과 1회 이상인 에피소드 비율)는 **순환 트랙에서 쓸모없다.**
        게이트 4개를 계속 돌므로 한 개만 지나도 1.0 이 되어 즉시 포화한다. 거기서는
        `gates_per_episode` 와 `laps_per_episode` 가 실질 지표다.
      - 랩(한 바퀴 완주) 수. 게이트 수만 보면 "3번 게이트에서 매번 막히는" 정책과
        "한 바퀴를 아슬아슬 돌는" 정책이 같은 숫자로 보인다.
      - 항별 보상의 **에피소드 누적**. `reward_terms/<name>` 은 스텝 평균이라 에피소드가
        길어지면 같은 값이 전혀 다른 총량을 뜻한다. p_Δu 는 481스텝에서 이미 −8~−10.6 로
        p_crash(−10)와 맞먹었고, 순환 트랙은 1440스텝이라 −24~−32 가 된다. 자살 정책이
        최적해가 되는지는 **누적**으로만 보인다 (CLAUDE.md "탐색 노이즈와 보상 구조").
    """

    REASONS = ("success", "crash", "out_of_bounds", "reverse_pass", "timeout")

    def __init__(self, log_freq: int = 1000, window: int = 100):
        super().__init__()
        self.log_freq = log_freq
        self._acc: dict[str, float] = {}
        self._n = 0
        self._passes = deque(maxlen=window)  # 에피소드당 통과 횟수
        self._ep_passes: dict[int, int] = {}
        self._reasons: deque[str] = deque(maxlen=window)
        # 통과 시점의 게이트 중심 오차. 3단계(p_offset)의 실질 성공 지표다 — 통과율은 2단계에서
        # 이미 1.00 이라 3단계에서 더 오를 곳이 없고, p_offset 이 듣는지는 이 값으로만 보인다.
        self._offsets: deque[float] = deque(maxlen=window * 2)
        # 랩: GateEnv._laps 누적 카운터라 종료 스텝 info 의 값이 그 에피소드의 최종값이다.
        # (통과/오프셋과 달리 이벤트가 아니라 상태라서 래퍼 구간 래치가 필요 없다.)
        self._laps: deque[int] = deque(maxlen=window)
        # 항별 **에피소드 누적**. 스텝 평균(_acc)과 별개로 env 별로 쌓아 종료 때 flush 한다.
        self._ep_terms: dict[int, dict[str, float]] = {}
        self._ep_term_hist: dict[str, deque[float]] = {}
        self._window = window
        # 4단계(선회) 지표. 필요한 꺾임 2β 를 yaw 가 실제로 따라갔는지의 비다.
        # 통과율로는 안 보인다 — 쿼드로터는 기수를 고정한 채 횡이동만으로도 비스듬한 게이트를
        # 지날 수 있어서, yaw-lock 정책과 선회 정책이 같은 통과율을 낸다. 5a 를 정체시킨 게
        # 정확히 그 yaw-lock 이므로 이 비가 4단계의 실질 성공 지표다.
        self._yaw_follow: deque[float] = deque(maxlen=window)
        # 통과 시점 사이드슬립 β_body 를 **게이트 인덱스별로** 나눠 담는다.
        # yaw_follow_ratio 와 같은 것을 재지만 순환 트랙에서 더 잘 읽힌다: 분모 2β 가 없고
        # (circle 은 β 가 게이트마다 고정이라 비가 정보를 주지 않는다), "어느 게이트에서
        # 횡이동으로 때우는가" 가 인덱스로 바로 나온다. 4단계 2차 진단에서 통과율 1.00 뒤에
        # 숨어 있던 yaw-lock 을 드러낸 지표다 (CLAUDE.md β_body 표).
        self._pass_slip: dict[int, deque[float]] = {}

    def _on_step(self) -> bool:
        for idx, info in enumerate(self.locals.get("infos", [])):
            ep_acc = self._ep_terms.setdefault(idx, {})
            for name, value in info.get("reward_terms", {}).items():
                self._acc[name] = self._acc.get(name, 0.0) + value
                ep_acc[name] = ep_acc.get(name, 0.0) + value
            self._n += 1

            if info.get("gate_passed", False):
                self._ep_passes[idx] = self._ep_passes.get(idx, 0) + 1
                self._offsets.append(float(info.get("pass_offset", 0.0)))
                g = int(info.get("pass_gate_idx", 0))
                self._pass_slip.setdefault(g, deque(maxlen=self._window)).append(
                    float(info.get("pass_slip", 0.0))
                )
            else:
                self._ep_passes.setdefault(idx, 0)
            if "episode" in info:  # Monitor 가 에피소드 종료 때만 넣는다
                self._passes.append(self._ep_passes.pop(idx, 0))
                self._laps.append(int(info.get("laps", 0)))
                # 작은 β 는 비의 분모가 0 에 가까워 값이 발산한다. 선회라고 부를 수 있는
                # 각도만 센다 (|β| >= 15° = circle 1번 게이트의 방위각).
                bearing = float(info.get("gate_bearing", 0.0))
                if abs(bearing) >= np.deg2rad(15.0):
                    self._yaw_follow.append(float(info.get("yaw_rotation", 0.0)) / (2.0 * bearing))
                for name, total in self._ep_terms.pop(idx, {}).items():
                    self._ep_term_hist.setdefault(name, deque(maxlen=self._window)).append(total)
                # VecEnv 는 자동 리셋하면서 종료 스텝의 info 를 terminal_observation 과 함께
                # 그대로 넘겨준다. 종료 사유는 그 info 에 들어 있다.
                if "termination" in info:
                    self._reasons.append(info["termination"])

        if self._n >= self.log_freq:
            for name, total in self._acc.items():
                self.logger.record(f"reward_terms/{name}", total / self._n)
            for name, hist in self._ep_term_hist.items():
                if hist:
                    self.logger.record(f"reward_terms_ep/{name}", float(np.mean(hist)))
            if self._passes:
                self.logger.record("rollout/gate_pass_rate", np.mean([p > 0 for p in self._passes]))
                self.logger.record("rollout/gates_per_episode", np.mean(self._passes))
            if self._laps:
                self.logger.record("rollout/laps_per_episode", float(np.mean(self._laps)))
                # 한 바퀴라도 완주한 에피소드 비율. 순환 트랙의 실질 성공률이다.
                self.logger.record("rollout/lap_complete_rate", float(np.mean([l >= 1 for l in self._laps])))
            if self._yaw_follow:
                self.logger.record("rollout/yaw_follow_ratio", float(np.mean(self._yaw_follow)))
            if self._offsets:
                self.logger.record("rollout/pass_offset_mean", np.mean(self._offsets))
                self.logger.record("rollout/pass_offset_max", np.max(self._offsets))
            if self._pass_slip:
                # deg 로 남긴다 — CLAUDE.md 의 β_body 표가 deg 이고, rad 로 보면 "86° 가 문제,
                # 30° 는 정상" 같은 기준을 매번 환산해야 한다.
                all_slip = [v for hist in self._pass_slip.values() for v in hist]
                self.logger.record("rollout/pass_slip_deg", float(np.rad2deg(np.mean(all_slip))))
                for g, hist in sorted(self._pass_slip.items()):
                    if hist:
                        self.logger.record(
                            f"pass_slip_deg/gate{g}", float(np.rad2deg(np.mean(hist)))
                        )
            if self._reasons:
                for reason in self.REASONS:
                    share = np.mean([r == reason for r in self._reasons])
                    self.logger.record(f"termination/{reason}", share)
            self._acc, self._n = {}, 0
        return True


class BearingCurriculumCallback(BaseCallback):
    """4단계 선회 드릴의 게이트 방위각 범위를 **성공률에 따라** 넓힌다.

    β_max=0 에서 시작한다. 그 지점의 `single_gate_turn.yaml` 은 `single_gate.yaml` 과 완전히
    같으므로 3단계 정책이 첫 에피소드부터 정상 보상을 받는다 — 4->5 워밍스타트를 무너뜨린
    "새 트랙에서 전 에피소드 −10(이탈)" 절벽이 없다. 범위는 거기서부터 열린다.

    **스텝 기준 램프를 쓰지 않는 이유**: 학습이 뒤처지면 범위가 실력을 앞지르고, 그 순간부터
    모든 에피소드가 실패라 그래디언트가 "움직이지 마라"로 수렴한다 (5단계 호버 붕괴와 같은
    어트랙터). 성공률로 게이팅하면 그 상황에서 범위가 자동으로 멈춘다. 멈춘 각도 자체가
    진단이 된다 — 어느 꺾임에서 막히는지 곡선에 그대로 남는다.

    통과(`success`)만 센다. crash/out_of_bounds/reverse_pass/timeout 은 전부 실패다.
    """

    def __init__(self, ceil_deg: float, step_deg: float = 10.0, threshold: float = 0.8, window: int = 100):
        super().__init__()
        self.ceil_deg = float(ceil_deg)
        self.step_deg = float(step_deg)
        self.threshold = float(threshold)
        self.window = int(window)
        self.current_deg = 0.0
        self._outcomes: deque[bool] = deque(maxlen=window)

    def _on_training_start(self) -> None:
        self._push()

    def _push(self) -> None:
        self.training_env.env_method("set_bearing_max_deg", self.current_deg)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info and "termination" in info:
                self._outcomes.append(info["termination"] == "success")

        # 창이 다 찼을 때만 판정한다. 부분 표본으로 올리면 운 좋은 몇 판에 범위가 열린다.
        if len(self._outcomes) == self.window and self.current_deg < self.ceil_deg:
            if float(np.mean(self._outcomes)) >= self.threshold:
                self.current_deg = min(self.current_deg + self.step_deg, self.ceil_deg)
                self._push()
                # 새 난이도의 성공률은 아직 관측되지 않았다. 창을 비워서 다음 판정이
                # 이전 난이도의 성적으로 열리지 않게 한다.
                self._outcomes.clear()
                print(f"[curriculum] bearing_max -> {self.current_deg:.0f}° @ {self.num_timesteps} steps")

        self.logger.record("curriculum/bearing_max_deg", self.current_deg)
        return True


class BankPerturbCurriculumCallback(BaseCallback):
    """초기 뱅크 교란 범위를 **성공률에 따라** 0° -> 상한까지 넓힌다 (P1 뱅크 드릴).

    `BearingCurriculumCallback` 과 같은 기제고(성공률 게이팅 · 창이 다 찼을 때만 판정 ·
    올린 뒤 창 비우기), 다른 점은 **성공의 정의** 하나다.

    **랩·`success` 로 셀 수 없다.** 3종 트랙 전부 `loop: true` 라 `success` 종료가 없고
    (CLAUDE.md "순환 트랙에는 성공 신호가 없다"), 랩 완주로 게이팅하면 kidney·figure8 이
    0 랩이라 램프가 **영원히 안 열린다** — 그런데 이 램프가 열려야 그 트랙이 낫는다는
    순환이 된다. 통과율도 못 쓴다(순환 트랙에서 즉시 포화).

    **이 드릴이 가르치는 것은 자세 회복이므로 "교란에서 살아남았는가" 가 성공이다.**
    교란은 t=0 에 한 번 걸리고 회복은 0.3~0.5초 안에 끝나므로(_perturb_initial_state 의
    낙하 모델), 1초(48스텝)를 넘겼으면 회복한 것이다. 트랙과 무관한 판정이라 혼합
    커리큘럼에서 트랙별로 쪼갤 필요도 없다 — 재는 대상이 트랙 성능이 아니라 교란 복구다.

    `timeout`/`success` 는 길이와 무관하게 성공으로 받는다 (짧은 트랙이 섞일 때를 위해서다 —
    그 종료는 교란 때문에 죽은 것이 아니다).
    """

    FAILURES = ("crash", "out_of_bounds", "reverse_pass")

    def __init__(
        self,
        ceil_deg: float,
        step_deg: float = 10.0,
        threshold: float = 0.8,
        window: int = 100,
        survive_steps: int = 48,  # 1초 @ 48Hz
    ):
        super().__init__()
        self.ceil_deg = float(ceil_deg)
        self.step_deg = float(step_deg)
        self.threshold = float(threshold)
        self.window = int(window)
        self.survive_steps = int(survive_steps)
        self.current_deg = 0.0
        self._outcomes: deque[bool] = deque(maxlen=window)

    def _on_training_start(self) -> None:
        self._push()

    def _push(self) -> None:
        self.training_env.env_method("set_bank_perturb_deg", self.current_deg)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" not in info or _is_frontier(info):
                continue
            reason = info.get("termination", "timeout")
            length = int(info["episode"].get("l", 0))
            self._outcomes.append(reason not in self.FAILURES or length >= self.survive_steps)

        if len(self._outcomes) == self.window and self.current_deg < self.ceil_deg:
            if float(np.mean(self._outcomes)) >= self.threshold:
                self.current_deg = min(self.current_deg + self.step_deg, self.ceil_deg)
                self._push()
                self._outcomes.clear()
                print(f"[curriculum] bank_perturb -> {self.current_deg:.0f}° @ {self.num_timesteps} steps")

        self.logger.record("curriculum/bank_perturb_deg", self.current_deg)
        return True


class YawDrillCurriculumCallback(BaseCallback):
    """시작 기수 교란을 0° -> 180° 로 넓힌다 (4회차 처방 B: 전방위 베어링 드릴).

    `BankPerturbCurriculumCallback` 과 같은 기제이고 **램프 축만 다르다** — 뱅크와 곱하지
    않는 이유는 `GateEnv._perturb_initial_state` 주석(요는 cos φ 에 안 들어가므로 복구
    가능성을 바꾸지 않는다)에 있다.

    **성공의 정의가 뱅크 드릴과 다르다.** 뱅크 드릴은 "교란에서 살아남았는가"(1초 생존)로
    셌다 — 가르치는 것이 자세 회복이라 그게 맞는 판정이다. 이 드릴이 가르치는 것은
    **엉뚱한 방위에서 목표 게이트로 다시 조준해 들어가는 것**이라, 생존은 너무 약하다
    (기수가 뒤를 봐도 제자리에서 버티면 1초는 넘긴다 — 정확히 피하려는 호버 어트랙터다).

    그래서 **"게이트 1개 이상 통과"** 로 센다. 랩으로는 못 센다 — 3종 전부 `loop: true` 라
    `success` 종료가 없고 kidney·figure8 은 0 랩이라 램프가 영원히 안 열린다 (CLAUDE.md
    "순환 트랙에는 성공 신호가 없다"). 통과 개수는 info 에 누적값이 없으므로 `gate_idx`
    (순환 트랙에서 0 이면 아직 하나도 못 지난 것) 와 `laps` 로 본다. `loop: false` 트랙과
    섞여도 되도록 `success` 도 인정한다.

    트랙과 무관한 판정이라 트랙별로 쪼개지 않는다 — 재는 대상이 트랙 성능이 아니라
    "임의 방위에서 조준이 되는가" 다. (트랙별 성적은 `PerTrackStatsCallback` 이 따로 남긴다.)
    """

    def __init__(
        self,
        ceil_deg: float,
        step_deg: float = 20.0,
        threshold: float = 0.8,
        window: int = 100,
    ):
        super().__init__()
        self.ceil_deg = float(ceil_deg)
        self.step_deg = float(step_deg)
        self.threshold = float(threshold)
        self.window = int(window)
        self.current_deg = 0.0
        self._outcomes: deque[bool] = deque(maxlen=window)

    def _on_training_start(self) -> None:
        self._push()

    def _push(self) -> None:
        self.training_env.env_method("set_yaw_drill_deg", self.current_deg)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" not in info or _is_frontier(info):
                continue
            ok = (
                int(info.get("gate_idx", 0)) >= 1
                or int(info.get("laps", 0)) >= 1
                or info.get("termination") == "success"
            )
            self._outcomes.append(bool(ok))

        if len(self._outcomes) == self.window and self.current_deg < self.ceil_deg:
            if float(np.mean(self._outcomes)) >= self.threshold:
                self.current_deg = min(self.current_deg + self.step_deg, self.ceil_deg)
                self._push()
                self._outcomes.clear()
                print(f"[curriculum] yaw_drill -> {self.current_deg:.0f}° @ {self.num_timesteps} steps")

        self.logger.record("curriculum/yaw_drill_deg", self.current_deg)
        return True


class PerTrackStatsCallback(BaseCallback):
    """지표를 **트랙별로** 쪼개 남긴다 (5c 트랙 혼합 전용).

    전체 평균을 보면 안 되는 이유가 두 개다.

    1. **circle 이 가린다.** 5b 정책은 circle 에서 timeout(1441스텝)까지 사는데 kidney·figure8
       에서는 98~118 스텝에 이탈한다. 스텝 가중 평균이면 circle 이 표본의 대부분이고,
       새 트랙이 전혀 나아지지 않아도 전체 수치는 멀쩡해 보인다.
    2. **조건부 지역 최적이 원리적으로 가능하다.** 관측 16~19(다음 게이트 상대 위치·yaw)가
       트랙을 **구분해 주므로** 정책은 "circle 에서만 날고 나머지는 호버" 를 학습할 수 있다.
       그 상태의 전체 평균은 좋아 보이고, 트랙별로 쪼개야만 drift 가 보인다.

    남기는 것: 통과율·게이트 수·랩 완주율·종료 사유·속력(평균/최대).
    속력을 넣는 이유는 5c 의 목적이 "코너 반경에 맞춰 속도를 조절한다" 이기 때문이다 —
    보상이나 통과율은 그게 되는지 말해 주지 않는다. r_min 1.80m 트랙에서 8 m/s 는 뱅크
    74.9° 를 요구하고 절대 한계가 63.6° 라, **속력이 안 내려가면 무엇을 해도 못 돈다.**
    """

    def __init__(self, log_freq: int = 1000, window: int = 30):
        super().__init__()
        self.log_freq = log_freq
        self.window = int(window)
        self._n = 0
        # 트랙별 에피소드 히스토리
        self._passes: dict[str, deque[int]] = {}
        self._laps: dict[str, deque[int]] = {}
        self._reasons: dict[str, deque[str]] = {}
        self._speed_mean: dict[str, deque[float]] = {}
        self._speed_max: dict[str, deque[float]] = {}
        # env 인덱스별 진행 중 에피소드 누적. 종료 스텝에 트랙별 히스토리로 flush 한다.
        # (에피소드 도중에는 트랙이 안 바뀐다 — GateEnv.set_track 이 reset 경계로 미룬다.)
        self._ep: dict[int, dict[str, float]] = {}

    def _hist(self, table: dict[str, deque], track: str) -> deque:
        return table.setdefault(track, deque(maxlen=self.window))

    def _on_step(self) -> bool:
        for idx, info in enumerate(self.locals.get("infos", [])):
            ep = self._ep.setdefault(idx, {"passes": 0.0, "speed_sum": 0.0, "n": 0.0, "speed_max": 0.0})
            speed = float(info.get("speed", 0.0))
            ep["speed_sum"] += speed
            ep["n"] += 1.0
            ep["speed_max"] = max(ep["speed_max"], speed)
            if info.get("gate_passed", False):
                ep["passes"] += 1.0
            self._n += 1

            if "episode" in info:
                track = str(info.get("track", "unknown"))
                ep = self._ep.pop(idx)
                # 프런티어 시작 에피소드는 **버린다** (`_is_frontier` 주석). 누적은 그대로
                # 받아 둬야 다음 에피소드 슬롯이 깨끗하게 시작한다 — pop 뒤에 거른다.
                if _is_frontier(info):
                    continue
                self._hist(self._passes, track).append(int(ep["passes"]))
                self._hist(self._laps, track).append(int(info.get("laps", 0)))
                self._hist(self._speed_mean, track).append(ep["speed_sum"] / max(ep["n"], 1.0))
                self._hist(self._speed_max, track).append(ep["speed_max"])
                if "termination" in info:
                    self._hist(self._reasons, track).append(info["termination"])

        if self._n >= self.log_freq:
            for track, passes in self._passes.items():
                self.logger.record(f"track_{track}/gate_pass_rate", float(np.mean([p > 0 for p in passes])))
                self.logger.record(f"track_{track}/gates_per_episode", float(np.mean(passes)))
            for track, laps in self._laps.items():
                self.logger.record(f"track_{track}/lap_complete_rate", float(np.mean([l >= 1 for l in laps])))
                self.logger.record(f"track_{track}/laps_per_episode", float(np.mean(laps)))
            for track, speeds in self._speed_mean.items():
                self.logger.record(f"track_{track}/speed_mean", float(np.mean(speeds)))
            for track, speeds in self._speed_max.items():
                self.logger.record(f"track_{track}/speed_max", float(np.mean(speeds)))
            for track, reasons in self._reasons.items():
                for reason in RewardTermsCallback.REASONS:
                    self.logger.record(
                        f"track_{track}/termination_{reason}", float(np.mean([r == reason for r in reasons]))
                    )
            self._n = 0
        return True


class TrackMixCurriculumCallback(BaseCallback):
    """트랙 3종 혼합의 비중을 **트랙별 성공률에 따라** 올린다 (5c).

    `BearingCurriculumCallback` 과 같은 기제다 — 성공률 게이팅, 창이 다 찼을 때만 판정,
    올린 뒤 창 비우기. 다른 점은 셋이다.

    **1. 비중을 env 슬롯 단위로 준다 (리셋마다 추첨이 아니다).** SB3 는 롤아웃마다 env 하나당
    정확히 `n_steps` 개를 모으므로, **env 단위 배정이면 스텝 점유율 = env 점유율**이 되어
    에피소드 길이와 무관해진다. 추첨식이면 점유율이 길이 가중이 된다: circle 은 1441스텝
    (timeout 까지 산다) 인데 kidney 는 98스텝(즉시 이탈)이라 14.7배 차이다. (⅓,⅓,⅓) 로
    추첨해도 실제 스텝은 circle 87% · kidney 5.9% 이고, 램프 초기 (0.8, 0.1, 0.1) 이면
    kidney 가 **0.8% = 버퍼당 0.7 에피소드**라 사실상 학습에 안 들어간다 — 그러면 성공률이
    안 오르고, 안 오르니 비중도 안 오르는 **교착**이 된다. env 단위면 최소 단위인 1 env 도
    12.5% · 버퍼당 1024스텝 · 10.4 에피소드라 신호가 충분하다.

    **2. 문턱이 트랙별이다.** 전체 평균으로 게이팅하면 circle 의 1.00 이 가려서 kidney 가
    0.00 이어도 비중이 올라간다 (PerTrackStatsCallback 주석).

    **3. 성공을 `success` 가 아니라 "랩 1회 이상" 으로 센다.** 3종 전부 `loop: true` 라
    `success` 종료가 아예 없다 (CLAUDE.md "순환 트랙에는 성공 신호가 없다"). `gate_pass_rate`
    도 못 쓴다 — 게이트 한 개만 지나도 1.0 이라 즉시 포화한다. `loop: false` 트랙과 섞여도
    되도록 둘 다 인정한다.

    **여기서는 램프가 멈춰도 덜 위험하다.** 4단계 방위각 램프는 멈추면 그 난이도에서 더 못
    가지만, 이쪽은 하한이 1 env(12.5%)라 멈춰도 새 트랙 학습은 계속 돈다. 램프는 **강조**를
    조절할 뿐이다. 그래서 문턱을 4단계와 같은 0.8 로 둔다.

    **기준 트랙은 여러 개일 수 있다 (`n_anchors`).** 4회차 처방에서 `circle_cw` 가 들어오면서
    필요해졌다 — 거울상 트랙은 "아직 못 나는 트랙" 이 아니라 **앵커의 반대 방향**이다.
    (a) 램프 대상에 넣으면 1 env 에서 시작해 혼합의 요점인 좌/우 대칭이 안 생기고,
    (b) 앵커 하한을 한 트랙에만 걸면 기준 비중이 한쪽 회전 방향으로 쏠린다. 그래서
    앞 `n_anchors` 개를 앵커로 보고 **각각** `base_floor` 를 보장하며, 슬롯을 내주는 쪽은
    그때 가장 많이 가진 앵커다 (한쪽만 깎여서 방향이 다시 치우치는 것을 막는다).
    """

    def __init__(
        self,
        tracks: list[Path],
        n_envs: int,
        threshold: float = 0.8,
        window: int = 30,
        base_floor: int = 2,
        new_cap: int = 3,
        n_anchors: int = 1,
        start_counts: list[int] | None = None,
    ):
        super().__init__()
        if len(tracks) < 2:
            raise ValueError("트랙 혼합은 2종 이상에서만 의미가 있다")
        # 이름은 YAML stem 이다 — GateEnv 가 info["track"] 에 넣는 키와 같아야 집계가 맞는다.
        self.paths = {Path(t).stem: str(t) for t in tracks}
        track_names = [Path(t).stem for t in tracks]
        if not 1 <= n_anchors < len(track_names):
            raise ValueError(f"앵커 수가 트랙 수와 안 맞는다: {n_anchors} / {len(track_names)}")
        # 앞 n_anchors 개가 **기준(앵커) 트랙**이다 (이미 날 줄 아는 트랙 = circle 양방향).
        # 나머지가 램프 대상. `base` 는 레이아웃 접두사의 첫 트랙이다.
        self.anchors, self.new = track_names[:n_anchors], track_names[n_anchors:]
        self.base = self.anchors[0]
        self.n_envs = int(n_envs)
        self.threshold = float(threshold)
        self.window = int(window)
        self.base_floor = int(base_floor)
        self.new_cap = int(new_cap)
        if self.base_floor * len(self.anchors) + len(self.new) > n_envs:
            raise ValueError(
                f"env {n_envs} 개로는 앵커 {len(self.anchors)}×{self.base_floor} + "
                f"신규 {len(self.new)} 를 못 채운다"
            )
        if start_counts is None:
            # 기본: 신규 트랙마다 1 env, 나머지를 앵커들이 나눠 갖는다 (앞쪽이 잔여를 먹는다).
            spare = n_envs - len(self.new)
            base_counts = [
                spare // len(self.anchors) + (1 if i < spare % len(self.anchors) else 0)
                for i in range(len(self.anchors))
            ]
            counts = base_counts + [1] * len(self.new)
        else:
            counts = [int(c) for c in start_counts]
            if len(counts) != len(track_names):
                raise ValueError(f"시작 비중 개수가 트랙 수와 다르다: {counts}")
            if sum(counts) != n_envs:
                raise ValueError(f"시작 비중 합 {sum(counts)} != env {n_envs}")
            if any(c < self.base_floor for c in counts[:n_anchors]):
                raise ValueError(f"앵커 시작 비중이 하한 {self.base_floor} 아래다: {counts}")
            if any(c < 1 for c in counts[n_anchors:]):
                raise ValueError(f"램프 대상 트랙은 1 env 이상이어야 한다: {counts}")
        self.counts = dict(zip(track_names, counts))
        self._outcomes: dict[str, deque[bool]] = {t: deque(maxlen=window) for t in self.new}
        self._assignment: list[str] = []

    def _layout(self) -> list[str]:
        """env 인덱스 -> 트랙. 앵커가 앞을 채운다 — 비중이 바뀌어도 **접두사가 안정**이라
        이미 그 트랙을 돌던 env 는 건드리지 않는다 (불필요한 트랙 교체 = 에피소드 낭비)."""
        out: list[str] = []
        for t in self.anchors + self.new:
            out += [t] * self.counts[t]
        return out

    def _donor(self) -> str | None:
        """슬롯을 내줄 앵커. 하한 위에 있는 앵커 중 **가장 많이 가진** 쪽 (없으면 None).

        가장 많은 쪽에서 가져오는 이유는 균형이다 — 늘 첫 앵커에서 빼면 circle 양방향
        비중이 한쪽으로 치우쳐서 좌/우 대칭 노출이라는 요점이 깨진다.
        """
        eligible = [t for t in self.anchors if self.counts[t] > self.base_floor]
        return max(eligible, key=lambda t: self.counts[t]) if eligible else None

    def _push(self) -> None:
        layout = self._layout()
        for idx, track in enumerate(layout):
            if idx < len(self._assignment) and self._assignment[idx] == track:
                continue
            self.training_env.env_method("set_track", self.paths[track], indices=[idx])
        self._assignment = layout

    def _on_training_start(self) -> None:
        self._push()
        print(f"[curriculum] 트랙 혼합 시작: {self.counts}")

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" not in info:
                continue
            if _is_frontier(info):
                continue
            track = str(info.get("track", ""))
            if track in self._outcomes:
                # 순환 트랙은 success 가 없으므로 "랩 1회 이상" 이 성공이다. loop: false 트랙과
                # 섞일 수 있으니 success 도 같이 인정한다.
                ok = int(info.get("laps", 0)) >= 1 or info.get("termination") == "success"
                self._outcomes[track].append(bool(ok))

        for track in self.new:
            hist = self._outcomes[track]
            if len(hist) < self.window or self.counts[track] >= self.new_cap:
                continue
            # 슬롯은 **앵커 중 가장 많이 가진 쪽**에서 가져온다 (`_donor`). 늘 첫 앵커에서
            # 빼면 circle 양방향 비중이 한쪽으로 쏠려 좌/우 대칭 노출이라는 요점이 깨진다.
            donor = self._donor()
            if donor is None:
                continue
            if float(np.mean(hist)) >= self.threshold:
                self.counts[track] += 1
                self.counts[donor] -= 1
                self._push()
                # 새 비중의 성적은 아직 관측되지 않았다 (4단계 램프와 같은 이유).
                hist.clear()
                print(f"[curriculum] {track} envs -> {self.counts[track]} @ {self.num_timesteps} steps")

        for track, count in self.counts.items():
            self.logger.record(f"curriculum/envs_{track}", count)
        return True


class FrontierResetCallback(BaseCallback):
    """현재 정책이 **실제로 살아서 지나간 상태**를 모아 초기 분포로 되돌려 쓴다 (5회차 처방 1).

    4회차와 같은 자리(노출)를 고치는데 **공급원이 다르다.** 4회차의 요 드릴은 "게이트가
    뒤에 있다" 는 **방위**만 맞춘 합성 상황이었고, 실제 사망 상태와 **속도·거리 축에서
    겹침이 0%** 였다 (`diag_frontier_gap.py`: 드릴 0.23~0.69 m/s · 2.4~3.4m 대 kidney
    2.96~3.90 m/s · 11.45~11.59m). 방위는 100%/76% 로 겹치는데도 전이가 0 이었다 —
    그래서 축을 골라 합성하지 않고 **상태를 그대로** 쓴다.

    왜 이게 `V` 평탄 문제를 건드리는가: critic 이 그 구간을 −10 으로 평탄하게 학습해 두면
    advantage ≈ 0 이라 **벌점을 더해도 흡수된다** (CLAUDE.md "critic 이 이미 손실 처리한
    구간"). 처방은 그 구간을 **분포에 넣어** critic 이 "여기서도 회복 가능" 을 학습하게 하는
    것이고, 그러려면 거기서 시작한 리턴 표본이 있어야 한다.

    **재수집을 현재 정책으로 하므로 "생존이 늘면 리셋 분포도 앞으로 밀기" 가 자동이다.**
    별도 스케줄이 없고, 따라서 **밀리는 양이 실력에 묶인다** — 스텝 수에 묶으면 4단계
    램프에서 겪은 "범위가 실력을 앞질러 붕괴" 가 재현된다 (CLAUDE.md "램프 기준을 스텝
    수가 아니라 성공률로"). `collect/*_steps` 가 그 "늘었는가" 의 증거다.

    **circle·circle_cw 는 뱅크에 넣지 않는다** (`--frontier-tracks` 가 kidney·figure8 뿐).
    뱅크가 트랙별 사전이라 그 트랙에는 키가 아예 없고, `GateEnv.reset` 이 키가 없으면
    난수를 **뽑지도 않으므로** 앵커 경로가 수치적으로 이전과 같다 — 5c 에서 +189랩짜리
    앵커를 유지하는 것이 혼합의 전제이고(호버 어트랙터 억제), 거기에 손대지 않는다.

    수집 비용: 100 에피소드/트랙 × 2 트랙 ≈ 60초. 1M 스텝마다 = 8M 당 9회 ≈ 9분으로
    8M 스텝 학습 시간 대비 무시할 수 있다 (실측, `--frontier-episodes 10` 에서 6초).
    """

    def __init__(
        self,
        tracks: list[Path],
        stage: int,
        prob: float = 0.3,
        episodes: int = 100,
        every: int = 1_000_000,
        tail_drop: int = 48,
        window: int = 96,
    ):
        super().__init__()
        self.tracks = [str(t) for t in tracks]
        self.stage = int(stage)
        self.prob = float(prob)
        self.episodes = int(episodes)
        self.every = int(every)
        self.tail_drop = int(tail_drop)
        self.window = int(window)
        self._next = 0
        self._stats: dict[str, dict] = {}

    def _collect(self) -> None:
        t0 = time.time()
        # 시드를 수집 회차마다 밀어 둔다 — 같은 시드를 다시 쓰면 정책이 변해도 같은
        # 궤적 묶음을 보게 되어 "앞으로 밀기" 가 시드 운에 묶인다.
        banks, stats = collect_bank(
            self.model,
            self.tracks,
            self.stage,
            self.episodes,
            seed0=100_000 + self._next,
            tail_drop=self.tail_drop,
            window=self.window,
        )
        self.training_env.env_method("set_frontier_bank", banks, self.prob)
        self._stats = stats
        took = time.time() - t0
        summary = " · ".join(
            f"{n} {s['states']}상태/{s['steps_mean']:.0f}스텝/{s['gates_mean']:.2f}게이트"
            for n, s in stats.items()
        )
        print(f"[frontier] 수집 @ {self.num_timesteps} steps ({took:.0f}s) — {summary}")

    def _on_training_start(self) -> None:
        self._collect()
        self._next = self.every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._collect()
            self._next = self.num_timesteps + self.every

        self.logger.record("frontier/prob", self.prob)
        for name, s in self._stats.items():
            # 수집 시점 성적이 "생존이 늘었는가" 의 지표다 — 학습 중 에피소드에는
            # 프런티어 시작이 섞여 있어 길이·게이트 수를 그대로 읽으면 안 된다.
            self.logger.record(f"collect_{name}/states", s["states"])
            self.logger.record(f"collect_{name}/steps_mean", s["steps_mean"])
            self.logger.record(f"collect_{name}/gates_mean", s["gates_mean"])
        return True


def snapshot_config(run_dir: Path, args: argparse.Namespace) -> None:
    """재현에 필요한 것 전부를 실행 디렉터리에 복사한다. 나중에 YAML을 고쳐도 이 실행은 남는다."""
    cfg_dir = run_dir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for src in (default_reward_path(), default_config_path(), *(Path(t) for t in args.track)):
        shutil.copy2(src, cfg_dir / src.name)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except subprocess.CalledProcessError:
        commit, dirty = "unknown", True

    (cfg_dir / "run.json").write_text(
        json.dumps(
            {**vars(args), "git_commit": commit, "git_dirty": dirty, "started": datetime.now().isoformat()},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def _saved_obs_dim(path: str) -> int:
    """체크포인트가 학습된 관측 차원. env 없이 읽어야 해서 PPO.load 를 env 없이 부른다."""
    return int(PPO.load(path, device="cpu").observation_space.shape[-1])


def _warm_start_expanded_obs(model: PPO, path: str, old_dim: int, new_dim: int) -> None:
    """관측 차원이 늘어난 뒤에도 이전 단계 가중치를 살린다.

    4단계에서 카메라 업틸트가 21번째 차원으로 추가되면서 3단계 체크포인트(20차원)를
    그대로는 못 싣는다. 첫 Linear 층의 입력 열만 늘어나므로, **기존 20열은 그대로 두고
    새 열만 0 으로** 둔다. 0 이면 새 입력이 출력에 기여하지 않아 t=0 시점 정책이 3단계와
    수치적으로 동일하다 — 랜덤 초기화하면 여기서 이미 다른 정책이라 워밍스타트가 무의미해진다.
    학습이 돌면서 그래디언트가 이 열을 0 에서 밀어낸다 (죽은 뉴런이 아니라 입력 가중치라
    영원히 0 에 머물지 않는다).

    나머지 층은 형상이 같으므로 그대로 복사한다.
    """
    old_sd = PPO.load(path, device="cpu").policy.state_dict()
    new_sd = model.policy.state_dict()

    expanded = []
    for k, new_w in new_sd.items():
        old_w = old_sd.get(k)
        if old_w is None:
            raise ValueError(f"체크포인트에 없는 파라미터: {k} — 신경망 구조가 다르다")
        if old_w.shape == new_w.shape:
            new_sd[k] = old_w.clone()
        elif old_w.ndim == 2 and old_w.shape[0] == new_w.shape[0] and old_w.shape[1] == old_dim:
            w = torch.zeros_like(new_w)
            w[:, :old_dim] = old_w
            new_sd[k] = w
            expanded.append(k)
        else:
            raise ValueError(f"확장할 수 없는 형상: {k} {tuple(old_w.shape)} -> {tuple(new_w.shape)}")

    if not expanded:
        raise ValueError(f"관측이 {old_dim}->{new_dim} 인데 확장된 입력층이 없다")
    model.policy.load_state_dict(new_sd)
    print(f"[train] 입력층 확장: {', '.join(expanded)}")


def _zero_obs_input_weights(model: PPO, dims: list[int], obs_dim: int) -> None:
    """워밍스타트한 가중치에서 **특정 관측 차원의 입력 열만** 0 으로 되돌린다.

    `_warm_start_expanded_obs` 의 "새 열은 0" 과 같은 기제인데 쓰는 상황이 다르다: 차원이
    늘어난 게 아니라 **이전 단계에서 그 차원이 상수였던** 경우다.

    4->5 가 그 경우다. 2~4단계 트랙은 게이트가 하나라 관측 16~19번(다음 게이트 상대 위치 3 +
    상대 yaw 1)이 **항상 정확히 0** 이었다 (실측: 40 에피소드 전 구간 절대값 최대 0.0).
    상수 입력에 붙은 가중치는 학습된 값이 아니라 신호를 한 번도 못 받은 잔여값이라, 5단계
    트랙에서 그 차원이 (6, 6, 0, 1.57) 로 뛰면 첫 층에 큰 상수 바이어스를 꽂는 것과 같다.
    실측으로 이게 4->5 붕괴의 절반이었다 (logs/warmstart_mask_circle_lap.txt, 8시드 결정론적):

        원본 그대로      보상 −15.3 · 50스텝 · 0게이트   <- 지금까지 "행동 불일치"로 적어둔 절벽
        16~19 만 0       보상 −13.4 · 183스텝 · 0게이트
        + 요 상대화      보상  +1.4 · 209스텝 · 1게이트  <- 정상 보상 프로파일

    0 으로 두면 t=0 정책이 이전 단계와 수치적으로 동일하고(그 차원이 0 이었으므로), 학습이
    돌면서 그래디언트가 열을 0 에서 밀어낸다 — 입력 가중치라 영원히 0 에 머물지 않는다.
    """
    bad = [d for d in dims if not 0 <= d < obs_dim]
    if bad:
        raise ValueError(f"관측 차원 범위를 벗어난 값: {bad} (0..{obs_dim - 1})")

    touched = []
    with torch.no_grad():
        for name, param in model.policy.named_parameters():
            if param.ndim == 2 and param.shape[1] == obs_dim:
                param[:, dims] = 0.0
                touched.append(name)
    if not touched:
        raise ValueError(f"입력 차원이 {obs_dim} 인 층을 못 찾았다 — 신경망 구조를 확인할 것")
    print(f"[train] 관측 {dims} 입력 가중치 0 초기화: {', '.join(touched)}")


def _set_log_std(model: PPO, rate: float, thrust: float | None) -> None:
    """탐색 노이즈를 **채널별로** 준다 — 추력만 올리고 각속도는 그대로 둔다 (P2).

    CTBR 액션은 `[c, ω_x, ω_y, ω_z]` 라 0번이 추력이다 (CLAUDE.md "제어 인터페이스").

    **왜 전 채널을 올리면 안 되는가.** 5c 혼합의 전제는 circle 앵커(+194.68 · 5랩)가
    호버 어트랙터를 60배 눌러 놓는 것인데, 그 앵커가 std 에 급격히 의존한다 — 실측
    det +194.8 → 0.05 에서 +85.7 → 0.135 에서 **+2.7** (logs/compare_paths_5c_preflight.txt).
    전 채널을 열면 **앵커 자체가 사라져** 노출을 주려다 혼합의 전제를 깬다. 각속도 노이즈는
    `p_rate`(유일한 제곱 항)와 `p_Δu` 를 통해 바닥 벌점도 가장 크게 올린다.

    **왜 추력 채널은 올려야 하는가.** 뱅크 구간의 필요 Δc 가 노이즈 반경 밖이면 그 구간은
    "기울기가 0인 구간" 과 똑같이 작동한다 (CLAUDE.md). 5c 의 −3.0(σ=0.0498) 기준 필요 Δc:
    circle 40-50° 0.19 = 3.9σ · kidney 40-50° **0.57 = 11.3σ** · 50-60° 1.13 = 22.6σ.
    닿지 않으므로 **스텝을 더 돌려도 안 된다.** σ ≥ 0.57/2 = 0.285 면 2σ 안에 들어오고,
    ln(0.285) = −1.255 → **−1.25 (σ=0.2865, Δc 0.57 = 1.99σ)**.

    교란 드릴(P1)이 그 구간을 **방문**하게 만들고, 이 노이즈가 그 구간에서 **다른 추력을
    시도**하게 만든다. 둘 중 하나만 있으면 안 된다 — 방문하지 않으면 노이즈가 쓰일 데가
    없고, 노이즈가 없으면 방문해도 같은 (틀린) 추력만 낸다.
    """
    with torch.no_grad():
        model.policy.log_std.fill_(rate)
        if thrust is not None:
            model.policy.log_std[0] = thrust
    std = model.policy.log_std.exp().detach().cpu().numpy()
    print(f"[train] log_std 채널별: 추력 {std[0]:.4f} / 각속도 {std[1:].mean():.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--run-name", type=str, default=None)
    # 두 개 이상 주면 **트랙 혼합**이 된다 (5c). 첫 번째가 기준 트랙(이미 날 줄 아는 쪽)이고
    # 나머지가 램프 대상이다 — TrackMixCurriculumCallback 참고.
    ap.add_argument("--track", type=str, nargs="+", default=[str(default_track_path())])
    ap.add_argument("--checkpoint-freq", type=int, default=100_000, help="총 스텝 기준")
    ap.add_argument("--n-steps", type=int, default=1024, help="env당 rollout 길이")
    ap.add_argument("--batch-size", type=int, default=2048)
    # γ=0.99 는 48Hz에서 유효 지평이 2초뿐이라 10초 에피소드를 끝까지 버티는 신호가 닿지 않는다.
    # 스텝당 벌점(≈0.2) > 추락(−10)을 한 스텝 미루는 이득((1−γ)·10=0.1) 이 되어
    # "빨리 죽는 게 국소 최적"이 된다. 0.999 면 지평 ≈20초로 에피소드 전체를 덮는다.
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    # SB3 기본값 0.0 은 std=1.0 — 액션 범위가 [-1,1] 인데 스텝마다 전 범위 노이즈가 섞인다.
    # 그러면 p_Δu 가 정책 평균과 무관하게 −0.08/스텝 바닥을 깔고, 481스텝이면 −40 으로
    # p_crash(−10)를 넘겨 "즉시 추락"이 최적해가 된다 (실측: 에피소드 길이 57→32 로 수렴).
    # exp(-2)≈0.135 로 시작해 탐색은 남기되 지터가 보상 구조를 뒤집지 않게 한다.
    ap.add_argument("--log-std-init", type=float, default=-2.0)
    # 추력 채널(0번)만 따로 주는 값. 근거는 `_set_log_std` 주석 — P1 드릴에서는 −1.25 다.
    # 안 주면 전 채널이 --log-std-init 으로 간다 (이전 동작과 동일).
    ap.add_argument("--log-std-thrust", type=float, default=None)
    ap.add_argument("--init-from", type=str, default=None, help="이전 단계 체크포인트에서 워밍스타트")
    # 워밍스타트 시 log_std 는 이전 단계 끝값(거의 0에 수렴)을 물려받는다. 새 항이 켜진
    # 단계에서는 그 좁은 분포로는 새 행동을 탐색하지 못해 이전 단계 해에 갇힌다.
    ap.add_argument("--reset-log-std", action="store_true", help="워밍스타트 시 log_std 를 다시 초기화")
    # 이전 단계에서 값이 상수였던 관측 차원의 입력 가중치를 0 으로 되돌린다.
    # 4->5 에서 `--zero-obs-dims 16 17 18 19` (다음 게이트 정보) — 근거는 함수 주석.
    ap.add_argument("--zero-obs-dims", type=int, nargs="+", default=None)
    ap.add_argument("--perturb-init", action="store_true", help="에피소드 시작 상태 랜덤화")
    # P1 뱅크 드릴의 램프 **상한**. 0 에서 시작해 성공률 게이팅으로 여기까지 올라간다
    # (BankPerturbCurriculumCallback). 60° 의 근거는 GateEnv._perturb_initial_state 주석 —
    # 천장 t2w·cos60° = 1.125 > 1 로 복구 가능한 최대 구간이고, 필요 z 여유 0.55m 가
    # 5b circle 의 관측 2번 실측 상한 0.674m 안에 들어가는 한계이기도 하다.
    ap.add_argument("--bank-perturb-deg", type=float, default=60.0)
    ap.add_argument("--z-bump", type=float, default=0.6, help="램프 상한에서의 시작 고도 가산 [m]")
    # 4회차 처방 (B) — **전방위 베어링 드릴** 램프 상한 [deg]. 에피소드 시작 기수를 ±이 값
    # 안에서 뽑아 목표 게이트가 드론 기준 임의 방위(뒤쪽 포함)에 오게 한다. 0 이면 끈다.
    # 뱅크 램프와 **독립 축**이다 (곱하지 않는다) — 요는 cos φ 에 안 들어가므로 뱅크 60° 와
    # 겹쳐도 천장 1.125 > 1 이 그대로이고 `--z-bump` 를 바꿀 필요가 없다. 근거는
    # GateEnv._perturb_initial_state 의 "4회차 처방 B" 절.
    ap.add_argument("--yaw-drill-deg", type=float, default=0.0)
    # 혼합에서 **앵커(기준) 트랙 개수**. `--track` 의 앞 n 개를 앵커로 본다. 4회차에서
    # circle 양방향을 둘 다 앵커로 둬야 해서 필요해졌다 (TrackMixCurriculumCallback 주석).
    ap.add_argument("--track-mix-anchors", type=int, default=1)
    # 트랙별 시작 env 슬롯 수. 생략하면 신규 트랙 1 env + 나머지를 앵커가 균등 분배.
    # 4회차 요청 비중은 `--track-mix 3 3 1 1` 이다 (기본값과 같지만 의도를 남긴다).
    ap.add_argument("--track-mix", type=int, nargs="+", default=None)
    # 5회차 처방 1 — **프런티어 리셋**. 여기 적은 트랙만 현재 정책의 생존 상태에서 다시
    # 시작한다. 앵커(circle·circle_cw)를 적지 않는 것이 요점이다 — 뱅크가 트랙별 사전이라
    # 키가 없으면 reset 이 난수를 뽑지도 않아 앵커 경로가 수치적으로 이전과 같다
    # (FrontierResetCallback 주석). 비우면 기능 전체가 꺼진다.
    ap.add_argument("--frontier-tracks", type=str, nargs="+", default=None)
    ap.add_argument("--frontier-prob", type=float, default=0.3, help="해당 트랙 에피소드 중 비율")
    ap.add_argument("--frontier-episodes", type=int, default=100, help="수집 롤아웃 수/트랙")
    ap.add_argument("--frontier-every", type=int, default=1_000_000, help="재수집 간격 [총 스텝]")
    ap.add_argument("--out", type=str, default="runs")
    args = ap.parse_args()

    name = args.run_name or datetime.now().strftime("%m%d_%H%M")
    run_dir = REPO_ROOT / args.out / f"stage{args.stage}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot_config(run_dir, args)

    set_random_seed(args.seed)
    tracks = [Path(t) for t in args.track]
    perturb = (
        InitPerturb(
            bank=np.deg2rad(args.bank_perturb_deg),
            z_bump=args.z_bump,
            yaw_drill=np.deg2rad(args.yaw_drill_deg),
        )
        if args.perturb_init
        else None
    )
    # env 는 전부 **기준 트랙**으로 만든다. 혼합이면 커리큘럼 콜백이 학습 시작 시점에 슬롯을
    # 배정한다 (set_track 은 reset 경계에서 적용되므로 배정받은 env 는 첫 에피소드만 기준
    # 트랙으로 돈다 — 8192스텝 버퍼에서 1441스텝 한 판이라 무시할 수 있다).
    env = make_vec_env(
        make_env(args.stage, tracks[0], perturb),
        n_envs=args.n_envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv if args.n_envs > 1 else None,
    )

    def fresh_model():
        return PPO(
            "MlpPolicy",
            env,
            seed=args.seed,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            gamma=args.gamma,
            ent_coef=args.ent_coef,
            policy_kwargs={"log_std_init": args.log_std_init},
            tensorboard_log=str(run_dir / "tb"),
            verbose=1,
        )

    if args.init_from:
        old_dim = _saved_obs_dim(args.init_from)
        new_dim = int(env.observation_space.shape[-1])
        if old_dim == new_dim:
            # 보통 경로: 단계가 바뀌어도 관측이 같다 (보상 항만 켜진다) — 가중치가 그대로 맞는다.
            model = PPO.load(
                args.init_from,
                env=env,
                device="cpu",
                tensorboard_log=str(run_dir / "tb"),
                gamma=args.gamma,
                ent_coef=args.ent_coef,
            )
        else:
            model = fresh_model()
            _warm_start_expanded_obs(model, args.init_from, old_dim, new_dim)
            print(f"[train] obs {old_dim} -> {new_dim}: 입력층 확장 (새 열 0 초기화)")
        model.set_random_seed(args.seed)
        if args.zero_obs_dims:
            _zero_obs_input_weights(model, list(args.zero_obs_dims), new_dim)
        if args.reset_log_std:
            _set_log_std(model, args.log_std_init, args.log_std_thrust)
        print(f"[train] warm start from {args.init_from}")
    else:
        model = fresh_model()
        # fresh 경로는 policy_kwargs 로 스칼라가 이미 들어갔다. 채널별 값은 그 위에 덮는다.
        if args.log_std_thrust is not None:
            _set_log_std(model, args.log_std_init, args.log_std_thrust)

    callbacks = [
        CheckpointCallback(
            save_freq=max(args.checkpoint_freq // args.n_envs, 1),  # per-env 호출 기준
            save_path=str(run_dir / "checkpoints"),
            name_prefix=f"stage{args.stage}",
        ),
        RewardTermsCallback(),
    ]
    # 방위각 상한이 있는 트랙(4단계 선회 드릴)에서만 커리큘럼을 붙인다. 트랙 YAML 이
    # 단일 출처라 스크립트 인자로 난이도를 따로 주지 않는다.
    ceil_deg = Track.from_yaml(tracks[0]).bearing_max_deg
    if ceil_deg is not None:
        callbacks.append(BearingCurriculumCallback(ceil_deg))
        print(f"[train] 방위각 커리큘럼: 0° -> {ceil_deg:.0f}° (성공률 게이팅)")
    # 교란이 켜졌을 때만 뱅크 램프를 붙인다. 안 붙이면 env 가 상한을 그대로 쓰므로
    # (평가·재생과 같은 규약) 첫 에피소드부터 60° 절벽이 된다 — 콜백이 0 으로 내려놓는다.
    if perturb is not None and args.bank_perturb_deg > 0:
        callbacks.append(BankPerturbCurriculumCallback(args.bank_perturb_deg))
        print(f"[train] 뱅크 교란 커리큘럼: 0° -> {args.bank_perturb_deg:.0f}° (생존률 게이팅)")
    # 요 드릴도 같은 이유로 0 에서 시작해야 한다 (env 기본값은 상한이다).
    if perturb is not None and args.yaw_drill_deg > 0:
        callbacks.append(YawDrillCurriculumCallback(args.yaw_drill_deg))
        print(f"[train] 전방위 베어링 드릴: 0° -> {args.yaw_drill_deg:.0f}° (게이트 통과 게이팅)")
    if len(tracks) > 1:
        callbacks.append(
            TrackMixCurriculumCallback(
                tracks,
                args.n_envs,
                n_anchors=args.track_mix_anchors,
                start_counts=args.track_mix,
            )
        )
        # 전체 평균은 circle 이 가리므로 트랙별 지표가 없으면 5c 는 사실상 관측 불가다.
        callbacks.append(PerTrackStatsCallback())
        n_a = args.track_mix_anchors
        print(f"[train] 트랙 혼합: 앵커 {[t.stem for t in tracks[:n_a]]} + "
              f"램프 {[t.stem for t in tracks[n_a:]]}")
    if args.frontier_tracks and args.frontier_prob > 0:
        ft = [Path(t) for t in args.frontier_tracks]
        unknown = {p.stem for p in ft} - {t.stem for t in tracks}
        if unknown:
            # 뱅크는 트랙 이름(YAML stem)으로 조회되므로 학습에 없는 트랙을 주면 **조용히**
            # 아무 일도 안 일어난다. 처방이 꺼진 채 8M 을 도는 것이 가장 나쁜 실패다.
            raise SystemExit(f"--frontier-tracks 가 --track 에 없다: {sorted(unknown)}")
        callbacks.append(
            FrontierResetCallback(
                ft,
                args.stage,
                prob=args.frontier_prob,
                episodes=args.frontier_episodes,
                every=args.frontier_every,
            )
        )
        print(f"[train] 프런티어 리셋: {[p.stem for p in ft]} {args.frontier_prob:.0%} · "
              f"{args.frontier_episodes} 에피소드 수집 / {args.frontier_every:,} 스텝")

    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)
    model.save(str(run_dir / "final_model"))
    env.close()
    print(f"[train] saved -> {run_dir}")


if __name__ == "__main__":
    main()
