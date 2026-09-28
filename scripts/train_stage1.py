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


def make_env(stage: int, track: Path, perturb: InitPerturb | None):
    """정책 주기(48Hz)로 보이는 환경 하나. 보상 적산 경계는 래퍼가 정한다.

    Monitor(ep_rew_mean/ep_len_mean 집계)와 인덱스별 시드는 make_vec_env 가 붙인다.
    """

    def _init():
        return PolicyRepeatWrapper(
            GateEnv(gui=False, curriculum_stage=stage, track=track, init_perturb=perturb)
        )

    return _init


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


def snapshot_config(run_dir: Path, args: argparse.Namespace) -> None:
    """재현에 필요한 것 전부를 실행 디렉터리에 복사한다. 나중에 YAML을 고쳐도 이 실행은 남는다."""
    cfg_dir = run_dir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for src in (default_reward_path(), default_config_path(), Path(args.track)):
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--track", type=str, default=str(default_track_path()))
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
    ap.add_argument("--init-from", type=str, default=None, help="이전 단계 체크포인트에서 워밍스타트")
    # 워밍스타트 시 log_std 는 이전 단계 끝값(거의 0에 수렴)을 물려받는다. 새 항이 켜진
    # 단계에서는 그 좁은 분포로는 새 행동을 탐색하지 못해 이전 단계 해에 갇힌다.
    ap.add_argument("--reset-log-std", action="store_true", help="워밍스타트 시 log_std 를 다시 초기화")
    # 이전 단계에서 값이 상수였던 관측 차원의 입력 가중치를 0 으로 되돌린다.
    # 4->5 에서 `--zero-obs-dims 16 17 18 19` (다음 게이트 정보) — 근거는 함수 주석.
    ap.add_argument("--zero-obs-dims", type=int, nargs="+", default=None)
    ap.add_argument("--perturb-init", action="store_true", help="에피소드 시작 상태 랜덤화")
    ap.add_argument("--out", type=str, default="runs")
    args = ap.parse_args()

    name = args.run_name or datetime.now().strftime("%m%d_%H%M")
    run_dir = REPO_ROOT / args.out / f"stage{args.stage}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot_config(run_dir, args)

    set_random_seed(args.seed)
    env = make_vec_env(
        make_env(args.stage, Path(args.track), InitPerturb() if args.perturb_init else None),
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
            with torch.no_grad():
                model.policy.log_std.fill_(args.log_std_init)
        std = float(model.policy.log_std.exp().mean())
        print(f"[train] warm start from {args.init_from} (std={std:.4f})")
    else:
        model = fresh_model()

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
    ceil_deg = Track.from_yaml(args.track).bearing_max_deg
    if ceil_deg is not None:
        callbacks.append(BearingCurriculumCallback(ceil_deg))
        print(f"[train] 방위각 커리큘럼: 0° -> {ceil_deg:.0f}° (성공률 게이팅)")

    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)
    model.save(str(run_dir / "final_model"))
    env.close()
    print(f"[train] saved -> {run_dir}")


if __name__ == "__main__":
    main()
