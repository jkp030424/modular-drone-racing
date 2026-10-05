"""5회차 사전 확인 — **요 드릴 초기 분포가 죽던 전환 상태를 덮는가.**

4회차는 "전환 부호" 를 노출했고 `circle_cw` 는 0 → 4.25랩으로 열렸는데 kidney g1→g2 ·
figure8 g2→g3 은 생존 0% 가 불변이었다 (CLAUDE.md "4회차 결과"). 가설은 **노출한 것이
부호뿐이었다** — 거울상은 부호만 다른 같은 기하라 그걸로 충분했지만, 두 전환에는
**속도·거리가 결합**돼 있다.

그 가설을 재는 방법이 이것이다. 두 분포를 같은 축에 세운다:

  - **전환 직후 30스텝** — 정책이 실제로 죽는 상태 구간
  - **요 드릴 초기 분포** — 그 구간을 덮으라고 넣은 교란 (뱅크 60° · 요 180°)

**축은 네 개다** (사용자 지정): 속도 · 목표 게이트까지 거리 · 게이트 방위 · 고도.
방위·고도는 드릴이 직접 건드리는 축이고, **속도·거리는 건드리지 않는 축**이다.
그래서 판정은 이렇게 된다 — 방위·고도는 겹치고 속도·거리가 벗어나 있으면, 드릴은
**유사 상황만 공급했고 실전 전환은 공급하지 못한 것**이다 (= 5회차 프런티어 리셋의 근거).

겹침은 **구간 겹침 비율**로 센다. 전환 직후 표본 각각이 드릴 분포의 [5, 95] 퍼센타일
안에 들어가는 비율이다. 평균만 비교하면 안 된다 — 분포 폭이 다를 수 있다.

사용:
    python scripts/diag_frontier_gap.py --model runs/stage5_turndir/final_model.zip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from trackb.envs.gate_env import GateEnv, InitPerturb  # noqa: E402
from trackb.envs.policy_repeat import PolicyRepeatWrapper  # noqa: E402

from diag_transition_window import rollout, transitions  # noqa: E402

TRACK_DIR = Path(__file__).resolve().parents[1] / "trackb" / "config" / "tracks"

WATCH = [("kidney", "g1->g2"), ("figure8", "g2->g3")]
AFTER = 30  # 전환 직후 몇 스텝을 볼 것인가
AXES = ["속도[m/s]", "게이트거리[m]", "방위[deg]", "고도[m]"]


def _axes_from_obs(obs: np.ndarray, z: float) -> tuple[float, float, float, float]:
    """관측에서 네 축을 뽑는다.

    관측 0~2 = 목표 게이트 로컬 기준 기체 위치, 3~5 = 같은 기준 속도, 8 = 게이트 기준
    상대 요다.

    **방위는 반드시 기수 기준으로 내야 한다.** 게이트 좌표계에서 게이트를 보는 각
    `atan2(−p_gi.y, −p_gi.x)` 만 쓰면 그 값은 **위치만의 함수**라 요 드릴이 무엇을 했는지
    전혀 반영하지 않는다 (실측으로 걸렸다 — 드릴 180° 인데 그 식의 최대값이 35.3° 였다).
    드릴이 랜덤화하는 것은 기수이므로, 게이트 방향에서 기수(관측 8)를 빼야 한다.
    그러면 "게이트가 기체 뒤에 있다" = |방위| → 180° 가 되어 드릴 램프와 같은 축이 된다.
    """
    p_gi = np.asarray(obs[0:3], dtype=float)
    v_gi = np.asarray(obs[3:6], dtype=float)
    speed = float(np.linalg.norm(v_gi))
    dist = float(np.linalg.norm(p_gi))
    to_gate = float(np.arctan2(-p_gi[1], -p_gi[0]))
    bearing = float(np.degrees(np.arctan2(np.sin(to_gate - obs[8]), np.cos(to_gate - obs[8]))))
    return speed, dist, abs(bearing), z


def _after_transition(episodes, label: str) -> np.ndarray:
    """전환 직후 1~AFTER 스텝의 네 축. 행 = 표본."""
    out = []
    for ep in episodes:
        rows = ep["rows"]
        hit = [i for i, lab in transitions(rows) if lab == label]
        if not hit:
            continue
        i = hit[0]
        for o in range(1, AFTER + 1):
            if i + o < len(rows):
                r = rows[i + o]
                out.append(_axes_from_obs(r["obs"], r["z"]))
    return np.array(out) if out else np.empty((0, 4))


def _drill_initial(track: str, stage: int, n: int, bank_deg: float, yaw_deg: float) -> np.ndarray:
    """요 드릴 초기 분포의 네 축. 램프는 상한에 둔다 (4회차가 실제로 돈 지점)."""
    perturb = InitPerturb(bank=np.deg2rad(bank_deg), yaw_drill=np.deg2rad(yaw_deg))
    env = PolicyRepeatWrapper(
        GateEnv(gui=False, curriculum_stage=stage, track=track, init_perturb=perturb)
    )
    inner = env.unwrapped
    inner.set_bank_perturb_deg(bank_deg)
    inner.set_yaw_drill_deg(yaw_deg)
    out = []
    for seed in range(5000, 5000 + n):
        obs, _ = env.reset(seed=seed)
        raw = np.asarray(obs, dtype=float).reshape(-1)
        out.append(_axes_from_obs(raw, float(inner.pos[0, 2])))
    env.close()
    return np.array(out)


def _row(name: str, a: np.ndarray) -> str:
    if len(a) == 0:
        return f"{name:<16} {'— 표본 없음':>48}"
    lo, med, hi = np.percentile(a, [5, 50, 95])
    return f"{name:<16} {a.min():>8.2f} {lo:>8.2f} {med:>8.2f} {hi:>8.2f} {a.max():>8.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--drill-samples", type=int, default=400)
    ap.add_argument("--bank-deg", type=float, default=60.0)
    ap.add_argument("--yaw-deg", type=float, default=180.0)
    # 전환에 **도달하는** 체크포인트를 골라야 한다 — 8M 최종은 kidney 게이트 1.00 이라
    # g1→g2 표본이 0 이다 (6M 은 도달 100%). 트랙마다 다른 모델을 쓸 수 있게 둔다.
    ap.add_argument("--only", choices=[n for n, _ in WATCH], default=None)
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    seeds = range(args.seed0, args.seed0 + args.episodes)

    print(f"\n==== 전환 직후 +1~+{AFTER}스텝  대  요 드릴 초기 분포 ====")
    print(f"모델 {Path(args.model).stem} · {args.episodes} 에피소드 · "
          f"드릴 {args.drill_samples} 시드 (뱅크 {args.bank_deg:.0f}° · 요 {args.yaw_deg:.0f}°)")

    for name, label in WATCH:
        if args.only and name != args.only:
            continue
        track = str(TRACK_DIR / f"{name}.yaml")
        eps, _ = rollout(model, track, args.stage, seeds)
        post = _after_transition(eps, label)
        drill = _drill_initial(track, args.stage, args.drill_samples, args.bank_deg, args.yaw_deg)

        print(f"\n--- {name} {label}  (전환 직후 표본 {len(post)}) ---")
        print(f"{'축':<16} {'최소':>8} {'5%':>8} {'중앙':>8} {'95%':>8} {'최대':>8}   겹침")
        for k, axis in enumerate(AXES):
            if len(post) == 0:
                print(f"{axis:<16}  — 전환 미도달")
                continue
            d = drill[:, k]
            lo, hi = np.percentile(d, [5, 95])
            cover = float(np.mean((post[:, k] >= lo) & (post[:, k] <= hi)))
            mark = "✅" if cover >= 0.5 else ("△" if cover >= 0.1 else "★ 벗어남")
            print(f"{'  전환후 ' + axis:<16} " + _row("", post[:, k])[16:]
                  + f"  {cover:>5.0%} {mark}")
            print(f"{'  드릴   ' + axis:<16} " + _row("", d)[16:])
    print()


if __name__ == "__main__":
    main()
