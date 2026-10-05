"""프런티어 리셋 분포 수집 (5회차 처방 1).

**현재 정책이 실제로 살아서 지나간 상태**를 모아 초기 분포로 되돌려 쓴다. 4회차가
실패한 이유가 수집이 아니라 합성이었다는 것이 출발점이다 — 요 드릴은 "게이트가 뒤에
있다" 는 **방위**만 맞춘 유사 상황이었고, 실제 사망 상태와 속도·거리 축에서 겹침이
0% 였다 (`diag_frontier_gap.py`). 그래서 축을 골라 합성하지 않고 상태를 그대로 쓴다.

**무엇을 모으는가 — "생존 구간" 이다.**
실패로 끝난 에피소드의 **마지막 `--tail-drop` 스텝은 버린다.** 그 구간은 이미 붕괴가
시작된 상태라, 거기서 시작하면 어떤 행동을 해도 죽는다 — critic 이 −10 으로 평탄하게
학습해 둔 바로 그 구간이고 (CLAUDE.md "critic 이 이미 손실 처리한 구간"), 초기 분포에
넣어도 advantage 가 안 생긴다. 우리가 원하는 것은 **아직 살아 있는 마지막 상태** =
프런티어다. 거기서 시작하면 그 뒤가 전부 새 리턴 표본이 된다.

**전환 직후 ±2초를 과표집한다** (`--window` · `--window-weight`). 죽는 지점이 게이트
전환 직후이기 때문이다 (CLAUDE.md "P1+P2 결과 — 미달의 원인": 붕괴가 통과 직후에
시작하고 `V` 가 그때부터 평탄해진다).

**"생존이 늘면 리셋 분포도 앞으로 밀기" 는 자동이다.** 재수집을 현재 정책으로 하므로,
정책이 더 멀리 가면 수집되는 상태도 그만큼 뒤쪽 구간이 된다. 별도의 스케줄이 필요 없고,
그래서 **밀리는 양이 실력에 묶인다** (스텝 수에 묶이면 4단계 램프에서 겪은 "범위가
실력을 앞질러 붕괴" 가 재현된다 — CLAUDE.md "램프 기준을 스텝 수가 아니라 성공률로").

사용 (단독 확인):
    python scripts/frontier_collect.py --model runs/stage5_turndir/final_model.zip \\
        --track trackb/config/tracks/kidney.yaml trackb/config/tracks/figure8.yaml \\
        --episodes 100 --out logs/frontier_bank.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackb.envs.gate_env import FRONTIER_DIM, GateEnv  # noqa: E402
from trackb.envs.policy_repeat import PolicyRepeatWrapper  # noqa: E402

# 실패 종료 — 이 사유로 끝난 에피소드만 꼬리를 버린다. timeout/success 는 붕괴가 아니다.
FAILURES = ("crash", "out_of_bounds", "reverse_pass")


def collect_track(
    model: PPO,
    track: str,
    stage: int,
    episodes: int,
    seed0: int = 0,
    tail_drop: int = 48,
    window: int = 96,
    window_weight: int = 3,
    cap: int = 6000,
    deterministic: bool = False,
) -> tuple[np.ndarray, dict]:
    """한 트랙의 프런티어 뱅크와 수집 통계.

    **정책 노이즈를 켠 채 모은다** (`deterministic=False`). 리셋 분포로 되돌려 쓸
    상태는 학습 중 실제로 방문하는 상태여야 하고, 학습은 노이즈를 켠 채 돈다.
    결정론적으로 모으면 궤적 한 줄만 나와서 뱅크가 사실상 한 경로가 된다.

    상태는 **step 직후에, 그 step 에 쓴 액션과 함께** 적는다. 관측 12~15 가 "마지막으로
    적용한 액션" 이라 그 쌍이 맞아야 복원된 관측이 비행 중 관측과 같아진다 — 액션을
    한 칸 밀려 적으면 조용히 off-distribution 이 된다.
    """
    env = PolicyRepeatWrapper(GateEnv(gui=False, curriculum_stage=stage, track=track))
    inner = env.unwrapped

    rows: list[np.ndarray] = []
    lengths: list[int] = []
    gate_counts: list[int] = []
    reasons: list[str] = []

    for seed in range(seed0, seed0 + episodes):
        obs, _ = env.reset(seed=seed)
        states: list[np.ndarray] = []
        gates: list[int] = []
        while True:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, term, trunc, info = env.step(action)
            states.append(inner.frontier_state(action))
            gates.append(int(inner._gate_idx))
            if term or trunc:
                break

        reason = str(info.get("termination", "unknown"))
        lengths.append(len(states))
        gate_counts.append(sum(1 for i in range(1, len(gates)) if gates[i] != gates[i - 1]))
        reasons.append(reason)

        keep = len(states) - tail_drop if reason in FAILURES else len(states)
        if keep <= 0:
            continue
        # 전환 직후 ±window 를 과표집한다 (죽는 지점이 거기다). 가중은 복제로 준다 —
        # 뱅크는 균등 추첨되므로 복제 횟수가 곧 확률이다.
        trs = [i for i in range(1, len(gates)) if gates[i] != gates[i - 1]]
        for i in range(keep):
            weight = window_weight if any(abs(i - t) <= window for t in trs) else 1
            rows.extend([states[i]] * weight)

    env.close()

    bank = (
        np.asarray(rows, dtype=np.float32).reshape(-1, FRONTIER_DIM)
        if rows
        else np.empty((0, FRONTIER_DIM), dtype=np.float32)
    )
    if cap and len(bank) > cap:
        # 균등 추첨이라 과표집 가중은 그대로 보존된다 (복제본이 같은 확률로 뽑힌다).
        idx = np.random.default_rng(seed0).choice(len(bank), size=cap, replace=False)
        bank = bank[np.sort(idx)]

    stats = {
        "states": int(len(bank)),
        "steps_mean": float(np.mean(lengths)) if lengths else 0.0,
        "gates_mean": float(np.mean(gate_counts)) if gate_counts else 0.0,
        "reasons": {r: reasons.count(r) / len(reasons) for r in sorted(set(reasons))},
    }
    return bank, stats


def collect_bank(
    model: PPO,
    tracks: list[str | Path],
    stage: int,
    episodes: int,
    **kwargs,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """트랙 이름 -> 뱅크. 이름은 YAML stem 이다 (`GateEnv.TRACK_NAME` 과 같은 키)."""
    banks: dict[str, np.ndarray] = {}
    stats: dict[str, dict] = {}
    for track in tracks:
        name = Path(track).stem
        banks[name], stats[name] = collect_track(model, str(track), stage, episodes, **kwargs)
    return banks, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--track", nargs="+", required=True)
    ap.add_argument("--stage", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--tail-drop", type=int, default=48, help="실패 에피소드에서 버릴 꼬리 [스텝]")
    ap.add_argument("--window", type=int, default=96, help="전환 전후 과표집 창 [스텝]")
    ap.add_argument("--window-weight", type=int, default=3)
    ap.add_argument("--cap", type=int, default=6000, help="트랙당 최대 상태 수")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    banks, stats = collect_bank(
        model,
        args.track,
        args.stage,
        args.episodes,
        seed0=args.seed0,
        tail_drop=args.tail_drop,
        window=args.window,
        window_weight=args.window_weight,
        cap=args.cap,
    )

    print(f"\n==== 프런티어 수집 · {args.episodes} 에피소드/트랙 ====")
    for name, s in stats.items():
        print(
            f"{name:<10} 상태 {s['states']:>6}  평균 {s['steps_mean']:>7.1f}스텝  "
            f"게이트 {s['gates_mean']:>5.2f}  {s['reasons']}"
        )
        bank = banks[name]
        if len(bank):
            speed = np.linalg.norm(bank[:, 7:10], axis=1)
            lo, hi = np.percentile(speed, [5, 95])
            print(
                f"{'':<10} 속도 5~95% {lo:.2f}~{hi:.2f} m/s · z 5~95% "
                f"{np.percentile(bank[:, 2], 5):.2f}~{np.percentile(bank[:, 2], 95):.2f} m · "
                f"게이트 인덱스 분포 {np.bincount(bank[:, 13].astype(int)).tolist()}"
            )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, **banks)
        print(f"\n저장 -> {args.out}")


if __name__ == "__main__":
    main()
