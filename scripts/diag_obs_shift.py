"""단계 전환 전 관측 분포 점검 — "이전 단계에서 상수였는데 다음 단계에서 변하는 차원" 찾기.

CLAUDE.md "그 절벽의 원인은 행동이 아니라 관측 인코딩이었다" 의 일반 규칙을 도구로 만든 것이다.
워밍스타트 유효 조건("초기 분포에서 정상 보상")을 **관측 쪽에서** 보는 검사다 — 행동이 전이돼도
관측이 분포 밖이면 정책은 학습한 함수를 **외삽 구간에서** 평가하게 되고, 그 출력은 행동 전이와
무관하다.

왜 평균·표준편차가 아니라 **min/max** 인가: 상수 차원을 찾는 검사이고, 상수 입력에 붙은
가중치는 "학습된 값" 이 아니라 **신호를 한 번도 못 받은 잔여값**이다. 그 차원이 다음 단계에서
움직이면 첫 층에 큰 상수 바이어스를 꽂는 것과 같다 (`train_stage1._zero_obs_input_weights`).
폭이 0 인지 아닌지가 문제라 극값으로 봐야 한다.

**게이트별로도 쪼갠다.** 전체 min/max 는 게이트를 뭉개므로, "마지막 게이트에서만 상수" 같은
국소 퇴화를 놓친다. 5a→5b 가 정확히 그 경우다 — `loop: false` 에서 마지막 게이트는 다음
게이트가 없어 관측 16~19 가 0 이지만, `loop: true` 에서는 그 자리가 되감겨 0번 게이트가 된다.

사용:
    # 5a(circle_lap, loop:false) -> 5b(circle, loop:true)
    python scripts/diag_obs_shift.py --model runs/stage5_5a_relyaw/final_model.zip --stage 5 \\
        --from-track trackb/config/tracks/circle_lap.yaml \\
        --to-track   trackb/config/tracks/circle.yaml --episodes 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackb.envs.gate_env import GateEnv  # noqa: E402
from trackb.envs.policy_repeat import PolicyRepeatWrapper  # noqa: E402

# 관측 21차원의 이름. `GateEnv._build_observation` 의 concatenate 순서와 같아야 한다.
OBS_NAMES = [
    "p_gi.x", "p_gi.y", "p_gi.z",
    "v_gi.x", "v_gi.y", "v_gi.z",
    "Φ.roll", "Φ.pitch", "Φ.yaw_rel",
    "Ω.x", "Ω.y", "Ω.z",
    "ω.c", "ω.wx", "ω.wy", "ω.wz",
    "next.x", "next.y", "next.z", "next.ψ",
    "uptilt",
]


def collect(model, track: str, stage: int, seeds: range) -> tuple[np.ndarray, dict]:
    """에피소드를 돌며 관측을 전부 모은다. (obs 배열, 게이트 인덱스별 obs) 를 돌려준다.

    게이트 인덱스는 **그 관측을 만들 때의 목표 게이트**다 (`info["gate_idx"]` 는 스텝 뒤
    값이라 한 칸 밀린다 — 여기서는 env 내부 상태를 스텝 **전에** 읽는다).
    """
    env = PolicyRepeatWrapper(GateEnv(gui=False, curriculum_stage=stage, track=track))
    inner = env.unwrapped
    rows: list[np.ndarray] = []
    lap0: list[np.ndarray] = []
    by_gate: dict[int, list[np.ndarray]] = {}
    summary = {"steps": [], "gates": [], "laps": [], "reasons": []}

    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        steps = gates = 0
        while True:
            idx = int(inner._gate_idx)  # 이 obs 가 어느 게이트를 목표로 한 것인지
            lap = int(inner._laps)
            flat = np.asarray(obs, dtype=float).reshape(-1)
            rows.append(flat)
            # **랩 0 만 모은다.** 랩 1 이후는 이미 되감기를 겪은 뒤의 상태라, 거기서 관측이
            # 벌어지는 건 원인이 아니라 결과다 (추락 중의 Ω 10 rad/s 가 표를 뒤덮는다).
            # 우리가 물어야 하는 것은 "되감기 **직전까지** 가 분포 안인가" 다.
            if lap == 0:
                by_gate.setdefault(idx, []).append(flat)
                lap0.append(flat)

            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            steps += 1
            gates += int(info.get("gate_passed", False))
            if term or trunc:
                summary["steps"].append(steps)
                summary["gates"].append(gates)
                summary["laps"].append(int(info.get("laps", 0)))
                summary["reasons"].append(str(info.get("termination", "unknown")))
                break

    env.close()
    return np.array(lap0), {"by_gate": by_gate, "all": np.array(rows), **summary}


def _ranges(rows: np.ndarray) -> np.ndarray:
    """(n_dim, 2) 의 [min, max]."""
    return np.column_stack([rows.min(axis=0), rows.max(axis=0)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", type=int, default=5)
    ap.add_argument("--from-track", required=True, help="이전 단계 트랙 (학습 분포)")
    ap.add_argument("--to-track", required=True, help="다음 단계 트랙 (초기 분포)")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=100)
    # "상수" 판정 폭. 부동소수 잡음 위, 의미 있는 변화 아래.
    ap.add_argument("--flat-eps", type=float, default=1e-6)
    # 이전 범위의 폭 대비 몇 %를 넘게 벗어나야 "분포 밖" 으로 볼 것인가.
    ap.add_argument("--out-frac", type=float, default=0.10)
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    seeds = range(args.seed, args.seed + args.episodes)

    print(f"[from] {args.from_track}")
    src, src_info = collect(model, args.from_track, args.stage, seeds)
    print(f"[to]   {args.to_track}")
    dst, dst_info = collect(model, args.to_track, args.stage, seeds)

    for tag, info in (("from", src_info), ("to", dst_info)):
        print(
            f"  {tag}: 스텝 {np.mean(info['steps']):.0f} · 게이트 {np.mean(info['gates']):.2f} · "
            f"랩 {np.mean(info['laps']):.2f} · 사유 "
            + ", ".join(f"{r}×{info['reasons'].count(r)}" for r in sorted(set(info["reasons"])))
        )

    sr, dr = _ranges(src), _ranges(dst)
    print(f"\n{'dim':>3} {'이름':<10} {'이전 [min, max]':>24} {'다음 [min, max]':>24}  판정")
    flagged = []
    for i, name in enumerate(OBS_NAMES):
        src_w = sr[i, 1] - sr[i, 0]
        # 다음 단계의 값이 이전 범위 밖으로 얼마나 나가는가 (0 이면 완전히 안쪽).
        out = max(sr[i, 0] - dr[i, 0], dr[i, 1] - sr[i, 1], 0.0)
        # "밖으로" 판정에는 **상대 허용치**를 쓴다. 절대 1e-6 으로 보면 PyBullet 롤아웃이
        # 완전 결정론적이지 않아(CLAUDE.md) 생기는 ±0.01 수준의 흔들림까지 전부 걸려서,
        # 진짜 분포 이동과 잡음이 같은 줄로 보인다. 상수 판정(폭 0)만 절대값으로 본다.
        tol = max(args.flat_eps, args.out_frac * src_w)
        if src_w <= args.flat_eps and (dr[i, 1] - dr[i, 0]) > args.flat_eps:
            verdict, flag = "★ 상수 → 변수", True
        elif out > tol:
            verdict, flag = f"★ 밖으로 {out:+.3f} (폭의 {100 * out / max(src_w, 1e-9):.0f}%)", True
        elif out > args.flat_eps:
            verdict, flag = f"· {out:+.3f} (잡음 수준)", False
        else:
            verdict, flag = "", False
        if flag:
            flagged.append(i)
        print(
            f"{i:>3} {name:<10} [{sr[i,0]:+8.3f}, {sr[i,1]:+8.3f}] "
            f"[{dr[i,0]:+8.3f}, {dr[i,1]:+8.3f}]  {verdict}"
        )

    # 게이트별 — 전체 min/max 는 게이트를 뭉개므로 "그 게이트에서만" 퇴화한 차원을 놓친다.
    #
    # **폭(max−min)만 보면 안 된다.** 16~19 는 모든 게이트에서 폭이 0 인데 값이 게이트마다
    # 다르다 (0~2 번은 (6,6,0,1.57), 3 번은 0). 폭 기준으로는 "전부 상수" 라 아무것도 안
    # 걸리고, 정작 문제인 **되감기 지점의 값 불일치**가 표에서 사라진다. 그래서 값 범위를
    # 찍고, **게이트마다 상수인데 그 상수가 서로 다른** 차원을 따로 표시한다.
    gates = sorted(set(src_info["by_gate"]) | set(dst_info["by_gate"]))
    print("\n[게이트별 · 랩 0] 목표 게이트별 관측 범위. 폭 0 인데 게이트마다 값이 다르면 ★")
    print(f"{'':>15}" + "".join(f"{'from g%d' % g:>17}{'to g%d' % g:>17}" for g in gates))
    for i, name in enumerate(OBS_NAMES):
        cells, widths, consts = "", [], []
        for g in gates:
            for info in (src_info, dst_info):
                block = info["by_gate"].get(g)
                if block is None:
                    cells += f"{'—':>17}"
                    continue
                arr = np.array(block)[:, i]
                lo, hi = float(arr.min()), float(arr.max())
                cells += f"{('[%+.2f,%+.2f]' % (lo, hi)):>17}"
                widths.append(hi - lo)
                consts.append(lo)
        if not widths:
            continue
        flat_everywhere = max(widths) <= args.flat_eps
        split = flat_everywhere and (max(consts) - min(consts) > args.flat_eps)
        if split or (min(widths) <= args.flat_eps < max(widths)):
            print(f"{i:>3} {name:<10}{'★' if split else ' '}" + cells)

    if flagged:
        print(f"\n→ 처리 필요한 차원: {' '.join(str(d) for d in flagged)}")
        print("   (--zero-obs-dims 로 그 열을 0 으로 되돌리거나, 인코딩을 상대화한다)")
    else:
        print("\n→ 분포 밖으로 나가는 차원 없음.")


if __name__ == "__main__":
    main()
