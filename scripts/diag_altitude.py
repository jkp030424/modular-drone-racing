"""고도 손실 진단 — "선회 뱅크에서 T·cosφ < mg 가 되는가" 를 실측으로 가른다.

5c 정책이 kidney·figure8 에서 게이트 프레임이 아니라 **지면**에 닿아 끝난다. 가설은
"뱅크를 주면서 추력을 안 올려 수직 성분이 무게보다 작아진다" 인데, 그 문장은 두 개의
서로 다른 원인을 가린다:

  (A) **추력 여유가 있는데 안 올린다** → 학습/신용할당 문제. 정책이 고칠 수 있다.
  (B) **이미 포화라 못 올린다** → 속도 문제. 코너 진입 속도가 너무 빨라서 필요 뱅크가
      절대 한계(t2w=2.25 → 63.6°)를 넘은 것이고, 처방은 고도가 아니라 감속이다.

둘의 처방이 정반대라 **먼저 갈라야 한다.** 가르는 값은 `thrust_margin` 이다:

    margin = T_cmd·cosφ / mg      (1.0 = 고도 유지, <1 = 하강)
    ceiling = t2w·cosφ            (그 뱅크에서 낼 수 있는 margin 의 최대값)

`ceiling` 이 1 보다 작으면 (B) — 어떤 추력을 줘도 못 버틴다. `ceiling > 1` 인데
`margin < 1` 이면 (A) — 여유를 두고도 안 올린 것이다.

**신용 할당은 가치함수로 본다.** "고도가 떨어지는 0.75초 동안 보상이 정상이었으니
신용 할당이 어려웠다" 는 추측은 γ 만 보면 반박된다 (γ=0.999 · 48Hz 라 36 스텝 뒤의
−10 은 −9.65 로 거의 안 깎인다). 진짜로 물어야 하는 것은 **정책의 critic 이 그 추락을
예측하고 있었는가** 다. V(s) 가 충돌 직전까지 평평하다가 마지막에 떨어지면, 그 구간의
advantage 가 0 이라 "여기서 뱅크를 줄여라" 라는 기울기가 애초에 없다.

사용:
    python scripts/diag_altitude.py --model runs/stage5_5c_mix/final_model.zip \\
        --track trackb/config/tracks/kidney.yaml --episodes 8
    # 대조군
    python scripts/diag_altitude.py --model ... --track .../circle.yaml --episodes 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pybullet as p
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackb.envs.gate_env import GateEnv  # noqa: E402
from trackb.envs.policy_repeat import PolicyRepeatWrapper  # noqa: E402

G = 9.81


def collect(model, track: str, stage: int, seeds: range) -> tuple[list[dict], list[dict]]:
    """에피소드별 스텝 시계열을 모은다. (에피소드 요약, 스텝 배열) 을 돌려준다."""
    env = PolicyRepeatWrapper(GateEnv(gui=False, curriculum_stage=stage, track=track))
    inner = env.unwrapped
    # 추력 한계는 CTBR 레이어가 URDF 에서 읽은 값을 그대로 쓴다 (코드에 t2w 를 적지 않는다 —
    # 기체 스펙이 바뀌면 URDF 만 갈아끼운다는 CLAUDE.md 규칙).
    ctrl = inner.ctbr_ctrl[0]
    mass, weight = float(ctrl.MASS), float(ctrl.WEIGHT)
    t2w = float(ctrl.MAX_COLLECTIVE_THRUST / weight)

    episodes, series = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        rows: list[dict] = []
        passes = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)

            # critic 값. 관측을 정책이 보는 그대로(정규화 포함) 넣어야 한다.
            with torch.no_grad():
                tensor, _ = model.policy.obs_to_tensor(obs)
                value = float(model.policy.predict_values(tensor).squeeze())

            c = float(np.asarray(action).reshape(-1)[0])
            # 추력 역정규화: c∈[-1,1] -> [0, t2w·mg] (CLAUDE.md "확정 사항").
            thrust = (c + 1.0) / 2.0 * ctrl.MAX_COLLECTIVE_THRUST

            quat = inner._getDroneStateVector(0)[3:7]
            R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
            cos_phi = float(np.clip(R[2, 2], 1e-6, 1.0))
            bank = float(np.degrees(np.arccos(cos_phi)))

            pos = inner.pos[0, :].copy()
            vel = inner.vel[0, :].copy()

            obs, reward, term, trunc, info = env.step(action)
            passes += int(bool(info.get("gate_passed", False)))
            rows.append(
                dict(
                    z=float(pos[2]),
                    vz=float(vel[2]),
                    speed=float(np.linalg.norm(vel)),
                    speed_xy=float(np.linalg.norm(vel[:2])),
                    bank=bank,
                    c=c,
                    # 이 뱅크에서 고도를 유지하려면 1.0 이 필요하다.
                    margin=thrust * cos_phi / weight,
                    # 전출력을 줬을 때의 margin. <1 이면 물리적으로 못 버틴다.
                    ceiling=t2w * cos_phi,
                    reward=float(reward),
                    value=value,
                    gate=int(info.get("gate_idx", -1)),
                )
            )
            if term or trunc:
                episodes.append(
                    dict(
                        seed=seed,
                        steps=len(rows),
                        reason=str(info.get("termination", "unknown")),
                        gates=passes,
                        laps=int(info.get("laps", 0)),
                        end_z=float(inner.pos[0, 2]),
                    )
                )
                series.append(rows)
                break
    env.close()
    return episodes, series


def bank_buckets(flat: list[dict]) -> str:
    """**이 함수가 진단의 핵심이다** — 뱅크각 구간별로 추력 보정이 되는지 본다.

    "T·cosφ < mg" 만 보면 "추력을 안 올린다" 까지만 알 수 있고, 그게 정책이 **원리를
    모르는 것**인지 **특정 작동점만 외운 것**인지 구분되지 않는다. 뱅크를 구간으로 쪼개
    구간마다 margin 을 재면 갈린다:

      - 전 구간 margin ≈ 1.0  -> 정책이 φ -> 추력 **함수**를 안다.
      - 어느 한 구간만 1.0, 나머지는 하락 -> 그 한 점의 **트림만 외웠다**.

    뒤쪽이면 처방은 보상도 관측도 아니라 **그 구간을 커리큘럼에 노출하는 것**이다.
    """
    edges = [0, 10, 20, 30, 40, 50, 60, 90]
    bank = np.array([r["bank"] for r in flat])
    margin = np.array([r["margin"] for r in flat])
    ceiling = np.array([r["ceiling"] for r in flat])
    cmd = np.array([r["c"] for r in flat])

    out = [f"{'뱅크 구간':>12} {'비중':>7} {'margin':>8} {'천장':>7} {'c 명령':>8} {'필요 c':>8}"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (bank >= lo) & (bank < hi)
        if sel.sum() < 5:
            continue
        # margin = (c+1)/2 · ceiling 이므로 margin=1 을 만드는 명령은 c_req = 2/ceiling − 1.
        c_req = 2.0 / ceiling[sel] - 1.0
        out.append(
            f"{lo:>5}-{hi:<6}° {sel.mean():>6.1%} {margin[sel].mean():>8.2f} "
            f"{ceiling[sel].mean():>7.2f} {cmd[sel].mean():>8.3f} {c_req.mean():>8.3f}"
        )
    return "\n".join(out)


def tail_table(rows: list[dict], seconds: float, hz: float) -> str:
    """종료 직전 구간을 표로. 뱅크가 붙는 순간과 고도가 꺾이는 순간을 나란히 본다."""
    n = int(seconds * hz)
    out = [
        f"{'t[s]':>6} {'z':>6} {'vz':>6} {'|v|':>5} {'뱅크°':>6} "
        f"{'c':>6} {'margin':>7} {'천장':>6} {'보상':>7} {'V':>8}"
    ]
    tail = rows[-n:]
    for i, r in enumerate(tail):
        t = (i - len(tail) + 1) / hz
        out.append(
            f"{t:>6.2f} {r['z']:>6.2f} {r['vz']:>6.2f} {r['speed']:>5.2f} "
            f"{r['bank']:>6.1f} {r['c']:>6.3f} {r['margin']:>7.3f} "
            f"{r['ceiling']:>6.2f} {r['reward']:>7.2f} {r['value']:>8.2f}"
        )
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--stage", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--tail", type=float, default=1.5, help="종료 직전 몇 초를 표로 볼지")
    ap.add_argument("--hz", type=float, default=48.0)
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    eps, series = collect(
        model, args.track, args.stage, range(args.seed0, args.seed0 + args.episodes)
    )

    name = Path(args.track).stem
    print(f"\n=== {name} · {len(eps)} 에피소드 ===")
    for e in eps:
        print(
            f"  seed {e['seed']}  {e['steps']:>4}스텝  게이트 {e['gates']}  "
            f"랩 {e['laps']}  {e['reason']:<14} 끝 z={e['end_z']:.2f}"
        )

    flat = [r for rows in series for r in rows]
    arr = {k: np.array([r[k] for r in flat]) for k in ("bank", "margin", "ceiling", "speed", "z")}

    print(f"\n-- 전 구간 통계 (n={len(flat)}) --")
    print(f"  뱅크각      평균 {arr['bank'].mean():5.1f}°  95%tile {np.percentile(arr['bank'], 95):5.1f}°  최대 {arr['bank'].max():5.1f}°")
    print(f"  margin      평균 {arr['margin'].mean():5.2f}   5%tile {np.percentile(arr['margin'], 5):5.2f}   최소 {arr['margin'].min():5.2f}")
    print(f"  천장(t2w·cosφ) 최소 {arr['ceiling'].min():5.2f}  — 1.00 미만이면 그 자세는 물리적으로 고도 유지 불가")
    print(f"  속도        평균 {arr['speed'].mean():5.2f}   최대 {arr['speed'].max():5.2f} m/s")

    # (A) vs (B) 판정. 고도가 실제로 떨어지는 스텝만 본다.
    sinking = arr["margin"] < 1.0
    if sinking.any():
        ceil_at_sink = arr["ceiling"][sinking]
        blocked = (ceil_at_sink < 1.0).mean()
        print(f"\n-- 고도 손실 스텝 {sinking.sum()} / {len(flat)} ({sinking.mean():.1%}) --")
        print(f"  그중 **물리적으로 불가능**(천장<1) : {blocked:.1%}  <- (B) 속도 문제")
        print(f"  그중 **여유 두고 안 올림**(천장>=1): {1 - blocked:.1%}  <- (A) 학습 문제")
        headroom = (1.0 - arr["margin"][sinking])[ceil_at_sink >= 1.0]
        if len(headroom):
            print(f"  (A) 구간의 부족분 평균 {headroom.mean():.3f}·mg  (추력을 그만큼 더 줬어야)")

    print("\n-- 뱅크각 구간별 추력 보정 (margin 이 1.0 을 유지하는가) --")
    print(bank_buckets(flat))

    for rows, e in zip(series, eps):
        if e["reason"] in ("crash", "out_of_bounds"):
            print(f"\n-- seed {e['seed']} ({e['reason']}) 종료 직전 {args.tail}s --")
            print(tail_table(rows, args.tail, args.hz))
            break


if __name__ == "__main__":
    main()
