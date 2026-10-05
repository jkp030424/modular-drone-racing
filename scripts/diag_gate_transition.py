"""게이트 인덱스 전환 직후의 관측이 분포 밖인가 — 그리고 그게 붕괴의 원인인가.

`diag_altitude.py` 가 찾은 것: kidney·figure8 의 추력 붕괴가 **게이트 전환 스텝 직후**에
시작한다. c 가 한 스텝에 −0.04 → −0.32 로 꺾이고 그 뒤 0.7초간 매끄럽게 −0.6 으로
수렴하며 뱅크가 34° → 64° 로 벌어진다. 잡음이 아니라 **포화한 출력**의 모습이다.

전환 스텝은 관측이 불연속으로 점프하는 유일한 순간이다 — 0~5(목표 게이트 상대 위치·속도)의
기준 게이트가 바뀌고, 16~19(다음 게이트)의 값이 갈린다. circle 에서는 그 점프의 착지점이
**항상 같다**(정4각형이라 `next` 가 전 게이트에서 (6,6,0,π/2) 상수). kidney·figure8 은
매 게이트마다 다르다. 5c 가 `--zero-obs-dims 16 17 19` 로 **시작**하긴 했지만 그건 초기
가중치만 0 으로 둔 것이고, 8M 스텝 동안 circle 이 슬롯의 75% 를 차지한 채 재학습됐다.

**이 스크립트는 두 단계다. 2단계가 없으면 아무것도 증명하지 못한다.**

  1단계 — 전환 직후 창에서 관측이 기준 트랙(circle)의 범위 밖으로 나가는지 센다.
  2단계 — 걸린 차원을 **0 으로 두고 다시 재서** 붕괴 시작점이 늦춰지는지 본다.

CLAUDE.md "관측 점검은 필요조건이지 충분조건이 아니다" 가 요구하는 절차다. 5b→kidney 에서
이미 한 번, 차원이 걸렸는데도 0 으로 둬도 절벽이 그대로였다 (원인이 속도였다). 걸렸다는
사실만으로 처방을 정하면 그때와 같은 오진을 반복한다.

**0~5 는 진단용으로만 본다 — 마스킹 대상이 아니다.** 그 블록이 목표 게이트의 유일한
입력이라, 0 으로 두면 분포 이동이 아니라 과제 자체가 사라진다 (어디로 갈지 모르는 정책의
붕괴가 늦춰지는지 재는 건 의미가 없다). 마스킹 아블레이션은 16~19 에만 적용한다.

사용:
    python scripts/diag_gate_transition.py --model runs/stage5_5c_mix/final_model.zip \\
        --ref trackb/config/tracks/circle.yaml \\
        --target trackb/config/tracks/kidney.yaml trackb/config/tracks/figure8.yaml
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

OBS_NAMES = [
    "p_gi.x", "p_gi.y", "p_gi.z",
    "v_gi.x", "v_gi.y", "v_gi.z",
    "Φ.roll", "Φ.pitch", "Φ.yaw_rel",
    "Ω.x", "Ω.y", "Ω.z",
    "ω.c", "ω.wx", "ω.wy", "ω.wz",
    "next.x", "next.y", "next.z", "next.ψ",
    "uptilt",
]

# 전환 직후 몇 스텝을 "전환 창" 으로 볼지. 48Hz 에서 24 스텝 = 0.5초 —
# diag_altitude 실측에서 c 붕괴가 전환 후 1 스텝에 시작해 0.7초에 접지하므로 그 앞쪽을 덮는다.
WINDOW = 24


def rollout(model, track: str, stage: int, seeds: range, zero_dims: tuple[int, ...] = ()):
    """에피소드를 돌며 관측·액션·물리량을 모은다.

    `zero_dims` 는 **정책에 넣기 직전에만** 0 으로 만든다. env 내부 상태는 건드리지 않으므로
    물리와 보상은 그대로이고, 바뀌는 것은 정책이 보는 입력뿐이다 — 학습 때의
    `--zero-obs-dims`(첫 층 가중치를 0 으로) 와 기제가 다르지만, "그 채널의 정보를 쓰지
    않는 정책" 을 흉내내는 데는 같은 효과다.
    """
    env = PolicyRepeatWrapper(GateEnv(gui=False, curriculum_stage=stage, track=track))
    inner = env.unwrapped
    ctrl = inner.ctbr_ctrl[0]
    weight = float(ctrl.WEIGHT)
    t2w = float(ctrl.MAX_COLLECTIVE_THRUST / weight)

    episodes = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        rows: list[dict] = []
        while True:
            raw = np.asarray(obs, dtype=float).reshape(-1).copy()
            fed = raw.copy()
            for d in zero_dims:
                fed[d] = 0.0
            fed_obs = fed.reshape(np.asarray(obs).shape).astype(np.float32)

            action, _ = model.predict(fed_obs, deterministic=True)
            with torch.no_grad():
                tensor, _ = model.policy.obs_to_tensor(fed_obs)
                value = float(model.policy.predict_values(tensor).squeeze())

            c = float(np.asarray(action).reshape(-1)[0])
            quat = inner._getDroneStateVector(0)[3:7]
            rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
            cos_phi = float(np.clip(rot[2, 2], 1e-6, 1.0))

            gate_idx = int(inner._gate_idx)
            z = float(inner.pos[0, 2])

            obs, _, term, trunc, info = env.step(action)
            rows.append(
                dict(
                    obs=raw,
                    gate=gate_idx,
                    z=z,
                    c=c,
                    bank=float(np.degrees(np.arccos(cos_phi))),
                    margin=(c + 1.0) / 2.0 * t2w * cos_phi,
                    value=value,
                )
            )
            if term or trunc:
                episodes.append(
                    dict(
                        seed=seed,
                        rows=rows,
                        reason=str(info.get("termination", "unknown")),
                        gates=sum(1 for i in range(1, len(rows)) if rows[i]["gate"] != rows[i - 1]["gate"]),
                        end_z=float(inner.pos[0, 2]),
                    )
                )
                break
    env.close()
    return episodes


def transition_steps(rows: list[dict]) -> list[int]:
    """게이트 인덱스가 바뀐 스텝의 인덱스들."""
    return [i for i in range(1, len(rows)) if rows[i]["gate"] != rows[i - 1]["gate"]]


def collapse_onset(rows: list[dict]) -> int | None:
    """**붕괴 시작점** = 종료까지 이어지는, margin<1.0 이 연속되는 가장 긴 구간의 시작.

    "고도를 못 유지하기 시작한 지점" 을 하나의 숫자로 고정하는 정의다. c 임계로 잡으면
    트랙마다 호버 트림이 달라 비교가 안 되고, vz 부호로 잡으면 선회 중 정상 진동에 걸린다.
    margin<1 은 **물리적으로** "지금 가라앉는다" 와 같은 뜻이라 트랙과 무관하다.

    종료 직전까지 이어지는 구간만 본다 — 중간에 회복한 하강은 붕괴가 아니다.
    """
    n = len(rows)
    i = n - 1
    if rows[i]["margin"] >= 1.0:
        return None
    while i > 0 and rows[i - 1]["margin"] < 1.0:
        i -= 1
    return i


def part1_distribution(ref_eps, tgt_eps, name: str, out_frac: float) -> list[int]:
    """1단계 — 전환 직후 창의 관측이 기준 트랙 범위 밖으로 나가는지."""
    ref = np.array([r["obs"] for e in ref_eps for r in e["rows"]])
    lo, hi = ref.min(axis=0), ref.max(axis=0)

    # 전환 창만 모은다 (전환 스텝 포함, 이후 WINDOW 스텝).
    win = []
    for e in tgt_eps:
        for t0 in transition_steps(e["rows"]):
            for r in e["rows"][t0 : t0 + WINDOW]:
                win.append(r["obs"])
    win = np.array(win)
    # 비교군: 같은 트랙의 전환 창 **밖** 스텝. 전환이 특별한지 트랙이 특별한지 가른다.
    rest = []
    for e in tgt_eps:
        mark = np.zeros(len(e["rows"]), dtype=bool)
        for t0 in transition_steps(e["rows"]):
            mark[t0 : t0 + WINDOW] = True
        rest.extend(r["obs"] for r, m in zip(e["rows"], mark) if not m)
    rest = np.array(rest)

    print(f"\n[1단계] {name} 전환 창(전환 스텝 + {WINDOW}스텝 = {WINDOW / 48:.2f}s) 관측이 circle 범위 밖인가")
    print(f"        n(전환창) = {len(win)} · n(그 밖) = {len(rest)} · 전환 {sum(len(transition_steps(e['rows'])) for e in tgt_eps)}회")
    print(f"{'dim':>3} {'이름':<10} {'circle [min, max]':>22} {'전환창 [min, max]':>22} {'초과':>9}  판정")

    flagged = []
    for i, nm in enumerate(OBS_NAMES):
        width = hi[i] - lo[i]
        out_w = max(lo[i] - win[:, i].min(), win[:, i].max() - hi[i], 0.0)
        out_r = max(lo[i] - rest[:, i].min(), rest[:, i].max() - hi[i], 0.0) if len(rest) else 0.0
        tol = max(1e-6, out_frac * width)
        if out_w > tol:
            # 전환 창이 그 밖보다 더 나가면 전환이 원인, 비슷하면 트랙 전체가 밖이다.
            where = "전환 고유" if out_w > 1.5 * max(out_r, 1e-9) else "트랙 전체"
            verdict = f"★ {where} (폭의 {100 * out_w / max(width, 1e-9):.0f}%)"
            flagged.append(i)
        elif out_w > 1e-6:
            verdict = "· 잡음 수준"
        else:
            verdict = ""
        print(
            f"{i:>3} {nm:<10} [{lo[i]:+8.3f},{hi[i]:+8.3f}] "
            f"[{win[:, i].min():+8.3f},{win[:, i].max():+8.3f}] {out_w:>9.3f}  {verdict}"
        )
    return flagged


def summarize(eps, tag: str) -> None:
    """2단계 비교용 한 줄 요약. 붕괴 시작점을 **종료 기준 초**로 찍는다."""
    onsets, dists, steps, gates, endz = [], [], [], [], []
    for e in eps:
        rows = e["rows"]
        steps.append(len(rows))
        gates.append(e["gates"])
        endz.append(e["end_z"])
        o = collapse_onset(rows)
        if o is None:
            continue
        onsets.append((len(rows) - o) / 48.0)
        tr = transition_steps(rows)
        # 붕괴 시작점이 전환 스텝과 몇 스텝 떨어져 있나 (0 이면 전환이 방아쇠).
        prior = [t for t in tr if t <= o]
        dists.append(o - prior[-1] if prior else -1)
    reasons = {}
    for e in eps:
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    print(
        f"  {tag:<22} 스텝 {np.mean(steps):>6.1f}  게이트 {np.mean(gates):>4.2f}  "
        f"끝z {np.mean(endz):>5.2f}  붕괴 {np.mean(onsets) if onsets else float('nan'):>5.2f}s전 "
        f"(n={len(onsets)})  전환후 {np.mean(dists) if dists else float('nan'):>5.1f}스텝  "
        + ", ".join(f"{k}×{v}" for k, v in sorted(reasons.items()))
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True, help="기준 트랙 (5b 학습 분포 = 5c 슬롯의 75%)")
    ap.add_argument("--target", nargs="+", required=True)
    ap.add_argument("--stage", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--out-frac", type=float, default=0.10)
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    seeds = range(args.seed0, args.seed0 + args.episodes)

    ref_eps = rollout(model, args.ref, args.stage, seeds)
    print(f"\n=== 기준 {Path(args.ref).stem} · {len(ref_eps)} 에피소드 ===")
    summarize(ref_eps, "circle (기준)")

    for track in args.target:
        name = Path(track).stem
        base = rollout(model, track, args.stage, seeds)
        flagged = part1_distribution(ref_eps, base, name, args.out_frac)

        # 2단계 — 걸린 차원 중 **마스킹이 의미 있는 것만** 끈다.
        # 0~5 는 목표 게이트의 유일한 입력이라 0 으로 두면 과제가 사라진다 (docstring).
        maskable = tuple(d for d in flagged if d >= 16)
        print(f"\n[2단계] {name} — 걸린 차원 {flagged} 중 마스킹 대상 {list(maskable)}")
        if not maskable:
            print("  (16~19 중 걸린 것이 없다 → 전환 창 분포 이동은 next 블록이 아니다)")
        summarize(base, "원본")
        for dims in filter(None, [maskable, (16, 17, 18, 19)]):
            if dims == maskable and dims == (16, 17, 18, 19):
                continue
            summarize(rollout(model, track, args.stage, seeds, dims), f"zero {list(dims)}")


if __name__ == "__main__":
    main()
