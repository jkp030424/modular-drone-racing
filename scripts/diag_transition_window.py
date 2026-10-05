"""게이트 전환 전후 ±30스텝을, **전환 지점별로 쪼개서** 본다.

`diag_gate_transition.py` 와 다른 점이 하나다 — 저쪽은 한 트랙의 전환을 **전부 합쳐**
평균한다. 그러면 "kidney 의 특정 전환 하나만 이상하다" 는 가설을 아예 표현할 수 없다.
이 스크립트는 전환을 `g1→g2` 처럼 **인덱스 쌍으로 라벨링**해서 나란히 세운다.

검증하려는 가설 (CLAUDE.md "P1+P2 결과 — 미달의 원인"):

  kidney 붕괴는 뱅크가 아니라 **게이트 통과 직후**에 시작한다. 그리고 3종 전체에서
  **kidney g1→g2 만** 게이트 i 의 중심이 게이트 i+1 의 평면 **뒤쪽**에 있다
  (로컬 x = +2.18, 간격 11.94m). 즉 전환 직후 목표 게이트 기준 `p_gi.x > 0` 인
  상태에서 출발한다 — 다른 모든 전환에는 없는 조건이다.

그래서 **기하 가설의 판정 기준은 "g1→g2 에서만 이상한가"** 다. kidney 의 다른 전환
(g2→g3 이후)도 같이 무너지면 원인은 그 기하가 아니라 트랙 전체에 있다.

**역방향 통과 판정을 같이 본다.** 위 기하가 참이면 전환 직후 드론은 목표 게이트 평면의
뒤쪽(x>0)에 있고, 정상적으로 통과하려면 먼저 앞쪽(x<0)으로 **돌아나와야** 한다.
그 복귀가 내경(1.5m) 안에서 일어나면 `check_gate_reverse_pass` 가 그것을 역방향 통과로
보고 `p_crash` + 즉시 종료를 낸다 (CLAUDE.md "3회차 — 왕복 우회"). 그 규칙은 왕복 우회를
막으려고 넣은 것인데, 이 기하에서는 **정상 접근을 벌할 수 있다.** 규칙 도입 당시의 근거는
"β>90° 면 개구부에서 d·sin β ≈ 2.9m 벗어나 있어 정상 접근은 안 걸린다" 였는데, 그 계산은
4단계 단일 게이트 기하에 대한 것이고 kidney g1→g2 에는 적용되지 않는다.

그래서 후진 교차를 **내경 안/밖으로 나눠** 센다:
  - 내경 안  → 규칙이 **실제로 발동**한다 (종료 사유가 `reverse_pass` 로 나와야 한다)
  - 내경 밖  → 발동하지 않지만, 개구부까지의 여유가 얼마인지 기록한다 (아슬아슬하면
               교란·노이즈에 따라 발동할 수 있다는 뜻이다)

사용:
    python scripts/diag_transition_window.py \\
        --model runs/stage5_bank_drill/final_model.zip \\
        --track trackb/config/tracks/kidney.yaml \\
                trackb/config/tracks/circle.yaml \\
                trackb/config/tracks/figure8.yaml
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pybullet as p
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trackb.envs.gate_env import GateEnv  # noqa: E402
from trackb.envs.policy_repeat import PolicyRepeatWrapper  # noqa: E402

# 사용자가 지정한 관측 블록 — 0~5 = 목표 게이트 상대 위치·속도.
OBS_NAMES = ["p_gi.x", "p_gi.y", "p_gi.z", "v_gi.x", "v_gi.y", "v_gi.z"]

WINDOW = 30  # 전환 전후 스텝 수
# 표에 찍을 오프셋. 0 = 전환이 **일어난** 스텝 (이 스텝의 step() 에서 인덱스가 올라갔다).
OFFSETS = [-30, -20, -10, -5, -1, 0, 1, 2, 5, 10, 20, 30]


def rollout(model: PPO, track: str, stage: int, seeds: range, zero_dims: tuple[int, ...] = ()):
    """에피소드를 돌며 스텝별 물리량·관측·가치를 모은다.

    `gate` 는 **그 스텝의 목표 게이트 인덱스**(step 호출 **전**)다. 전환 스텝은 이 값이
    다음 행에서 바뀌는 지점이고, 그 step() 안에서 통과가 일어났다는 뜻이다.
    """
    env = PolicyRepeatWrapper(GateEnv(gui=False, curriculum_stage=stage, track=track))
    inner = env.unwrapped
    ctrl = inner.ctbr_ctrl[0]
    t2w = float(ctrl.MAX_COLLECTIVE_THRUST / ctrl.WEIGHT)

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

            rows.append(
                dict(
                    obs=raw,
                    gate=int(inner._gate_idx),
                    pos=inner.pos[0, :].copy(),
                    z=float(inner.pos[0, 2]),
                    c=c,
                    bank=float(np.degrees(np.arccos(cos_phi))),
                    # margin < 1 이면 전출력으로도 고도를 유지할 수 없다 (가라앉는 중).
                    margin=(c + 1.0) / 2.0 * t2w * cos_phi,
                    # 천장 — 자세만으로 정해지는 상한. (B) 복구불가 영역 판정용.
                    ceiling=t2w * cos_phi,
                    value=value,
                )
            )

            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                episodes.append(
                    dict(
                        seed=seed,
                        rows=rows,
                        reason=str(info.get("termination", "unknown")),
                        end_z=float(inner.pos[0, 2]),
                        gates=sum(1 for i in range(1, len(rows)) if rows[i]["gate"] != rows[i - 1]["gate"]),
                    )
                )
                break
    track_obj = inner.TRACK
    env.close()
    return episodes, track_obj


def transitions(rows: list[dict]) -> list[tuple[int, str]]:
    """(전환 스텝 인덱스, 라벨). 라벨은 `g{이전}->g{이후}`."""
    out = []
    for i in range(1, len(rows)):
        if rows[i]["gate"] != rows[i - 1]["gate"]:
            out.append((i, f"g{rows[i - 1]['gate']}->g{rows[i]['gate']}"))
    return out


def backward_crossings(rows: list[dict], track) -> list[dict]:
    """목표 게이트 평면을 **뒤->앞**(로컬 x: + -> -)으로 지난 스텝들.

    `check_gate_reverse_pass` 와 같은 계산을 재현하되, 내경 안/밖을 **둘 다** 기록한다.
    env 는 안쪽만 실패로 치지만, 밖이라도 여유가 얼마 없으면 교란 한 번에 걸린다.
    """
    half = track.gate_inner / 2.0
    out = []
    for i in range(1, len(rows)):
        gate = track.gates[rows[i - 1]["gate"]]
        prev_l = gate.to_local(rows[i - 1]["pos"])
        curr_l = gate.to_local(rows[i]["pos"])
        # 역방향: 이전이 평면 뒤(>=0), 현재가 앞(<0).
        if not (curr_l[0] < 0.0 <= prev_l[0]):
            continue
        t = prev_l[0] / (prev_l[0] - curr_l[0])
        cy = prev_l[1] + t * (curr_l[1] - prev_l[1])
        cz = prev_l[2] + t * (curr_l[2] - prev_l[2])
        out.append(
            dict(
                step=i,
                gate=rows[i - 1]["gate"],
                cross=(cy, cz),
                inside=bool(abs(cy) <= half and abs(cz) <= half),
                # 개구부 경계까지의 여유 [m]. 음수면 안쪽.
                slack=float(max(abs(cy), abs(cz)) - half),
            )
        )
    return out


def geometry_table(name: str, track) -> None:
    """게이트 i 중심이 게이트 i+1 의 로컬 좌표에서 어디인가.

    로컬 x > 0 이면 **다음 게이트 평면의 뒤쪽**이라는 뜻이다 — 전환 직후 목표 게이트를
    기준으로 `p_gi.x > 0` 에서 출발하게 된다. 3종 중 kidney g1->g2 만 그렇다는 것이
    기하 가설의 전제다.
    """
    n = len(track.gates)
    print(f"\n[기하] {name} — 게이트 i 중심을 게이트 i+1 로컬로 변환 (x>0 = 다음 게이트 평면 뒤쪽)")
    print(f"{'전환':>10} {'local x':>9} {'local y':>9} {'local z':>9} {'간격[m]':>9}  판정")
    for i in range(n):
        j = (i + 1) % n
        if j == 0 and not track.loop:
            break
        local = track.gates[j].to_local(track.gates[i].position)
        gap = float(np.linalg.norm(track.gates[j].position - track.gates[i].position))
        flag = "★ 평면 뒤쪽에서 출발" if local[0] > 0 else ""
        print(f"{f'g{i}->g{j}':>10} {local[0]:>9.3f} {local[1]:>9.3f} {local[2]:>9.3f} {gap:>9.2f}  {flag}")


def window_table(label: str, wins: list[list[dict]]) -> None:
    """한 전환 라벨의 ±WINDOW 창을 오프셋별 평균으로 찍는다."""
    print(f"\n  --- {label}  (n={len(wins)}) ---")
    print(f"{'off':>5} {'V':>9} {'c':>7} {'margin':>7} {'ceil':>6} {'bank°':>6} " + " ".join(f"{nm:>8}" for nm in OBS_NAMES))
    for k, off in enumerate(OFFSETS):
        vals = [w[k] for w in wins if w[k] is not None]
        if not vals:
            continue
        m = lambda key: np.mean([v[key] for v in vals])  # noqa: E731
        obs = np.mean([v["obs"][:6] for v in vals], axis=0)
        print(
            f"{off:>+5} {m('value'):>9.2f} {m('c'):>7.3f} {m('margin'):>7.3f} "
            f"{m('ceiling'):>6.3f} {m('bank'):>6.1f} " + " ".join(f"{x:>8.3f}" for x in obs)
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--track", nargs="+", required=True)
    ap.add_argument("--stage", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--zero-obs-dims", type=int, nargs="*", default=[])
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    seeds = range(args.seed0, args.seed0 + args.episodes)
    zero = tuple(args.zero_obs_dims)

    for track_path in args.track:
        name = Path(track_path).stem
        eps, track = rollout(model, track_path, args.stage, seeds, zero)

        print("\n" + "#" * 100)
        print(f"######## {name}  ·  {len(eps)} 에피소드  ·  zero_dims={list(zero)}")
        print("#" * 100)

        geometry_table(name, track)

        reasons: dict[str, int] = defaultdict(int)
        for e in eps:
            reasons[e["reason"]] += 1
        print(
            f"\n[요약] 스텝 {np.mean([len(e['rows']) for e in eps]):.1f}  "
            f"게이트 {np.mean([e['gates'] for e in eps]):.2f}  "
            f"끝z {np.mean([e['end_z'] for e in eps]):.2f}  "
            + ", ".join(f"{k}×{v}" for k, v in sorted(reasons.items()))
        )

        # ---- 전환 라벨별 창 수집 ----
        by_label: dict[str, list] = defaultdict(list)
        for e in eps:
            rows = e["rows"]
            for t0, label in transitions(rows):
                win = []
                for off in OFFSETS:
                    i = t0 + off
                    win.append(rows[i] if 0 <= i < len(rows) else None)
                by_label[label].append(win)

        print(f"\n[전환 창] ±{WINDOW}스텝. off=0 은 전환이 일어난 스텝.")
        for label in sorted(by_label, key=lambda s: (len(s), s)):
            window_table(label, by_label[label])

        # ---- 역방향 교차 ----
        print(f"\n[역방향 교차] 목표 게이트 평면을 뒤->앞으로 지난 스텝 (내경 {track.gate_inner:.2f}m)")
        total = defaultdict(lambda: [0, 0])  # label -> [내경 안, 내경 밖]
        slacks: dict[str, list[float]] = defaultdict(list)
        for e in eps:
            rows = e["rows"]
            tr = dict(transitions(rows))
            for bc in backward_crossings(rows, track):
                # 이 교차가 어느 전환 직후에 일어났나 (가장 가까운 앞선 전환).
                prior = [t for t in tr if t <= bc["step"]]
                label = tr[prior[-1]] if prior else "시작직후"
                total[label][0 if bc["inside"] else 1] += 1
                slacks[label].append(bc["slack"])
        if not total:
            print("  (없음 — 이 정책은 목표 게이트 평면을 역방향으로 지나지 않는다)")
        else:
            print(f"{'직전 전환':>12} {'내경 안':>8} {'내경 밖':>8} {'여유 min[m]':>12}  판정")
            for label in sorted(total):
                inside, outside = total[label]
                mn = min(slacks[label])
                verdict = "★ 규칙 발동 (reverse_pass 종료)" if inside else ("아슬아슬" if mn < 0.3 else "")
                print(f"{label:>12} {inside:>8} {outside:>8} {mn:>12.3f}  {verdict}")


if __name__ == "__main__":
    main()
