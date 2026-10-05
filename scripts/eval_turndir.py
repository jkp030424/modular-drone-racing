"""4회차(전환 방향) 체크포인트 평가 — 성공 판정 5항을 한 번에 찍는다.

사용자가 정한 판정 항목 그대로다. **`ep_rew_mean` 은 찍지 않는다** — kidney 단독 2M 에서
게이트 2.00 · 지면충돌 8/8 로 전혀 안 낫는 동안 −9.75 → +1.92 로 올랐다 (CLAUDE.md
"노출 처방 4회차" 절). 보상 곡선은 이 처방의 진행을 말해 주지 않는다.

1. **kidney g1→g2 생존률** — 3종 전체에서 게이트 i 중심이 게이트 i+1 평면 **뒤쪽**에
   있는 유일한 전환이고(로컬 x=+2.18), `V` 가 무너지던 지점이다.
2. **figure8 g2→g3 생존률** — 앞-우 부호이고, kidney 와 **기제가 다른데도** 같이 죽던
   전환이다 (추력은 주는데 천장이 1.772→0.117 로 무너진다).
3. **circle_cw 랩** — 램프 대상으로 감시한다. 학습 전 0랩/−11.69 였다.
4. **circle(반시계) 랩** — 유일한 **중단 기준**이다. 5랩 아래로 떨어지면 앵커가 깨진 것이다
   (학습 전 6.00랩). circle_cw 는 시작부터 0랩이라 중단 기준이 못 된다.
5. **죽던 두 전환의 `V` 상승 여부** — 전환 직후 `V` 가 −10 평탄이면 critic 이 그 구간을
   **이미 손실 처리**한 것이고, 그러면 벌점이든 노출이든 advantage 가 0 이라 정책이
   안 움직인다 (CLAUDE.md "critic 이 이미 손실 처리한 구간엔 벌점 추가가 흡수된다").
   올라가야 처방이 먹은 것이다.

**생존률의 정의가 중요하다.** "그 전환을 지났는가" 로 세면 안 된다 — 지나는 것은 이미
되고 있었고(kidney 게이트 2.00), 지난 **직후에** 죽는 것이 문제였다. 그래서 두 가지를
따로 센다:

  - `도달`  = 그 전환까지 간 에피소드 비율 (분모를 만든다)
  - `생존`  = 도달한 에피소드 중, 전환 후 **다음 전환까지 간** 비율

`다음 전환까지` 를 쓰는 이유는 스텝 수 문턱(예: 2초)이 트랙 속도에 따라 의미가 달라지기
때문이다. 다음 게이트를 지났으면 그 전환을 **빠져나온 것**이라 기하와 무관하게 같은 뜻이다.
참고로 스텝 기준 생존(`+96스텝`)도 같이 찍는다.

사용:
    python scripts/eval_turndir.py --model runs/stage5_turndir/checkpoints/*_2000000_steps.zip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diag_transition_window import rollout, transitions  # noqa: E402

TRACK_DIR = Path(__file__).resolve().parents[1] / "trackb" / "config" / "tracks"

# (트랙, 감시할 전환 라벨). None 이면 랩만 본다.
WATCH = [
    ("circle", None),
    ("circle_cw", None),
    ("kidney", "g1->g2"),
    ("figure8", "g2->g3"),
]
SURVIVE_STEPS = 96  # 2초 @48Hz — 스텝 기준 생존의 보조 지표
V_OFFSETS = [1, 10, 20, 30]  # 전환 후 V 를 읽는 지점

# 지면 충돌과 프레임 충돌을 가르는 높이 (`eval_bank_drill.GROUND_Z` 와 같은 값·같은 근거).
# 게이트 중심이 1.05m 이라 프레임에 걸리면 끝 z 가 1.0 근처이고 지면이면 기체 반경(0.05)이다.
GROUND_Z = 0.3
# 이탈을 천장과 수평으로 가를 여유 [m]. 종료 스텝은 이미 경계를 넘은 상태라 z_max 바로
# 아래까지 올라가 있으면 상향 이탈로 본다.
CEIL_EPS = 0.2

DEATH_MODES = ("지면", "천장", "프레임", "수평이탈", "역통과", "만기")


def _death_mode(ep, track_obj) -> str:
    """사망 모드 — **원인이 다르면 처방도 다르므로 종료 사유만으로는 부족하다.**

    `crash` 하나에 고도 손실(지면)과 조준 실패(프레임)가 섞여 있고, 둘은 CLAUDE.md 가
    별도 항목으로 분리해 둔 서로 다른 문제다. 실제로 P1+P2 에서 figure8 프레임 4/8 → 0/8
    이 "고쳐진 것이 아니라 지면 8/8 로 **가려진 것**" 이었다 — 합쳐 세면 그 교체가 개선처럼
    보인다. `out_of_bounds` 도 상향(천장)과 수평이 다른 실패다: 전자는 추력 과다,
    후자는 선회 반경 부족이고 5회차에서 바뀔 것으로 기대하는 쪽은 전자가 아니다.
    """
    reason = ep["reason"]
    z = float(ep["end_z"])
    if reason == "crash":
        return "지면" if z < GROUND_Z else "프레임"
    if reason == "out_of_bounds":
        return "천장" if z >= track_obj.bounds_z_max - CEIL_EPS else "수평이탈"
    if reason == "reverse_pass":
        return "역통과"
    return "만기"


def _laps(track_obj, episodes) -> float:
    """랩 = 통과 게이트 수 / 게이트 개수. info 누적값 대신 전환 횟수로 센다."""
    n = len(track_obj.gates)
    return float(np.mean([ep["gates"] / n for ep in episodes]))


def _transition_stats(episodes, label: str):
    """(도달률, 다음전환 생존률, 스텝 생존률, V 프로파일, V 기울기)."""
    reached, escaped, survived_steps = 0, 0, 0
    v_at = {o: [] for o in V_OFFSETS}
    slopes = []
    for ep in episodes:
        rows = ep["rows"]
        trs = transitions(rows)
        hit = [i for i, lab in trs if lab == label]
        if not hit:
            continue
        reached += 1
        i = hit[0]
        # 이 전환 **이후의** 다른 전환이 있으면 빠져나온 것이다.
        if any(j > i for j, _ in trs):
            escaped += 1
        if len(rows) - i > SURVIVE_STEPS:
            survived_steps += 1
        for o in V_OFFSETS:
            if i + o < len(rows):
                v_at[o].append(rows[i + o]["value"])
        # 기울기 — 전환 후 창의 선형 추세 (양수면 critic 이 회복을 본다).
        win = [rows[i + o]["value"] for o in range(1, 31) if i + o < len(rows)]
        if len(win) >= 10:
            slopes.append(float(np.polyfit(np.arange(len(win)), win, 1)[0]))
    if reached == 0:
        return 0.0, None, None, {}, None
    return (
        reached / len(episodes),
        escaped / reached,
        survived_steps / reached,
        {o: (float(np.mean(v)) if v else None) for o, v in v_at.items()},
        float(np.mean(slopes)) if slopes else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=100)
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    seeds = range(args.seed0, args.seed0 + args.episodes)
    label = Path(args.model).stem

    print(f"\n==== {label} · {args.episodes} 에피소드 (결정론적) ====")
    print(f"{'트랙':<11} {'랩':>5} {'게이트':>6} {'스텝':>7} {'끝z':>6}  종료 사유")
    results = {}
    for name, watch in WATCH:
        eps, track_obj = rollout(model, str(TRACK_DIR / f"{name}.yaml"), args.stage, seeds)
        results[name] = (eps, track_obj, watch)
        from collections import Counter
        reasons = Counter(ep["reason"] for ep in eps).most_common()
        print(
            f"{name:<11} {_laps(track_obj, eps):>5.2f} "
            f"{np.mean([e['gates'] for e in eps]):>6.2f} "
            f"{np.mean([len(e['rows']) for e in eps]):>7.1f} "
            f"{np.mean([e['end_z'] for e in eps]):>6.3f}  "
            + " ".join(f"{r}×{c}" for r, c in reasons)
        )

    # --- 판정 3·4: 앵커 ---
    circle_laps = _laps(results["circle"][1], results["circle"][0])
    cw_laps = _laps(results["circle_cw"][1], results["circle_cw"][0])
    print(f"\n[3] circle_cw 랩 {cw_laps:.2f}  (학습 전 0.00 — 램프 대상으로 감시)")
    verdict = "유지" if circle_laps >= 5.0 else "★ 깨짐 — 중단 기준"
    print(f"[4] circle 랩 {circle_laps:.2f}  (기준 5.00 / 학습 전 6.00)  -> {verdict}")

    # --- 사망 모드 (지면·천장·프레임) ---
    print("\n[6] 사망 모드 — `crash` 를 지면(고도 손실)/프레임(조준)으로 가른다. "
          "둘은 서로 다른 문제고 한쪽이 다른 쪽을 가린다")
    print(f"{'트랙':<11} " + " ".join(f"{m:>9}" for m in DEATH_MODES))
    for name, _ in WATCH:
        eps, track_obj, _ = results[name]
        modes = [_death_mode(e, track_obj) for e in eps]
        cells = " ".join(
            f"{modes.count(m)}/{len(eps)}".rjust(9) if modes.count(m) else f"{'·':>9}"
            for m in DEATH_MODES
        )
        print(f"{name:<11} {cells}")

    # --- 판정 1·2·5: 전환 ---
    print(f"\n{'전환':<20} {'도달':>6} {'생존(다음전환)':>14} {'생존(+96스텝)':>13}")
    v_rows = []
    for name, watch in WATCH:
        if watch is None:
            continue
        eps, _, _ = results[name]
        reach, esc, surv, v_at, slope = _transition_stats(eps, watch)
        tag = f"{name} {watch}"
        if esc is None:
            print(f"{tag:<20} {reach:>6.0%} {'— 미도달':>14} {'—':>13}")
            continue
        print(f"{tag:<20} {reach:>6.0%} {esc:>14.0%} {surv:>13.0%}")
        v_rows.append((tag, v_at, slope))

    print(f"\n[5] 전환 후 V — −10 평탄이면 critic 이 손실 처리한 것이다 (벌점·노출 흡수)")
    print(f"{'전환':<20} " + " ".join(f"{'V+'+str(o):>8}" for o in V_OFFSETS) + f" {'기울기':>9}  판정")
    for tag, v_at, slope in v_rows:
        cells = " ".join(
            (f"{v_at[o]:>8.2f}" if v_at.get(o) is not None else f"{'—':>8}") for o in V_OFFSETS
        )
        v1 = v_at.get(V_OFFSETS[0])
        if slope is None:
            judge = "표본 부족"
        elif slope > 0.05:
            judge = "상승 ✅"
        elif v1 is not None and v1 < -8.0:
            judge = "★ −10 평탄"
        else:
            judge = "정체"
        print(f"{tag:<20} {cells} {slope if slope is not None else float('nan'):>9.3f}  {judge}")
    print()


if __name__ == "__main__":
    main()
