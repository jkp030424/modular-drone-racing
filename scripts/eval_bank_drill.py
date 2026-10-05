"""P1+P2 뱅크 드릴의 **성공 판정 3종**을 한 번에 찍는다. 매 평가마다 전부 기록한다.

**figure8 통과율은 성공 지표가 아니다.** 이 드릴이 고치려는 것은 "뱅크를 줬을 때 추력을
올리는가" 하나인데, 통과율은 거기에 조준(aiming) · 감속 · 코스 추종이 전부 섞여 들어와서
고쳐졌는지 안 고쳐졌는지를 말해 주지 않는다. CLAUDE.md "새 보상 항을 켤 단계에서는 그 항의
발동률을 먼저 확인한다" 와 같은 성격의 규칙이다 — **의도한 변화를 직접 재는 값**을 본다.

세 지표:

  (1) **뱅크 구간별 Δc = 명령 c − 필요 c 의 부호.** 이게 본 지표다. 5c 정책은 40° 이상에서
      부호가 **음수**였다 (kidney 50-60°: 명령 −0.555 / 필요 +0.572 → Δc −1.13). 즉 뱅크가
      붙을수록 추력을 **줄였다**. 40-90° 구간에서 Δc 가 0 이상으로 뒤집히면 드릴이 들은 것이다.
      부분 개선도 보이도록 구간별 원값을 같이 찍는다 (음수 폭이 줄어드는 것도 진행이다).

  (2) **kidney crash@z≈0.06 비율.** (1)이 액션 쪽 지표라면 이쪽은 결과 쪽이다. 5c 는 8/8 이
      지면(끝 z 0.05~0.06)에 닿아 끝났다. 프레임 충돌(끝 z ≈1.45)과 **구분해서** 센다 —
      둘은 원인이 다르고(고도 손실 vs 조준) 이번 드릴은 전자만 건드린다. 끝 z 로 가른다.

  (3) **circle 5랩 앵커.** 5c 혼합의 전제가 circle 의 +194.68 · 5랩이고, 그게 호버
      어트랙터를 60배 눌러 놓는 장치다 (CLAUDE.md "혼합은 ... 호버 어트랙터를 60배 눌러
      놓는 장치다"). 추력 노이즈를 올렸으니 **이 앵커가 깨지는지**를 매번 확인해야 한다 —
      깨지면 (1)(2)가 좋아져도 전체가 무너진다. 회귀 감시용 지표다.

사용:
    python scripts/eval_bank_drill.py --model runs/stage5_bank/checkpoints/stage5_2000000_steps.zip
    python scripts/eval_bank_drill.py --model ... --episodes 8 >> logs/bank_drill_eval.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.diag_altitude import collect  # noqa: E402

TRACKS = ("circle", "kidney", "figure8")
# 지면 충돌과 프레임 충돌을 가르는 높이. 게이트 중심이 1.05m 이므로 프레임에 걸리면 끝 z 가
# 1.0 근처 이상이고, 지면이면 기체 반경 수준(0.05)이다. 0.3 은 그 사이의 넉넉한 칸막이다.
GROUND_Z = 0.3
# 본 지표를 보는 구간. 40° 아래는 5c 가 이미 맞추는 구간이라 뒤집힐 것이 없다.
TARGET_BANDS = ((40, 50), (50, 60), (60, 90))
# 구간의 복구불가(`ceiling < 1`) 비율이 이 값을 넘으면 그 칸은 정책의 추력 결정을 재지
# 못한다 (delta_c 의 주석). 0.5 는 "절반 이상이 이미 끝난 자세" 를 가르는 선이다.
UNRECOVERABLE_MAX = 0.5


def track_path(name: str) -> str:
    return str(Path(__file__).resolve().parents[1] / "trackb" / "config" / "tracks" / f"{name}.yaml")


def delta_c(flat: list[dict]) -> dict[tuple[int, int], tuple[float, float, int, float]]:
    """뱅크 구간 -> (Δc 평균, 구간 비중, 표본 수, 복구불가 비율). Δc = 명령 c − 필요 c.

    필요 c 는 margin=1 을 만드는 명령이다: margin = (c+1)/2·ceiling 이므로 c_req = 2/ceiling − 1
    (diag_altitude.bank_buckets 와 같은 식 — 여기서는 구간별 **차이**만 뽑는다).

    **`ceiling < 1` 비율을 같이 돌려주는 이유 — Δc 구간표는 날고 있는 스텝과 죽는 중인
    스텝을 섞는다.** `ceiling = t2w·cos φ < 1` 이면 전출력으로도 고도를 유지할 수 없는
    영역 (B) 이라, 거기서는 추력을 어떻게 줘도 Δc 가 음수다 — 즉 그 스텝의 Δc 는 **정책의
    추력 결정이 아니라 자세가 이미 끝난 결과**다. 섞어서 평균하면 붕괴가 깊은 트랙일수록
    칸이 더 음수로 나와서, 고칠 수 있는 오류처럼 보인다.

    실측 예 (P1+P2 최종, 8 에피소드): figure8 60-90° 가 Δc **−5.390** 인데 그 구간의
    **92%** 가 복구 불가였다. Δc −5.39 를 명령 c ≈ −1 에서 내려면 ceiling ≈ 0.371 = 뱅크
    80.5° 로 절대 한계 63.6° 밖이다 — 추력 문제가 아니다. 같은 표의 circle 60-90° 는
    복구불가 20% 라 그 칸은 대체로 유효하고, 40-60° 구간은 3종 전부 0% 로 깨끗하다.
    → **복구불가 비율이 높은 칸은 부호를 읽지 않는다.** 이건 `V` 가 평탄한 구간에 벌점을
    더해도 흡수되는 것과 같은 이야기다 (CLAUDE.md) — 이미 손실 확정된 구간이다.
    """
    bank = np.array([r["bank"] for r in flat])
    cmd = np.array([r["c"] for r in flat])
    ceiling = np.array([r["ceiling"] for r in flat])

    out = {}
    for lo, hi in TARGET_BANDS:
        sel = (bank >= lo) & (bank < hi)
        if sel.sum() == 0:
            out[(lo, hi)] = (float("nan"), 0.0, 0, float("nan"))
            continue
        c_req = 2.0 / ceiling[sel] - 1.0
        out[(lo, hi)] = (
            float(np.mean(cmd[sel] - c_req)),
            float(sel.mean()),
            int(sel.sum()),
            float(np.mean(ceiling[sel] < 1.0)),
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=100)
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    seeds = range(args.seed0, args.seed0 + args.episodes)

    print(f"\n########## {args.model} · {args.episodes} 에피소드/트랙 ##########")
    data = {}
    for name in TRACKS:
        eps, series = collect(model, track_path(name), args.stage, seeds)
        data[name] = (eps, [r for rows in series for r in rows])

    # ---- (1) 뱅크 구간별 Δc — 본 지표 ----
    print("\n[1] 뱅크 구간별 Δc = 명령 c − 필요 c  (>= 0 이면 뒤집힌 것. 5c 는 전부 음수였다)")
    print(f"    괄호는 (구간 비중 · 복구불가 비율). 복구불가 >= {UNRECOVERABLE_MAX:.0%} 인 칸은 "
          "[*] 로 표시하고 판정에서 뺀다 — 추력 결정이 아니라 사망 과정을 재는 칸이다.")
    header = "".join(f"{f'{lo}-{hi}°':>22}" for lo, hi in TARGET_BANDS)
    print(f"{'트랙':>10}{header}")
    flipped = {}
    for name in TRACKS:
        table = delta_c(data[name][1])
        cells = []
        for band in TARGET_BANDS:
            dc, share, n, bad = table[band]
            if n == 0:
                cells.append("—".rjust(22))
                continue
            mark = "[*]" if bad >= UNRECOVERABLE_MAX else "   "
            cells.append(f"{dc:>+9.3f}({share:>3.0%}·{bad:>3.0%}){mark}".rjust(22))
        print(f"{name:>10}{''.join(cells)}")
        # 표본이 있고 **복구 가능 구간이 대부분인** 칸만 본다. 한 구간도 방문하지 않으면
        # 판정 불가다 (노출이 없다). 복구불가 칸은 부호가 자세의 결과라 정책 판정에 못 쓴다.
        seen = [
            table[b][0]
            for b in TARGET_BANDS
            if table[b][2] > 0 and table[b][3] < UNRECOVERABLE_MAX
        ]
        flipped[name] = (all(v >= 0 for v in seen), len(seen))

    # ---- (2) kidney 지면 충돌 비율 ----
    print("\n[2] 지면 충돌 비율 (끝 z < 0.3 = 고도 손실) vs 프레임 충돌 (끝 z >= 0.3 = 조준)")
    for name in TRACKS:
        eps = data[name][0]
        ground = [e for e in eps if e["reason"] == "crash" and e["end_z"] < GROUND_Z]
        frame = [e for e in eps if e["reason"] == "crash" and e["end_z"] >= GROUND_Z]
        other = [e for e in eps if e["reason"] != "crash"]
        print(
            f"{name:>10}  지면 {len(ground)}/{len(eps)} ({len(ground) / len(eps):.0%})  "
            f"프레임 {len(frame)}/{len(eps)}  기타 {len(other)}/{len(eps)} "
            f"({', '.join(sorted({e['reason'] for e in other})) or '-'})"
        )

    # ---- (3) circle 앵커 ----
    print("\n[3] 트랙별 랩·게이트·스텝  (circle 5랩 = 5c 앵커. 깨지면 혼합 전제가 무너진다)")
    for name in TRACKS:
        eps = data[name][0]
        laps = np.mean([e["laps"] for e in eps])
        print(
            f"{name:>10}  랩 {laps:>5.2f}  게이트 {np.mean([e['gates'] for e in eps]):>5.2f}  "
            f"스텝 {np.mean([e['steps'] for e in eps]):>7.1f}  끝z {np.mean([e['end_z'] for e in eps]):>4.2f}"
        )
    circle_laps = float(np.mean([e["laps"] for e in data["circle"][0]]))

    print("\n-- 판정 --")
    for name in TRACKS:
        ok, seen = flipped[name]
        verdict = (
            "유효 구간 없음(판정 불가)" if seen == 0 else ("뒤집힘 ✅" if ok else "아직 음수 ❌")
        )
        print(f"  (1) {name:>8} 40-90° Δc : {verdict}  (유효 {seen}/{len(TARGET_BANDS)} 구간)")
    kid = data["kidney"][0]
    kid_ground = np.mean([e["reason"] == "crash" and e["end_z"] < GROUND_Z for e in kid])
    print(f"  (2) kidney 지면 충돌 : {kid_ground:.0%}  (5c 기준선 100%)")
    print(f"  (3) circle 앵커      : {circle_laps:.2f}랩  {'유지 ✅' if circle_laps >= 5 else '깨짐 ❌'}")


if __name__ == "__main__":
    main()
