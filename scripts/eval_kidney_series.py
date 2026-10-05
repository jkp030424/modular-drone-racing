"""체크포인트 열에 대해 **kidney 지면 충돌 비율과 게이트 수**만 찍는다.

`eval_bank_drill.py` 는 3종 전부(circle 1441 스텝 포함)를 돌아서 체크포인트 20개에
쓰기엔 너무 느리다. 여기서는 kidney 단독 학습의 판정에 필요한 두 값만 본다
(CLAUDE.md "성공 판정은 figure8 통과율이 아니다" 의 (2) 항목).

지면 충돌 vs 프레임 충돌은 `eval_bank_drill.GROUND_Z` 와 **같은 기준**으로 가른다 —
두 스크립트의 숫자를 나란히 읽어야 하므로 상수를 재정의하지 않고 가져온다.

사용:
    python scripts/eval_kidney_series.py --run runs/stage5_kidney_solo [--episodes 8]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.diag_altitude import collect  # noqa: E402
from scripts.eval_bank_drill import GROUND_Z, track_path  # noqa: E402


def checkpoints(run: Path) -> list[tuple[int, Path]]:
    """(스텝, 경로) 를 스텝 순으로. `final_model.zip` 은 맨 뒤에 붙인다."""
    found: list[tuple[int, Path]] = []
    for path in (run / "checkpoints").glob("*_steps.zip"):
        match = re.search(r"_(\d+)_steps\.zip$", path.name)
        if match:
            found.append((int(match.group(1)), path))
    found.sort()
    final = run / "final_model.zip"
    if final.exists():
        found.append((-1, final))
    return found


def row(model, track: str, stage: int, episodes: int, seed0: int) -> dict:
    eps, _ = collect(model, track, stage, range(seed0, seed0 + episodes))
    ground = [e for e in eps if e["reason"] == "crash" and e["end_z"] < GROUND_Z]
    frame = [e for e in eps if e["reason"] == "crash" and e["end_z"] >= GROUND_Z]
    return dict(
        n=len(eps),
        gates=float(np.mean([e["gates"] for e in eps])),
        laps=float(np.mean([e["laps"] for e in eps])),
        steps=float(np.mean([e["steps"] for e in eps])),
        end_z=float(np.mean([e["end_z"] for e in eps])),
        ground=len(ground),
        frame=len(frame),
        oob=sum(1 for e in eps if e["reason"] == "out_of_bounds"),
        rev=sum(1 for e in eps if e["reason"] == "reverse_pass"),
        timeout=sum(1 for e in eps if e["reason"] == "timeout"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--track", default="kidney")
    ap.add_argument("--stage", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=100)
    args = ap.parse_args()

    run = Path(args.run)
    path = track_path(args.track)
    found = checkpoints(run)
    if not found:
        raise SystemExit(f"체크포인트가 없다: {run}")

    print(f"\n==== {run.name} · {args.track} · {args.episodes} 에피소드 ====")
    print(
        f"{'steps':>9}  {'게이트':>6} {'랩':>4} {'스텝':>7} {'끝z':>6} "
        f"| {'지면':>4} {'프레임':>5} {'이탈':>4} {'역통과':>5} {'만기':>4}"
    )
    for steps, ckpt in found:
        model = PPO.load(str(ckpt), device="cpu")
        r = row(model, path, args.stage, args.episodes, args.seed0)
        label = "final" if steps < 0 else f"{steps/1e6:.1f}M"
        print(
            f"{label:>9}  {r['gates']:>6.2f} {r['laps']:>4.2f} {r['steps']:>7.1f} "
            f"{r['end_z']:>6.2f} | {r['ground']:>2d}/{r['n']:<2d} {r['frame']:>5d} "
            f"{r['oob']:>4d} {r['rev']:>5d} {r['timeout']:>4d}",
            flush=True,
        )


if __name__ == "__main__":
    main()
