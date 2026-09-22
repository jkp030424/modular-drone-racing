"""학습된 정책 재생 — GUI로 눈으로 보거나, 헤드리스로 생존율/통과율을 센다.

GUI는 발표 자료용이고 학습 루프와 무관하다 (CLAUDE.md "렌더링": 학습은 항상 DIRECT).

사용:
    # 교란 없이 한 번 + 교란 3회
    python scripts/replay_policy.py runs/stage1_main/final_model.zip --gui --perturbed 3
    # 헤드리스 통계 20 에피소드
    python scripts/replay_policy.py runs/stage1_main/final_model.zip --episodes 20 --perturb
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from stable_baselines3 import PPO

from trackb.envs.gate_env import GateEnv, InitPerturb, default_track_path
from trackb.envs.policy_repeat import PolicyRepeatWrapper
from trackb.viz import follow_drone, frame_track, hide_debug_panels


def run_episode(model, env, seed: int, realtime: bool, follow: float | None = None) -> dict:
    obs, _ = env.reset(seed=seed)
    inner = env.unwrapped
    start = inner.pos[0, :].copy()
    steps, total, passes = 0, 0.0, 0

    if inner.GUI:
        hide_debug_panels(inner)
        # 추적 카메라는 매 스텝 갱신하므로 여기서 한 번 잡을 필요가 없다.
        if follow is None:
            frame_track(inner)

    while True:
        # deterministic=True — 재생은 정책 평균만 본다. 탐색 노이즈는 학습용이다.
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total += reward
        passes += int(info.get("gate_passed", False))
        if inner.GUI and follow is not None:
            follow_drone(inner, distance=follow)
        if realtime:
            time.sleep(1.0 / inner.CTRL_FREQ * inner.policy_step_substeps)
        if terminated or truncated:
            break

    return {
        "steps": steps,
        "reward": total,
        "passes": passes,
        "crashed": bool(terminated),  # truncated = 만기 생존, terminated = 추락·이탈
        "start_z": float(start[2]),
        "end_z": float(inner.pos[0, 2]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--track", type=str, default=str(default_track_path()))
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--realtime", action="store_true", help="GUI에서 실시간 속도로 재생")
    ap.add_argument("--follow", action="store_true", help="드론 추적 카메라 (기본: 트랙 전체 고정)")
    ap.add_argument("--follow-distance", type=float, default=2.5, help="추적 카메라 거리 [m]")
    ap.add_argument("--episodes", type=int, default=1, help="교란 없이 돌릴 에피소드 수")
    ap.add_argument("--perturbed", type=int, default=0, help="교란을 켜고 추가로 돌릴 에피소드 수")
    ap.add_argument("--perturb", action="store_true", help="--episodes 전부를 교란으로 돌린다")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--pos", type=float, default=0.5, help="위치 교란 ±m")
    ap.add_argument("--deg", type=float, default=20.0, help="자세 교란 ±deg")
    ap.add_argument("--vel", type=float, default=0.5, help="속도 교란 ±m/s")
    ap.add_argument("--ang-vel", type=float, default=1.0, help="각속도 교란 ±rad/s")
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    perturb = InitPerturb(args.pos, np.deg2rad(args.deg), args.vel, args.ang_vel)

    plan = [(False, args.episodes)] if not args.perturb else [(True, args.episodes)]
    if args.perturbed:
        plan.append((True, args.perturbed))

    seed = args.seed
    for use_perturb, count in plan:
        if count <= 0:
            continue
        env = PolicyRepeatWrapper(
            GateEnv(
                gui=args.gui,
                curriculum_stage=args.stage,
                track=args.track,
                init_perturb=perturb if use_perturb else None,
            )
        )
        label = f"교란 ±{args.pos}m/±{args.deg}°" if use_perturb else "교란 없음"
        results = []
        for i in range(count):
            results.append(
                run_episode(
                    model,
                    env,
                    seed + i,
                    args.realtime and args.gui,
                    follow=args.follow_distance if args.follow else None,
                )
            )
            r = results[-1]
            print(
                f"[{label}] ep{i:<3d} steps={r['steps']:>4d} reward={r['reward']:+8.2f} "
                f"passes={r['passes']} {'추락' if r['crashed'] else '생존'} z={r['end_z']:.2f}"
            )
        seed += count
        env.close()

        n = len(results)
        survived = sum(not r["crashed"] for r in results)
        passed = sum(r["passes"] > 0 for r in results)
        print(
            f"  └ {label}: 생존 {survived}/{n} ({100 * survived / n:.0f}%) · "
            f"게이트 통과 {passed}/{n} ({100 * passed / n:.0f}%) · "
            f"평균 길이 {np.mean([r['steps'] for r in results]):.1f} · "
            f"평균 보상 {np.mean([r['reward'] for r in results]):+.2f}\n"
        )


if __name__ == "__main__":
    main()
