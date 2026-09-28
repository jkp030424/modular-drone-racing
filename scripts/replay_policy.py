"""학습된 정책 재생 — GUI로 눈으로 보거나, 헤드리스로 생존율/통과율을 센다.

GUI는 발표 자료용이고 학습 루프와 무관하다 (CLAUDE.md "렌더링": 학습은 항상 DIRECT).

사용:
    # 교란 없이 한 번 + 교란 3회
    python scripts/replay_policy.py runs/stage1_main/final_model.zip --gui --perturbed 3
    # 헤드리스 통계 20 에피소드
    python scripts/replay_policy.py runs/stage1_main/final_model.zip --episodes 20 --perturb
    # 발표 영상 — 트랙 전체 고정 시점 + 궤적, 실시간 속도
    python scripts/replay_policy.py runs/stage5_5a_relyaw/final_model.zip --stage 5 \\
        --track trackb/config/tracks/circle_lap.yaml --gui --realtime --trail --episodes 3

카메라는 **에피소드 리셋 뒤마다 다시 건다.** `BaseAviary.reset()` 의 `p.resetSimulation()` 이
카메라·디버그 패널 설정·디버그 라인을 전부 되돌리기 때문에, 한 번만 잡아두면 두 번째
에피소드부터 기본 시점으로 튄다 (수동으로 각도를 잡아둘 수 없는 것도 같은 이유다).
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
from stable_baselines3 import PPO

from trackb.envs.gate_env import GateEnv, InitPerturb, default_track_path
from trackb.envs.policy_repeat import PolicyRepeatWrapper
from trackb.viz import Trail, follow_drone, hide_debug_panels, set_camera, track_view_defaults

# GateEnv._termination_reason 의 사유 문자열 -> 출력용 한글.
_REASON_KO = {
    "success": "성공",
    "crash": "충돌",
    "out_of_bounds": "이탈",
    "timeout": "만기",
    "unknown": "미상",
}


def run_episode(
    model,
    env,
    seed: int,
    realtime: bool,
    follow: float | None = None,
    cam: dict | None = None,
    trail: Trail | None = None,
) -> dict:
    obs, _ = env.reset(seed=seed)
    inner = env.unwrapped
    start = inner.pos[0, :].copy()
    steps, total, passes = 0, 0.0, 0
    reason, laps = "unknown", 0

    # **리셋 뒤에** 건다. BaseAviary.reset() 의 p.resetSimulation() 이 카메라·디버그 패널
    # 설정·디버그 라인을 전부 되돌리므로, 한 번만 잡아두면 두 번째 에피소드부터 튄다.
    if inner.GUI:
        hide_debug_panels(inner)
        if cam is None:
            cam = track_view_defaults(inner)
        # 추적 카메라도 매 스텝 갱신하지만, 첫 프레임이 기본 시점으로 번쩍이지 않게
        # 여기서도 한 번 잡아둔다.
        if follow is None:
            set_camera(inner, **cam)
        else:
            follow_drone(inner, distance=follow, yaw=cam["yaw"], pitch=cam["pitch"])
    if trail is not None:
        trail.clear()
        trail.add(start)

    while True:
        # deterministic=True — 재생은 정책 평균만 본다. 탐색 노이즈는 학습용이다.
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total += reward
        passes += int(info.get("gate_passed", False))
        if trail is not None:
            trail.add(inner.pos[0, :])
        if inner.GUI and follow is not None:
            follow_drone(inner, distance=follow, yaw=cam["yaw"], pitch=cam["pitch"])
        if realtime:
            time.sleep(1.0 / inner.CTRL_FREQ * inner.policy_step_substeps)
        if terminated or truncated:
            laps = int(info.get("laps", 0))
            reason = str(info.get("termination", "unknown"))
            break

    return {
        "steps": steps,
        "reward": total,
        "passes": passes,
        # terminated 를 추락으로 읽으면 안 된다 — 2단계 수정 이후 **성공도 terminated** 다
        # (GateEnv._computeTerminated 주석). env 가 주는 termination 사유를 그대로 쓴다.
        "reason": reason,
        "laps": laps,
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
    # 고정 카메라. 미지정이면 트랙에서 자동으로 뽑는다(track_view_defaults). 지정한 값은
    # **에피소드 리셋 뒤에도 그대로 다시 걸리므로** 발표 영상에서 시점이 튀지 않는다.
    # yaw/pitch 는 --follow 에도 적용된다.
    ap.add_argument("--cam-distance", type=float, default=None, help="고정 카메라 거리 [m]")
    ap.add_argument("--cam-yaw", type=float, default=None, help="고정 카메라 yaw [deg]")
    ap.add_argument("--cam-pitch", type=float, default=None, help="고정 카메라 pitch [deg]")
    ap.add_argument(
        "--cam-target", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
        help="고정 카메라가 바라보는 점 [m]",
    )
    ap.add_argument("--trail", action="store_true", help="비행 궤적을 선으로 남긴다 (논문 Figure 용)")
    ap.add_argument(
        "--trail-color", type=float, nargs=3, default=[1.0, 0.25, 0.0], metavar=("R", "G", "B"),
        help="궤적 색 0~1 (기본: 주황)",
    )
    ap.add_argument("--trail-width", type=float, default=2.5, help="궤적 선 두께 [px]")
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

        # 트랙에서 뽑은 기본값 위에 --cam-* 로 준 것만 덮어쓴다. 일부만 지정해도 나머지는
        # 자동으로 채워지므로 "거리만 조금 당기고 싶다" 가 한 플래그로 된다.
        cam = track_view_defaults(env.unwrapped)
        if args.cam_distance is not None:
            cam["distance"] = args.cam_distance
        if args.cam_yaw is not None:
            cam["yaw"] = args.cam_yaw
        if args.cam_pitch is not None:
            cam["pitch"] = args.cam_pitch
        if args.cam_target is not None:
            cam["target"] = tuple(args.cam_target)
        # 궤적은 디버그 라인이라 GUI 에서만 의미가 있다 (DIRECT 에서는 조용히 무시).
        trail = (
            Trail(env.unwrapped, color=tuple(args.trail_color), width=args.trail_width)
            if args.trail and args.gui
            else None
        )

        results = []
        for i in range(count):
            results.append(
                run_episode(
                    model,
                    env,
                    seed + i,
                    args.realtime and args.gui,
                    follow=args.follow_distance if args.follow else None,
                    cam=cam,
                    trail=trail,
                )
            )
            r = results[-1]
            print(
                f"[{label}] ep{i:<3d} steps={r['steps']:>4d} reward={r['reward']:+8.2f} "
                f"passes={r['passes']} laps={r['laps']} {_REASON_KO[r['reason']]} z={r['end_z']:.2f}"
            )
        seed += count
        env.close()

        n = len(results)
        # 사유별로 센다. "생존율"은 순환 트랙(loop)에서 의미가 뒤집힌다 — 거기서는 성공 종료가
        # 없고 timeout 이 정상 완주라, 추락/이탈만 따로 봐야 한다.
        counts = Counter(r["reason"] for r in results)
        breakdown = " · ".join(f"{_REASON_KO[k]} {v}" for k, v in counts.most_common())
        crashes = counts["crash"] + counts["out_of_bounds"]
        print(
            f"  └ {label}: {breakdown} (무사고 {n - crashes}/{n}, {100 * (n - crashes) / n:.0f}%) · "
            f"평균 통과 게이트 {np.mean([r['passes'] for r in results]):.2f} · "
            f"평균 랩 {np.mean([r['laps'] for r in results]):.2f} · "
            f"평균 길이 {np.mean([r['steps'] for r in results]):.1f} · "
            f"평균 보상 {np.mean([r['reward'] for r in results]):+.2f}\n"
        )


if __name__ == "__main__":
    main()
