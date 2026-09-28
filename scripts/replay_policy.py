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
    # 자세 축 + 속도 벡터 (사이드슬립을 눈으로 — 빨강 기수축과 노랑 속도선의 벌어짐이 β_body)
    python scripts/replay_policy.py runs/stage5_5a_relyaw/final_model.zip --stage 5 \\
        --track trackb/config/tracks/circle_lap.yaml --gui --realtime --follow \\
        --axes --axes-length 0.8

카메라는 **첫 에피소드에 한 번만 건다.** `BaseAviary.reset()` 의 `p.resetSimulation()` 은
디버그 라인은 지우지만 카메라는 건드리지 않으므로(실측), 매 에피소드 다시 거는 것은 복구가
아니라 덮어쓰기다 — 마우스로 잡아둔 시점이 에피소드마다 튀는 원인이 그것이었다.
고정값으로 매번 되돌리려면 `--cam-lock`.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
from stable_baselines3 import PPO

from trackb.envs.gate_env import GateEnv, InitPerturb, default_track_path
from trackb.envs.policy_repeat import PolicyRepeatWrapper
from trackb.viz import (
    AttitudeAxes,
    Trail,
    follow_drone,
    hide_debug_panels,
    set_camera,
    track_view_defaults,
)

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
    axes: AttitudeAxes | None = None,
    set_view: bool = False,
) -> dict:
    obs, _ = env.reset(seed=seed)
    inner = env.unwrapped
    start = inner.pos[0, :].copy()
    steps, total, passes = 0, 0.0, 0
    reason, laps = "unknown", 0

    # **카메라는 `set_view` 일 때만 건다 — 보통 그 창의 첫 에피소드 한 번이다.**
    # `BaseAviary.reset()` 의 `p.resetSimulation()` 은 디버그 라인은 지우지만 **카메라는
    # 건드리지 않는다** (실측: reset 2초 뒤까지 d/yaw/pitch/target 그대로). 그래서 매
    # 에피소드 다시 거는 것은 복구가 아니라 **덮어쓰기**이고, 사용자가 마우스로 잡아둔
    # 시점을 스크립트가 도로 뺏는다 — "에피소드마다 시점이 튄다" 의 진짜 원인이 이것이었다
    # (예전 `frame_track(inner)` 도 같은 자리에서 같은 일을 했다).
    # 매번 고정값으로 되돌리고 싶으면 `--cam-lock`.
    if inner.GUI:
        # 패널 플래그는 카메라를 움직이지 않으므로 매번 불러도 무해하다 (멱등).
        hide_debug_panels(inner)
        if cam is None:
            cam = track_view_defaults(inner)
        if set_view:
            if follow is None:
                set_camera(inner, **cam)
            else:
                # 추적 카메라는 매 스텝 갱신하지만, 첫 프레임이 기본 시점으로 번쩍이지
                # 않게 여기서도 한 번 잡아둔다.
                follow_drone(inner, distance=follow, yaw=cam["yaw"], pitch=cam["pitch"])
    # 디버그 라인은 리셋에서 실제로 지워지므로(id 가 0 부터 다시 나온다) 내부 상태도
    # 같이 비운다. 안 비우면 다음 에피소드 첫 선이 이전 에피소드 끝점에서 그어진다.
    if trail is not None:
        trail.clear()
        trail.add(start)
    # 축도 같은 이유로 비운다 — 리셋이 디버그 항목을 지워서 들고 있던 id 가 무효다.
    if axes is not None:
        axes.clear()
        axes.update()

    while True:
        # deterministic=True — 재생은 정책 평균만 본다. 탐색 노이즈는 학습용이다.
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total += reward
        passes += int(info.get("gate_passed", False))
        if trail is not None:
            trail.add(inner.pos[0, :])
        if axes is not None:
            axes.update()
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
    ap.add_argument(
        "--cam-lock", action="store_true",
        help="에피소드마다 카메라를 고정값으로 되돌린다 (기본: 첫 에피소드에만 걸고 "
             "이후에는 마우스로 잡은 시점을 그대로 둔다)",
    )
    ap.add_argument("--trail", action="store_true", help="비행 궤적을 선으로 남긴다 (논문 Figure 용)")
    ap.add_argument(
        "--trail-color", type=float, nargs=3, default=[1.0, 0.25, 0.0], metavar=("R", "G", "B"),
        help="궤적 색 0~1 (기본: 주황)",
    )
    ap.add_argument("--trail-width", type=float, default=2.5, help="궤적 선 두께 [px]")
    # 자세 축. 기체(대각 0.09m)에 맞춰 그리면 안 보이므로 길이를 따로 받는다.
    ap.add_argument(
        "--axes", action="store_true",
        help="동체 좌표축을 그린다 (x=빨강 전방 · y=초록 좌 · z=파랑 상)",
    )
    ap.add_argument("--axes-length", type=float, default=0.5, help="축 길이 [m]")
    ap.add_argument("--axes-width", type=float, default=3.0, help="축 선 두께 [px]")
    ap.add_argument(
        "--no-velocity", action="store_true",
        help="--axes 에서 속도 벡터(노랑)를 빼고 축만 그린다",
    )
    # 속도는 길이가 아니라 시간으로 환산한다 — 선 끝이 "그 속도로 이만큼 뒤의 위치" 다.
    ap.add_argument("--vel-seconds", type=float, default=0.2, help="속도 벡터 길이 = 속도 × 이 값 [s]")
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
        # 축도 디버그 라인이라 GUI 에서만 의미가 있다.
        axes = (
            AttitudeAxes(
                env.unwrapped,
                length=args.axes_length,
                width=args.axes_width,
                show_velocity=not args.no_velocity,
                vel_seconds=args.vel_seconds,
            )
            if args.axes and args.gui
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
                    axes=axes,
                    # 이 창(=이 env)의 첫 에피소드에만 건다. 구간이 바뀌면 env 를 새로
                    # 만들어 GUI 창도 새로 열리므로 그때 다시 한 번 걸어야 한다.
                    set_view=(i == 0 or args.cam_lock),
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
