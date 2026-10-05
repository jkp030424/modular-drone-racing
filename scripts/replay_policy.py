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
    # 1인칭 녹화 (PiP 합성) — step 3 에서 GateNet 이 볼 화면. GUI 불필요.
    python scripts/replay_policy.py runs/stage5_5b_loop/final_model.zip --stage 5 \\
        --track trackb/config/tracks/circle.yaml --record logs/video/5b --record-gif
    # 1인칭만 전체 프레임으로 (GateNet 입력 점검용)
    python scripts/replay_policy.py ... --record logs/video/fpv --record-layout fpv --fpv-fov 90
    # 실시간으로 1인칭을 보려면 (GUI 메인 카메라를 기체에 붙인다 — FOV 는 수직 60° 고정)
    python scripts/replay_policy.py ... --gui --realtime --fpv-fullscreen

**GUI 창 안에 1인칭을 작게 겹치는(PiP) 것은 PyBullet 으로 불가능하다.** `getCameraImage` 는
픽셀 배열만 돌려주고 그 배열을 창 위에 그리는 API 가 없다. 그래서 겹친 화면이 필요하면
`--record` 로 오프라인 합성하고, 실시간이 필요하면 `--fpv-fullscreen` 을 쓴다.

카메라는 **첫 에피소드에 한 번만 건다.** `BaseAviary.reset()` 의 `p.resetSimulation()` 은
디버그 라인은 지우지만 카메라는 건드리지 않으므로(실측), 매 에피소드 다시 거는 것은 복구가
아니라 덮어쓰기다 — 마우스로 잡아둔 시점이 에피소드마다 튀는 원인이 그것이었다.
고정값으로 매번 되돌리려면 `--cam-lock`.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter

import numpy as np
from stable_baselines3 import PPO

from trackb.envs.gate_env import GateEnv, InitPerturb, default_track_path
from trackb.envs.policy_repeat import PolicyRepeatWrapper
from trackb.viz import (
    AttitudeAxes,
    FPVCamera,
    FrameRecorder,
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
    "reverse_pass": "역통과",
    "timeout": "만기",
    "unknown": "미상",
}

# 관측 21차원 중 마지막이 카메라 업틸트 [rad] (GateEnv._build_observation 의 concatenate 순서).
# **여기서 관측을 읽는 것이 요점이다** — env 내부값을 읽으면 화면과 정책이 본 각도가 갈릴 수
# 있지만, 관측을 쓰면 정의상 같은 값이라 1인칭 화면이 곧 학습 조건이 된다.
_OBS_UPTILT_IDX = 20


def _uptilt_from_obs(obs) -> float:
    return float(np.asarray(obs, dtype=float).reshape(-1)[_OBS_UPTILT_IDX])


def legacy_abs_yaw(obs, inner):
    """관측 8번을 **절대 월드 yaw 로 되돌린다** — 상대화 이전에 학습된 체크포인트 재생용.

    `GateEnv._build_observation` 은 이제 `wrap(yaw − gate.yaw)` 를 넣는다 (CLAUDE.md
    "그 절벽의 원인은 행동이 아니라 관측 인코딩이었다"). 그 전에 학습된 4단계 체크포인트
    (`stage4_turn120` · `stage4_sliprev120`) 는 절대 yaw 로 배웠으므로, 지금 코드로 그냥
    재생하면 **자기 트랙에서도 무너진다** — 실측으로 4 시드 전부 0 게이트에 crash/이탈이다.
    `single_gate.yaml`(게이트 yaw=0)에서는 두 인코딩이 같아서 1~3단계 체크포인트는 멀쩡하고,
    게이트를 2β 로 돌리는 4단계 트랙에서만 드러난다.

    되돌리는 식은 인코딩의 역이다: `abs = wrap(rel + gate.yaw)`. 환경을 건드리지 않고
    관측 벡터만 고치므로 물리·보상·판정은 전부 현재 코드 그대로다.

    **새로 학습할 때 쓰면 안 된다.** 이건 과거 체크포인트를 다시 보기 위한 호환 껍데기이지
    인코딩 선택지가 아니다 (상대 yaw 를 쓰는 이유는 CLAUDE.md "관측" 절).
    """
    out = np.array(obs, dtype=np.float32)
    flat = out.reshape(-1)
    gate_yaw = inner.TRACK.gates[inner._gate_idx].yaw
    flat[8] = math.atan2(math.sin(flat[8] + gate_yaw), math.cos(flat[8] + gate_yaw))
    return flat.reshape(out.shape)


def run_episode(
    model,
    env,
    seed: int,
    realtime: bool,
    follow: float | None = None,
    cam: dict | None = None,
    trail: Trail | None = None,
    axes: AttitudeAxes | None = None,
    fpv: FPVCamera | None = None,
    recorder: FrameRecorder | None = None,
    set_view: bool = False,
    legacy_yaw: bool = False,
    epilogue: float = 0.0,
    freeze: float = 0.0,
    epilogue_zoom: float = 2.2,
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
        # 전체 화면 1인칭은 메인 카메라를 직접 몬다 — 고정/추적 시점을 걸면 매 스텝 서로
        # 덮어쓰며 싸운다. 그래서 그 모드에서는 여기서 아무것도 걸지 않는다.
        if set_view and not (fpv is not None and fpv.fullscreen):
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
    # 1인칭은 디버그 항목이 아니라 렌더라 리셋의 영향을 안 받는다. 첫 프레임이 이전
    # 에피소드 끝 화면으로 남지 않게 여기서 한 번 갱신만 한다.
    if fpv is not None:
        fpv.update(_uptilt_from_obs(obs))
    # 녹화는 **리셋 직후 상태부터** 담는다. 첫 프레임을 빼면 영상이 이미 움직이는 장면에서
    # 시작해 출발 자세를 확인할 수 없다.
    if recorder is not None:
        recorder.capture(_uptilt_from_obs(obs))

    while True:
        # deterministic=True — 재생은 정책 평균만 본다. 탐색 노이즈는 학습용이다.
        action, _ = model.predict(
            legacy_abs_yaw(obs, inner) if legacy_yaw else obs, deterministic=True
        )
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total += reward
        passes += int(info.get("gate_passed", False))
        if trail is not None:
            trail.add(inner.pos[0, :])
        if axes is not None:
            axes.update()
        # 업틸트는 에피소드마다 다시 뽑히므로 상수로 들고 있지 않고 매번 관측에서 읽는다.
        if fpv is not None:
            fpv.update(_uptilt_from_obs(obs))
        if recorder is not None:
            recorder.capture(_uptilt_from_obs(obs))
        if inner.GUI and follow is not None and not (fpv is not None and fpv.fullscreen):
            follow_drone(inner, distance=follow, yaw=cam["yaw"], pitch=cam["pitch"])
        if realtime:
            time.sleep(1.0 / inner.CTRL_FREQ * inner.policy_step_substeps)
        if terminated or truncated:
            laps = int(info.get("laps", 0))
            reason = str(info.get("termination", "unknown"))
            # **종료 직후 몇 초를 더 담는다.** 에피소드가 끝나는 프레임에서 영상을 끊으면
            # 기체가 추락한 것인지 그냥 낮게 나는 것인지 화면으로 구분되지 않는다
            # (실패 영상의 용도가 "여기서 막힌다" 를 보여주는 것이라 치명적이다).
            # 물리만 계속 돌려 지면에 닿는 장면까지 붙인다 — 그러면 충돌은 알아서 읽히므로
            # 화면에 덧그리는 표시는 두지 않는다 (`FrameRecorder.epilogue` 주석).
            if recorder is not None and epilogue > 0:
                recorder.epilogue(
                    _uptilt_from_obs(obs),
                    seconds=epilogue,
                    freeze_seconds=freeze,
                    zoom=epilogue_zoom,
                )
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
    # 1인칭(FPV). step 3 에서 GateNet 입력이 될 화면을 미리 보는 용도라, 업틸트는 관측
    # 21번째 차원의 값을 그대로 쓴다 (에피소드마다 20~50° 로 랜덤화되는 값).
    ap.add_argument(
        "--fpv-fullscreen", action="store_true",
        help="GUI 메인 화면 전체를 1인칭으로 (주의: PyBullet 제약으로 FOV 수직 60° 고정, "
             "--fpv-fov 무시. --follow/--cam-* 도 무시된다)",
    )
    # 수평 시야각이다 (PyBullet 은 수직을 받지만 카메라 규격·"옆 게이트가 보이는가"는 수평 기준).
    ap.add_argument("--fpv-fov", type=float, default=90.0, help="1인칭 **수평** 시야각 [deg]")
    ap.add_argument(
        "--fpv-every", type=int, default=1,
        help="--fpv-fullscreen 에서 N 스텝마다 카메라를 옮긴다 (녹화는 --record-every)",
    )
    # 녹화 — GUI 안에서 PiP 가 불가능한 것의 대안이자, 발표 영상의 정식 경로다.
    # GUI 를 켜지 않는 것이 기본이다: DIRECT 렌더가 더 빠르고 창 포커스에 안 흔들린다.
    ap.add_argument(
        "--record", type=str, default=None, metavar="DIR",
        help="프레임을 PNG 로 저장한다 (GUI 불필요). 3인칭+1인칭 PiP 를 직접 합성한다",
    )
    ap.add_argument(
        "--record-layout", choices=("pip", "fpv", "chase"), default="pip",
        help="pip=3인칭+1인칭 인셋(기본) · fpv=1인칭 전체 · chase=3인칭만",
    )
    ap.add_argument("--record-width", type=int, default=640, help="녹화 가로 [px] (기본 640)")
    ap.add_argument("--record-height", type=int, default=480, help="녹화 세로 [px] (기본 480)")
    ap.add_argument(
        "--record-inset", type=float, default=0.30, help="PiP 인셋 가로 비율 (기본 0.30)"
    )
    ap.add_argument(
        "--record-every", type=int, default=1,
        help="N 정책 스텝마다 한 프레임 (1=48fps 원본, 2=24fps)",
    )
    ap.add_argument(
        "--record-fps", type=float, default=None,
        help="출력 프레임률 [fps] (기본: 정책 주기 48). 낮추면 슬로모션 — 짧은 4단계 클립용",
    )
    ap.add_argument("--record-no-shadow", action="store_true", help="그림자를 꺼서 ~30%% 빠르게")
    ap.add_argument(
        "--record-gif", action="store_true",
        help="확인용 GIF 도 같이 굽는다 (발표에는 mp4 를 쓸 것)",
    )
    ap.add_argument(
        "--record-no-mp4", action="store_true",
        help="PNG 만 남기고 mp4 합치기를 건너뛴다",
    )
    ap.add_argument(
        "--record-after", type=float, default=0.0, metavar="SEC",
        help="종료 후 물리만 더 돌려 N초 추가 녹화 (충돌 장면 · 실패 영상에 쓴다)",
    )
    ap.add_argument(
        "--record-freeze", type=float, default=0.8, metavar="SEC",
        help="--record-after 끝에서 마지막 프레임을 N초 정지 (기본 0.8)",
    )
    ap.add_argument(
        # 1.8 은 kidney 103 실측(접지 후 3.6m 미끄러짐)에 맞춘 값이다. 2.2 로 빼면
        # 미끄러짐은 다 담기지만 Crazyflie 가 몇 픽셀짜리 점이 되어 접지가 안 읽힌다.
        "--record-after-zoom", type=float, default=1.8, metavar="X",
        help="에필로그에서 카메라를 X배 빼서 미끄러지는 거리를 담는다 (기본 1.8)",
    )
    ap.add_argument(
        "--record-axes", action="store_true",
        help="녹화 화면에 동체 축·속도 벡터를 그린다 (--axes 의 디버그 선은 오프라인 렌더에 안 나온다)",
    )
    ap.add_argument(
        "--legacy-abs-yaw", action="store_true",
        help="관측 8번을 절대 yaw 로 되돌린다 — 상대화 이전 체크포인트(stage4_*) 재생용",
    )
    ap.add_argument("--episodes", type=int, default=1, help="교란 없이 돌릴 에피소드 수")
    ap.add_argument("--perturbed", type=int, default=0, help="교란을 켜고 추가로 돌릴 에피소드 수")
    ap.add_argument("--perturb", action="store_true", help="--episodes 전부를 교란으로 돌린다")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--pos", type=float, default=0.5, help="위치 교란 ±m")
    ap.add_argument("--deg", type=float, default=20.0, help="자세 교란 ±deg")
    ap.add_argument("--vel", type=float, default=0.5, help="속도 교란 ±m/s")
    ap.add_argument("--ang-vel", type=float, default=1.0, help="각속도 교란 ±rad/s")
    ap.add_argument("--z-bump", type=float, default=0.0, help="시작 고도 추가 [m] (P1 뱅크 드릴 재생용)")
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    # `--deg` 하나를 뱅크·요 양쪽에 준다 — 이전 동작(롤·피치·요 공통 반경)과 같은 크기다.
    # z_bump 는 기본 0 으로 둔다: CLAUDE.md 에 적힌 교란 성적(±0.5m/±20° 에서 20/20 등)이
    # 고도 가산 없는 값이라, 기본값을 0.6 으로 두면 같은 명령이 다른 실험이 된다.
    perturb = InitPerturb(
        pos=args.pos,
        # 수직도 `--pos` 와 같은 반경으로 흔든다. 학습 기본값(`pos_z=0`)과 다른 이유는
        # 위에 적은 것과 같다 — CLAUDE.md 의 ±0.5m·±20° 성적이 **3축 전부** 흔든 값이다.
        pos_z=args.pos,
        bank=np.deg2rad(args.deg),
        yaw=np.deg2rad(args.deg),
        vel=args.vel,
        ang_vel=args.ang_vel,
        z_bump=args.z_bump,
    )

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
        # 폴더 이름에는 ASCII 만 쓴다 — 한글 경로는 ffmpeg 호출을 따옴표에 민감하게 만든다.
        label_slug = "perturb" if use_perturb else "ep"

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
        # 1인칭 카메라는 두 소비자가 공유한다 — 전체 화면(GUI 실시간)과 녹화(오프라인).
        # 같은 객체를 쓰는 것이 요점이다: 광축·FOV 계산이 한 곳이라 화면과 녹화본이 갈리지
        # 않는다. `fullscreen=False` 면 `update()` 는 no-op 이고 `render()` 만 쓰인다.
        fpv = FPVCamera(
            env.unwrapped, fov_deg=args.fpv_fov, every=args.fpv_every,
            fullscreen=args.fpv_fullscreen and args.gui,
        )
        if args.fpv_fullscreen and args.gui:
            print("  1인칭: 전체 화면 (FOV 수직 60° 고정 — PyBullet 제약)")

        if args.fpv_fullscreen and not args.gui:
            print("  주의: --fpv-fullscreen 은 --gui 가 있어야 한다. 무시한다.")
        if args.record:
            aspect = args.record_width / args.record_height
            vfov = 2.0 * math.degrees(
                math.atan(math.tan(math.radians(args.fpv_fov) / 2.0) / aspect)
            )
            print(
                f"  녹화: {args.record_layout} · {args.record_width}×{args.record_height} · "
                f"1인칭 수평 {args.fpv_fov:.0f}° = 수직 {vfov:.1f}° · "
                f"{args.record_every} 스텝마다 -> {args.record}"
            )

        results = []
        for i in range(count):
            # **에피소드마다 폴더를 나눈다.** 한 폴더에 섞으면 프레임 번호가 이어져
            # ffmpeg 가 서로 다른 에피소드를 한 영상으로 붙인다. 한 편만 찍을 때는
            # 폴더를 더 파지 않는다 (경로가 길어지기만 한다).
            recorder = None
            if args.record:
                total = sum(c for _, c in plan if c > 0)
                sub = args.record if total == 1 else f"{args.record}/{label_slug}{i}"
                recorder = FrameRecorder(
                    env.unwrapped,
                    sub,
                    fpv,
                    width=args.record_width,
                    height=args.record_height,
                    layout=args.record_layout,
                    inset_frac=args.record_inset,
                    every=args.record_every,
                    shadow=not args.record_no_shadow,
                    follow=args.follow_distance if args.follow else None,
                    cam=cam,
                    fps=(
                        args.record_fps
                        if args.record_fps
                        else int(round(
                            env.unwrapped.CTRL_FREQ / env.unwrapped.policy_step_substeps
                        ))
                    ),
                    axes=args.record_axes,
                    axes_length=args.axes_length,
                    axes_width=int(args.axes_width),
                    vel_seconds=args.vel_seconds,
                )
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
                    fpv=fpv,
                    recorder=recorder,
                    legacy_yaw=args.legacy_abs_yaw,
                    epilogue=args.record_after,
                    freeze=args.record_freeze,
                    epilogue_zoom=args.record_after_zoom,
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
            if recorder is not None:
                info = recorder.finish(mp4=not args.record_no_mp4, gif=args.record_gif)
                print(f"        프레임 {info['frames']}장 -> {info['dir']} ({info['fps']:g}fps)")
                if "mp4" in info:
                    print(f"        영상 -> {info['mp4']} ({info['mp4_mb']}MB)")
                if "mp4_error" in info:
                    print(f"        mp4 실패: {info['mp4_error']}\n        수동: {info['ffmpeg']}")
                if "gif" in info:
                    print(f"        GIF {info['gif_frames']}장 -> {info['gif']}")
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
