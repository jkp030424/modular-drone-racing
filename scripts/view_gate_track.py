"""GUI로 트랙과 드론을 띄워 육안 확인한다 (통과 판정/관측 로직 검증용, 발표 스크린샷용 아님).

카메라는 트랙 전체가 들어오도록 게이트 배치에서 자동으로 잡는다. Crazyflie 가 작아서
고정 카메라로는 점처럼 보이므로, 기체를 볼 때는 --follow 를 쓴다.

사용:
    python scripts/view_gate_track.py
    python scripts/view_gate_track.py --track skydreamer_figure8_tilted --duration 20
    python scripts/view_gate_track.py --track skydreamer_ellipse --follow
    python scripts/view_gate_track.py --list
"""

import argparse
import time
from pathlib import Path

from trackb.envs.gate_env import GateEnv, default_track_path
from trackb.viz import follow_drone, frame_track, hide_debug_panels

TRACK_DIR = default_track_path().parent


def resolve_track(name: str) -> Path:
    """트랙 이름(stem) 또는 경로를 받는다. 이름이면 config/tracks/ 에서 찾는다."""
    candidate = Path(name)
    if candidate.exists():
        return candidate
    for suffix in ("", ".yaml", ".yml"):
        guess = TRACK_DIR / f"{name}{suffix}"
        if guess.exists():
            return guess
    available = ", ".join(sorted(f.stem for f in TRACK_DIR.glob("*.yaml")))
    raise SystemExit(f"트랙을 찾을 수 없다: {name}\n사용 가능: {available}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", default=None, help="트랙 이름 또는 YAML 경로 (기본: single_gate)")
    parser.add_argument("--duration", type=float, default=10.0, help="시뮬레이션 시간 [s]")
    parser.add_argument("--list", action="store_true", help="사용 가능한 트랙 목록만 출력")
    parser.add_argument("--follow", action="store_true", help="드론 추적 카메라 (기본: 트랙 전체 고정)")
    parser.add_argument("--follow-distance", type=float, default=2.5, help="추적 카메라 거리 [m]")
    args = parser.parse_args()

    if args.list:
        for f in sorted(TRACK_DIR.glob("*.yaml")):
            print(f"  {f.stem}")
        return

    track = resolve_track(args.track) if args.track else default_track_path()
    env = GateEnv(gui=True, track=track)
    env.reset(seed=0)
    hide_debug_panels(env)
    frame_track(env)
    print(f"[view_gate_track] {track.name}: 게이트 {len(env.TRACK.gates)}개")

    n_steps = int(args.duration * env.CTRL_FREQ)
    for i in range(n_steps):
        _, _, terminated, truncated, info = env.step(env.hover_action())
        if args.follow:
            follow_drone(env, distance=args.follow_distance)
        time.sleep(env.CTRL_TIMESTEP)
        if terminated or truncated:
            print(f"[view_gate_track] step {i}: 종료 (info={info}), reset")
            env.reset(seed=0)
            if not args.follow:
                frame_track(env)

    env.close()


if __name__ == "__main__":
    main()
