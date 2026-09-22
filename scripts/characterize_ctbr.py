"""CTBR 각속도 루프 스텝 응답 특성화.

config의 게인이 의도한 대로 동작하는지 실측으로 확인한다.
kp = 1/시간상수 로 잡았으므로, 측정된 63% 상승시간이 1/kp 와 맞아야 근거가 성립한다.

기체 스펙이 바뀌면(커리큘럼 step 2 내부 작업 4번) URDF와 config를 교체한 뒤
이 스크립트를 다시 돌려서 게인을 재확인할 것.

사용:
    python scripts/characterize_ctbr.py
    python scripts/characterize_ctbr.py --ctrl-freq 120
"""

import argparse

import numpy as np
from scipy.spatial.transform import Rotation

from trackb.envs.ctbr_aviary import CTBRAviary

AXES = ["roll", "pitch", "yaw"]


class _BareCTBRAviary(CTBRAviary):
    """보상/종료가 없는 최소 환경 — 액션 레이어만 떼어내 본다."""

    def _computeReward(self):
        return 0.0

    def _computeTerminated(self):
        return False

    def _computeTruncated(self):
        return False

    def _computeInfo(self):
        return {}


def step_response(axis: int, cmd_norm: float, ctrl_freq: int, duration: float = 0.5):
    """한 축에 스텝 각속도를 명령하고 동체 각속도 시계열을 기록한다."""
    env = _BareCTBRAviary(
        ctrl_freq=ctrl_freq, pyb_freq=max(ctrl_freq, 240), initial_xyzs=np.array([[0, 0, 3.0]])
    )
    env.reset(seed=0)

    action = env.hover_action()
    action[0, 1 + axis] = cmd_norm
    target = cmd_norm * env.CTBR_CONFIG.max_body_rate[axis]

    n = int(duration * ctrl_freq)
    measured = np.zeros((n, 3))
    for i in range(n):
        env.step(action)
        s = env._getDroneStateVector(0)
        measured[i] = Rotation.from_quat(s[3:7]).as_matrix().T @ s[13:16]

    env.close()
    return measured, target, np.arange(1, n + 1) / ctrl_freq


def analyze(measured, target, t, axis):
    """정상상태 오차 / 시간상수 / 오버슈트 / 축간 커플링."""
    tail = measured[int(0.8 * len(measured)) :, axis]
    steady = float(np.mean(tail))
    ss_err = abs(steady - target) / abs(target) * 100

    # 63.2% 도달 시점 = 1차 지연 시간상수
    thresh = 0.632 * target
    reached = np.where(measured[:, axis] >= thresh)[0] if target > 0 else np.where(measured[:, axis] <= thresh)[0]
    tau = t[reached[0]] * 1000 if len(reached) else float("nan")

    peak = np.max(measured[:, axis]) if target > 0 else np.min(measured[:, axis])
    overshoot = max(0.0, (peak - target) / target * 100) if target > 0 else max(0.0, (target - peak) / abs(target) * 100)

    others = [i for i in range(3) if i != axis]
    coupling = max(abs(np.mean(measured[int(0.8 * len(measured)) :, i])) for i in others)
    coupling_pct = coupling / abs(target) * 100

    return ss_err, tau, overshoot, coupling_pct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl-freq", type=int, default=240)
    args = ap.parse_args()

    env = _BareCTBRAviary(ctrl_freq=args.ctrl_freq, pyb_freq=max(args.ctrl_freq, 240))
    cfg = env.CTBR_CONFIG
    env.close()

    print(f"\nCTBR 각속도 루프 특성화  (ctrl_freq = {args.ctrl_freq} Hz)")
    print(f"config kp = {cfg.kp}  ->  이론 시간상수 = {1000 / cfg.kp} ms")
    print(f"max_body_rate = {cfg.max_body_rate} rad/s\n")
    print(f"{'축':<6}{'명령':>10}{'정상상태오차':>14}{'시간상수':>12}{'이론':>9}{'오버슈트':>11}{'축간커플링':>12}")
    print("-" * 76)

    for axis in range(3):
        cmd = 0.5
        measured, target, t = step_response(axis, cmd, args.ctrl_freq)
        ss_err, tau, overshoot, coupling = analyze(measured, target, t, axis)
        print(
            f"{AXES[axis]:<6}{target:>8.2f} r/s{ss_err:>12.1f} %{tau:>10.1f} ms"
            f"{1000 / cfg.kp[axis]:>7.1f} ms{overshoot:>9.1f} %{coupling:>10.1f} %"
        )
    print()


if __name__ == "__main__":
    main()
