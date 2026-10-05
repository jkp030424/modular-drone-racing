"""종료 경로별 에피소드 누적 보상 비교 — 커리큘럼 단계 전환 전 필수 검증.

CLAUDE.md "종료 구조와 보상 부등호" 참고. 보상 항을 추가하거나 λ를 바꾼 뒤에는 반드시
이걸 돌려서 **목표 행동이 실제로 최적인지** 확인한다. 학습을 돌려보고 아는 건 너무 늦다.

두 가지를 같이 본다.
  - 결정론적(정책 평균만): 경로 간 부등호의 기본값
  - 탐색 노이즈 포함(--std, 학습에 쓸 log_std_init 수준): 실제 학습 중 정책이 보는 부등호.
    CLAUDE.md "탐색 노이즈와 보상 구조" — 결정론적 비교만으로는 불충분하다. std=1.0 에서
    p_Δu 바닥이 p_crash 를 넘겨 자살 정책이 최적이 된 적이 있다.

사용:
    # 스크립트 경로만 (체크포인트 불필요)
    python scripts/compare_paths.py --stage 2
    # 학습된 정책을 경로로 추가
    python scripts/compare_paths.py --stage 2 \
        --policy 호버=runs/stage1_main/final_model.zip \
        --policy 통과=runs/stage2_scratch/checkpoints/stage2_2000000_steps.zip
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from trackb.envs.gate_env import GateEnv, default_track_path
from trackb.envs.policy_repeat import PolicyRepeatWrapper

TERM_ORDER = [
    "r_prog",
    "r_gate",
    "p_rate",
    "p_offset",
    "p_perc",
    "p_slip",
    "p_delta_u",
    "p_u",
    "p_crash",
]


def rollout(env, act_fn, seed: int, std, rng: np.random.Generator) -> dict:
    """한 에피소드를 끝까지 돌리고 항별 누적과 종료 사유를 돌려준다.

    `std` 는 스칼라 또는 **길이 4 벡터**다 (`[c, ωx, ωy, ωz]`). 벡터가 필요한 이유는 P2 가
    추력 채널만 열기 때문이다 — 전 채널을 올리면 circle 앵커(+194.68)가 무너진다
    (CLAUDE.md "탐색을 올리면 안 되는 단계다"). 스칼라로만 재면 그 비대칭이 안 보인다.
    """
    obs, _ = env.reset(seed=seed)
    acc: dict[str, float] = {}
    total, steps = 0.0, 0
    reason = "timeout"
    laps, gates = 0, 0
    offsets: list[float] = []

    while True:
        action = np.asarray(act_fn(obs, env.unwrapped), dtype=float).reshape(1, 4)
        if np.any(np.asarray(std) > 0.0):
            # 학습 중 정책이 실제로 내보내는 것과 같은 가우시안 탐색 노이즈.
            action = np.clip(action + rng.normal(0.0, std, action.shape), -1.0, 1.0)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        steps += 1
        for name, value in info.get("reward_terms", {}).items():
            acc[name] = acc.get(name, 0.0) + value
        if info.get("gate_passed", False):
            gates += 1
            offsets.append(float(info.get("pass_offset", 0.0)))
        if terminated or truncated:
            laps = int(info.get("laps", 0))
            reason = info.get("termination", "timeout")
            break

    return {
        "total": total,
        "steps": steps,
        "reason": reason,
        "terms": acc,
        "offsets": offsets,
        "laps": laps,
        "gates": gates,
    }


def scripted_paths(env: GateEnv) -> dict:
    """모델 없이 만들 수 있는 대표 경로들. 액션은 [c, wx, wy, wz] 정규화 값이다."""
    hover_c = float(env.hover_action()[0, 0])

    def hover(obs, e):
        return [hover_c, 0.0, 0.0, 0.0]

    def fall(obs, e):
        # 추력 최소 -> 즉시 추락. "빨리 끝내기"가 이득인지 보는 기준선.
        return [-1.0, 0.0, 0.0, 0.0]

    # 피치 레이트 부호: **+가 전진(+x_body)이다.** 실측으로 확인했다 — 호버 추력에 ω_y=±0.05
    # 를 30스텝 주면 x=+0.168 / −0.168 로 갈린다. 아래 두 경로는 한동안 −(후진)로 되어 있어서
    # "게이트로 기어간다/돌진한다"는 이름과 반대로 날고 있었다 (r_prog 가 −5 로 나온 이유).
    def creep(obs, e):
        # 아주 약한 전진 피치. 게이트 쪽으로 기어가며 r_prog 만 조금씩 긁는 경로
        # (2단계 첫 실험에서 워밍스타트가 수렴한 국소 최적이 정확히 이것이었다).
        return [hover_c + 0.02, 0.0, 0.02, 0.0]

    def dive(obs, e):
        # 강한 전진 -> 게이트를 향해 돌진. 통과하거나 프레임에 박히거나 이탈한다.
        # 주의: 이건 각도가 아니라 **레이트** 명령이라 계속 주면 피치가 쌓여 뒤집힌다.
        # "무보정 상수 명령" 기준선이고, 실제 목표 행동의 기준선은 아래 '유도'다.
        return [hover_c + 0.25, 0.0, 0.18, 0.0]

    return {"호버(만기)": hover, "즉시추락": fall, "크립": creep, "돌진": dive, "유도": guidance(env)}


def guidance(env: GateEnv):
    """목표 게이트를 향해 날아가는 고정 유도 법칙.

    **순환 트랙에서는 이게 없으면 compare_paths 가 자기 질문에 답할 수 없다.** 호버·추락·
    크립·돌진은 circle 에서 게이트를 한 개도 못 지나므로, "완주가 정말 최적인가" 를 물어도
    비교 대상이 표에 없다. 게다가 loop 트랙에는 success 종료가 아예 없어서(마지막 게이트를
    지나도 첫 게이트로 돌아간다) 기존 판정 기준 자체가 성립하지 않는다.

    최적 경로가 아니라 **완주 가능한 하한**이다. 학습된 정책은 이보다 나아야 한다.

    구조: 월드 xy 속도 제어 -> 목표 롤·피치 -> 각속도 P. 요는 translation 과 분리해서
    조준점 방위만 따라간다(카메라 지향 = p_perc 용).

    **요로 선회하려고 하면 안 된다 — 이게 첫 두 시도가 실패한 이유다 (실측).**
    쿼드로터에는 방향타가 없다. 기수만 돌리면 속도 벡터는 그대로 직진한다. 실제 로그:
    기수는 62°→154° 로 돌았는데 피치는 +1.4° 로 거의 수평이라 횡가속이 없었고, 드론은
    출발 방향 그대로 직진해 게이트 1 의 프레임 내측(중심에서 0.71m, 내경 반폭 0.75m)에
    스쳐 충돌했다 — 105스텝, 0게이트. 선회는 **롤로 기울여** 횡가속을 만들어야 한다.

    부호는 실측으로 고정했다: ω_y = +0.05 -> 전진(+x_body), ω_x = −0.05 -> 좌(+y_body).
    즉 목표 롤은 좌향 가속의 **음수**다. 호버 자세에서는 둘 다 안 보이니 눈으로 못 잡는다.

    속도 v_des 는 **r_prog 클립의 설계 속도(4.0 m/s)에 맞춰 3.5 m/s 로 둔다.**
    한때 2.0 으로 묶어 뒀는데(선회 반경 v²/(g·tanφ) 를 걱정해서) 그러면 기준선이 설계
    속도보다 느려서, 1랩 분량 상한(circle_lap 672스텝)에 **기준선 자신이 못 닿는다** —
    게이트 4개 중 2개만 지나고 timeout 이라 "완주가 최적인가"를 물을 수가 없었다.
    선회 반경 계산(`scripts/turn_radius.py`)으로는 circle 의 r=6.00m 를 3.5 m/s 로 도는 데
    11.8° 뱅크면 되고, 이는 75% 추력 여유(53.7°) 한참 안쪽이다. 걱정이 과했다.
    조준점을 게이트 중심이 아니라 진입축 뒤 1.5m 로 두는 이유: 중심을 직접 조준하면
    비스듬히 들어가 통과 직후 바깥으로 튀어나간다.

    게인은 눈으로 맞춘 값이고 튜닝 대상이 아니다 — 기준선이라 '되기만' 하면 된다.
    """
    rate_max = env.CTBR_CONFIG.max_body_rate
    # 정규화 추력 c -> 전출력 대비 비율. 고도 보정을 비율 단위로 해야 t2w 와 무관해진다.
    hover_frac = (float(env.hover_action()[0, 0]) + 1.0) / 2.0
    v_des, approach, g = 3.5, 1.5, 9.8
    tilt_max = 0.35  # 목표 롤·피치 상한 [rad] ≈ 20°

    def guide(obs, e):
        pos, rpy, vel = e.pos[0], e.rpy[0], e.vel[0]
        gate = e.TRACK.gates[e._gate_idx]
        # 게이트 로컬 +x = 통과 방향. 멀리 있으면 진입축 뒤쪽을 조준해 정면으로 들어가게 한다.
        axis = gate.rotation()[:, 0]
        aim = gate.position - approach * axis
        if float(np.dot(pos - aim, axis)) > 0.0:  # 이미 조준점을 지났으면 중심을 본다
            aim = gate.position

        d = aim[0:2] - pos[0:2]
        dist = max(float(np.linalg.norm(d)), 1e-6)
        # 조준점은 통과점이지 정지점이 아니라 감속이 거의 필요 없다. 다만 0 으로 두면
        # 조준점을 빠르게 지나쳐 게이트 중심으로 급선회하다 프레임에 박는다 (실측: 232스텝,
        # 1게이트, 중심오차 0.496). 아주 가까울 때만 줄인다 — 계수 2.5 면 1.4m 밖에서는
        # v_des 가 그대로 나간다. (계수 1.5 는 게이트마다 감속·재가속해 평균 2.04 m/s 였다.)
        v_cmd = d / dist * min(v_des, 2.5 * dist)
        a_cmd = 2.0 * (v_cmd - vel[0:2])
        a_norm = float(np.linalg.norm(a_cmd))
        if a_norm > 4.0:  # 횡가속 상한 [m/s²]. tilt_max 와 짝이다 (g·tan20° ≈ 3.6)
            a_cmd = a_cmd / a_norm * 4.0

        # 월드 가속 명령을 기수 기준으로 분해 -> 목표 자세. 여기서 translation 이 결정된다.
        c, s = math.cos(rpy[2]), math.sin(rpy[2])
        a_fwd = c * a_cmd[0] + s * a_cmd[1]
        a_left = -s * a_cmd[0] + c * a_cmd[1]
        pitch_des = float(np.clip(a_fwd / g, -tilt_max, tilt_max))
        roll_des = float(np.clip(-a_left / g, -tilt_max, tilt_max))
        wy = 8.0 * (pitch_des - rpy[1]) / rate_max[1]
        wx = 8.0 * (roll_des - rpy[0]) / rate_max[0]

        # 요는 조준점 방위만 따라간다. 선회에 기여하지 않으니 게인을 낮게 둔다(p_rate 절약).
        bearing = math.atan2(d[1], d[0])
        e_yaw = math.atan2(math.sin(bearing - rpy[2]), math.cos(bearing - rpy[2]))
        wz = 3.0 * e_yaw / rate_max[2]

        # 추력: 기울면 수직 성분이 cos 만큼 줄어드니 1/cos 로 되돌린다.
        tilt = max(math.cos(rpy[0]) * math.cos(rpy[1]), 0.3)
        frac = hover_frac / tilt + 0.15 * (gate.position[2] - pos[2]) - 0.10 * vel[2]
        return np.clip([2.0 * frac - 1.0, wx, wy, wz], -1.0, 1.0)

    return guide


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--track", type=str, default=str(default_track_path()))
    ap.add_argument("--std", type=float, default=0.135, help="탐색 노이즈 (log_std_init=-2 상당)")
    ap.add_argument(
        "--std-thrust",
        type=float,
        default=None,
        help="추력 채널(c)만 다른 노이즈로 둔다 (P2: 각속도는 --std 유지). 미지정이면 --std 공통",
    )
    ap.add_argument("--episodes", type=int, default=5, help="노이즈 구간 평균 낼 에피소드 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--bearing-max",
        type=float,
        default=None,
        help="4단계 선회 드릴의 β 랜덤화 범위 [deg]. 커리큘럼 램프 수준을 재현한다 "
        "(0 이면 정면 게이트 = 워밍스타트 조건, 미지정이면 트랙 상한)",
    )
    ap.add_argument(
        "--policy",
        action="append",
        default=[],
        metavar="이름=경로",
        help="학습된 정책을 경로로 추가 (여러 번 지정 가능)",
    )
    args = ap.parse_args()

    env = PolicyRepeatWrapper(GateEnv(gui=False, curriculum_stage=args.stage, track=args.track))
    if args.bearing_max is not None:
        env.unwrapped.set_bearing_max_deg(args.bearing_max)
    paths = scripted_paths(env.unwrapped)

    for spec in args.policy:
        label, _, path = spec.partition("=")
        from stable_baselines3 import PPO

        model = PPO.load(path, device="cpu")
        # 이전 단계 체크포인트는 관측 차원이 작을 수 있다 (4단계에서 업틸트가 21번째로 추가됨).
        # 앞쪽 차원은 그대로이므로 잘라서 먹인다 — 학습 시 입력층 확장(train_stage1)의
        # "새 열 0" 과 수치적으로 같은 동작이라 비교 기준선으로 쓸 수 있다.
        dim = int(model.observation_space.shape[-1])
        paths[label] = lambda obs, e, _m=model, _d=dim: _m.predict(obs[..., :_d], deterministic=True)[0]

    loop = bool(env.unwrapped.TRACK.loop)
    # 게이트 방위각이 에피소드마다 바뀌는 트랙(4단계 선회 드릴)은 결정론적 구간도 평균을
    # 내야 한다 — 한 에피소드만 보면 그 한 번의 β 를 트랙 전체로 착각한다. 시드가 경로마다
    # 같으므로 β 열은 경로 간 정렬돼 있다.
    det_n = args.episodes if env.unwrapped.BEARING_CEIL_DEG is not None else 1
    # 채널별 노이즈 벡터 [c, ωx, ωy, ωz]. 추력만 열었을 때 circle 앵커가 버티는지가 P2 의
    # 사전 확인 항목이라, 스칼라와 벡터를 같은 스크립트로 재야 비교가 된다.
    noise = np.full(4, args.std, dtype=float)
    noise_tag = f"std={args.std}"
    if args.std_thrust is not None:
        noise[0] = args.std_thrust
        noise_tag = f"std c={args.std_thrust} / ω={args.std}"
    for tag, std, n in [("결정론적", 0.0, det_n), (f"노이즈 {noise_tag}", noise, args.episodes)]:
        print(f"\n===== {tag} =====")
        print(f"{'경로':<14} {'누적보상':>10} {'스텝':>6} {'게이트':>6} {'랩':>4} {'종료':>14} {'중심오차':>8}   항별")
        rows = []
        for label, fn in paths.items():
            rng = np.random.default_rng(args.seed)
            runs = [rollout(env, fn, args.seed + i, std, rng) for i in range(n)]
            total = float(np.mean([r["total"] for r in runs]))
            steps = float(np.mean([r["steps"] for r in runs]))
            gates = float(np.mean([r["gates"] for r in runs]))
            laps = float(np.mean([r["laps"] for r in runs]))
            reasons = {}
            for r in runs:
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
            reason = max(reasons, key=reasons.get)
            terms = {k: float(np.mean([r["terms"].get(k, 0.0) for r in runs])) for k in TERM_ORDER}
            detail = " ".join(f"{k}={terms[k]:+.2f}" for k in TERM_ORDER if abs(terms[k]) >= 0.005)
            # 통과한 스텝만 모은다. 통과가 없으면 "-" — 0.0 으로 쓰면 안 지나간 경로가
            # 중심을 완벽히 통과한 것처럼 보인다.
            off = [o for r in runs for o in r["offsets"]]
            off_txt = f"{np.mean(off):>8.3f}" if off else f"{'-':>8}"
            print(
                f"{label:<14} {total:>+10.2f} {steps:>6.0f} {gates:>6.1f} {laps:>4.1f} "
                f"{reason:>14} {off_txt}   {detail}"
            )
            rows.append({"label": label, "total": total, "reason": reason, "laps": laps, "gates": gates})

        best = max(rows, key=lambda r: r["total"])
        if loop:
            # 순환 트랙에는 success 종료가 없다 — 마지막 게이트를 지나도 첫 게이트로 돌아간다.
            # 목표는 "완주" 이므로 판정 기준은 '가장 많이 도는 경로가 가장 높은 보상을 받는가'다.
            most = max(rows, key=lambda r: (r["laps"], r["gates"]))
            ok = most["laps"] >= 1.0 and best["label"] == most["label"]
            note = f"완주 최다={most['label']}({most['laps']:.1f}랩)"
            verdict = "OK" if ok else "!! 목표 행동(완주)이 최적이 아니다"
            print(f"  -> 최적 보상={best['label']} ({best['total']:+.2f}) · {note}  {verdict}")
        else:
            winner = "성공" if best["reason"] == "success" else best["reason"]
            verdict = "OK" if best["reason"] == "success" else "!! 목표 행동이 최적이 아니다"
            print(f"  -> 최적 경로: {best['label']} ({best['total']:+.2f}, {winner})  {verdict}")

    env.close()


if __name__ == "__main__":
    main()
