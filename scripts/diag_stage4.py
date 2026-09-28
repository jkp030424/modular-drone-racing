"""4단계 선회 드릴 진단 — "의도한 행동(선회)이 성공의 유일한 길인가" 를 사후 검증한다.

β_max=120° 로 직선 우회를 막았는데도 통과율 1.00 · yaw_follow 0.005 가 나왔다. 즉 직선이
아닌 **다른** 우회 경로가 있다. 쿼드로터는 방향타가 없는 대신 기수를 고정한 채 롤·피치만으로
횡·후진 이동을 할 수 있으므로, 후보는 "기수 고정 + 속도 벡터만 돌리기" 다.

결정적 측정은 통과 직전의 **동체 좌표계 속도 방향** β_body 다:
  0°   기수 방향 전진      = 진짜 선회
  90°  완전 횡이동          = 우회 (기수 안 돌림)
  180° 후진

평균은 쉬운 β 와 어려운 β 를 섞어 뭉개므로 **실제 β 로 버킷을 나눈다.** 또 β>90° 에서는
yaw_follow = yaw/(2β) 의 분모가 180° 를 넘어 해석이 흐려지므로 **각도 원값**으로 본다.

같이 재는 것: 기수를 게이트로 향한 채 접근하는 기준 경로(compare_paths 의 `유도`)와의
p_perc · p_rate 차이. 그 차이로 "λ 를 얼마로 올리면 기수 정렬이 이득이 되는가" 를 역산하고,
그 λ 가 5단계 예산(1441 스텝)에서 p_crash 를 넘지 않는지 확인한다.

사용: python scripts/diag_stage4.py --model runs/stage4_turn120/final_model.zip
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pybullet as p
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_paths import guidance  # noqa: E402
from trackb.envs.gate_env import GateEnv  # noqa: E402
from trackb.envs.policy_repeat import PolicyRepeatWrapper  # noqa: E402

BUCKETS = [(0, 30), (30, 60), (60, 90), (90, 120)]


def rollout(env, inner, act_fn, seed: int) -> dict:
    """한 에피소드. 통과 직전 상태와 항별 누적을 모은다."""
    obs, _ = env.reset(seed=seed)
    total = 0.0
    # p_slip 이 이 진단의 핵심 항이다 — 기수를 진행 방향으로 돌리게 만드는 유일한 신호이고,
    # β_body 가 줄었는지와 부호가 맞아야 한다 (안 맞으면 다른 이유로 줄어든 것이다).
    acc = dict.fromkeys(
        ("p_perc", "p_slip", "p_rate", "p_offset", "p_delta_u", "p_u", "p_crash"), 0.0
    )
    prog = 0.0
    theta_sum = 0.0
    n_over = n = 0
    over = dict.fromkeys((30, 40, 50, 60), 0)
    course0 = None
    last = None  # (β_body, 속력, 월드 침로)

    while True:
        obs, reward, term, trunc, info = env.step(act_fn(obs, inner))
        total += reward
        terms = info.get("reward_terms", {})
        for k in acc:
            acc[k] += terms.get(k, 0.0)
        prog += terms.get("r_prog", 0.0) + terms.get("r_gate", 0.0)

        rot = np.array(p.getMatrixFromQuaternion(inner.quat[0, :])).reshape(3, 3)
        theta = inner._camera_angle_to_gate(inner.pos[0, :], rot)
        theta_sum += theta
        n_over += int(theta > np.deg2rad(60.0))
        for d in over:
            over[d] += int(theta > np.deg2rad(float(d)))
        n += 1

        v = inner.vel[0, :]
        speed = float(np.linalg.norm(v[0:2]))
        if speed > 0.3:
            course = math.atan2(v[1], v[0])
            if course0 is None:
                course0 = course
            v_body = rot.T @ v
            last = (math.atan2(v_body[1], v_body[0]), speed, course)

        if term or trunc:
            break

    beta = np.rad2deg(info.get("gate_bearing", 0.0))
    return dict(
        beta=beta,
        ok=info.get("termination") == "success",
        term=info.get("termination"),
        yaw=np.rad2deg(info.get("yaw_rotation", 0.0)),
        target=2.0 * beta,
        body=np.rad2deg(last[0]) if last else np.nan,
        speed=last[1] if last else np.nan,
        course=(
            np.rad2deg(np.arctan2(np.sin(last[2] - course0), np.cos(last[2] - course0)))
            if last and course0 is not None
            else np.nan
        ),
        theta_mean=np.rad2deg(theta_sum / n),
        over=n_over / n * 100.0,
        **{f"over{d}": over[d] / n * 100.0 for d in over},
        steps=n,
        rew=total,
        prog=prog,
        **acc,
    )


def bucket(eps: list[dict], lo: float, hi: float) -> list[dict]:
    top = hi + (1e-6 if hi >= 120 else 0.0)
    return [e for e in eps if lo <= abs(e["beta"]) < top]


def table(name: str, eps: list[dict]) -> None:
    print(f"\n--- {name} ---")
    print(f"{'|β| 구간':>10} {'n':>4} {'성공':>5} {'yaw회전':>8} {'2β':>7} {'부족':>7} "
          f"{'침로변화':>9} {'β_body':>7} {'속도':>6} {'θcam':>6} {'θ>60%':>7} "
          f"{'p_perc':>8} {'p_slip':>8} {'p_rate':>8} {'보상':>8}")
    for lo, hi in BUCKETS:
        g = bucket(eps, lo, hi)
        if not g:
            continue
        yaw = float(np.mean([abs(e["yaw"]) for e in g]))
        tgt = float(np.mean([abs(e["target"]) for e in g]))
        print(f"{lo:>4}-{hi:<5} {len(g):>4} {np.mean([e['ok'] for e in g]):>5.2f} "
              f"{yaw:>8.0f} {tgt:>7.0f} {tgt - yaw:>7.0f} "
              f"{np.nanmean([abs(e['course']) for e in g]):>9.0f} "
              f"{np.nanmean([abs(e['body']) for e in g]):>7.0f} "
              f"{np.nanmean([e['speed'] for e in g]):>6.2f} "
              f"{np.mean([e['theta_mean'] for e in g]):>6.0f} "
              f"{np.mean([e['over'] for e in g]):>6.1f}% "
              f"{np.mean([e['p_perc'] for e in g]):>8.2f} "
              f"{np.mean([e['p_slip'] for e in g]):>8.2f} "
              f"{np.mean([e['p_rate'] for e in g]):>8.2f} "
              f"{np.mean([e['rew'] for e in g]):>8.2f}")
    print(f"{'전체':>10} {len(eps):>4} {np.mean([e['ok'] for e in eps]):>5.2f} "
          f"{float(np.mean([abs(e['yaw']) for e in eps])):>8.0f} "
          f"{float(np.mean([abs(e['target']) for e in eps])):>7.0f} {'':>7} "
          f"{np.nanmean([abs(e['course']) for e in eps]):>9.0f} "
          f"{np.nanmean([abs(e['body']) for e in eps]):>7.0f} "
          f"{np.nanmean([e['speed'] for e in eps]):>6.2f} "
          f"{np.mean([e['theta_mean'] for e in eps]):>6.0f} "
          f"{np.mean([e['over'] for e in eps]):>6.1f}% "
          f"{np.mean([e['p_perc'] for e in eps]):>8.2f} "
          f"{np.mean([e['p_slip'] for e in eps]):>8.2f} "
          f"{np.mean([e['p_rate'] for e in eps]):>8.2f} "
          f"{np.mean([e['rew'] for e in eps]):>8.2f}")
    print(f"{'':>10} 종료 라벨: {dict(Counter(e['term'] for e in eps))}")


def lam_star(pol: list[dict], gui: list[dict], lam0: float) -> None:
    """기수 정렬이 이득이 되는 λ 를 역산한다.

    p_perc 는 λ 에 선형이므로 total(λ) = (total − P) + P·λ/λ0 로 쪼갤 수 있다.
    유도 경로가 이기는 조건: base_g − base_p > (P_p − P_g)·λ/λ0.
    """
    print("\n=== λ 역산: 기수를 게이트로 향한 채 접근하는 것이 이득이 되려면 ===")
    print(f"{'|β| 구간':>10} {'정책 보상':>9} {'유도 보상':>9} {'p_perc 정책':>11} {'p_perc 유도':>11} "
          f"{'p_rate 정책':>11} {'p_rate 유도':>11} {'필요 λ':>9}")
    rows = []
    for lo, hi in BUCKETS + [(0, 120)]:
        gp, gg = bucket(pol, lo, hi), bucket(gui, lo, hi)
        if not gp or not gg:
            continue
        Pp = float(np.mean([e["p_perc"] for e in gp]))
        Pg = float(np.mean([e["p_perc"] for e in gg]))
        Tp = float(np.mean([e["rew"] for e in gp]))
        Tg = float(np.mean([e["rew"] for e in gg]))
        base_p, base_g = Tp - Pp, Tg - Pg
        denom = Pg - Pp  # 유도가 아끼는 p_perc (양수여야 한다)
        need = lam0 * (base_p - base_g) / denom if denom > 1e-9 else math.nan
        tag = "전체" if (lo, hi) == (0, 120) else f"{lo:>4}-{hi:<5}"
        print(f"{tag:>10} {Tp:>9.2f} {Tg:>9.2f} {Pp:>11.2f} {Pg:>11.2f} "
              f"{float(np.mean([e['p_rate'] for e in gp])):>11.2f} "
              f"{float(np.mean([e['p_rate'] for e in gg])):>11.2f} "
              f"{need if math.isfinite(need) else float('nan'):>9.3f}")
        rows.append((tag.strip(), need, base_p - base_g, denom))

    print("\n  필요 λ = λ0·(base_p − base_g)/(P_g − P_p).  base = p_perc 를 제외한 보상.")
    print("  base_p − base_g > 0 이면 '유도는 p_perc 말고는 정책보다 나쁘다' 는 뜻이고,")
    print("  그 격차를 p_perc 로만 메워야 하므로 λ 가 그만큼 커진다.")
    for tag, need, gap, den in rows:
        if not math.isfinite(need):
            print(f"  {tag:>9}: 유도가 p_perc 를 더 먹는다 — λ 로 뒤집을 수 없다")
        elif need < 0:
            print(f"  {tag:>9}: 이미 유도가 우세 (λ 불필요). base 격차 {gap:+.2f}")
        else:
            print(f"  {tag:>9}: λ ≥ {need:.3f} ({need / lam0:.0f}배). base 격차 {gap:+.2f}, "
                  f"p_perc 절약 {den:+.2f}")


def lam_star_idealized(pol: list[dict], gui: list[dict], lam0: float, env) -> None:
    """`유도` 기준선은 게인이 거칠어 λ* 를 선회에 불리하게 만든다 — 이상적 선회로 다시 낸다.

    두 가지를 교체한다:
      p_rate: 유도의 실측치(요 진동 포함) 대신 **기수를 2β 까지 돌리는 데 드는 이론 최소치**.
              ω_z = 부족한 각도 / 에피소드 시간, p_rate = λ_rate·ω_z²·스텝.
      p_perc: 기수가 게이트를 향하면 θ_cam ≈ 업틸트(20~50°, 평균 35°) 라 θ_max=60° 를 넘지
              않는다 -> **0**. 유도의 −1.18 은 유도가 조준을 놓친 몫이다.
    """
    lam_rate = float(env.REWARD_CONFIG.terms["p_rate"].weight)
    rate_max = env.CTBR_CONFIG.max_body_rate[2]
    hz = env.POLICY_HZ if hasattr(env, "POLICY_HZ") else 48.0
    print("\n=== λ 역산 (이상적 선회 기준) — 유도 기준선의 거친 게인을 걷어낸다 ===")
    print(f"  λ_rate={lam_rate}, 정책 {hz:.0f}Hz, ω_z 상한 {rate_max:.1f} rad/s")
    print(f"{'|β| 구간':>10} {'스텝':>5} {'부족 각도':>9} {'필요 ω_z':>9} {'p_rate 최소':>11} "
          f"{'base 격차':>10} {'p_perc 절약':>11} {'필요 λ':>9}")
    for lo, hi in BUCKETS + [(0, 120)]:
        gp = bucket(pol, lo, hi)
        gg = bucket(gui, lo, hi)
        if not gp or not gg:
            continue
        steps = float(np.mean([e["steps"] for e in gp]))
        short = float(np.mean([abs(e["target"]) - abs(e["yaw"]) for e in gp]))
        if short <= 0:
            continue
        omega = np.deg2rad(short) / (steps / hz)
        rate_min = lam_rate * omega**2 * steps
        # 정책의 p_rate 는 이미 지출된 몫이라 증분만 더한다.
        rate_pol = float(np.mean([e["p_rate"] for e in gp]))
        Pp = float(np.mean([e["p_perc"] for e in gp]))
        Tp = float(np.mean([e["rew"] for e in gp]))
        base_p = Tp - Pp
        base_ideal = base_p - rate_min  # 그 외 항은 정책과 같다고 본다 (성공·r_prog 동일)
        gap = base_p - base_ideal
        denom = 0.0 - Pp  # 이상적 선회의 p_perc = 0
        need = lam0 * gap / denom if denom > 1e-9 else math.nan
        tag = "전체" if (lo, hi) == (0, 120) else f"{lo:>4}-{hi:<5}"
        print(f"{tag:>10} {steps:>5.0f} {short:>8.0f}° {omega:>9.2f} {-rate_min:>11.2f} "
              f"{gap:>+10.2f} {denom:>+11.2f} {need:>9.3f}")
    print("\n  이상적 선회는 p_rate 증분만 더 쓰고 p_perc 를 전액 아낀다고 가정한 상한 시나리오다.")
    print("  이 λ 도 못 넘기면 λ 경로는 가능성이 없다.")


def theta_deadzone(pol: list[dict]) -> None:
    """p_perc 의 사각지대. θ_max=60° 가 |β|<60 구간을 전부 놓치는지 본다.

    θ_max 를 낮추면 λ 도 함수 형태도 안 건드리고 사각지대만 줄어든다 — 계단 크기 λ·θ 는
    그대로라 5단계 예산이 λ 인상만큼 나빠지지 않는다.
    """
    print("\n=== p_perc 사각지대: θ_max 를 낮추면 어디서부터 발동하는가 (정책 기준) ===")
    print(f"{'|β| 구간':>10} {'θcam 평균':>9} " + " ".join(f"{f'>{d}°':>7}" for d in (30, 40, 50, 60)))
    for lo, hi in BUCKETS:
        g = bucket(pol, lo, hi)
        if not g:
            continue
        row = " ".join(f"{np.mean([e[f'over{d}'] for e in g]):>6.1f}%" for d in (30, 40, 50, 60))
        print(f"{lo:>4}-{hi:<5} {np.mean([e['theta_mean'] for e in g]):>8.0f}° {row}")
    print("  θ_max=60° 는 |β|<60 에서 거의 발동하지 않는다 — 그 구간의 기수 정렬은 무보상이다.")


def sideslip_sizing(pol: list[dict], env) -> None:
    """B안 사이징 — 기수 대 속도 벡터 각(β_body)에 선형 벌점을 걸면 λ 가 얼마여야 하는가.

    p_perc 와 달리 (a) 사각지대가 없고 (b) 계단이 아니라 선형이라 접근 구간 내내 기울기가
    있다. 필요 조건: 벌점 절약분 > 기수를 돌리는 p_rate 증분.
    """
    lam_rate = float(env.REWARD_CONFIG.terms["p_rate"].weight)
    print("\n=== B안 사이징: p_slip = λ·|β_body| (선형, rad, 스텝당) ===")
    print(f"{'|β| 구간':>10} {'β_body':>7} {'스텝':>5} {'적분 Σ|β|':>10} {'p_rate 증분':>11} "
          f"{'필요 λ_slip':>12}")
    needs = []
    for lo, hi in BUCKETS:
        g = bucket(pol, lo, hi)
        if not g:
            continue
        body = float(np.nanmean([abs(e["body"]) for e in g]))
        steps = float(np.mean([e["steps"] for e in g]))
        integral = np.deg2rad(body) * steps
        short = float(np.mean([abs(e["target"]) - abs(e["yaw"]) for e in g]))
        omega = np.deg2rad(max(short, 0.0)) / (steps / 48.0)
        rate_inc = lam_rate * omega**2 * steps
        need = rate_inc / integral if integral > 1e-9 else math.nan
        needs.append(need)
        print(f"{lo:>4}-{hi:<5} {body:>6.0f}° {steps:>5.0f} {integral:>10.1f} "
              f"{-rate_inc:>11.2f} {need:>12.4f}")
    lam_slip = max(n for n in needs if math.isfinite(n))
    print(f"\n  전 구간을 덮는 최소 λ_slip = {lam_slip:.4f}. 여유 2배면 {2 * lam_slip:.3f}.")
    for lam in (lam_slip, 2 * lam_slip, 0.02, 0.05):
        worst4 = lam * np.deg2rad(90.0) * 100  # 4단계 최악(횡이동 유지, ~100 스텝)
        worst5 = lam * np.deg2rad(90.0) * 1441  # 5단계 최악
        print(f"    λ_slip={lam:>6.4f}: 4단계 최악 −{worst4:.2f}  5단계 최악 −{worst5:.1f}  "
              f"{'랩 보상 +64.9 안쪽' if worst5 < 64.9 else '**랩 보상 초과**'}")
    print("  주의: 8번째 항이라 MonoRace 7항 구성에서 벗어난다 — 팀 합의 대상이다.")


def stage5_budget(lam0: float, lams: list[float]) -> None:
    """그 λ 를 5단계(1441 정책 스텝)로 가져갔을 때의 최악 누적 vs p_crash(−10)."""
    print("\n=== 5단계 예산 검사 (1441 정책 스텝, p_crash = −10) ===")
    print("p_perc 는 θ>θ_max 일 때 λ·θ 전액이 실리는 **계단**이라 최악이 크다.")
    print(f"{'λ':>8} {'θ=60°(경계) 내내':>18} {'θ=120°':>11} {'θ=180°(최악)':>14} {'p_crash 대비':>14}")
    for lam in lams:
        vals = [lam * np.deg2rad(d) * 1441 for d in (60.0, 120.0, 180.0)]
        print(f"{lam:>8.3f} {-vals[0]:>18.1f} {-vals[1]:>11.1f} {-vals[2]:>14.1f} "
              f"{vals[2] / 10.0:>13.0f}배")
    print(f"\n  현재 λ={lam0} 에서도 최악 −{lam0 * math.pi * 1441:.0f} 로 이미 p_crash 를 넘는다.")
    print("  덮어 주는 것은 랩 보상(circle 1랩 +64.9)이다 — 즉 부등호가 정책 품질에 의존한다.")
    print("  λ 를 올리면 그 균형이 깨지는 지점: λ·θ·1441 > 랩 보상 이면 '못 보겠으면 추락'.")
    for lam in lams:
        worst = lam * np.deg2rad(120.0) * 1441  # 실측 5a 의 θ_cam 100~144° 구간
        print(f"    λ={lam:>6.3f}: θ=120° 내내 −{worst:.0f}  "
              f"{'랩 보상 +64.9 로 덮인다' if worst < 64.9 else '**랩 보상을 압도 — 추락이 최적**'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/stage4_turn120/final_model.zip")
    ap.add_argument("--track", default="trackb/config/tracks/single_gate_turn.yaml")
    ap.add_argument("--episodes", type=int, default=160)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--bearing-max", type=float, default=120.0)
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    env = PolicyRepeatWrapper(GateEnv(gui=False, curriculum_stage=4, track=args.track))
    inner = env.unwrapped
    inner.set_bearing_max_deg(args.bearing_max)
    lam0 = float(inner.REWARD_CONFIG.terms["p_perc"].weight)

    def policy_act(obs, _e):
        a, _ = model.predict(obs, deterministic=True)
        return a

    guide_act = guidance(inner)
    seeds = [args.seed + i for i in range(args.episodes)]

    print(f"MODEL={args.model}  β~U(−{args.bearing_max:.0f}°, +{args.bearing_max:.0f}°)  "
          f"에피소드 {args.episodes}개  λ_p_perc={lam0}")
    print("β_body = 통과 직전 동체계 속도 방향: 0°=기수 방향 전진(선회), 90°=횡이동, 180°=후진")

    pol = [rollout(env, inner, policy_act, s) for s in seeds]
    table("학습된 정책", pol)
    gui = [rollout(env, inner, guide_act, s) for s in seeds]
    table("기준 경로 `유도` (기수를 조준점으로 향한 채 접근)", gui)
    env.close()

    # β 가 같은 시드에서 같게 뽑혔는지 — 다르면 위 비교가 무의미하다.
    dev = max(abs(a["beta"] - b["beta"]) for a, b in zip(pol, gui))
    print(f"\n시드별 β 일치 확인: 최대 편차 {dev:.6f}° {'(OK)' if dev < 1e-6 else '(**불일치**)'}")

    lam_star(pol, gui, lam0)
    lam_star_idealized(pol, gui, lam0, inner)
    theta_deadzone(pol)
    stage5_budget(lam0, [lam0, 0.04, 0.05, 0.1, 0.2])
    sideslip_sizing(pol, inner)


if __name__ == "__main__":
    main()
