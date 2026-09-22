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

import numpy as np

from trackb.envs.gate_env import GateEnv, default_track_path
from trackb.envs.policy_repeat import PolicyRepeatWrapper

TERM_ORDER = ["r_prog", "r_gate", "p_rate", "p_offset", "p_perc", "p_delta_u", "p_u", "p_crash"]


def rollout(env, act_fn, seed: int, std: float, rng: np.random.Generator) -> dict:
    """한 에피소드를 끝까지 돌리고 항별 누적과 종료 사유를 돌려준다."""
    obs, _ = env.reset(seed=seed)
    acc: dict[str, float] = {}
    total, steps = 0.0, 0
    reason = "timeout"
    offsets: list[float] = []

    while True:
        action = np.asarray(act_fn(obs, env.unwrapped), dtype=float).reshape(1, 4)
        if std > 0.0:
            # 학습 중 정책이 실제로 내보내는 것과 같은 가우시안 탐색 노이즈.
            action = np.clip(action + rng.normal(0.0, std, action.shape), -1.0, 1.0)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        steps += 1
        for name, value in info.get("reward_terms", {}).items():
            acc[name] = acc.get(name, 0.0) + value
        if info.get("gate_passed", False):
            offsets.append(float(info.get("pass_offset", 0.0)))
        if terminated or truncated:
            reason = info.get("termination", "timeout")
            break

    return {"total": total, "steps": steps, "reason": reason, "terms": acc, "offsets": offsets}


def scripted_paths(env: GateEnv) -> dict:
    """모델 없이 만들 수 있는 대표 경로들. 액션은 [c, wx, wy, wz] 정규화 값이다."""
    hover_c = float(env.hover_action()[0, 0])

    def hover(obs, e):
        return [hover_c, 0.0, 0.0, 0.0]

    def fall(obs, e):
        # 추력 최소 -> 즉시 추락. "빨리 끝내기"가 이득인지 보는 기준선.
        return [-1.0, 0.0, 0.0, 0.0]

    def creep(obs, e):
        # 아주 약한 전진 피치. 게이트 쪽으로 기어가며 r_prog 만 조금씩 긁는 경로
        # (2단계 첫 실험에서 워밍스타트가 수렴한 국소 최적이 정확히 이것이었다).
        return [hover_c + 0.02, 0.0, -0.02, 0.0]

    def dive(obs, e):
        # 강한 전진 -> 게이트를 향해 돌진. 통과하거나 프레임에 박히거나 이탈한다.
        return [hover_c + 0.25, 0.0, -0.18, 0.0]

    return {"호버(만기)": hover, "즉시추락": fall, "크립": creep, "돌진": dive}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--track", type=str, default=str(default_track_path()))
    ap.add_argument("--std", type=float, default=0.135, help="탐색 노이즈 (log_std_init=-2 상당)")
    ap.add_argument("--episodes", type=int, default=5, help="노이즈 구간 평균 낼 에피소드 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--policy",
        action="append",
        default=[],
        metavar="이름=경로",
        help="학습된 정책을 경로로 추가 (여러 번 지정 가능)",
    )
    args = ap.parse_args()

    env = PolicyRepeatWrapper(GateEnv(gui=False, curriculum_stage=args.stage, track=args.track))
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

    for tag, std, n in [("결정론적", 0.0, 1), (f"노이즈 std={args.std}", args.std, args.episodes)]:
        print(f"\n===== {tag} =====")
        print(f"{'경로':<14} {'누적보상':>10} {'스텝':>6} {'종료':>14} {'중심오차':>8}   항별")
        rows = []
        for label, fn in paths.items():
            rng = np.random.default_rng(args.seed)
            runs = [rollout(env, fn, args.seed + i, std, rng) for i in range(n)]
            total = float(np.mean([r["total"] for r in runs]))
            steps = float(np.mean([r["steps"] for r in runs]))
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
            print(f"{label:<14} {total:>+10.2f} {steps:>6.0f} {reason:>14} {off_txt}   {detail}")
            rows.append((label, total, reason))

        best = max(rows, key=lambda r: r[1])
        winner = "성공" if best[2] == "success" else best[2]
        verdict = "OK" if best[2] == "success" else "!! 목표 행동이 최적이 아니다"
        print(f"  -> 최적 경로: {best[0]} ({best[1]:+.2f}, {winner})  {verdict}")

    env.close()


if __name__ == "__main__":
    main()
