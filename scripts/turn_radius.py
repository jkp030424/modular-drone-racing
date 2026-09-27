"""트랙별 선회 반경 -> 필요 뱅크각 -> `r_prog` 클립 상한.

**트랙을 추가·변경하거나 기체 스펙(t2w)이 바뀌면 이 스크립트를 돌려
`config/reward_monorace.yaml` 의 `r_prog.clip` 을 재계산한다** (CLAUDE.md
"r_prog 클립은 직선 최고속이 아니라 선회 반경에서 역산한다").

    python scripts/turn_radius.py trackb/config/tracks/*.yaml

왜 게이트 yaw 를 쓰는가 — 처음엔 게이트 중심을 **직선**으로 이은 다각형을 가정하고
    r = (min(L_in, L_out)/2) / tan(Δψ/2)
를 썼다. 그 식은 진행 방향을 **코드(현) 방향**에서 추론한다. 게이트 사이 경로가
원호인 트랙에서는 코드가 접선과 전혀 다르므로 값이 엉뚱해진다 — `kidney` 의
게이트 1->2 를 "Δψ=165.5°, r=0.21m 의 비행 불가 헤어핀"으로 오판했다. 실제로는
위쪽 큰 호를 넘어가는 **R=6.07m · 201° 선회**이고, 게이트 yaw 가 이미 그 지점의
경로 접선이라 yaw 로 계산하면 바로 나온다 (yaw 정합 오차 0.0°).

두 게이트 P1, P2 를 잇고 P1 에서 방향 t1 에 접하는 원의 반지름:
    R_in = |P2 - P1| / (2 sin a),   a = t1 과 코드 (P2-P1) 사이 각
그 호에서 방향은 2a 만큼 꺾인다. P2 의 yaw 와 t1 + 2a 가 맞으면(yaw 정합 ≈ 0)
구간 전체가 단일 원호다. 안 맞으면 S 커브(biarc)이고, 양 끝에서 각각 필요한
곡률의 하한이 R_in · R_out 이다 — 둘 중 작은 쪽을 그 구간의 반경으로 쓴다.

뱅크 한계는 고도 유지에 T = mg/cosφ 가 필요한 데서 온다. 각속도 루프에 여유를
남기려면 전출력이 아니라 75% 추력 기준으로 봐야 한다.
"""

import argparse
import math

import numpy as np

from trackb.control.ctbr import _read_airframe
from trackb.track.track import Track

G = 9.81
# 추력 여유. 각속도 루프가 자세를 잡을 여유를 남긴다 — 전출력으로 선회하면
# 롤·피치 토크를 낼 여지가 없다.
THRUST_MARGIN = 0.75


def bank_for(v, r):
    """반경 r 을 속도 v 로 정상 선회할 때 필요한 뱅크각 [deg]."""
    return math.degrees(math.atan(v * v / (r * G)))


def bank_limit(t2w, frac=1.0):
    """추력 frac·t2w·mg 로 고도를 유지할 수 있는 최대 뱅크각 [deg]. T = mg/cosφ."""
    avail = frac * t2w
    if avail <= 1.0:
        return 0.0  # 호버조차 못 한다
    return math.degrees(math.acos(1.0 / avail))


def max_turn_speed(r, t2w, frac=THRUST_MARGIN):
    """반경 r 을 돌 수 있는 최대 속도 [m/s]. v = sqrt(r·g·tanφ_max)."""
    return math.sqrt(r * G * math.tan(math.radians(bank_limit(t2w, frac))))


def analyse(path, v_ref, t2w):
    tr = Track.from_yaml(path)
    gates = tr.gates
    n = len(gates)
    print(f"\n=== {path.split('/')[-1]}  게이트 {n}개  loop={tr.loop} ===")
    print(f"{'구간':>10} {'코드[m]':>8} {'꺾임':>8} {'yaw정합':>8} "
          f"{'R_in':>7} {'R_out':>7} {'뱅크@vref':>10} {'v_max':>7}")
    radii = []
    # 시작점 -> 첫 게이트 런업도 포함해서 본다.
    pts = [(tr.start_position[0:2], tr.start_yaw, "시작")]
    for i, g in enumerate(gates):
        pts.append((g.position[0:2], g.yaw, f"G{i}"))
    if tr.loop:
        pts.append((gates[0].position[0:2], gates[0].yaw, "G0'"))

    for (p1, y1, n1), (p2, y2, n2) in zip(pts, pts[1:]):
        d = np.asarray(p2, float) - np.asarray(p1, float)
        L = float(np.linalg.norm(d))
        t1 = np.array([math.cos(y1), math.sin(y1)])
        chord_ang = math.atan2(d[1], d[0])
        a = math.atan2(math.sin(chord_ang - y1), math.cos(chord_ang - y1))
        turn = 2.0 * a
        # yaw 정합: 단일 원호라면 y1 + 2a == y2. 0 이 아니면 S 커브다.
        resid = math.atan2(math.sin(y1 + turn - y2), math.cos(y1 + turn - y2))

        def arc_R(ang):
            s = abs(math.sin(ang))
            return float("inf") if s < 1e-9 else L / (2.0 * s)

        # 진입단: t1 과 코드 사이 각. 진출단: 코드와 t2 사이 각.
        # yaw 정합 ≈ 0 이면 둘이 같고 구간 전체가 단일 원호다. 아니면 biarc 이고
        # 양 끝에서 각각 필요한 곡률의 하한이 R_in · R_out 이다 -> 작은 쪽을 쓴다.
        a_out = math.atan2(math.sin(y2 - chord_ang), math.cos(y2 - chord_ang))
        R_in, R_out = arc_R(a), arc_R(a_out)
        R = min(R_in, R_out)
        radii.append((f"{n1}->{n2}", R))

        def fmt(x):
            return "   직선" if math.isinf(x) else f"{x:7.2f}"

        if math.isinf(R):
            bank_s, vmax_s = "         -", "      -"
        else:
            bank_s = f"{bank_for(v_ref, R):9.1f}°"
            vmax_s = f"{max_turn_speed(R, t2w):7.2f}"
        print(f"{n1 + '->' + n2:>10} {L:8.2f} {math.degrees(turn):+7.1f}° "
              f"{math.degrees(resid):+7.1f}° {fmt(R_in)} {fmt(R_out)} {bank_s} {vmax_s}")

    finite = [(k, r) for k, r in radii if not math.isinf(r)]
    if not finite:
        print("  선회 구간이 없다 (전부 직선).")
        return float("inf")
    k, rmin = min(finite, key=lambda kv: kv[1])
    print(f"  최소 반경 {rmin:.2f}m ({k}) -> {v_ref:.1f}m/s 에 뱅크 "
          f"{bank_for(v_ref, rmin):.1f}° · 이 트랙 최대 선회 속도 "
          f"{max_turn_speed(rmin, t2w):.2f}m/s")
    return rmin


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tracks", nargs="+", help="트랙 YAML 경로")
    ap.add_argument("--v-ref", type=float, default=4.0,
                    help="검토할 속도 [m/s]. 현재 r_prog.clip 에 해당하는 값 (기본 4.0)")
    ap.add_argument("--policy-hz", type=float, default=48.0,
                    help="정책 주기 [Hz]. clip = v / policy_hz 환산에 쓴다")
    ap.add_argument("--drone", default="cf2x", help="URDF 에서 t2w 를 읽을 기체 모델")
    args = ap.parse_args()

    t2w = _read_airframe(args.drone)["thrust2weight"]
    lim_full, lim_margin = bank_limit(t2w, 1.0), bank_limit(t2w, THRUST_MARGIN)
    print(f"기체 {args.drone}: t2w={t2w:.3f} -> 뱅크 한계 전출력 {lim_full:.1f}° · "
          f"{THRUST_MARGIN:.0%} 추력 {lim_margin:.1f}°")
    print(f"검토 속도 v_ref={args.v_ref:.2f} m/s  (= clip {args.v_ref / args.policy_hz:.4f} "
          f"@ {args.policy_hz:.0f}Hz)")

    worst = {p.split("/")[-1]: analyse(p, args.v_ref, t2w) for p in args.tracks}

    print("\n=== 요약 (r_prog.clip 은 가장 빡빡한 트랙 기준으로 하나를 쓴다) ===")
    for k, r in sorted(worst.items(), key=lambda kv: kv[1]):
        bank = bank_for(args.v_ref, r)
        vmax = max_turn_speed(r, t2w)
        ok = "OK" if bank < lim_margin else "X  <- v_ref 가 이 트랙을 못 돈다"
        print(f"  {k:<18} r_min {r:5.2f}m · 뱅크@v_ref {bank:5.1f}° / "
              f"{lim_margin:.1f}° · v_max {vmax:5.2f}m/s  {ok}")

    binding = min(worst, key=lambda k: worst[k])
    v_cap = max_turn_speed(worst[binding], t2w)
    print(f"\n  가장 빡빡한 트랙: {binding} (r_min {worst[binding]:.2f}m)")
    print(f"  -> {THRUST_MARGIN:.0%} 추력으로 낼 수 있는 상한 {v_cap:.2f} m/s "
          f"= clip {v_cap / args.policy_hz:.4f}")
    if args.v_ref <= v_cap:
        print(f"  현재 v_ref {args.v_ref:.2f} m/s (clip "
              f"{args.v_ref / args.policy_hz:.4f}) 는 그 안쪽이다 — 여유 "
              f"{v_cap - args.v_ref:.2f} m/s. 유지해도 된다.")
    else:
        print(f"  !! 현재 v_ref {args.v_ref:.2f} m/s 는 상한을 {args.v_ref - v_cap:.2f} m/s "
              f"넘는다. clip 을 {v_cap / args.policy_hz:.4f} 이하로 낮출 것.")


if __name__ == "__main__":
    main()
