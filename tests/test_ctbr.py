"""CTBR 레이어 검증.

핵심은 test_tracks_commanded_body_rate — 실제 시뮬레이터 안에서 명령한 각속도를
추종하는지 확인한다. 나머지는 그 결과가 우연이 아님을 보장하는 단위 검사다.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel

from trackb.control.ctbr import CTBRConfig, CTBRRateControl, default_config_path
from trackb.envs.ctbr_aviary import CTBRAviary

CTRL_FREQ = 240


class _BareCTBRAviary(CTBRAviary):
    """보상/종료 없는 최소 구현.

    CTBRAviary는 BaseRLAviary와 마찬가지로 추상 클래스다 — 보상과 종료 조건은
    GateEnv의 몫이다. 여기서는 액션 레이어만 떼어내 보기 위해 빈 구현을 붙인다.
    """

    def _computeReward(self):
        return 0.0

    def _computeTerminated(self):
        return False

    def _computeTruncated(self):
        return False

    def _computeInfo(self):
        return {}


@pytest.fixture
def ctrl():
    return CTBRRateControl("cf2x")


# --------------------------------------------------------------------- allocation


def test_allocation_signs_match_dsl_mixer(ctrl):
    """URDF 기하에서 유도한 allocation이 DSLPIDControl의 검증된 믹서와 같은 부호 규약인지.

    우리 행렬은 f -> [T, tau] 방향이고 DSL MIXER_MATRIX는 torque -> pwm 방향이라
    크기는 다르다. 부호 패턴만 비교한다. 여기가 틀리면 축이 뒤집혀
    '학습이 안 되는' 형태로만 드러나서 원인 추적이 매우 어렵다.
    """
    dsl = DSLPIDControl(drone_model=DroneModel.CF2X)
    assert np.array_equal(np.sign(ctrl.ALLOCATION[1:, :].T), np.sign(dsl.MIXER_MATRIX))


def test_allocation_roundtrip(ctrl):
    f = np.array([0.05, 0.07, 0.06, 0.04])
    wrench = ctrl.ALLOCATION @ f
    assert np.allclose(ctrl.ALLOCATION_INV @ wrench, f)


def test_equal_thrust_gives_pure_collective(ctrl):
    """네 모터가 같으면 토크는 0이어야 한다 (기하 대칭성 확인)."""
    wrench = ctrl.ALLOCATION @ np.full(4, 0.05)
    assert wrench[0] == pytest.approx(0.2)
    assert np.allclose(wrench[1:], 0.0, atol=1e-12)


# --------------------------------------------------------------- normalization


def test_thrust_normalization_endpoints(ctrl):
    assert ctrl.denormalize([-1, 0, 0, 0])[0] == pytest.approx(0.0)
    assert ctrl.denormalize([+1, 0, 0, 0])[0] == pytest.approx(ctrl.MAX_COLLECTIVE_THRUST)


def test_hover_thrust_is_near_zero_action(ctrl):
    """호버가 액션 0 근처여야 평균 0인 초기 정책이 호버에서 출발한다 (config 근거)."""
    c = 2.0 * ctrl.WEIGHT / ctrl.MAX_COLLECTIVE_THRUST - 1.0
    assert c == pytest.approx(-0.1111, abs=1e-3)
    assert ctrl.denormalize([c, 0, 0, 0])[0] == pytest.approx(ctrl.WEIGHT)


def test_body_rate_normalization(ctrl):
    _, rate = ctrl.denormalize([0, 1, -1, 0.5])
    assert np.allclose(rate, [10.0, -10.0, 2.5])


def test_action_outside_range_is_clipped(ctrl):
    thrust, rate = ctrl.denormalize([5.0, -9.0, 0, 0])
    assert thrust == pytest.approx(ctrl.MAX_COLLECTIVE_THRUST)
    assert rate[0] == pytest.approx(-10.0)


def test_hover_action_produces_hover_rpm(ctrl):
    """호버 액션 → 정확히 HOVER_RPM. 정규화와 allocation이 함께 맞아야 통과한다."""
    c = 2.0 * ctrl.WEIGHT / ctrl.MAX_COLLECTIVE_THRUST - 1.0
    rpm = ctrl.compute_rpm([c, 0, 0, 0], np.zeros(3), np.eye(3), 1 / CTRL_FREQ)
    assert np.allclose(rpm, ctrl.HOVER_RPM, rtol=1e-9)


# ------------------------------------------------------------------- frames


def test_world_to_body_rates_uses_transpose(ctrl):
    """90도 요 회전에서 월드 x축 회전은 동체 -y축 회전으로 보여야 한다."""
    rot = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    body = ctrl.world_to_body_rates(np.array([1.0, 0.0, 0.0]), rot)
    assert np.allclose(body, [0.0, -1.0, 0.0], atol=1e-12)


def test_frame_conversion_actually_matters(ctrl):
    """월드/동체 변환을 생략하면 결과가 달라진다는 것을 명시적으로 고정한다.

    이 테스트가 실패하면 누군가 R^T를 제거했는데도 다른 테스트가 통과한다는 뜻이다
    (호버 자세에서는 R=I 라 차이가 안 난다).
    """
    rot = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    omega_world = np.array([2.0, 0.0, 0.0])
    with_rot = ctrl.compute_rpm([0, 0, 0, 0], omega_world, rot, 1 / CTRL_FREQ)
    ctrl.reset()
    without_rot = ctrl.compute_rpm([0, 0, 0, 0], omega_world, np.eye(3), 1 / CTRL_FREQ)
    assert not np.allclose(with_rot, without_rot)


# ---------------------------------------------------------------------- PID


def test_first_step_has_no_derivative_kick(ctrl):
    """리셋 직후 큰 오차를 줘도 D항이 오차/dt 로 튀지 않아야 한다."""
    dt = 1 / CTRL_FREQ
    alpha = ctrl._rate_pid(np.array([10.0, 0, 0]), np.zeros(3), dt)
    kp_only = ctrl.cfg.kp[0] * 10.0 + ctrl.cfg.ki[0] * 10.0 * dt
    assert alpha[0] == pytest.approx(kp_only, rel=1e-9)


def test_integral_antiwindup_releases_immediately(ctrl):
    """포화 후 오차 부호가 뒤집히면 적분 기여분이 바로 따라 내려와야 한다."""
    dt = 1 / CTRL_FREQ
    for _ in range(2000):
        ctrl._rate_pid(np.array([10.0, 0, 0]), np.zeros(3), dt)
    saturated = ctrl.cfg.ki[0] * ctrl._integral[0]
    assert saturated == pytest.approx(ctrl.cfg.integral_alpha, rel=1e-6)

    for _ in range(50):
        ctrl._rate_pid(np.array([-10.0, 0, 0]), np.zeros(3), dt)
    assert ctrl.cfg.ki[0] * ctrl._integral[0] < saturated


def test_alpha_is_clipped(ctrl):
    alpha = ctrl._rate_pid(np.array([1e6, 1e6, 1e6]), np.zeros(3), 1 / CTRL_FREQ)
    assert np.all(alpha <= ctrl.cfg.max_alpha + 1e-9)


def test_rpm_never_exceeds_max(ctrl):
    rng = np.random.default_rng(0)
    for _ in range(300):
        rpm = ctrl.compute_rpm(
            rng.uniform(-1, 1, 4), rng.uniform(-15, 15, 3), np.eye(3), 1 / CTRL_FREQ
        )
        assert np.all(np.isfinite(rpm))
        assert np.all(rpm >= 0) and np.all(rpm <= ctrl.MAX_RPM + 1e-6)


# -------------------------------------------------------------------- config


def test_config_rejects_bad_values():
    cfg = CTBRConfig.from_yaml(default_config_path())
    with pytest.raises(ValueError, match="kp"):
        CTBRConfig(**{**cfg.__dict__, "kp": np.zeros(3)}).validate()
    with pytest.raises(ValueError, match="길이 3"):
        CTBRConfig(**{**cfg.__dict__, "max_alpha": np.ones(4)}).validate()


def test_gains_come_from_config_not_code():
    """게인을 config에서 바꾸면 실제 출력이 바뀌어야 한다 (하드코딩 방지)."""
    cfg = CTBRConfig.from_yaml(default_config_path())
    soft = CTBRConfig(**{**cfg.__dict__, "kp": np.array([1.0, 1.0, 1.0])})
    a = CTBRRateControl("cf2x", config=cfg)
    b = CTBRRateControl("cf2x", config=soft)
    args = ([0, 0.5, 0, 0], np.zeros(3), np.eye(3), 1 / CTRL_FREQ)
    assert not np.allclose(a.compute_rpm(*args), b.compute_rpm(*args))


# ------------------------------------------------------------- closed loop


def test_low_ctrl_freq_is_rejected():
    """HoverAviary 기본값 30 Hz는 각속도 루프가 발산하므로 막아야 한다."""
    with pytest.raises(ValueError, match="발산"):
        _BareCTBRAviary(ctrl_freq=30, pyb_freq=240)


@pytest.mark.parametrize(
    "axis,cmd", [(0, 0.5), (1, 0.5), (2, 0.4), (0, -0.6)]
)
def test_tracks_commanded_body_rate(axis, cmd):
    """시뮬레이터 안에서 명령 각속도를 실제로 추종하는지.

    각속도 루프 시간상수가 33 ms(kp=30)이므로 0.4 s면 정상상태에 충분히 도달한다.
    집합추력은 호버로 두고 기체는 자유롭게 기울어지게 둔다 — 각속도 루프만 본다.
    """
    env = _BareCTBRAviary(ctrl_freq=CTRL_FREQ, pyb_freq=CTRL_FREQ, initial_xyzs=np.array([[0, 0, 2.0]]))
    env.reset(seed=0)

    action = env.hover_action()
    action[0, 1 + axis] = cmd
    target = cmd * env.CTBR_CONFIG.max_body_rate[axis]

    for _ in range(int(0.4 * CTRL_FREQ)):
        env.step(action)

    state = env._getDroneStateVector(0)
    rot = Rotation.from_quat(state[3:7]).as_matrix()
    measured = rot.T @ state[13:16]

    # 실측 정상상태 오차는 0.6~0.8% (scripts/characterize_ctbr.py).
    # 5%로 잡아 회귀는 잡아내되 적분 수렴 여유는 남긴다.
    env.close()
    assert measured[axis] == pytest.approx(target, rel=0.05), (
        f"axis {axis}: 목표 {target:.2f} rad/s, 실측 {measured[axis]:.2f} rad/s"
    )


def test_hover_action_holds_altitude():
    """호버 액션으로 고도가 유지되는지 — 추력 정규화가 물리적으로 맞는지 확인."""
    env = _BareCTBRAviary(ctrl_freq=CTRL_FREQ, pyb_freq=CTRL_FREQ, initial_xyzs=np.array([[0, 0, 1.0]]))
    env.reset(seed=0)
    action = env.hover_action()
    for _ in range(CTRL_FREQ):
        env.step(action)
    z = env._getDroneStateVector(0)[2]
    env.close()
    assert z == pytest.approx(1.0, abs=0.05), f"1초 호버 후 고도 {z:.3f} m"


def test_zero_rate_command_stays_level():
    """각속도 0 명령이면 자세가 유지되어야 한다."""
    env = _BareCTBRAviary(ctrl_freq=CTRL_FREQ, pyb_freq=CTRL_FREQ, initial_xyzs=np.array([[0, 0, 2.0]]))
    env.reset(seed=0)
    action = env.hover_action()
    for _ in range(CTRL_FREQ):
        env.step(action)
    rpy = env._getDroneStateVector(0)[7:10]
    env.close()
    assert np.all(np.abs(rpy) < 0.02), f"자세 이탈 {np.degrees(rpy)} deg"
