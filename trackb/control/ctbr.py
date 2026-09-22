"""CTBR (Collective Thrust and Body Rates) → 모터 RPM 변환 레이어.

정책 출력 [c, wx, wy, wz] (각 [-1,1] 정규화)를 받아 각속도 PID를 거쳐 모터 RPM을 만든다.

    [c, ω_sp] --역정규화--> (T[N], ω_sp[rad/s])
                              |
                              v
                      각속도 PID (ω_sp - ω_body)
                              |
                              v  α_des [rad/s^2]
                      τ = I·α_des + ω×(I·ω)
                              |
                              v
                      allocation (T, τ) -> 모터별 추력 f_i
                              |
                              v
                      rpm_i = sqrt(f_i / kf)

DSLPIDControl과의 관계
----------------------
DSLPIDControl의 위치/속도 루프는 제외했다. 각속도 루프도 그대로 쓰지 않고 다시 구현했는데,
DSLPIDControl._dslPIDAttitudeControl 은 실제로는 **자세(각도) PID**이기 때문이다:
회전행렬 오차 rot_e에 P를 걸고, 각속도는 D항의 피드포워드로만 들어가며,
측정 각속도 cur_ang_vel은 아예 쓰지 않는다 (해당 docstring에 명시되어 있음).
CTBR은 각속도를 직접 명령하는 인터페이스이므로 측정 각속도로 루프를 닫아야 한다.

재사용한 것은 allocation의 부호 규약이다. 아래 _build_allocation 이 URDF 기하에서
유도한 행렬은 DSLPIDControl.MIXER_MATRIX 의 부호와 일치한다 (tests에서 검증).

좌표계 (중요)
-------------
BaseAviary의 state[13:16]은 p.getBaseVelocity()가 준 **월드 좌표계** 각속도다.
CTBR은 **동체 좌표계** 각속도(p, q, r)를 명령하므로 R^T를 곱해 변환해야 한다.
이 변환을 빼먹으면 호버 근처에서는 거의 맞아 보이지만 기울어질수록 축이 섞인다.
"""

from __future__ import annotations

import xml.etree.ElementTree as etxml
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import yaml


# ----------------------------------------------------------------------------- config


@dataclass(frozen=True)
class CTBRConfig:
    """정규화 범위 · 클리핑 · PID 게인. 전부 YAML에서 온다 (코드에 기본값을 두지 않는다)."""

    thrust_mode: str
    max_body_rate: np.ndarray
    kp: np.ndarray
    ki: np.ndarray
    kd: np.ndarray
    integral_alpha: float
    max_alpha: np.ndarray
    min_motor_thrust_ratio: float
    gyroscopic_compensation: bool
    rate_loop_hz: int
    policy_hz: int

    @staticmethod
    def from_yaml(path: str | Path) -> "CTBRConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)

        freq, act, pid, lim, opt = (
            raw["frequencies"], raw["action"], raw["rate_pid"], raw["limits"], raw["options"]
        )

        if act["thrust_mode"] != "thrust2weight":
            raise ValueError(
                f"지원하지 않는 thrust_mode: {act['thrust_mode']!r}. "
                "'thrust2weight'만 구현되어 있다."
            )

        cfg = CTBRConfig(
            thrust_mode=act["thrust_mode"],
            max_body_rate=np.asarray(act["max_body_rate"], dtype=float),
            kp=np.asarray(pid["kp"], dtype=float),
            ki=np.asarray(pid["ki"], dtype=float),
            kd=np.asarray(pid["kd"], dtype=float),
            integral_alpha=float(lim["integral_alpha"]),
            max_alpha=np.asarray(lim["max_alpha"], dtype=float),
            min_motor_thrust_ratio=float(lim["min_motor_thrust_ratio"]),
            gyroscopic_compensation=bool(opt["gyroscopic_compensation"]),
            rate_loop_hz=int(freq["rate_loop_hz"]),
            policy_hz=int(freq["policy_hz"]),
        )
        cfg.validate()
        return cfg

    @property
    def policy_repeat(self) -> int:
        """정책 스텝 한 번당 반복할 rate-loop 스텝 수 (= rate_loop_hz / policy_hz)."""
        return self.rate_loop_hz // self.policy_hz

    def validate(self) -> None:
        for name in ("max_body_rate", "kp", "ki", "kd", "max_alpha"):
            v = getattr(self, name)
            if v.shape != (3,):
                raise ValueError(f"{name} 는 길이 3이어야 한다 (roll, pitch, yaw). got {v.shape}")
        if np.any(self.max_body_rate <= 0):
            raise ValueError("max_body_rate 는 모두 양수여야 한다.")
        if np.any(self.kp <= 0):
            raise ValueError("kp 는 모두 양수여야 한다. 0이면 각속도 루프가 열린다.")
        if np.any(self.ki < 0) or np.any(self.kd < 0):
            raise ValueError("ki, kd 는 음수일 수 없다.")
        if not 0.0 <= self.min_motor_thrust_ratio < 1.0:
            raise ValueError("min_motor_thrust_ratio 는 [0,1) 범위여야 한다.")
        if self.rate_loop_hz <= 0 or self.policy_hz <= 0:
            raise ValueError("rate_loop_hz, policy_hz 는 양수여야 한다.")
        if self.policy_hz > self.rate_loop_hz:
            raise ValueError("policy_hz 는 rate_loop_hz 를 넘을 수 없다.")
        if self.rate_loop_hz % self.policy_hz != 0:
            raise ValueError(
                f"rate_loop_hz({self.rate_loop_hz})가 policy_hz({self.policy_hz})로 "
                "나누어떨어져야 한다 — action repeat 횟수가 정수여야 한다."
            )


def default_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "config" / "ctbr_cf2x.yaml"


# ----------------------------------------------------------------------------- URDF


def _urdf_path(drone_model_value: str) -> Path:
    return Path(str(files("gym_pybullet_drones") / "assets" / f"{drone_model_value}.urdf"))


def _read_airframe(drone_model_value: str) -> dict:
    """URDF에서 기체 물리 파라미터와 프로펠러 배치를 읽는다.

    프로펠러 위치는 링크의 inertial origin을 쓴다. BaseAviary._physics 가
    applyExternalForce(..., posObj=[0,0,0], flags=p.LINK_FRAME) 로 힘을 주는데,
    PyBullet의 LINK_FRAME 원점은 그 링크의 질량중심이기 때문이다.
    """
    root = etxml.parse(_urdf_path(drone_model_value)).getroot()
    props = root.find("properties").attrib

    positions = []
    for i in range(4):
        link = root.find(f"./link[@name='prop{i}_link']")
        if link is None:
            raise ValueError(f"{drone_model_value}.urdf 에 prop{i}_link 가 없다.")
        xyz = link.find("./inertial/origin").attrib["xyz"]
        positions.append([float(s) for s in xyz.split()])

    inertial = root.find("./link[@name='base_link']/inertial")
    mass = float(inertial.find("mass").attrib["value"])
    inertia = inertial.find("inertia").attrib

    return {
        "mass": mass,
        "inertia": np.diag([float(inertia["ixx"]), float(inertia["iyy"]), float(inertia["izz"])]),
        "kf": float(props["kf"]),
        "km": float(props["km"]),
        "thrust2weight": float(props["thrust2weight"]),
        "prop_positions": np.asarray(positions, dtype=float),
    }


def _build_allocation(prop_positions: np.ndarray, kf: float, km: float, invert_yaw: bool) -> np.ndarray:
    """모터 추력 f(4,) → [T, tau_x, tau_y, tau_z] 인 4x4 행렬을 URDF 기하에서 유도한다.

    링크 i에 동체 z축 방향 힘 f_i 를 위치 r_i=(x_i, y_i, z_i) 에 걸면 τ = r × F 이므로
        tau_x = +y_i · f_i
        tau_y = -x_i · f_i
    요 토크는 프로펠러 항력에서 나온다. BaseAviary._physics 가
        z_torque = km·(-n0^2 + n1^2 - n2^2 + n3^2),  f_i = kf·n_i^2
    이므로 f 기준으로는 (km/kf)·[-1, +1, -1, +1] 이다.

    이 행렬을 URDF에서 유도하기 때문에 cf2x/cf2p/race 처럼 모터 배치가 다른 기체도
    코드 수정 없이 동작한다.
    """
    x, y = prop_positions[:, 0], prop_positions[:, 1]
    yaw_sign = np.array([-1.0, 1.0, -1.0, 1.0])
    if invert_yaw:  # DroneModel.RACE 는 _physics 에서 항력 토크 부호가 뒤집힌다
        yaw_sign = -yaw_sign

    return np.vstack([np.ones(4), y, -x, (km / kf) * yaw_sign])


# ----------------------------------------------------------------------------- control


class CTBRRateControl:
    """CTBR 명령을 모터 RPM으로 바꾸는 각속도 PID 레이어. 드론 1기당 1개 인스턴스."""

    def __init__(self, drone_model_value: str = "cf2x", config: CTBRConfig | None = None, g: float = 9.8):
        self.cfg = config if config is not None else CTBRConfig.from_yaml(default_config_path())

        af = _read_airframe(drone_model_value)
        self.MASS = af["mass"]
        self.INERTIA = af["inertia"]
        self.KF = af["kf"]

        self.WEIGHT = self.MASS * g
        self.MAX_COLLECTIVE_THRUST = af["thrust2weight"] * self.WEIGHT
        self.MAX_RPM = float(np.sqrt(self.MAX_COLLECTIVE_THRUST / (4 * self.KF)))
        self.HOVER_RPM = float(np.sqrt(self.WEIGHT / (4 * self.KF)))

        self.ALLOCATION = _build_allocation(
            af["prop_positions"], af["kf"], af["km"], invert_yaw=(drone_model_value == "race")
        )
        # allocation 이 특이행렬이면 그 기체 배치로는 4자유도를 독립 제어할 수 없다.
        if abs(np.linalg.det(self.ALLOCATION)) < 1e-18:
            raise ValueError(f"{drone_model_value}: allocation 행렬이 특이하다. 모터 배치를 확인할 것.")
        self.ALLOCATION_INV = np.linalg.inv(self.ALLOCATION)

        self.reset()

    def reset(self) -> None:
        self._integral = np.zeros(3)
        self._last_error = np.zeros(3)
        self._has_last = False

    # -- 정규화 --------------------------------------------------------------

    def denormalize(self, action: np.ndarray) -> tuple[float, np.ndarray]:
        """[-1,1]^4 → (집합추력 N, 동체 각속도 setpoint rad/s).

        범위를 벗어난 입력은 먼저 [-1,1]로 자른다. 학습 초기 정책은 tanh 이전 값이 크게
        튀는데, 자르지 않으면 역정규화에서 물리적으로 불가능한 추력이 나와
        allocation 포화로 이어진다.
        """
        a = np.clip(np.asarray(action, dtype=float).reshape(4), -1.0, 1.0)
        thrust = (a[0] + 1.0) * 0.5 * self.MAX_COLLECTIVE_THRUST
        body_rate_sp = a[1:] * self.cfg.max_body_rate
        return float(thrust), body_rate_sp

    @staticmethod
    def world_to_body_rates(ang_vel_world: np.ndarray, rot_body_to_world: np.ndarray) -> np.ndarray:
        """월드 각속도 → 동체 각속도. BaseAviary state[13:16]은 월드 좌표계다."""
        return rot_body_to_world.T @ np.asarray(ang_vel_world, dtype=float).reshape(3)

    # -- 메인 ----------------------------------------------------------------

    def compute_rpm(
        self,
        action: np.ndarray,
        cur_ang_vel_world: np.ndarray,
        rot_body_to_world: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """CTBR 액션 한 스텝을 모터 RPM (4,) 으로 변환한다.

        Parameters
        ----------
        action : (4,) [c, wx, wy, wz], 각 [-1,1]
        cur_ang_vel_world : (3,) 월드 좌표계 각속도 [rad/s] (= state[13:16])
        rot_body_to_world : (3,3) 동체→월드 회전행렬 (= quat 에서 얻은 R)
        dt : 제어 주기 [s]
        """
        if dt <= 0:
            raise ValueError(f"dt 는 양수여야 한다. got {dt}")

        thrust, rate_sp = self.denormalize(action)
        omega = self.world_to_body_rates(cur_ang_vel_world, rot_body_to_world)

        alpha_des = self._rate_pid(rate_sp, omega, dt)
        torque = self.INERTIA @ alpha_des
        if self.cfg.gyroscopic_compensation:
            torque += np.cross(omega, self.INERTIA @ omega)

        return self._allocate(thrust, torque)

    def _rate_pid(self, rate_sp: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
        """각속도 오차 → 목표 각가속도 [rad/s^2]."""
        error = rate_sp - omega

        # D항: 첫 스텝은 미분을 0으로 둔다. reset 직후 _last_error=0 을 그대로 쓰면
        # 오차 전체가 dt로 나뉘어 들어가 리셋마다 큰 토크 스파이크가 생긴다.
        derivative = (error - self._last_error) / dt if self._has_last else np.zeros(3)
        self._last_error = error
        self._has_last = True

        # I항: 적분값이 아니라 적분이 만들어내는 각가속도 기여분을 클리핑한다 (config 주석 참고).
        self._integral += error * dt
        ki_term = self.cfg.ki * self._integral
        clipped = np.clip(ki_term, -self.cfg.integral_alpha, self.cfg.integral_alpha)
        # 잘린 만큼 적분값 자체를 되돌린다. 안 하면 포화 중 적분이 계속 자라
        # 오차 부호가 뒤집혀도 한동안 빠져나오지 못한다 (classic windup).
        nonzero = self.cfg.ki != 0
        self._integral[nonzero] = clipped[nonzero] / self.cfg.ki[nonzero]

        alpha = self.cfg.kp * error + clipped + self.cfg.kd * derivative
        return np.clip(alpha, -self.cfg.max_alpha, self.cfg.max_alpha)

    def _allocate(self, thrust: float, torque: np.ndarray) -> np.ndarray:
        """(집합추력, 토크) → 모터별 추력 → RPM.

        음수 추력이 나오면(=요청한 토크가 현재 집합추력으로 감당이 안 되면) 클리핑한다.
        이때 집합추력이 요청값과 어긋나지만, 자세를 잃는 것보다 낫다는 판단이다.
        실기체 mixer(PX4 airmode)도 같은 우선순위를 쓴다.
        """
        f = self.ALLOCATION_INV @ np.array([thrust, torque[0], torque[1], torque[2]])

        f_min = self.cfg.min_motor_thrust_ratio * (self.MAX_COLLECTIVE_THRUST / 4.0)
        f_max = self.MAX_COLLECTIVE_THRUST / 4.0
        f = np.clip(f, f_min, f_max)

        return np.sqrt(f / self.KF)
