"""5c 트랙 혼합 — 트랙 교체 기제와 램프 게이팅.

이 파일이 고정하는 것은 두 가지다.

1. **트랙 교체는 reset 경계에서만 일어난다.** 커리큘럼 콜백은 롤아웃 도중(에피소드 중간)에
   불리므로, 즉시 적용하면 진행 중인 에피소드의 r_prog 기준·게이트 인덱스·이탈 경계가 한
   스텝 만에 바뀐다. 게다가 `INIT_XYZS` 를 같이 갱신하지 않으면 **게이트만 새 트랙이고
   기체는 이전 트랙 시작점**이라는 상태가 조용히 만들어진다 (예외가 안 난다).

2. **램프 문턱은 트랙별이다.** 전체 평균으로 게이팅하면 circle 의 성공률 1.00 이 kidney 의
   0.00 을 가려서, kidney 가 전혀 못 나는데도 비중이 올라간다. CLAUDE.md "5b→kidney·figure8"
   절의 실측이 그 상황이다 — circle +194.68 / kidney −6.30 이고 에피소드 길이는 14배 차이다.
"""

from collections import deque
from pathlib import Path

import numpy as np
import pytest

from trackb.envs.gate_env import GateEnv

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_stage1 import TrackMixCurriculumCallback  # noqa: E402

TRACK_DIR = Path(__file__).resolve().parents[1] / "trackb" / "config" / "tracks"
CIRCLE, KIDNEY, FIGURE8 = (TRACK_DIR / f"{n}.yaml" for n in ("circle", "kidney", "figure8"))


def test_set_track_takes_effect_only_at_the_next_reset():
    """예약 -> (에피소드 계속) -> reset 에서 적용. 게이트·시작점·이름이 전부 새 트랙이어야 한다."""
    env = GateEnv(gui=False, curriculum_stage=5, track=CIRCLE)
    env.reset(seed=0)
    assert env.TRACK_NAME == "circle" and len(env.TRACK.gates) == 4

    env.set_track(KIDNEY)
    # 예약만 했을 뿐 이번 에피소드는 circle 이다. 여기서 바뀌면 진행 중인 에피소드가 오염된다.
    env.step(np.zeros((1, 4)))
    assert env.TRACK_NAME == "circle" and len(env.TRACK.gates) == 4

    env.reset(seed=0)
    assert env.TRACK_NAME == "kidney"
    assert len(env.TRACK.gates) == 5
    # 게이트 바디도 새 트랙 개수로 다시 만들어져야 한다 (resetSimulation -> _addObstacles).
    assert len(env._gate_body_ids) == 5
    # **기체 시작점이 같이 따라와야 한다.** BaseAviary._housekeeping 이 INIT_XYZS 로 되돌리므로
    # 이걸 안 갱신하면 게이트만 kidney 이고 기체는 circle 시작점에 남는다.
    assert np.allclose(env.pos[0, :], env.TRACK.start_position, atol=1e-6)
    assert np.isclose(float(env.rpy[0, 2]), env.TRACK.start_yaw, atol=1e-6)
    # 이탈 경계도 트랙 속성이다 (circle 8.0 / kidney 8.5).
    assert np.isclose(env.TRACK.bounds_xy_radius, 8.5)
    env.close()


class _FakeVecEnv:
    """env_method 호출만 기록한다. 램프 판정은 환경 없이 검증할 수 있어야 한다."""

    def __init__(self):
        self.calls: list[tuple[str, tuple, list]] = []

    def env_method(self, name, *args, indices=None):
        self.calls.append((name, args, list(indices)))


class _FakeLogger:
    def record(self, *args, **kwargs):
        pass


class _FakeModel:
    """`BaseCallback.training_env`·`logger` 는 **모델을 거쳐 가는 프로퍼티**라 직접 대입할 수 없다.
    콜백에 주입해야 하는 것은 env 가 아니라 모델이다."""

    def __init__(self, env):
        self._env = env
        self.logger = _FakeLogger()
        self.num_timesteps = 0

    def get_env(self):
        return self._env


def _make_callback(**kwargs) -> TrackMixCurriculumCallback:
    cb = TrackMixCurriculumCallback([CIRCLE, KIDNEY, FIGURE8], n_envs=8, **kwargs)
    cb.model = _FakeModel(_FakeVecEnv())
    cb.num_timesteps = 0
    cb.locals = {"infos": []}
    cb._on_training_start()
    return cb


def _feed(cb, track: str, ok: bool, n: int) -> None:
    """트랙 `track` 에서 성공/실패 에피소드를 n 번 종료시킨다."""
    for _ in range(n):
        cb.locals = {"infos": [{"episode": {}, "track": track, "laps": 1 if ok else 0,
                                "termination": "timeout"}]}
        cb._on_step()


def test_initial_layout_gives_each_new_track_one_env():
    """시작 배정은 (기준 6, 신규 1, 신규 1). 1 env = 12.5% 로 스텝 점유율이 정해진다 —
    env 단위 배정이라 에피소드 길이(circle 1441 vs kidney 98)에 안 휘둘린다."""
    cb = _make_callback()
    assert cb.counts == {"circle": 6, "kidney": 1, "figure8": 1}
    assigned = {idx: args[0] for name, args, idxs in cb.training_env.calls for idx in idxs}
    assert Path(assigned[6]).stem == "kidney"
    assert Path(assigned[7]).stem == "figure8"
    assert all(Path(assigned[i]).stem == "circle" for i in range(6))


def test_base_track_success_never_raises_a_new_track():
    """circle 이 100% 완주해도 kidney 비중은 안 올라간다 — 이게 '문턱은 트랙별로' 의 내용이다."""
    cb = _make_callback()
    _feed(cb, "circle", ok=True, n=200)
    assert cb.counts == {"circle": 6, "kidney": 1, "figure8": 1}


def test_each_new_track_ramps_on_its_own_success_rate():
    """kidney 만 완주하면 kidney 만 올라간다. figure8 은 제자리."""
    cb = _make_callback(window=10)
    _feed(cb, "kidney", ok=True, n=10)
    assert cb.counts["kidney"] == 2
    assert cb.counts["figure8"] == 1
    assert cb.counts["circle"] == 5  # 기준 트랙에서 한 칸 가져온다

    # 올린 직후 창을 비우므로 **바로 다음 판정이 이전 비중의 성적으로 열리지 않는다.**
    assert len(cb._outcomes["kidney"]) == 0


def test_partial_window_does_not_ramp():
    """창이 다 찰 때까지는 판정하지 않는다 (운 좋은 몇 판으로 비중이 열리는 것을 막는다)."""
    cb = _make_callback(window=10)
    _feed(cb, "kidney", ok=True, n=9)
    assert cb.counts["kidney"] == 1


def test_ramp_stops_at_the_cap_and_at_the_base_floor():
    """상한(3 env)과 기준 트랙 하한(2 env)에서 멈춘다.

    기준 트랙 하한이 필요한 이유: circle 을 0 으로 만들면 이미 배운 것을 잊고, 호버
    어트랙터를 눌러 놓던 +194.68 짜리 기대값도 같이 사라진다.
    """
    cb = _make_callback(window=5)
    for _ in range(10):
        _feed(cb, "kidney", ok=True, n=5)
        _feed(cb, "figure8", ok=True, n=5)
    assert cb.counts == {"circle": 2, "kidney": 3, "figure8": 3}


def test_failing_track_stays_at_its_floor_of_one_env():
    """못 나는 트랙은 비중이 안 오르지만 **0 이 되지도 않는다.**

    4단계 방위각 램프와 다른 점이다: 거기서는 멈추면 그 난이도에서 더 못 가지만, 여기는
    하한이 1 env(12.5% · 버퍼당 1024스텝)라 멈춰도 학습은 계속 돈다. 램프는 강조만 조절한다.
    """
    cb = _make_callback(window=10)
    _feed(cb, "kidney", ok=False, n=100)
    assert cb.counts["kidney"] == 1


def test_stable_prefix_avoids_reassigning_untouched_envs():
    """비중이 바뀌어도 이미 그 트랙을 돌던 env 는 다시 배정하지 않는다 (에피소드 낭비 방지)."""
    cb = _make_callback(window=5)
    cb.training_env.calls.clear()
    _feed(cb, "kidney", ok=True, n=5)
    touched = sorted({idx for _, _, idxs in cb.training_env.calls for idx in idxs})
    assert touched == [5]  # circle 6개 -> 5개, 6번 슬롯이 kidney 로 바뀌며 한 칸만 이동


def test_loop_tracks_are_graded_by_laps_not_success():
    """순환 트랙에는 `success` 종료가 없다. 랩 완주로 세지 않으면 램프가 영원히 안 열린다."""
    cb = _make_callback(window=5)
    for _ in range(5):
        cb.locals = {"infos": [{"episode": {}, "track": "kidney", "laps": 3,
                                "termination": "timeout"}]}
        cb._on_step()
    assert cb.counts["kidney"] == 2


def test_env_budget_is_validated():
    """기준 하한 + 신규 개수가 env 수를 넘으면 배정이 불가능하다 — 조용히 넘어가면 안 된다."""
    with pytest.raises(ValueError):
        TrackMixCurriculumCallback([CIRCLE, KIDNEY, FIGURE8], n_envs=3)
