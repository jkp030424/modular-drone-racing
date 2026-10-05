"""프런티어 리셋 (5회차 처방 1) — 저장·복원이 **같은 상태**를 되돌리는지.

이 처방의 전제는 "정책이 실제로 지나간 상태를 그대로 초기 분포에 넣는다" 다. 그래서
깨지는 방식이 전부 **조용하다** — 열 순서가 어긋나면 속도가 각속도로 들어가고,
`_gate_idx` 를 안 되돌리면 같은 위치가 다른 상태가 되며, `action_buffer` 를 비워 두면
"아무 명령도 안 줬는데 6 m/s 로 난다" 는 비행 중에는 없는 관측이 된다. 예외가 나지
않으므로 테스트로만 잡힌다.

핵심은 **왕복 테스트**다 (`test_banked_state_round_trips_...`): 비행 중 한 스텝의 상태를
떠내 복원하면 관측이 그 스텝의 관측과 **같아야** 한다. 위의 네 가지 실패가 전부 이 한
등식에서 드러난다.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from trackb.envs.gate_env import FRONTIER_DIM, GateEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_stage1 import (  # noqa: E402
    BankPerturbCurriculumCallback,
    PerTrackStatsCallback,
    TrackMixCurriculumCallback,
    YawDrillCurriculumCallback,
)

TRACKS = Path(__file__).resolve().parents[1] / "trackb" / "config" / "tracks"


def _row(pos, quat, vel, ang_v, gate_idx, action) -> np.ndarray:
    return np.concatenate([pos, quat, vel, ang_v, [gate_idx], action]).astype(np.float32)


def test_empty_bank_leaves_the_reset_numerically_unchanged():
    """뱅크가 없거나 확률이 0 이면 **난수 호출까지** 같아야 한다.

    워밍스타트 유효 조건이다 (CLAUDE.md "램프 0 에서 교란이 전부 0 이어야 한다" 와 같은
    이유). 뽑기를 조건 안에 두지 않고 매 reset 에서 돌리면, 뱅크가 비어 있는 평가·재생
    경로에서도 시드 수열이 한 칸 밀려 이전 실행이 재현되지 않는다.
    """
    env = GateEnv(gui=False, curriculum_stage=5, track=str(TRACKS / "kidney.yaml"))
    base, _ = env.reset(seed=7)
    base = base.copy()

    env.set_frontier_bank({}, 0.3)  # 뱅크가 비었다
    assert np.array_equal(env.reset(seed=7)[0], base)

    row = _row([1.0, 2.0, 1.5], [0, 0, 0, 1], [3, 0, 0], [0, 0, 0], 2, [0.1, 0, 0, 0])
    env.set_frontier_bank({"kidney": row[None, :]}, 0.0)  # 확률이 0 이다
    assert np.array_equal(env.reset(seed=7)[0], base)
    env.close()


def test_restored_episode_starts_from_the_banked_state():
    """위치·속도·각속도·목표 게이트·마지막 액션이 모두 저장값으로 돌아온다."""
    env = GateEnv(gui=False, curriculum_stage=5, track=str(TRACKS / "kidney.yaml"))
    pos = np.array([2.5, -1.0, 1.4])
    vel = np.array([3.0, -1.5, 0.2])
    ang_v = np.array([0.3, -0.2, 0.7])
    action = np.array([0.42, -0.1, 0.25, -0.05])
    row = _row(pos, [0.0, 0.0, 0.0, 1.0], vel, ang_v, 2, action)

    env.set_frontier_bank({"kidney": row[None, :]}, 1.0)
    obs, info = env.reset(seed=3)

    assert info["frontier_start"] is True
    assert env.pos[0, :] == pytest.approx(pos, abs=1e-5)
    assert env.vel[0, :] == pytest.approx(vel, abs=1e-5)
    assert env.ang_v[0, :] == pytest.approx(ang_v, abs=1e-5)
    assert env._gate_idx == 2
    # 관측 12~15 = 마지막 CTBR 액션. 0 으로 두면 off-distribution 이다 (함수 주석).
    assert obs[0, 12:16] == pytest.approx(action, abs=1e-5)
    # 랩은 0 에서 시작한다 — 중간 게이트에서 출발하므로 첫 랩은 부분 랩이다.
    assert info["laps"] == 0
    env.close()


def test_restore_reanchors_progress_so_the_first_step_has_no_fake_jump():
    """`_prev_dist` 가 복원된 목표 게이트 기준으로 다시 잡힌다.

    트랙 시작점 기준으로 남으면 첫 스텝 `r_prog` 에 수 m 짜리 가짜 점프가 실린다
    (`_perturb_initial_state` 가 같은 함정을 가졌고 거기서도 다시 잡는다).
    """
    env = GateEnv(gui=False, curriculum_stage=5, track=str(TRACKS / "kidney.yaml"))
    pos = np.array([2.5, -1.0, 1.4])
    row = _row(pos, [0.0, 0.0, 0.0, 1.0], [0, 0, 0], [0, 0, 0], 3, [0, 0, 0, 0])
    env.set_frontier_bank({"kidney": row[None, :]}, 1.0)
    env.reset(seed=3)

    expected = float(np.linalg.norm(env.TRACK.gates[3].position - pos))
    assert env._prev_dist == pytest.approx(expected, abs=1e-5)
    assert env._prev_pos == pytest.approx(pos, abs=1e-5)
    # 첫 스텝의 진행량은 한 스텝에 실제로 움직인 거리 수준이어야 한다 (가짜 점프가 없다).
    env.step(np.zeros((1, 4)))
    assert abs(env._progress_delta) < 0.1
    env.close()


def test_frontier_bank_is_keyed_by_track_so_other_tracks_are_untouched():
    """사전에 없는 트랙은 아무 영향도 받지 않는다 — "circle 은 변경 없음" 의 근거다.

    혼합 커리큘럼은 **같은 env 슬롯의 트랙을 바꾼다** (`set_track`). 뱅크가 트랙별이
    아니면 kidney 상태를 꽂아 둔 슬롯이 circle 로 재배정될 때 circle 에서 kidney 좌표로
    시작하게 되고, 예외 없이 조용히 어긋난다.
    """
    env = GateEnv(gui=False, curriculum_stage=5, track=str(TRACKS / "circle.yaml"))
    base, info = env.reset(seed=11)
    base = base.copy()
    assert info["frontier_start"] is False

    row = _row([2.5, -1.0, 1.4], [0, 0, 0, 1], [3, 0, 0], [0, 0, 0], 2, [0.4, 0, 0, 0])
    env.set_frontier_bank({"kidney": row[None, :]}, 1.0)
    obs, info = env.reset(seed=11)
    assert np.array_equal(obs, base)
    assert info["frontier_start"] is False
    env.close()


def test_banked_state_round_trips_through_frontier_state():
    """비행 중 한 스텝을 떠내 복원하면 **관측이 같다** (업틸트만 제외).

    이 파일의 핵심 테스트다. 열 순서 · `_gate_idx` · `action_buffer` 중 하나라도 어긋나면
    여기서 깨진다. 업틸트(20번)는 에피소드 속성이라 reset 마다 새로 뽑는 것이 정상이므로
    비교에서 뺀다 — 상태 저장 시점 값에 묶으면 랜덤화가 그만큼 좁아진다.
    """
    env = GateEnv(gui=False, curriculum_stage=5, track=str(TRACKS / "figure8.yaml"))
    env.reset(seed=5)
    action = np.array([[0.3, 0.05, -0.02, 0.01]])
    for _ in range(40):  # 자세·속도·각속도가 모두 0 이 아닌 상태로 날려 둔다
        obs, *_ = env.step(action)
    row = env.frontier_state(action[0])
    assert row.shape == (FRONTIER_DIM,)
    assert np.linalg.norm(row[7:10]) > 0.1, "속도가 0 이면 왕복이 아무것도 검증하지 않는다"

    env.set_frontier_bank({"figure8": row[None, :]}, 1.0)
    restored, _ = env.reset(seed=9)
    assert restored[0, :20] == pytest.approx(obs[0, :20], abs=1e-4)
    env.close()


# --- 램프·지표에서 프런티어 에피소드를 빼는지 (`train_stage1._is_frontier`) ---------------
#
# 세 램프가 전부 **거짓 신호**를 받는다 — 요 드릴은 `gate_idx >= 1` 이 t=0 에 참이고, 뱅크
# 드릴은 교란이 덮여서 안 걸리며, 혼합은 랩이 부분 랩이다. 전부 "열려선 안 되는 램프가
# 열리는" 방향이라 조용히 난이도가 실력을 앞지른다 (4단계 램프에서 겪은 그 실패다).


class _FakeLogger:
    def record(self, *args, **kwargs):
        pass


class _FakeVecEnv:
    def env_method(self, name, *args, indices=None):
        pass


class _FakeModel:
    """`training_env`·`logger` 는 모델을 거쳐 가는 프로퍼티라 직접 대입할 수 없다."""

    def __init__(self):
        self._env = _FakeVecEnv()
        self.logger = _FakeLogger()
        self.num_timesteps = 0

    def get_env(self):
        return self._env


def _wire(cb):
    cb.model = _FakeModel()
    cb.num_timesteps = 0
    cb.locals = {"infos": []}
    cb._on_training_start()
    return cb


def _ep(**kw) -> dict:
    base = {"episode": {"l": 500}, "track": "kidney", "termination": "timeout", "speed": 1.0}
    return {**base, **kw}


def test_frontier_episodes_do_not_open_the_yaw_drill_ramp():
    """프런티어 시작은 `gate_idx >= 1` 이 **출발부터** 참이라 공짜 성공이 된다."""
    cb = _wire(YawDrillCurriculumCallback(150.0, window=10))
    for _ in range(10):
        cb.locals = {"infos": [_ep(gate_idx=3, laps=0, frontier_start=True)]}
        cb._on_step()
    assert cb.current_deg == 0.0
    assert len(cb._outcomes) == 0

    # 정상 시작이면 같은 증거로 열린다 — 거르는 쪽이 과하지 않다는 확인.
    for _ in range(10):
        cb.locals = {"infos": [_ep(gate_idx=3, laps=0, frontier_start=False)]}
        cb._on_step()
    assert cb.current_deg == 20.0


def test_frontier_episodes_do_not_open_the_bank_drill_ramp():
    """교란이 저장 상태에 덮이므로 그 에피소드의 '1초 생존' 은 회복의 증거가 아니다."""
    cb = _wire(BankPerturbCurriculumCallback(50.0, window=10))
    for _ in range(10):
        cb.locals = {"infos": [_ep(frontier_start=True)]}
        cb._on_step()
    assert cb.current_deg == 0.0


def test_frontier_episodes_do_not_raise_the_track_mix_weight():
    """프런티어 시작의 랩은 **부분 랩**이다 — 비중이 실력과 무관하게 흔들린다."""
    cb = TrackMixCurriculumCallback(
        [TRACKS / "circle.yaml", TRACKS / "kidney.yaml", TRACKS / "figure8.yaml"],
        n_envs=8,
        window=10,
    )
    _wire(cb)
    for _ in range(10):
        cb.locals = {"infos": [_ep(laps=1, frontier_start=True)]}
        cb._on_step()
    assert cb.counts["kidney"] == 1


def test_per_track_stats_drop_frontier_episodes_without_leaking_into_the_next_one():
    """지표에서 빼되 env 슬롯의 누적은 비워야 한다 — 안 비우면 다음 에피소드에 샌다."""
    cb = _wire(PerTrackStatsCallback(log_freq=10**9, window=10))
    cb.locals = {"infos": [_ep(gate_passed=True, laps=1, frontier_start=True)]}
    cb._on_step()
    assert "kidney" not in cb._passes  # 기록되지 않았다
    assert 0 not in cb._ep  # 그러나 슬롯은 정리됐다

    cb.locals = {"infos": [_ep(gate_passed=True, laps=1, frontier_start=False)]}
    cb._on_step()
    # 앞 에피소드의 통과 1 회가 넘어오면 2 가 된다.
    assert list(cb._passes["kidney"]) == [1]
