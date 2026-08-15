import numpy as np
import pytest

from bwm_smoke.history import build_real_history_from_arrays


def _frames(count=12):
    frames = np.empty((count, 2, 3, 3), dtype=np.uint8)
    for index in range(count):
        frames[index].fill(index)
    return frames


def _states(count=12):
    return np.arange(count * 14, dtype=np.float32).reshape(count, 14)


def test_real_history_selects_nine_distinct_indices_and_matching_state_rows():
    frames = _frames()
    states = _states()
    history = build_real_history_from_arrays(
        frames,
        states,
        tb=10,
        source_fps=30.0,
    )
    assert history.video_indices == tuple(range(2, 11))
    assert history.state_indices == history.video_indices
    assert history.frames.shape == (9, 2, 3, 3)
    assert history.frames.dtype == np.uint8
    assert history.states.dtype == np.float32
    np.testing.assert_array_equal(history.frames, frames[2:11])
    np.testing.assert_array_equal(history.states, states[2:11])
    assert len(history.frame_sha256) == 9
    assert len(set(history.frame_sha256)) == 9
    assert history.boundary_video_index == 10
    assert history.first_prediction_video_index == 11
    assert history.first_prediction_state_index == 11
    assert history.source_fps == 30.0
    assert history.frame_times_seconds == pytest.approx(
        tuple(index / 30.0 for index in range(2, 11))
    )


def test_real_history_applies_only_explicit_rgb_state_offset():
    frames = _frames(9)
    states = _states(10)
    history = build_real_history_from_arrays(
        frames,
        states,
        tb=8,
        rgb_state_offset=1,
    )
    assert history.video_indices == tuple(range(9))
    assert history.state_indices == tuple(range(1, 10))
    np.testing.assert_array_equal(history.states, states[1:10])
    assert history.first_prediction_video_index == 9
    assert history.first_prediction_state_index == 10


def test_real_static_frames_are_not_rejected_as_fake_history():
    frames = np.zeros((9, 2, 3, 3), dtype=np.uint8)
    history = build_real_history_from_arrays(frames, _states(9), tb=8)
    assert history.video_indices == tuple(range(9))
    assert len(set(history.frame_sha256)) == 1


def test_real_history_contract_rejects_stride_and_non_nine_history():
    with pytest.raises(ValueError, match="stride=1"):
        build_real_history_from_arrays(
            _frames(18),
            _states(18),
            tb=16,
            stride=2,
        )
    with pytest.raises(ValueError, match="exactly 9"):
        build_real_history_from_arrays(_frames(10), _states(10), tb=9, history_frames=5)


def test_real_history_rejects_invalid_frame_and_state_contracts():
    with pytest.raises(ValueError, match="uint8"):
        build_real_history_from_arrays(
            np.zeros((9, 2, 3, 3), dtype=np.float32),
            _states(9),
            tb=8,
        )
    with pytest.raises(ValueError, match=r"\(T,14\)"):
        build_real_history_from_arrays(
            _frames(9),
            np.zeros((9, 26), dtype=np.float32),
            tb=8,
        )
    with pytest.raises(ValueError, match="outside decoded video"):
        build_real_history_from_arrays(_frames(9), _states(10), tb=9)
    with pytest.raises(ValueError, match="outside state rows"):
        build_real_history_from_arrays(
            _frames(9),
            _states(9),
            tb=8,
            rgb_state_offset=1,
        )


def test_real_history_rejects_nonpositive_or_nonfinite_fps():
    with pytest.raises(ValueError, match="source_fps"):
        build_real_history_from_arrays(_frames(9), _states(9), tb=8, source_fps=0)
    with pytest.raises(ValueError, match="source_fps"):
        build_real_history_from_arrays(
            _frames(9),
            _states(9),
            tb=8,
            source_fps=np.nan,
        )
