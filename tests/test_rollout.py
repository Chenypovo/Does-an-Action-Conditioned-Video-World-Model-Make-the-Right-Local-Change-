import numpy as np
import pytest

from bwm_smoke.history import build_real_history_from_arrays
from bwm_smoke.rollout import (
    build_conditioned_rollout_input,
    history_rgb_to_bcthw,
    initialise_rollout_frames,
    materialise_condition_windows,
)


def _frames(count=143):
    frames = np.empty((count, 2, 2, 3), dtype=np.uint8)
    for index in range(count):
        frames[index].fill(index)
    return frames


def _states(count=143):
    states = np.zeros((count, 14), dtype=np.float32)
    states[:, 0] = np.arange(count, dtype=np.float32)
    states[:, 1] = np.arange(count, dtype=np.float32) + 1000
    return states


def test_nonzero_start_real_history_enters_all_nine_rollout_slots():
    frames = _frames()
    states = _states()
    history = build_real_history_from_arrays(
        frames,
        states,
        tb=20,
        source_fps=30.0,
    )
    assert history.video_indices == tuple(range(12, 21))

    bcthw = history_rgb_to_bcthw(history)
    assert bcthw.shape == (1, 3, 9, 2, 2)
    rollout_frames = initialise_rollout_frames(bcthw)
    assert len(rollout_frames) == 9
    reconstructed = np.stack(rollout_frames, axis=2)
    np.testing.assert_array_equal(reconstructed, bcthw)
    assert [int(frame[0, 0, 0, 0]) for frame in rollout_frames] == list(range(12, 21))


def test_conditioned_rollout_maps_history_future_and_4n_plus_1_globally():
    frames = _frames()
    states = _states()
    history = build_real_history_from_arrays(frames, states, tb=20)
    prepared = build_conditioned_rollout_input(
        history,
        states,
        end_frame_inclusive=142,
    )
    assert prepared.initial_generated_frames == 9
    assert prepared.alignment.raw_length == 131
    assert prepared.alignment.effective_length == 129
    assert prepared.source_video_indices == tuple(range(12, 141))
    assert prepared.alignment.dropped_video_indices == (141, 142)
    assert prepared.first_prediction_source_video_index == 21
    assert prepared.first_prediction_source_state_index == 21
    np.testing.assert_array_equal(prepared.conditions[:, 0], np.arange(12, 141))

    first = prepared.windows[0]
    assert first["condition_source_video_indices"] == list(range(12, 69))
    assert first["future_source_video_indices"] == list(range(21, 69))
    second = prepared.windows[1]
    assert second["condition_source_video_indices"] == [12] + list(range(61, 117))
    assert second["future_source_video_indices"] == list(range(69, 117))
    third = prepared.windows[2]
    assert third["future_source_video_indices"] == list(range(117, 141))

    condition_windows = materialise_condition_windows(
        prepared.conditions[None, ...],
        prepared.windows,
    )
    assert [window.shape[1] for window in condition_windows] == [57, 57, 33]
    np.testing.assert_array_equal(
        condition_windows[0][0, :, 0],
        np.arange(12, 69, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        condition_windows[1][0, :, 0],
        np.asarray([12] + list(range(61, 117)), dtype=np.float32),
    )


def test_rollout_rejects_repeated_or_misaligned_conditions():
    duplicate_window = [{"condition_indices": [0, 0]}]
    with pytest.raises(ValueError, match="repeats"):
        materialise_condition_windows(
            np.zeros((1, 9, 14), dtype=np.float32),
            duplicate_window,
        )

    frames = _frames()
    states = _states()
    history = build_real_history_from_arrays(frames, states, tb=20)
    changed = states.copy()
    changed[12, 0] = -1
    with pytest.raises(ValueError, match="history states differ"):
        build_conditioned_rollout_input(
            history,
            changed,
            end_frame_inclusive=142,
        )


def test_rollout_initializer_rejects_official_single_frame_prefix():
    single = np.zeros((1, 3, 1, 2, 2), dtype=np.uint8)
    with pytest.raises(ValueError, match="Expected 9 real input frames"):
        initialise_rollout_frames(single)
