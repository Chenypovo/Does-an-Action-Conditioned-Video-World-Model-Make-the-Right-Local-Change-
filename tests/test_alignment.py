import numpy as np
import pytest

from bwm_smoke.alignment import (
    align_4n_plus_1,
    first_divergence_index,
    official_autoregressive_plan,
    real_history_indices,
    validate_matched_branch_lengths,
    validate_timeline,
)


@pytest.mark.parametrize(
    ("raw", "effective"), [(141, 141), (143, 141), (150, 149), (57, 57), (81, 81)]
)
def test_effective_length_4n_plus_1(raw, effective):
    assert align_4n_plus_1(raw) == effective
    assert effective % 4 == 1


def test_real_nine_frame_indices_are_distinct_and_end_at_tb():
    assert real_history_indices(20) == list(range(12, 21))
    with pytest.raises(ValueError, match="cannot provide"):
        real_history_indices(7)


def test_official_first_window_repeats_one_frame_and_is_not_real_history():
    plan = official_autoregressive_plan(141, chunk_frames=57, history_frames=9)
    assert plan[0]["history_indices"] == [0] * 9
    assert len(set(plan[0]["history_indices"])) == 1
    assert sum(window["future_count"] for window in plan) == 140


def test_first_divergence_uses_strict_separate_tolerances():
    first = np.zeros((6, 14))
    second = first.copy()
    second[2, 0] = 0.01
    # Equality does not trigger; the next larger difference does.
    second[3, 0] = 0.01001
    assert (
        first_divergence_index(
            first,
            second,
            position_tolerance_m=0.01,
            rotation_tolerance_rad=0.05,
            gripper_tolerance=0.1,
        )
        == 3
    )


def test_first_divergence_detects_rotation_without_mixing_units():
    first = np.zeros((5, 14))
    second = first.copy()
    second[4, 12] = 0.2
    assert (
        first_divergence_index(
            first,
            second,
            position_tolerance_m=0.01,
            rotation_tolerance_rad=0.1,
            gripper_tolerance=0.1,
            start_index=1,
        )
        == 4
    )


def test_timeline_and_paired_lengths_guards():
    validate_timeline(tb=8, t_delta=10, tc=12, te=20, effective_frames=21)
    assert validate_matched_branch_lengths([143, 143, 143]) == 141
    with pytest.raises(ValueError, match="do not match"):
        validate_matched_branch_lengths([143, 150, 143])
    with pytest.raises(ValueError, match="t_delta"):
        validate_timeline(tb=8, t_delta=8, tc=12, te=20, effective_frames=21)

