import numpy as np
import pytest

from bwm_smoke.alignment import (
    align_4n_plus_1,
    build_index_preserving_alignment,
    real_history_autoregressive_plan,
    remap_event_indices,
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


def test_alignment_rejects_non_integer_frame_values():
    with pytest.raises(ValueError, match="integer"):
        align_4n_plus_1(143.5)
    with pytest.raises(ValueError, match="integer"):
        real_history_indices(20.5)


def test_index_alignment_uses_inclusive_bounds_and_joint_tail_floor():
    alignment = build_index_preserving_alignment(
        video_frames=143,
        state_rows=143,
        start_frame=0,
        end_frame_inclusive=142,
        source_fps=30.0,
        output_fps=24,
    )
    assert alignment.raw_length == 143
    assert alignment.effective_length == 141
    assert alignment.video_indices == tuple(range(141))
    assert alignment.state_indices == alignment.video_indices
    assert alignment.dropped_video_indices == (141, 142)
    assert alignment.dropped_state_indices == (141, 142)
    assert alignment.metadata_end_frame_inclusive == 142
    assert alignment.source_fps == 30.0
    assert alignment.output_fps == 24
    assert alignment.resampling_policy == "none_index_preserving"


def test_inclusive_end_is_proven_before_4n_plus_1_floor():
    exact = build_index_preserving_alignment(
        video_frames=20,
        state_rows=20,
        start_frame=10,
        end_frame_inclusive=14,
    )
    assert exact.raw_length == 5
    assert exact.video_indices == (10, 11, 12, 13, 14)
    assert exact.dropped_video_indices == ()

    floored = build_index_preserving_alignment(
        video_frames=20,
        state_rows=20,
        start_frame=10,
        end_frame_inclusive=16,
    )
    assert floored.raw_length == 7
    assert floored.video_indices == (10, 11, 12, 13, 14)
    assert floored.dropped_video_indices == (15, 16)
    assert remap_event_indices(floored, {"tb": 12}) == {"tb": 2}
    with pytest.raises(ValueError, match=r"removed by 4n\+1"):
        remap_event_indices(floored, {"te": 16})


def test_index_alignment_offset_is_explicit_and_bounds_checked():
    alignment = build_index_preserving_alignment(
        video_frames=9,
        state_rows=10,
        end_frame_inclusive=8,
        rgb_state_offset=1,
    )
    assert alignment.video_indices == tuple(range(9))
    assert alignment.state_indices == tuple(range(1, 10))

    with pytest.raises(ValueError, match="outside state rows"):
        build_index_preserving_alignment(
            video_frames=9,
            state_rows=9,
            end_frame_inclusive=8,
            rgb_state_offset=1,
        )


def test_event_remap_rejects_4n_plus_1_dropped_tail():
    alignment = build_index_preserving_alignment(
        video_frames=143,
        state_rows=143,
        end_frame_inclusive=142,
    )
    assert remap_event_indices(alignment, {"tb": 8, "te": 140}) == {
        "tb": 8,
        "te": 140,
    }
    with pytest.raises(ValueError, match=r"removed by 4n\+1"):
        remap_event_indices(alignment, {"te": 142})


def test_real_history_plan_initialises_nine_frames_and_predicts_tb_plus_one():
    plan = real_history_autoregressive_plan(
        141,
        chunk_frames=57,
        history_frames=9,
    )
    assert plan[0]["history_indices"] == list(range(9))
    assert plan[0]["future_start"] == 9
    assert [window["future_count"] for window in plan] == [48, 48, 36]
    assert sum(window["future_count"] for window in plan) == 132
    assert plan[1]["history_indices"] == [0] + list(range(49, 57))
    assert plan[0]["future_indices"] == list(range(9, 57))
    assert plan[0]["condition_indices"] == list(range(57))
    assert plan[1]["future_indices"] == list(range(57, 105))
    assert plan[1]["condition_indices"] == [0] + list(range(49, 105))
    assert plan[2]["future_indices"] == list(range(105, 141))
    assert plan[2]["condition_indices"] == [0] + list(range(97, 141))
    future_union = [index for window in plan for index in window["future_indices"]]
    assert future_union == list(range(9, 141))
    assert len(future_union) == len(set(future_union))


def test_real_history_plan_requires_effective_4n_plus_1_length():
    with pytest.raises(ValueError, match=r"4n\+1"):
        real_history_autoregressive_plan(143)


def test_real_history_plan_rejects_history_without_future():
    with pytest.raises(ValueError, match="at least one future"):
        real_history_autoregressive_plan(9)
