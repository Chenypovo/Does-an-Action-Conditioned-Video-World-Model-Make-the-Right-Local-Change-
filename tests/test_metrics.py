import numpy as np
import pytest

from bwm_smoke.metrics import (
    action_effect_error,
    common_drift_preservation,
    pairwise_nonlocal_preservation,
    permutation_control_action_effect,
    three_seed_ratio,
    validate_held_pose_targets,
)


def test_action_effect_perfect_match_and_action_insensitive_null():
    perfect = action_effect_error(
        [0.2, 0.0], [0.0, 0.0], [0.2, 0.0], [0.0, 0.0], epsilon=1e-3
    )
    assert perfect["action_effect_error"] == pytest.approx(0.0)

    insensitive = action_effect_error(
        [0.0, 0.0], [0.0, 0.0], [0.2, 0.0], [0.0, 0.0], epsilon=1e-3
    )
    assert insensitive["action_effect_error"] == pytest.approx(
        insensitive["action_insensitive_null_error"]
    )


def test_pairwise_misses_common_background_drift_but_common_metric_detects_it():
    shape = (3, 2, 2, 1)
    simulator_a = np.zeros(shape)
    simulator_ap = np.zeros(shape)
    common_drift_a = np.ones(shape)
    common_drift_ap = np.ones(shape)
    outside = np.ones(shape[:-1], dtype=bool)

    pairwise = pairwise_nonlocal_preservation(
        common_drift_a, common_drift_ap, simulator_a, simulator_ap, outside
    )
    assert pairwise["corrected_pairwise_distance"] == pytest.approx(0.0)

    common = common_drift_preservation(
        common_drift_a,
        np.zeros(shape),
        simulator_a,
        np.zeros(shape),
        outside,
    )
    assert common["corrected_common_drift"] == pytest.approx(1.0)


def test_pairwise_detects_one_branch_only_drift():
    shape = (2, 2, 2, 1)
    zeros = np.zeros(shape)
    ones = np.ones(shape)
    outside = np.ones(shape[:-1], dtype=bool)
    result = pairwise_nonlocal_preservation(ones, zeros, zeros, zeros, outside)
    assert result["corrected_pairwise_distance"] == pytest.approx(1.0)


def test_three_seed_pairing_uses_ids_and_formula():
    values = {
        "A": {31: [1.0, 0.0], 7: [1.1, 0.0], 19: [0.9, 0.0]},
        "A_prime": {19: [-0.1, 0.0], 31: [0.0, 0.0], 7: [0.1, 0.0]},
        "A0": {7: [0.0, 0.0], 19: [0.0, 0.1], 31: [0.0, -0.1]},
    }
    result = three_seed_ratio(values, epsilon=1e-6)
    assert len(result["within_condition_pair_distances"]) == 9
    assert len(result["matched_a_a_prime_distances"]) == 3
    assert result["matched_effect_median"] == pytest.approx(1.0)
    assert result["r_seed"] < 1.0


def test_permutation_swaps_prediction_side_only():
    ordinary = action_effect_error(
        [1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0], epsilon=1e-6
    )
    permuted = permutation_control_action_effect(
        [1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0], epsilon=1e-6
    )
    assert ordinary["action_effect_error"] == pytest.approx(0.0)
    assert permuted["action_effect_error"] > 1.99


def test_noop_hold_is_not_zero_and_holds_both_arms_and_grippers():
    targets = np.tile(np.arange(1, 15, dtype=np.float64), (6, 1))
    validate_held_pose_targets(targets, tb=2)

    zero = np.zeros((6, 14))
    with pytest.raises(ValueError, match="all-zero"):
        validate_held_pose_targets(zero, tb=2)

    moving = targets.copy()
    moving[4, 13] += 0.1
    with pytest.raises(ValueError, match="held"):
        validate_held_pose_targets(moving, tb=2)

