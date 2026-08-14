"""Small, dependency-light metric primitives and invariants.

LPIPS/SAM 2 integration is deliberately absent from Phase 1.  These functions
fix algebra and pairing behaviour so that later feature extractors cannot
silently change the experiment definition.
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np


def centroid_displacement(
    centroid_tb_xy: Sequence[float],
    centroid_te_xy: Sequence[float],
    *,
    width: int,
    height: int,
) -> np.ndarray:
    """Return target-centroid displacement divided by the image diagonal."""

    start = np.asarray(centroid_tb_xy, dtype=np.float64)
    end = np.asarray(centroid_te_xy, dtype=np.float64)
    if start.shape != (2,) or end.shape != (2,) or not np.all(np.isfinite([start, end])):
        raise ValueError("Centroids must be finite xy pairs")
    diagonal = float(np.hypot(width, height))
    if diagonal <= 0.0:
        raise ValueError("Image width and height must be positive")
    return (end - start) / diagonal


def action_effect_error(
    bwm_a: Sequence[float],
    bwm_a_prime: Sequence[float],
    simulator_a: Sequence[float],
    simulator_a_prime: Sequence[float],
    *,
    epsilon: float,
) -> Dict[str, object]:
    """Compute the preregistered paired action-effect and null errors."""

    values = [np.asarray(value, dtype=np.float64) for value in (bwm_a, bwm_a_prime, simulator_a, simulator_a_prime)]
    if any(value.shape != (2,) or not np.all(np.isfinite(value)) for value in values):
        raise ValueError("All displacements must be finite 2-D vectors")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    b_a, b_ap, s_a, s_ap = values
    predicted_delta = b_a - b_ap
    reference_delta = s_a - s_ap
    denominator = float(np.linalg.norm(reference_delta) + epsilon)
    error = float(np.linalg.norm(predicted_delta - reference_delta) / denominator)
    null_error = float(np.linalg.norm(reference_delta) / denominator)
    return {
        "predicted_delta": predicted_delta,
        "reference_delta": reference_delta,
        "action_effect_error": error,
        "action_insensitive_null_error": null_error,
    }


def displacement_direction_agreement(
    predicted_delta: Sequence[float],
    reference_delta: Sequence[float],
    *,
    minimum_norm: float,
) -> Optional[bool]:
    """Compare paired-effect directions, returning None below the frozen norm."""

    predicted = np.asarray(predicted_delta, dtype=np.float64)
    reference = np.asarray(reference_delta, dtype=np.float64)
    if predicted.shape != (2,) or reference.shape != (2,):
        raise ValueError("Direction inputs must be 2-D vectors")
    if minimum_norm < 0.0:
        raise ValueError("minimum_norm must be non-negative")
    if np.linalg.norm(predicted) <= minimum_norm or np.linalg.norm(reference) <= minimum_norm:
        return None
    return bool(np.dot(predicted, reference) > 0.0)


def corrected_difference(
    predicted_distance: float,
    simulator_distance: float,
    *,
    negative_policy: str = "preserve",
) -> float:
    """Subtract simulator drift with an explicit, frozen negative policy."""

    predicted = float(predicted_distance)
    simulator = float(simulator_distance)
    if not np.isfinite(predicted) or not np.isfinite(simulator) or min(predicted, simulator) < 0.0:
        raise ValueError("Distances must be finite and non-negative")
    corrected = predicted - simulator
    if negative_policy == "preserve":
        return corrected
    if negative_policy == "clip_zero":
        return max(0.0, corrected)
    raise ValueError("negative_policy must be 'preserve' or 'clip_zero'")


def masked_mean_absolute_distance(
    first: np.ndarray,
    second: np.ndarray,
    outside_mask: np.ndarray,
) -> float:
    """A synthetic-test distance, not the final temporal LPIPS implementation."""

    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    mask = np.asarray(outside_mask, dtype=bool)
    if left.shape != right.shape:
        raise ValueError("Compared arrays must have equal shape")
    if left.shape[: mask.ndim] != mask.shape:
        raise ValueError("Mask must match the leading video/image dimensions")
    if not np.any(mask):
        raise ValueError("Outside mask contains no pixels")
    difference = np.abs(left - right)
    if difference.ndim > mask.ndim:
        difference = difference.mean(axis=tuple(range(mask.ndim, difference.ndim)))
    return float(difference[mask].mean())


def pairwise_nonlocal_preservation(
    bwm_a: np.ndarray,
    bwm_a_prime: np.ndarray,
    simulator_a: np.ndarray,
    simulator_a_prime: np.ndarray,
    outside_mask: np.ndarray,
    *,
    distance: Callable[[np.ndarray, np.ndarray, np.ndarray], float] = masked_mean_absolute_distance,
    negative_policy: str = "preserve",
) -> Dict[str, float]:
    """Return raw simulator and BWM pairwise divergence plus correction."""

    predicted = distance(bwm_a, bwm_a_prime, outside_mask)
    simulator = distance(simulator_a, simulator_a_prime, outside_mask)
    return {
        "predicted_pairwise_distance": predicted,
        "simulator_pairwise_distance": simulator,
        "corrected_pairwise_distance": corrected_difference(
            predicted, simulator, negative_policy=negative_policy
        ),
    }


def common_drift_preservation(
    bwm_branch: np.ndarray,
    bwm_history_boundary: np.ndarray,
    simulator_branch: np.ndarray,
    simulator_history_boundary: np.ndarray,
    outside_mask: np.ndarray,
    *,
    distance: Callable[[np.ndarray, np.ndarray, np.ndarray], float] = masked_mean_absolute_distance,
    negative_policy: str = "preserve",
) -> Dict[str, float]:
    """Return one branch's simulator-corrected temporal drift."""

    predicted = distance(bwm_branch, bwm_history_boundary, outside_mask)
    simulator = distance(simulator_branch, simulator_history_boundary, outside_mask)
    return {
        "predicted_temporal_distance": predicted,
        "simulator_temporal_distance": simulator,
        "corrected_common_drift": corrected_difference(
            predicted, simulator, negative_policy=negative_policy
        ),
    }


def three_seed_ratio(
    displacements: Mapping[str, Mapping[int, Sequence[float]]],
    *,
    epsilon: float,
) -> Dict[str, object]:
    """Compute R_seed with branch and seed IDs, never array position."""

    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    required = {"A", "A_prime", "A0"}
    if set(displacements) != required:
        raise ValueError(f"Expected branches {sorted(required)}")
    seed_sets = [set(displacements[branch]) for branch in sorted(required)]
    if any(len(seeds) != 3 for seeds in seed_sets) or len({frozenset(seeds) for seeds in seed_sets}) != 1:
        raise ValueError("All branches must use the same three generation seed IDs")
    seeds = sorted(seed_sets[0])

    within = []
    for branch in sorted(required):
        vectors = {seed: np.asarray(displacements[branch][seed], dtype=np.float64) for seed in seeds}
        if any(vector.shape != (2,) or not np.all(np.isfinite(vector)) for vector in vectors.values()):
            raise ValueError("Every displacement must be a finite 2-D vector")
        for first_seed, second_seed in combinations(seeds, 2):
            within.append(float(np.linalg.norm(vectors[first_seed] - vectors[second_seed])))

    matched_effects = [
        float(
            np.linalg.norm(
                np.asarray(displacements["A"][seed], dtype=np.float64)
                - np.asarray(displacements["A_prime"][seed], dtype=np.float64)
            )
        )
        for seed in seeds
    ]
    numerator = float(np.median(within))
    denominator_effect = float(np.median(matched_effects))
    return {
        "within_condition_pair_distances": within,
        "matched_a_a_prime_distances": matched_effects,
        "within_condition_median": numerator,
        "matched_effect_median": denominator_effect,
        "r_seed": numerator / (denominator_effect + epsilon),
    }


def permutation_control_action_effect(
    bwm_a: Sequence[float],
    bwm_a_prime: Sequence[float],
    simulator_a: Sequence[float],
    simulator_a_prime: Sequence[float],
    *,
    epsilon: float,
) -> Dict[str, object]:
    """Swap only predicted A/A_prime labels against fixed simulator labels."""

    return action_effect_error(
        bwm_a=bwm_a_prime,
        bwm_a_prime=bwm_a,
        simulator_a=simulator_a,
        simulator_a_prime=simulator_a_prime,
        epsilon=epsilon,
    )


def validate_held_pose_targets(targets: np.ndarray, *, tb: int, atol: float = 1e-8) -> None:
    """Validate commanded A0 hold targets, not noisy realised states."""

    array = np.asarray(targets, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 14 or not np.all(np.isfinite(array)):
        raise ValueError("Expected finite A0 target array of shape (T,14)")
    if not (0 <= tb < array.shape[0]):
        raise ValueError("tb is outside the A0 target array")
    if np.allclose(array[tb], 0.0, atol=atol, rtol=0.0):
        raise ValueError("A0 hold target must not be the all-zero 14-D vector")
    expected = np.broadcast_to(array[tb], array[tb:].shape)
    if not np.allclose(array[tb:], expected, atol=atol, rtol=0.0):
        raise ValueError("Both EEF poses and gripper targets must be held from tb")

