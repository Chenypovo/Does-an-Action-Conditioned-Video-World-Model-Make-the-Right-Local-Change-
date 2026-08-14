"""CPU-side contracts for the BWM x RoboTwin smoke test."""

from .alignment import (
    align_4n_plus_1,
    first_divergence_index,
    real_history_indices,
    validate_timeline,
)
from .conversion import (
    EEF14_FROM_STATE26,
    euler_sxyz_to_matrix,
    extract_eef14_from_state26,
    normalise_p01_p99,
    pack_robotwin_eef14_candidate,
    quaternion_wxyz_to_euler_sxyz,
    quaternion_wxyz_to_matrix,
    rotation_matrix_to_euler_sxyz,
)

__all__ = [
    "EEF14_FROM_STATE26",
    "align_4n_plus_1",
    "euler_sxyz_to_matrix",
    "extract_eef14_from_state26",
    "first_divergence_index",
    "normalise_p01_p99",
    "pack_robotwin_eef14_candidate",
    "quaternion_wxyz_to_euler_sxyz",
    "quaternion_wxyz_to_matrix",
    "real_history_indices",
    "rotation_matrix_to_euler_sxyz",
    "validate_timeline",
]

