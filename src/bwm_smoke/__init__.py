"""CPU-side contracts for the BWM x RoboTwin smoke test."""

from .alignment import (
    IndexAlignment,
    align_4n_plus_1,
    build_index_preserving_alignment,
    first_divergence_index,
    real_history_autoregressive_plan,
    real_history_indices,
    remap_event_indices,
    validate_timeline,
)
from .conversion import (
    EEF14_FROM_STATE26,
    ConversionContract,
    convert_robotwin_eef14,
    euler_sxyz_to_matrix,
    extract_eef14_from_state26,
    normalise_eef14_from_state_stats,
    normalise_p01_p99,
    quaternion_wxyz_to_euler_sxyz,
    quaternion_wxyz_to_matrix,
    rotation_matrix_to_euler_sxyz,
)
from .history import (
    RealHistoryBatch,
    build_real_history_from_arrays,
    load_real_history_from_video,
)
from .rollout import (
    ConditionedRolloutInput,
    build_conditioned_rollout_input,
    history_rgb_to_bcthw,
    initialise_rollout_frames,
    materialise_condition_windows,
)

__all__ = [
    "ConditionedRolloutInput",
    "ConversionContract",
    "EEF14_FROM_STATE26",
    "IndexAlignment",
    "RealHistoryBatch",
    "align_4n_plus_1",
    "build_conditioned_rollout_input",
    "build_index_preserving_alignment",
    "build_real_history_from_arrays",
    "convert_robotwin_eef14",
    "euler_sxyz_to_matrix",
    "extract_eef14_from_state26",
    "first_divergence_index",
    "history_rgb_to_bcthw",
    "initialise_rollout_frames",
    "load_real_history_from_video",
    "materialise_condition_windows",
    "normalise_eef14_from_state_stats",
    "normalise_p01_p99",
    "quaternion_wxyz_to_euler_sxyz",
    "quaternion_wxyz_to_matrix",
    "real_history_autoregressive_plan",
    "real_history_indices",
    "remap_event_indices",
    "rotation_matrix_to_euler_sxyz",
    "validate_timeline",
]
