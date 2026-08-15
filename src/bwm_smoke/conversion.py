"""Validated geometry and normalisation primitives for the 14-D gate.

The production path is fixed to RoboTwin ``[xyz,qw,qx,qy,qz]`` poses in the
SAPIEN world frame, static/extrinsic XYZ Euler principal values, metres,
radians, continuous open-is-one grippers, and final float32 output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


# BWM JOINT_AND_EEF_NAMES order at commit 44acfd1... is:
# L joints[0:6], L grip[6], L EEF xyz/euler[7:13],
# R joints[13:19], R grip[19], R EEF xyz/euler[20:26].
EEF14_FROM_STATE26 = np.asarray(
    [7, 8, 9, 10, 11, 12, 6, 20, 21, 22, 23, 24, 25, 19],
    dtype=np.int64,
)
ROBOTWIN_POSE_WXYZ_NAMES = ("x", "y", "z", "qw", "qx", "qy", "qz")
EEF14_NAMES = (
    "left_eef_pos_x_m",
    "left_eef_pos_y_m",
    "left_eef_pos_z_m",
    "left_eef_rot_euler_x_rad",
    "left_eef_rot_euler_y_rad",
    "left_eef_rot_euler_z_rad",
    "left_gripper_open",
    "right_eef_pos_x_m",
    "right_eef_pos_y_m",
    "right_eef_pos_z_m",
    "right_eef_rot_euler_x_rad",
    "right_eef_rot_euler_y_rad",
    "right_eef_rot_euler_z_rad",
    "right_gripper_open",
)
POSITION_UNIT_TO_METRES = {
    "metre": 1.0,
    "millimetre": 1e-3,
}
_EULER_SINGULARITY_EPS = np.finfo(np.float64).eps * 4.0


@dataclass(frozen=True)
class ConversionContract:
    """Explicit source/target semantics required by the Stage 2 converter.

    The default records the strongest public RoboTwin contract. The target
    frame is deliberately explicit: callers must not silently treat a base- or
    camera-frame pose as a SAPIEN-world pose.
    """

    source_pose_order: Tuple[str, ...] = ROBOTWIN_POSE_WXYZ_NAMES
    source_frame: str = "sapien_world"
    target_frame: str = "sapien_world"
    position_unit: str = "metre"
    quaternion_order: str = "wxyz"
    quaternion_norm_tolerance: float = 1e-6
    euler_convention: str = "sxyz"
    angle_unit: str = "radian"
    euler_wrap_policy: str = "framewise_canonical"
    gripper_min: float = 0.0
    gripper_max: float = 1.0
    gripper_open_value: float = 1.0
    output_dtype: str = "float32"


def _as_finite_array(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinity")
    return array


def extract_eef14_from_state26(state: np.ndarray) -> np.ndarray:
    """Extract BWM's EEF14 order from one or more 26-D state rows."""

    state_array = _as_finite_array(state, "state")
    if state_array.ndim < 1 or state_array.shape[-1] != 26:
        raise ValueError(f"Expected final state dimension 26, got {state_array.shape}")
    return state_array[..., EEF14_FROM_STATE26]


def quaternion_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Convert normalised-or-unnormalised `[qw,qx,qy,qz]` to rotation matrices."""

    quat = _as_finite_array(quaternion, "quaternion")
    if quat.ndim < 1 or quat.shape[-1] != 4:
        raise ValueError(f"Expected quaternion final dimension 4, got {quat.shape}")

    w, x, y, z = np.moveaxis(quat, -1, 0)
    norm_squared = w * w + x * x + y * y + z * z
    if np.any(norm_squared <= 1e-24):
        raise ValueError("Quaternion norm must be non-zero")
    scale = 2.0 / norm_squared
    x_scaled, y_scaled, z_scaled = x * scale, y * scale, z * scale
    wx, wy, wz = w * x_scaled, w * y_scaled, w * z_scaled
    xx, xy, xz = x * x_scaled, x * y_scaled, x * z_scaled
    yy, yz, zz = y * y_scaled, y * z_scaled, z * z_scaled

    matrix = np.empty(quat.shape[:-1] + (3, 3), dtype=np.float64)
    matrix[..., 0, 0] = 1.0 - (yy + zz)
    matrix[..., 0, 1] = xy - wz
    matrix[..., 0, 2] = xz + wy
    matrix[..., 1, 0] = xy + wz
    matrix[..., 1, 1] = 1.0 - (xx + zz)
    matrix[..., 1, 2] = yz - wx
    matrix[..., 2, 0] = xz - wy
    matrix[..., 2, 1] = yz + wx
    matrix[..., 2, 2] = 1.0 - (xx + yy)
    return matrix


def euler_sxyz_to_matrix(euler_xyz: np.ndarray) -> np.ndarray:
    """Convert static/extrinsic XYZ Euler radians to rotation matrices.

    For column vectors this is `Rz(z) @ Ry(y) @ Rx(x)`.
    """

    euler = _as_finite_array(euler_xyz, "euler_xyz")
    if euler.ndim < 1 or euler.shape[-1] != 3:
        raise ValueError(f"Expected Euler final dimension 3, got {euler.shape}")

    x, y, z = np.moveaxis(euler, -1, 0)
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)

    matrix = np.empty(euler.shape[:-1] + (3, 3), dtype=np.float64)
    matrix[..., 0, 0] = cz * cy
    matrix[..., 0, 1] = cz * sy * sx - sz * cx
    matrix[..., 0, 2] = cz * sy * cx + sz * sx
    matrix[..., 1, 0] = sz * cy
    matrix[..., 1, 1] = sz * sy * sx + cz * cx
    matrix[..., 1, 2] = sz * sy * cx - cz * sx
    matrix[..., 2, 0] = -sy
    matrix[..., 2, 1] = cy * sx
    matrix[..., 2, 2] = cy * cx
    return matrix


def rotation_matrix_to_euler_sxyz(matrix: np.ndarray) -> np.ndarray:
    """Convert rotation matrices to canonical static/extrinsic XYZ Euler.

    This follows the independent ``transforms3d.mat2euler(..., axes="sxyz")``
    branch rule used by RoboTwin, including its deterministic singular branch.
    """

    rotations = _as_finite_array(matrix, "matrix")
    if rotations.ndim < 2 or rotations.shape[-2:] != (3, 3):
        raise ValueError(
            f"Expected final matrix dimensions (3,3), got {rotations.shape}"
        )

    flat = rotations.reshape((-1, 3, 3))
    output = np.empty((flat.shape[0], 3), dtype=np.float64)
    for index, rotation in enumerate(flat):
        cos_y = float(np.hypot(rotation[0, 0], rotation[1, 0]))
        if cos_y > _EULER_SINGULARITY_EPS:
            x = float(np.arctan2(rotation[2, 1], rotation[2, 2]))
            y = float(np.arctan2(-rotation[2, 0], cos_y))
            z = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        else:
            x = float(np.arctan2(-rotation[1, 2], rotation[1, 1]))
            y = float(np.arctan2(-rotation[2, 0], cos_y))
            z = 0.0
        output[index] = (x, y, z)
    return output.reshape(rotations.shape[:-2] + (3,))


def quaternion_wxyz_to_euler_sxyz(quaternion: np.ndarray) -> np.ndarray:
    """Apply the validated framewise wxyz -> static XYZ conversion."""

    return rotation_matrix_to_euler_sxyz(quaternion_wxyz_to_matrix(quaternion))


def unwrap_euler_trajectory(euler_xyz: np.ndarray) -> np.ndarray:
    """Unwrap each Euler component over time without changing frame zero."""

    euler = _as_finite_array(euler_xyz, "euler_xyz")
    if euler.ndim != 2 or euler.shape[1] != 3:
        raise ValueError(f"Expected Euler trajectory shape (T,3), got {euler.shape}")
    return np.unwrap(euler, axis=0)


def _gripper_column(value: np.ndarray, frames: int, name: str) -> np.ndarray:
    gripper = _as_finite_array(value, name)
    if gripper.ndim == 2 and gripper.shape[1] == 1:
        gripper = gripper[:, 0]
    if gripper.shape != (frames,):
        raise ValueError(
            f"Expected {name} shape ({frames},) or ({frames},1), got {gripper.shape}"
        )
    if np.any(gripper < 0.0) or np.any(gripper > 1.0):
        raise ValueError(f"{name} must be continuous values in [0,1]")
    return gripper


def pack_robotwin_eef14_candidate(
    left_pose_wxyz: np.ndarray,
    left_gripper: np.ndarray,
    right_pose_wxyz: np.ndarray,
    right_gripper: np.ndarray,
    *,
    unwrap: bool = True,
) -> np.ndarray:
    """Pack RoboTwin poses into the BWM EEF14 field order.

    This validates source shape `[x,y,z,qw,qx,qy,qz]`, units supplied by the
    caller, arm order, and continuous gripper direction.  Its Euler convention
    remains a candidate until the public golden-frame gate passes.
    """

    left = _as_finite_array(left_pose_wxyz, "left_pose_wxyz")
    right = _as_finite_array(right_pose_wxyz, "right_pose_wxyz")
    if left.ndim != 2 or left.shape[1] != 7:
        raise ValueError(f"Expected left pose shape (T,7), got {left.shape}")
    if right.shape != left.shape:
        raise ValueError(
            f"Right pose shape {right.shape} does not match left {left.shape}"
        )

    frames = left.shape[0]
    left_grip = _gripper_column(left_gripper, frames, "left_gripper")
    right_grip = _gripper_column(right_gripper, frames, "right_gripper")
    left_euler = quaternion_wxyz_to_euler_sxyz(left[:, 3:7])
    right_euler = quaternion_wxyz_to_euler_sxyz(right[:, 3:7])
    if unwrap:
        left_euler = unwrap_euler_trajectory(left_euler)
        right_euler = unwrap_euler_trajectory(right_euler)

    return np.column_stack(
        (
            left[:, 0:3],
            left_euler,
            left_grip,
            right[:, 0:3],
            right_euler,
            right_grip,
        )
    )


def state_pose_stats_to_eef14(values: np.ndarray) -> np.ndarray:
    """Accept BWM 14-D stats or extract EEF14 from 26-D stats."""

    array = _as_finite_array(values, "state_pose statistics")
    if array.shape == (14,):
        return array
    if array.shape == (26,):
        return array[EEF14_FROM_STATE26]
    raise ValueError(f"Expected 14-D or 26-D statistics, got {array.shape}")


def normalise_p01_p99(
    data: np.ndarray,
    p01: np.ndarray,
    p99: np.ndarray,
    *,
    epsilon: float = 1e-8,
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply BWM p01/p99 normalisation and return clipping evidence.

    Returns `(normalised, clipped_mask, clipping_rate_per_dimension)`.
    Clipping rates are computed across every axis except the final feature
    axis, so the function works for `(T,D)` and batched arrays.
    """

    # The pinned BWM loader casts Parquet rows and statistics to float32 before
    # applying this formula.  Keep that as the default so audit hashes are
    # byte-faithful; callers may request float64 explicitly for analysis.
    array = np.asarray(data, dtype=dtype)
    lower = np.asarray(p01, dtype=dtype)
    upper = np.asarray(p99, dtype=dtype)
    if not np.all(np.isfinite(array)):
        raise ValueError("data contains NaN or infinity")
    if not np.all(np.isfinite(lower)):
        raise ValueError("p01 contains NaN or infinity")
    if not np.all(np.isfinite(upper)):
        raise ValueError("p99 contains NaN or infinity")
    if array.ndim < 1:
        raise ValueError("Data must have at least one dimension")
    if lower.shape != (array.shape[-1],) or upper.shape != lower.shape:
        raise ValueError(
            f"Statistics must have shape ({array.shape[-1]},), got {lower.shape} and {upper.shape}"
        )
    if np.any(upper <= lower):
        raise ValueError("Every p99 value must be greater than p01")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    raw_normalised = 2.0 * (array - lower) / (upper - lower + epsilon) - 1.0
    clipped_mask = (raw_normalised < -1.0) | (raw_normalised > 1.0)
    axes = tuple(range(array.ndim - 1))
    clipping_rates = (
        clipped_mask.mean(axis=axes) if axes else clipped_mask.astype(np.float64)
    )
    return np.clip(raw_normalised, -1.0, 1.0), clipped_mask, clipping_rates


def rotation_roundtrip_error(quaternion: np.ndarray) -> np.ndarray:
    """Return per-frame Frobenius error for the candidate Euler round trip."""

    source = quaternion_wxyz_to_matrix(quaternion)
    reconstructed = euler_sxyz_to_matrix(rotation_matrix_to_euler_sxyz(source))
    return np.linalg.norm(source - reconstructed, axis=(-2, -1))


def _validate_contract(contract: ConversionContract) -> float:
    if tuple(contract.source_pose_order) != ROBOTWIN_POSE_WXYZ_NAMES:
        raise ValueError(
            "RoboTwin pose order must be exactly "
            f"{ROBOTWIN_POSE_WXYZ_NAMES}, got {contract.source_pose_order}"
        )
    if not contract.source_frame or not contract.target_frame:
        raise ValueError("source_frame and target_frame must be non-empty")
    if contract.position_unit not in POSITION_UNIT_TO_METRES:
        raise ValueError(
            f"Unsupported position_unit {contract.position_unit!r}; "
            f"expected one of {sorted(POSITION_UNIT_TO_METRES)}"
        )
    if contract.quaternion_order != "wxyz":
        raise ValueError("Only the audited RoboTwin wxyz quaternion order is supported")
    if (
        not np.isfinite(contract.quaternion_norm_tolerance)
        or not 0.0 < contract.quaternion_norm_tolerance <= 1e-3
    ):
        raise ValueError("quaternion_norm_tolerance must be in (0,1e-3]")
    if contract.euler_convention != "sxyz":
        raise ValueError(
            "Only the candidate static/extrinsic XYZ convention is supported"
        )
    if contract.euler_wrap_policy != "framewise_canonical":
        raise ValueError("BWM golden fixtures require framewise canonical Euler angles")
    if contract.angle_unit != "radian":
        raise ValueError("BWM EEF Euler fields must use radians")
    if contract.output_dtype != "float32":
        raise ValueError("The pinned BWM loader contract requires float32 output")
    if not np.isclose(contract.gripper_min, 0.0) or not np.isclose(
        contract.gripper_max, 1.0
    ):
        raise ValueError("RoboTwin gripper values must use the audited [0,1] interval")
    if not np.isclose(contract.gripper_open_value, 1.0):
        raise ValueError("RoboTwin gripper direction must use 1=open and 0=closed")
    return POSITION_UNIT_TO_METRES[contract.position_unit]


def validate_rigid_transform(source_to_target: np.ndarray) -> np.ndarray:
    """Validate and return a homogeneous source-to-target rigid transform.

    Translation is expressed in target-frame metres.
    """

    transform = _as_finite_array(source_to_target, "source_to_target")
    if transform.shape != (4, 4):
        raise ValueError(
            f"Expected source_to_target shape (4,4), got {transform.shape}"
        )
    if not np.allclose(transform[3], np.asarray([0.0, 0.0, 0.0, 1.0]), atol=1e-10):
        raise ValueError("Homogeneous transform bottom row is invalid")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8):
        raise ValueError("source_to_target rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-8):
        raise ValueError("source_to_target rotation determinant must be +1")
    return transform


def _resolve_frame_transform(
    contract: ConversionContract,
    source_to_target: Optional[np.ndarray],
) -> np.ndarray:
    same_frame = contract.source_frame == contract.target_frame
    if source_to_target is None:
        if not same_frame:
            raise ValueError(
                "A source_to_target transform is required when source_frame and "
                "target_frame differ"
            )
        return np.eye(4, dtype=np.float64)
    transform = validate_rigid_transform(source_to_target)
    if same_frame and not np.allclose(transform, np.eye(4), atol=1e-10):
        raise ValueError(
            "source_to_target must be identity when source_frame equals target_frame"
        )
    return transform


def _validate_unit_quaternions(
    pose: np.ndarray,
    name: str,
    tolerance: float,
) -> None:
    deviation = np.abs(np.linalg.norm(pose[:, 3:7], axis=1) - 1.0)
    if np.any(deviation > tolerance):
        raise ValueError(
            f"{name} quaternion norm deviation exceeds {tolerance}: "
            f"max={float(np.max(deviation))}"
        )


def convert_robotwin_eef14(
    left_pose_wxyz: np.ndarray,
    left_gripper: np.ndarray,
    right_pose_wxyz: np.ndarray,
    right_gripper: np.ndarray,
    *,
    contract: ConversionContract,
    source_to_target: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert recorded RoboTwin EEF states to BWM raw float32 EEF14.

    The semantic contract is mandatory. ``source_to_target`` means
    ``T_target_from_source`` and is applied to both arms after positions are
    converted to metres. Euler output is always framewise canonical: trajectory
    unwrapping is not part of this production interface.
    """

    position_scale = _validate_contract(contract)
    transform = _resolve_frame_transform(contract, source_to_target)
    left = _as_finite_array(left_pose_wxyz, "left_pose_wxyz")
    right = _as_finite_array(right_pose_wxyz, "right_pose_wxyz")
    if left.ndim != 2 or left.shape[1] != 7:
        raise ValueError(f"Expected left pose shape (T,7), got {left.shape}")
    if left.shape[0] == 0:
        raise ValueError("At least one RoboTwin frame is required")
    if right.shape != left.shape:
        raise ValueError(
            f"Right pose shape {right.shape} does not match left {left.shape}"
        )
    _validate_unit_quaternions(
        left, "left_pose_wxyz", contract.quaternion_norm_tolerance
    )
    _validate_unit_quaternions(
        right, "right_pose_wxyz", contract.quaternion_norm_tolerance
    )

    frames = left.shape[0]
    left_grip = _gripper_column(left_gripper, frames, "left_gripper")
    right_grip = _gripper_column(right_gripper, frames, "right_gripper")
    frame_rotation = transform[:3, :3]
    frame_translation = transform[:3, 3]

    def convert_arm(pose: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        position_m = pose[:, :3] * position_scale
        target_position = position_m @ frame_rotation.T + frame_translation
        source_rotation = quaternion_wxyz_to_matrix(pose[:, 3:7])
        target_rotation = frame_rotation[None, :, :] @ source_rotation
        euler = rotation_matrix_to_euler_sxyz(target_rotation)
        return target_position, euler

    left_position, left_euler = convert_arm(left)
    right_position, right_euler = convert_arm(right)
    packed = np.column_stack(
        (
            left_position,
            left_euler,
            left_grip,
            right_position,
            right_euler,
            right_grip,
        )
    )
    output = np.asarray(packed, dtype=np.float32)
    if not np.all(np.isfinite(output)):
        raise ValueError("Converted float32 EEF14 contains NaN or infinity")
    return output


def normalise_eef14_from_state_stats(
    eef14: np.ndarray,
    p01: np.ndarray,
    p99: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalise EEF14 with 14-D stats or 26-D state stats exactly as BWM."""

    data = np.asarray(eef14, dtype=np.float32)
    if data.ndim < 1 or data.shape[-1] != 14:
        raise ValueError(f"Expected EEF14 final dimension 14, got {data.shape}")
    lower = state_pose_stats_to_eef14(p01)
    upper = state_pose_stats_to_eef14(p99)
    return normalise_p01_p99(data, lower, upper, dtype=np.float32)


def quaternion_euler_rotation_error(
    quaternion_wxyz: np.ndarray,
    expected_euler_sxyz: np.ndarray,
) -> np.ndarray:
    """Compare paired quaternion/Euler evidence using rotation matrices."""

    quaternion = _as_finite_array(quaternion_wxyz, "quaternion_wxyz")
    expected = _as_finite_array(expected_euler_sxyz, "expected_euler_sxyz")
    if (
        quaternion.ndim < 1
        or quaternion.shape[-1] != 4
        or expected.ndim < 1
        or expected.shape[-1] != 3
        or quaternion.shape[:-1] != expected.shape[:-1]
    ):
        raise ValueError(
            "Expected paired quaternion (...,4) and Euler (...,3), got "
            f"{quaternion.shape} and {expected.shape}"
        )
    source = quaternion_wxyz_to_matrix(quaternion)
    target = euler_sxyz_to_matrix(expected)
    return np.linalg.norm(source - target, axis=(-2, -1))
