"""Geometry and normalisation primitives for the 14-D conversion gate.

The public evidence confirms the source quaternion order and the target field
order, but not the exact Euler convention used by the missing upstream
RoboTwin-to-BWM converter.  The `sxyz` functions in this module therefore
implement an explicit *candidate* static/extrinsic XYZ convention.  They must
not be relabelled as the validated production converter until a public
20-frame golden comparison passes.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


# BWM JOINT_AND_EEF_NAMES order at commit 44acfd1... is:
# L joints[0:6], L grip[6], L EEF xyz/euler[7:13],
# R joints[13:19], R grip[19], R EEF xyz/euler[20:26].
EEF14_FROM_STATE26 = np.asarray(
    [7, 8, 9, 10, 11, 12, 6, 20, 21, 22, 23, 24, 25, 19],
    dtype=np.int64,
)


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

    norms = np.linalg.norm(quat, axis=-1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Quaternion norm must be non-zero")
    q = quat / norms
    w, x, y, z = np.moveaxis(q, -1, 0)

    matrix = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    matrix[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrix[..., 0, 1] = 2.0 * (x * y - z * w)
    matrix[..., 0, 2] = 2.0 * (x * z + y * w)
    matrix[..., 1, 0] = 2.0 * (x * y + z * w)
    matrix[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrix[..., 1, 2] = 2.0 * (y * z - x * w)
    matrix[..., 2, 0] = 2.0 * (x * z - y * w)
    matrix[..., 2, 1] = 2.0 * (y * z + x * w)
    matrix[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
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
    """Convert rotation matrices to one static/extrinsic XYZ Euler branch.

    The returned middle angle lies in `[-pi/2, pi/2]`.  At gimbal lock the
    z angle is fixed to zero, making the branch deterministic.  Rotation
    matrices, not raw Euler values, must be used for equivalence tests.
    """

    rotations = _as_finite_array(matrix, "matrix")
    if rotations.ndim < 2 or rotations.shape[-2:] != (3, 3):
        raise ValueError(f"Expected final matrix dimensions (3,3), got {rotations.shape}")

    flat = rotations.reshape((-1, 3, 3))
    output = np.empty((flat.shape[0], 3), dtype=np.float64)
    for index, rotation in enumerate(flat):
        # Clip guards against tiny numerical excursions outside asin's domain.
        sin_y = float(np.clip(-rotation[2, 0], -1.0, 1.0))
        y = float(np.arcsin(sin_y))
        cos_y = float(np.cos(y))
        if abs(cos_y) > 1e-8:
            x = float(np.arctan2(rotation[2, 1], rotation[2, 2]))
            z = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        elif sin_y > 0.0:
            x = float(np.arctan2(rotation[0, 1], rotation[0, 2]))
            z = 0.0
        else:
            x = float(np.arctan2(-rotation[0, 1], -rotation[0, 2]))
            z = 0.0
        output[index] = (x, y, z)
    return output.reshape(rotations.shape[:-2] + (3,))


def quaternion_wxyz_to_euler_sxyz(quaternion: np.ndarray) -> np.ndarray:
    """Apply the explicit candidate wxyz -> static XYZ conversion."""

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
        raise ValueError(f"Expected {name} shape ({frames},) or ({frames},1), got {gripper.shape}")
    if np.any(gripper < -1e-8) or np.any(gripper > 1.0 + 1e-8):
        raise ValueError(f"{name} must be continuous values in [0,1]")
    return np.clip(gripper, 0.0, 1.0)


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
        raise ValueError(f"Right pose shape {right.shape} does not match left {left.shape}")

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
    clipping_rates = clipped_mask.mean(axis=axes) if axes else clipped_mask.astype(np.float64)
    return np.clip(raw_normalised, -1.0, 1.0), clipped_mask, clipping_rates


def rotation_roundtrip_error(quaternion: np.ndarray) -> np.ndarray:
    """Return per-frame Frobenius error for the candidate Euler round trip."""

    source = quaternion_wxyz_to_matrix(quaternion)
    reconstructed = euler_sxyz_to_matrix(rotation_matrix_to_euler_sxyz(source))
    return np.linalg.norm(source - reconstructed, axis=(-2, -1))
