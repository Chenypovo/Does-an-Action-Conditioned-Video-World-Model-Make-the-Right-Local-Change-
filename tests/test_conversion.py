import numpy as np
import pytest

from bwm_smoke.conversion import (
    EEF14_FROM_STATE26,
    euler_sxyz_to_matrix,
    extract_eef14_from_state26,
    normalise_p01_p99,
    pack_robotwin_eef14_candidate,
    quaternion_wxyz_to_euler_sxyz,
    quaternion_wxyz_to_matrix,
    rotation_roundtrip_error,
)


def test_state26_to_eef14_order_with_sentinels():
    state = np.arange(26, dtype=np.float64)[None, :]
    extracted = extract_eef14_from_state26(state)
    np.testing.assert_array_equal(extracted[0], EEF14_FROM_STATE26)


def test_state26_rejects_wrong_width():
    with pytest.raises(ValueError, match="dimension 26"):
        extract_eef14_from_state26(np.zeros((2, 14)))


def test_quaternion_sign_invariance_and_roundtrip():
    random = np.random.default_rng(7)
    quaternions = random.normal(size=(200, 4))
    matrices = quaternion_wxyz_to_matrix(quaternions)
    negative_matrices = quaternion_wxyz_to_matrix(-quaternions)
    np.testing.assert_allclose(matrices, negative_matrices, atol=1e-12)
    assert np.max(rotation_roundtrip_error(quaternions)) < 1e-10


def test_pi_boundary_policy_compares_rotations_not_raw_euler_values():
    euler = np.asarray(
        [
            [np.pi - 1e-8, 0.2, -0.3],
            [-np.pi + 1e-8, -0.2, 0.3],
            [0.4, np.pi / 2, -0.9],
            [0.4, -np.pi / 2, -0.9],
        ]
    )
    matrices = euler_sxyz_to_matrix(euler)
    # Convert through a matrix-derived quaternion-free Euler branch.
    from bwm_smoke.conversion import rotation_matrix_to_euler_sxyz

    reconstructed = euler_sxyz_to_matrix(rotation_matrix_to_euler_sxyz(matrices))
    np.testing.assert_allclose(matrices, reconstructed, atol=1e-9)


def test_pack_preserves_continuous_gripper_and_arm_order():
    frames = 3
    identity_pose = np.tile([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0], (frames, 1))
    right_pose = np.tile([4.0, 5.0, 6.0, 1.0, 0.0, 0.0, 0.0], (frames, 1))
    left_grip = np.asarray([0.0, 0.5, 1.0])
    right_grip = np.asarray([1.0, 0.5, 0.0])
    packed = pack_robotwin_eef14_candidate(
        identity_pose, left_grip, right_pose, right_grip
    )
    np.testing.assert_allclose(packed[:, 0:3], identity_pose[:, 0:3])
    np.testing.assert_allclose(packed[:, 6], left_grip)
    np.testing.assert_allclose(packed[:, 7:10], right_pose[:, 0:3])
    np.testing.assert_allclose(packed[:, 13], right_grip)


def test_pack_rejects_out_of_range_gripper():
    pose = np.asarray([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        pack_robotwin_eef14_candidate(pose, [1.1], pose, [0.0])


def test_p01_p99_normalisation_and_clipping_rates():
    data = np.asarray(
        [
            [-1.0, 0.0],
            [0.0, 0.5],
            [1.0, 1.0],
            [2.0, 1.5],
        ]
    )
    normalised, clipped, rates = normalise_p01_p99(
        data, np.zeros(2), np.ones(2)
    )
    assert normalised.dtype == np.float32
    np.testing.assert_allclose(normalised[1], [-1.0, 0.0], atol=3e-8)
    np.testing.assert_allclose(normalised[2], [1.0, 1.0], atol=3e-8)
    assert clipped[:, 0].tolist() == [True, False, False, True]
    assert clipped[:, 1].tolist() == [False, False, False, True]
    np.testing.assert_allclose(rates, [0.5, 0.25])


def test_normalisation_rejects_degenerate_statistics():
    with pytest.raises(ValueError, match="p99"):
        normalise_p01_p99(np.zeros((2, 1)), np.zeros(1), np.zeros(1))
