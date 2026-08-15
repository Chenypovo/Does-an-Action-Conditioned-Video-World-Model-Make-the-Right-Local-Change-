import numpy as np
import pytest

from bwm_smoke.conversion import (
    ConversionContract,
    EEF14_FROM_STATE26,
    convert_robotwin_eef14,
    normalise_eef14_from_state_stats,
    euler_sxyz_to_matrix,
    extract_eef14_from_state26,
    normalise_p01_p99,
    pack_robotwin_eef14_candidate,
    quaternion_wxyz_to_euler_sxyz,
    quaternion_wxyz_to_matrix,
    rotation_roundtrip_error,
    quaternion_euler_rotation_error,
    validate_rigid_transform,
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
    normalised, clipped, rates = normalise_p01_p99(data, np.zeros(2), np.ones(2))
    assert normalised.dtype == np.float32
    np.testing.assert_allclose(normalised[1], [-1.0, 0.0], atol=3e-8)
    np.testing.assert_allclose(normalised[2], [1.0, 1.0], atol=3e-8)
    assert clipped[:, 0].tolist() == [True, False, False, True]
    assert clipped[:, 1].tolist() == [False, False, False, True]
    np.testing.assert_allclose(rates, [0.5, 0.25])


def test_normalisation_rejects_degenerate_statistics():
    with pytest.raises(ValueError, match="p99"):
        normalise_p01_p99(np.zeros((2, 1)), np.zeros(1), np.zeros(1))


def test_strict_converter_requires_explicit_frame_contract_and_float32():
    pose_mm = np.asarray([[1000.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    contract = ConversionContract(position_unit="millimetre")
    converted = convert_robotwin_eef14(
        pose_mm,
        [1.0],
        pose_mm,
        [0.0],
        contract=contract,
    )
    assert converted.dtype == np.float32
    assert converted.shape == (1, 14)
    np.testing.assert_allclose(converted[0, 0:3], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(converted[0, 7:10], [1.0, 0.0, 0.0])
    assert converted[0, 6] == 1.0
    assert converted[0, 13] == 0.0

    with pytest.raises(ValueError, match="source_to_target"):
        convert_robotwin_eef14(
            pose_mm,
            [1.0],
            pose_mm,
            [0.0],
            contract=ConversionContract(
                source_frame="sapien_world",
                target_frame="bwm_unknown",
                position_unit="millimetre",
            ),
        )


def test_strict_converter_applies_one_rigid_transform_to_position_and_rotation():
    pose = np.asarray([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    transform[:3, 3] = [1.0, 2.0, 3.0]
    converted = convert_robotwin_eef14(
        pose,
        [0.25],
        pose,
        [0.75],
        contract=ConversionContract(
            source_frame="sapien_world",
            target_frame="audited_target",
        ),
        source_to_target=transform,
    )
    np.testing.assert_allclose(converted[0, 0:3], [1.0, 3.0, 3.0], atol=1e-7)
    np.testing.assert_allclose(
        euler_sxyz_to_matrix(converted[0, 3:6]),
        transform[:3, :3],
        atol=1e-7,
    )


def test_rigid_transform_rejects_non_rotation_and_invalid_bottom_row():
    invalid_rotation = np.eye(4)
    invalid_rotation[0, 0] = 2.0
    with pytest.raises(ValueError, match="orthonormal"):
        validate_rigid_transform(invalid_rotation)

    invalid_bottom = np.eye(4)
    invalid_bottom[3, 0] = 1.0
    with pytest.raises(ValueError, match="bottom row"):
        validate_rigid_transform(invalid_bottom)


def test_normalise_eef14_accepts_26d_stats_and_preserves_float32():
    p01 = np.zeros(26, dtype=np.float32)
    p99 = np.ones(26, dtype=np.float32)
    data = np.full((2, 14), 0.5, dtype=np.float32)
    normalised, clipped, rates = normalise_eef14_from_state_stats(data, p01, p99)
    assert normalised.dtype == np.float32
    np.testing.assert_allclose(normalised, 0.0, atol=3e-8)
    assert not clipped.any()
    np.testing.assert_array_equal(rates, np.zeros(14))


def test_paired_quaternion_euler_error_uses_rotation_equivalence():
    half_sqrt = np.sqrt(0.5)
    quaternion = np.asarray(
        [
            [half_sqrt, 0.0, 0.0, half_sqrt],
            [-half_sqrt, 0.0, 0.0, -half_sqrt],
        ]
    )
    expected = np.asarray([[0.0, 0.0, np.pi / 2]] * 2)
    error = quaternion_euler_rotation_error(quaternion, expected)
    assert np.max(error) < 1e-12


def test_euler_branch_matches_independent_transforms3d_oracle():
    from transforms3d.euler import euler2quat, quat2euler

    source_eulers = [
        (0.7, -0.4, 1.1),
        (-2.4, 0.8, 2.7),
        (0.3, np.pi / 2, -1.2),
        (-0.6, -np.pi / 2, 2.1),
        (1.7, np.pi / 2 - 1e-12, -2.2),
        (-1.3, -np.pi / 2 + 1e-12, 0.9),
    ]
    quaternions = np.asarray(
        [euler2quat(*angles, axes="sxyz") for angles in source_eulers]
    )
    expected = np.asarray(
        [quat2euler(quaternion, axes="sxyz") for quaternion in quaternions]
    )
    actual = quaternion_wxyz_to_euler_sxyz(quaternions)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.0)


def test_strict_converter_keeps_framewise_pi_branch_without_unwrap():
    from transforms3d.euler import euler2quat

    quaternions = np.asarray(
        [
            euler2quat(0.2, -0.3, np.pi - 0.05, axes="sxyz"),
            euler2quat(0.2, -0.3, -np.pi + 0.05, axes="sxyz"),
        ]
    )
    poses = np.column_stack((np.zeros((2, 3)), quaternions))
    converted = convert_robotwin_eef14(
        poses,
        [0.0, 0.0],
        poses,
        [1.0, 1.0],
        contract=ConversionContract(),
    )
    assert converted[0, 5] > 3.0
    assert converted[1, 5] < -3.0
    assert converted[1, 5] - converted[0, 5] < -6.0


def test_strict_converter_rejects_nonunit_quaternion_and_tiny_gripper_clip():
    pose = np.asarray([[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="quaternion norm deviation"):
        convert_robotwin_eef14(
            pose,
            [0.0],
            pose,
            [0.0],
            contract=ConversionContract(),
        )

    unit_pose = pose.copy()
    unit_pose[0, 3] = 1.0
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        convert_robotwin_eef14(
            unit_pose,
            [1.0 + 1e-10],
            unit_pose,
            [0.0],
            contract=ConversionContract(),
        )


def test_same_frame_rejects_nonidentity_transform():
    pose = np.asarray([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    transform = np.eye(4)
    transform[0, 3] = 0.1
    with pytest.raises(ValueError, match="must be identity"):
        convert_robotwin_eef14(
            pose,
            [0.0],
            pose,
            [0.0],
            contract=ConversionContract(),
            source_to_target=transform,
        )


def test_frame_rotation_left_multiplies_noncommuting_source_rotation():
    half_sqrt = np.sqrt(0.5)
    pose = np.asarray([[1.0, 0.0, 0.0, half_sqrt, half_sqrt, 0.0, 0.0]])
    transform = np.eye(4)
    transform[:3, :3] = euler_sxyz_to_matrix(np.asarray([0.0, 0.0, np.pi / 2]))
    converted = convert_robotwin_eef14(
        pose,
        [0.0],
        pose,
        [1.0],
        contract=ConversionContract(
            source_frame="robotwin_world",
            target_frame="bwm_world",
        ),
        source_to_target=transform,
    )
    source_rotation = quaternion_wxyz_to_matrix(pose[0, 3:7])
    expected = transform[:3, :3] @ source_rotation
    wrong_order = source_rotation @ transform[:3, :3]
    actual = euler_sxyz_to_matrix(converted[0, 3:6])
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    assert np.linalg.norm(actual - wrong_order) > 1.0


def test_converter_fails_if_finite_float64_overflows_float32():
    pose = np.asarray([[1e100, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="float32"):
            convert_robotwin_eef14(
                pose,
                [0.0],
                pose,
                [0.0],
                contract=ConversionContract(),
            )
