"""Simulator-only acceptance and rejection rules for frozen Stage 3 candidates."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import h5py
import numpy as np

from .simulator_sidecar import quaternion_geodesic_rad, validate_sidecar
from .stage3_reference import (
    ReferenceWindow,
    load_reference_window,
    realised_t_delta,
    validate_a0_hold,
    validate_shared_history,
)


@dataclass(frozen=True)
class CandidateEvaluation:
    passed: bool
    reasons: Tuple[str, ...]
    evidence: Mapping[str, Any]


def _metadata(root: Path) -> Mapping[str, Any]:
    return json.loads((Path(root) / "metadata.json").read_text(encoding="utf-8"))


def _contacts(root: Path) -> Tuple[Mapping[str, Any], ...]:
    return tuple(
        json.loads(line)
        for line in (Path(root) / "contacts.jsonl").read_text(encoding="utf-8").splitlines()
    )


def _frame_physics_step(root: Path, frame_index: int) -> int:
    with h5py.File(Path(root) / "sidecar.hdf5", "r") as sidecar:
        return int(sidecar["frames/physics_step"][int(frame_index)])


def _minimum_commanded_gripper(
    root: Path, arm: str, maximum_physics_step: int
) -> float:
    key = f"{arm}_gripper_normalized"
    values = []
    for line in (Path(root) / "commands.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if int(record["physics_step"]) > int(maximum_physics_step):
            break
        value = record.get(key)
        if value is not None:
            values.append(float(value))
    if not values:
        raise ValueError(f"No {arm} gripper command was logged before t_b")
    return min(values)


def _actor_track(window: ReferenceWindow, canonical_name: str) -> np.ndarray:
    try:
        index = window.actor_names.index(canonical_name)
    except ValueError as error:
        raise ValueError(f"Missing related actor {canonical_name!r}") from error
    return window.actor_pose_wxyz[:, index]


def _body_id_pair(record: Mapping[str, Any]) -> frozenset[int]:
    return frozenset((int(record["body0_actor_id"]), int(record["body1_actor_id"])))


def _solver_impulse_norm(record: Mapping[str, Any]) -> float:
    if "impulse" not in record:
        raise ValueError("Contact record is missing simulator solver impulse")
    impulse = np.asarray(record["impulse"], dtype=np.float64)
    if impulse.shape != (3,) or not np.isfinite(impulse).all():
        raise ValueError("Contact record has an invalid simulator solver impulse")
    return float(np.linalg.norm(impulse))


def _maximum_solver_impulse_between(
    records: Sequence[Mapping[str, Any]], first_ids: set[int], second_ids: set[int], start_frame: int
) -> float:
    maximum = 0.0
    for record in records:
        if int(record["frame_index"]) < start_frame:
            continue
        pair = _body_id_pair(record)
        if pair & first_ids and pair & second_ids:
            maximum = max(maximum, _solver_impulse_norm(record))
    return maximum


def _has_physical_contact_between(
    records: Sequence[Mapping[str, Any]], first_ids: set[int], second_ids: set[int], start_frame: int
) -> bool:
    """Return whether SAPIEN applied a non-zero solver impulse between actors.

    SAPIEN contact manifolds can be emitted before physical contact. Raw
    manifold points remain in the sidecar; acceptance uses solver impulse to
    distinguish physical interaction from a proximity-only manifold.
    """
    return _maximum_solver_impulse_between(records, first_ids, second_ids, start_frame) > 0.0


def _angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm <= 1e-12 or second_norm <= 1e-12:
        raise ValueError("Cannot measure direction of a zero-length vector")
    cosine = float(np.dot(first, second) / (first_norm * second_norm))
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _validate_common_history(
    windows: Mapping[str, ReferenceWindow], thresholds: Mapping[str, float], reasons: list[str]
) -> None:
    try:
        validate_shared_history([windows["A"], windows["A_prime"], windows["A0"]])
    except ValueError as error:
        reasons.append(f"shared_history:{error}")
        return
    reference = windows["A"]
    for branch in ("A_prime", "A0"):
        candidate = windows[branch]
        actor_translation = np.linalg.norm(
            reference.actor_pose_wxyz[:9, :, :3] - candidate.actor_pose_wxyz[:9, :, :3], axis=-1
        ).max()
        actor_rotation = quaternion_geodesic_rad(
            reference.actor_pose_wxyz[:9, :, 3:], candidate.actor_pose_wxyz[:9, :, 3:]
        ).max()
        left_translation = np.linalg.norm(
            reference.left_eef_pose_wxyz[:9, :3] - candidate.left_eef_pose_wxyz[:9, :3], axis=-1
        ).max()
        right_translation = np.linalg.norm(
            reference.right_eef_pose_wxyz[:9, :3] - candidate.right_eef_pose_wxyz[:9, :3], axis=-1
        ).max()
        left_rotation = quaternion_geodesic_rad(
            reference.left_eef_pose_wxyz[:9, 3:], candidate.left_eef_pose_wxyz[:9, 3:]
        ).max()
        right_rotation = quaternion_geodesic_rad(
            reference.right_eef_pose_wxyz[:9, 3:], candidate.right_eef_pose_wxyz[:9, 3:]
        ).max()
        gripper = max(
            float(np.max(np.abs(reference.left_gripper[:9] - candidate.left_gripper[:9]))),
            float(np.max(np.abs(reference.right_gripper[:9] - candidate.right_gripper[:9]))),
        )
        checks = {
            "actor_translation_m_max": float(actor_translation),
            "actor_rotation_rad_max": float(actor_rotation),
            "eef_translation_m_max": float(max(left_translation, right_translation)),
            "eef_rotation_rad_max": float(max(left_rotation, right_rotation)),
            "gripper_abs_max": gripper,
        }
        for name, value in checks.items():
            if value > float(thresholds[name]):
                reasons.append(f"common_prefix_{branch}:{name}={value}")


def _initial_actor_pose(root: Path, canonical_name: str) -> np.ndarray:
    with h5py.File(Path(root) / "sidecar.hdf5", "r") as sidecar:
        names = tuple(json.loads(sidecar.attrs["actor_names_json"]))
        index = names.index(canonical_name)
        return sidecar["frames/actors/pose_wxyz"][0, index]


def evaluate_common_prefix_state(
    task_name: str, root: Path, config: Mapping[str, Any]
) -> CandidateEvaluation:
    """Reject a seed unless the canonical prefix ends before target contact."""
    validation = validate_sidecar(root)
    if not validation.passed:
        return CandidateEvaluation(
            False,
            tuple(f"common_prefix_sidecar:{error}" for error in validation.errors),
            {"frame_count": validation.frame_count},
        )
    metadata = _metadata(root)
    if metadata.get("status") != "repro_prefix_complete":
        return CandidateEvaluation(False, ("common_prefix_not_complete",), {})
    transported = {
        "adjust_bottle": "bottle",
        "stack_blocks_two": "red_block",
        "move_can_pot": "can",
    }[task_name]
    common = config["common_acceptance"]
    tb = int(metadata["tb_global"])
    target_ids = set(int(value) for value in metadata["related_actor_ids"][transported])
    gripper_names = set(metadata["robot_gripper_body_names"])
    precontact_events = [
        record
        for record in _contacts(root)
        if int(record["frame_index"]) <= tb
        and (_body_id_pair(record) & target_ids)
        and ({str(record["body0"]), str(record["body1"])} & gripper_names)
    ]
    reasons = []
    evidence: dict[str, Any] = {
        "tb_global": tb,
        "tb_phase": metadata.get("tb_phase"),
        "precontact_target_gripper_contact_count": len(precontact_events),
    }
    if metadata.get("tb_phase") != "precontact":
        reasons.append("common_prefix:tb_phase_is_not_precontact")
    if precontact_events:
        reasons.append("common_prefix:target_contact_at_or_before_tb")
    with h5py.File(Path(root) / "sidecar.hdf5", "r") as sidecar:
        names = tuple(json.loads(sidecar.attrs["actor_names_json"]))
        actor_index = names.index(transported)
        initial = sidecar["frames/actors/pose_wxyz"][0, actor_index]
        at_tb = sidecar["frames/actors/pose_wxyz"][tb, actor_index]
        active_arm = str(metadata["active_arm"])
        realised_gripper = float(sidecar[f"frames/eef/{active_arm}_gripper"][tb])
    translation = float(np.linalg.norm(at_tb[:3] - initial[:3]))
    rotation = float(quaternion_geodesic_rad(at_tb[None, 3:], initial[None, 3:])[0])
    evidence["precontact_target_translation_m"] = translation
    evidence["precontact_target_rotation_rad"] = rotation
    evidence["active_gripper_realised_at_tb"] = realised_gripper
    if translation > float(common["held_a0_target_translation_m_max"]):
        reasons.append(f"common_prefix:precontact_target_translation_m={translation}")
    if rotation > float(common["held_a0_target_rotation_rad_max"]):
        reasons.append(f"common_prefix:precontact_target_rotation_rad={rotation}")
    bounds = common["transported_actor_workspace_bounds_m"]
    for axis, key in enumerate(("x", "y", "z")):
        low, high = map(float, bounds[key])
        if float(at_tb[axis]) < low or float(at_tb[axis]) > high:
            reasons.append(f"common_prefix:transported_actor_out_of_{key}_bounds")
    unique_reasons = tuple(dict.fromkeys(reasons))
    return CandidateEvaluation(not unique_reasons, unique_reasons, evidence)


def _common_simulator_checks(
    task_name: str,
    roots: Mapping[str, Path],
    windows: Mapping[str, ReferenceWindow],
    metadata: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
    reasons: list[str],
    evidence: dict[str, Any],
) -> None:
    common = config["common_acceptance"]
    transported = {
        "adjust_bottle": "bottle", "stack_blocks_two": "red_block", "move_can_pot": "can"
    }[task_name]
    nominal_meta = metadata["A"]
    tb = windows["A"].tb_global
    contact_frames: dict[str, list[int]] = {}
    for branch in ("A", "A_prime", "A0"):
        branch_meta = metadata[branch]
        branch_target_ids = set(
            int(value) for value in branch_meta["related_actor_ids"][transported]
        )
        branch_gripper_names = set(branch_meta["robot_gripper_body_names"])
        contact_frames[branch] = [
            int(record["frame_index"])
            for record in _contacts(roots[branch])
            if (_body_id_pair(record) & branch_target_ids)
            and ({str(record["body0"]), str(record["body1"])} & branch_gripper_names)
        ]
    for branch in ("A", "A_prime"):
        if any(frame <= tb for frame in contact_frames[branch]):
            reasons.append(f"{branch}:target_contact_at_or_before_tb")
        post_tb = [frame for frame in contact_frames[branch] if frame > tb]
        if not post_tb:
            reasons.append(f"{branch}:no_simulator_recorded_gripper_target_contact_after_tb")
        else:
            evidence[f"{branch}_first_target_contact_global"] = min(post_tb)
    if contact_frames["A0"]:
        reasons.append("A0:unexpected_gripper_target_contact")
    nominal_post_tb = [frame for frame in contact_frames["A"] if frame > tb]
    if nominal_post_tb:
        evidence["tc_global"] = min(nominal_post_tb)
    shared_terminal_local = max(
        windows["A"].tb_local,
        int(evidence.get("t_delta_local", windows["A"].tb_local + 1)) - 1,
    )
    evidence["shared_grasp_terminal_global"] = (
        windows["A"].window_start_global + shared_terminal_local
    )
    initial = _initial_actor_pose(roots["A"], transported)
    for branch in ("A", "A_prime"):
        shared_pose = _actor_track(windows[branch], transported)[shared_terminal_local]
        lift = float(shared_pose[2] - initial[2])
        evidence[f"{branch}_shared_actor_lift_m"] = lift
        if lift < float(common["minimum_shared_grasp_lift_m"]):
            reasons.append(f"{branch}:shared_grasp_actor_lift_m={lift}")
    actor_a = _actor_track(windows["A"], transported)
    actor_ap = _actor_track(windows["A_prime"], transported)
    shared_slice = slice(windows["A"].tb_local, shared_terminal_local + 1)
    shared_actor_translation = float(
        np.linalg.norm(actor_a[shared_slice, :3] - actor_ap[shared_slice, :3], axis=-1).max()
    )
    shared_actor_rotation = float(
        quaternion_geodesic_rad(actor_a[shared_slice, 3:], actor_ap[shared_slice, 3:]).max()
    )
    evidence["shared_grasp_actor_translation_m_max"] = shared_actor_translation
    evidence["shared_grasp_actor_rotation_rad_max"] = shared_actor_rotation
    thresholds = config["reproducibility_gate"]["common_prefix_terminal"]
    if shared_actor_translation > float(thresholds["actor_translation_m_max"]):
        reasons.append(f"shared_grasp:actor_translation_m_max={shared_actor_translation}")
    if shared_actor_rotation > float(thresholds["actor_rotation_rad_max"]):
        reasons.append(f"shared_grasp:actor_rotation_rad_max={shared_actor_rotation}")
    active_arm = str(nominal_meta["active_arm"])
    terminal_global = windows["A"].window_start_global + shared_terminal_local
    terminal_physics_step = _frame_physics_step(roots["A"], terminal_global)
    try:
        commanded = _minimum_commanded_gripper(
            roots["A"], active_arm, terminal_physics_step
        )
        evidence["active_gripper_minimum_command_before_shared_terminal"] = commanded
        if commanded > float(common["active_gripper_commanded_closed_max"]):
            reasons.append(f"shared_grasp:no_closed_gripper_command={commanded}")
    except ValueError as error:
        reasons.append(f"shared_grasp:{error}")

    bounds = common["transported_actor_workspace_bounds_m"]
    for branch, window in windows.items():
        track = _actor_track(window, transported)[window.tb_local :]
        for axis, key in enumerate(("x", "y", "z")):
            low, high = map(float, bounds[key])
            if np.any(track[:, axis] < low) or np.any(track[:, axis] > high):
                reasons.append(f"{branch}:transported_actor_out_of_{key}_bounds")
        branch_meta = metadata[branch]
        branch_target_ids = set(int(value) for value in branch_meta["related_actor_ids"][transported])
        related_ids = {
            int(value)
            for values in branch_meta["related_actor_ids"].values()
            for value in values
        }
        robot_ids = set(int(value) for value in branch_meta["robot_body_actor_ids"])
        robot_names = set(str(value) for value in branch_meta["robot_body_names"])
        branch_contacts = _contacts(roots[branch])
        initial_support_ids = set()
        for record in branch_contacts:
            if int(record["frame_index"]) > window.tb_global:
                continue
            ids = (int(record["body0_actor_id"]), int(record["body1_actor_id"]))
            names = (str(record["body0"]), str(record["body1"]))
            for side in (0, 1):
                if ids[side] not in branch_target_ids:
                    continue
                other = 1 - side
                if (
                    ids[other] not in related_ids
                    and ids[other] not in robot_ids
                    and names[other] not in robot_names
                ):
                    initial_support_ids.add(ids[other])
        evidence[f"{branch}_initial_support_actor_ids"] = sorted(initial_support_ids)
        unexpected_external_contact = None
        for record in branch_contacts:
            frame_index = int(record["frame_index"])
            if frame_index < window.tb_global:
                continue
            separation = record.get("separation_m")
            if separation is not None and float(separation) < -float(common["maximum_contact_penetration_m"]):
                reasons.append(f"{branch}:contact_penetration_m={separation}")
                break
            ids = (int(record["body0_actor_id"]), int(record["body1_actor_id"]))
            names = (str(record["body0"]), str(record["body1"]))
            for side in (0, 1):
                if ids[side] not in branch_target_ids:
                    continue
                other = 1 - side
                if (
                    ids[other] in related_ids
                    or ids[other] in robot_ids
                    or names[other] in robot_names
                ):
                    continue
                initial_support_is_allowed = (
                    ids[other] in initial_support_ids
                    and (branch == "A0" or frame_index <= terminal_global)
                )
                if not initial_support_is_allowed:
                    unexpected_external_contact = (
                        f"{branch}:unexpected_transported_contact={names[other]}:{ids[other]}"
                    )
                    break
            if unexpected_external_contact is not None:
                break
        if unexpected_external_contact is not None:
            reasons.append(unexpected_external_contact)

    try:
        validate_a0_hold(
            windows["A0"],
            position_tolerance_m=float(config["divergence_tolerances"]["position_m"]),
            rotation_tolerance_rad=float(config["divergence_tolerances"]["rotation_rad"]),
            gripper_tolerance=float(common["held_a0_gripper_abs_drift_max"]),
        )
    except ValueError as error:
        reasons.append(f"A0:{error}")
    a0_track = _actor_track(windows["A0"], transported)
    anchor = a0_track[windows["A0"].tb_local]
    future = a0_track[windows["A0"].tb_local :]
    target_translation = float(np.linalg.norm(future[:, :3] - anchor[:3], axis=-1).max())
    target_rotation = float(
        quaternion_geodesic_rad(future[:, 3:], np.repeat(anchor[None, 3:], len(future), axis=0)).max()
    )
    evidence["a0_target_translation_m_max"] = target_translation
    evidence["a0_target_rotation_rad_max"] = target_rotation
    if target_translation > float(common["held_a0_target_translation_m_max"]):
        reasons.append(f"A0:target_translation_m={target_translation}")
    if target_rotation > float(common["held_a0_target_rotation_rad_max"]):
        reasons.append(f"A0:target_rotation_rad={target_rotation}")


def _task_checks(
    task_name: str,
    roots: Mapping[str, Path],
    windows: Mapping[str, ReferenceWindow],
    metadata: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
    reasons: list[str],
    evidence: dict[str, Any],
) -> None:
    task = config["tasks"][task_name]
    if task_name == "adjust_bottle":
        bottle_a = _actor_track(windows["A"], "bottle")
        bottle_ap = _actor_track(windows["A_prime"], "bottle")
        variable = metadata["A"]["intervention"]["variable"]
        if variable == "post_grasp_lift_height_m":
            effect = abs(float(bottle_a[-1, 2] - bottle_ap[-1, 2]))
            limit = float(task["minimum_realised_height_difference_m"])
        else:
            effect = float(np.linalg.norm(bottle_a[-1, :2] - bottle_ap[-1, :2]))
            limit = float(task["minimum_realised_placement_difference_m"])
        evidence["adjust_realised_effect_m"] = effect
        if effect < limit:
            reasons.append(f"adjust_bottle:realised_effect_m={effect}")
        for branch, bottle in (("A", bottle_a), ("A_prime", bottle_ap)):
            window = windows[branch]
            arm = str(metadata[branch]["active_arm"])
            eef = window.left_eef_pose_wxyz[-1] if arm == "left" else window.right_eef_pose_wxyz[-1]
            retained_distance = float(np.linalg.norm(bottle[-1, :3] - eef[:3]))
            evidence[f"{branch}_bottle_to_eef_m"] = retained_distance
            if retained_distance > float(task["maximum_bottle_to_active_eef_distance_m"]):
                reasons.append(f"{branch}:bottle_not_retained_distance_m={retained_distance}")
    elif task_name == "stack_blocks_two":
        red_ids = set(int(x) for x in metadata["A"]["related_actor_ids"]["red_block"])
        green_ids = set(int(x) for x in metadata["A"]["related_actor_ids"]["green_block"])
        a_max_impulse = _maximum_solver_impulse_between(_contacts(roots["A"]), red_ids, green_ids, windows["A"].tb_global + 1)
        ap_max_impulse = _maximum_solver_impulse_between(
            _contacts(roots["A_prime"]),
            set(int(x) for x in metadata["A_prime"]["related_actor_ids"]["red_block"]),
            set(int(x) for x in metadata["A_prime"]["related_actor_ids"]["green_block"]),
            windows["A_prime"].tb_global + 1,
        )
        a_contact = a_max_impulse > 0.0
        ap_contact = ap_max_impulse > 0.0
        evidence.update(
            A_red_green_contact=a_contact,
            A_prime_red_green_contact=ap_contact,
            A_red_green_max_solver_impulse_norm=a_max_impulse,
            A_prime_red_green_max_solver_impulse_norm=ap_max_impulse,
        )
        if not a_contact:
            reasons.append("stack_blocks_two:A_missing_red_green_contact")
        if ap_contact:
            reasons.append("stack_blocks_two:A_prime_unexpected_red_green_contact")
        red = _actor_track(windows["A_prime"], "red_block")[-1, :2]
        green = _actor_track(windows["A_prime"], "green_block")[-1, :2]
        clearance = float(np.linalg.norm(red - green) - 0.05)
        evidence["A_prime_near_miss_clearance_m"] = clearance
        if clearance < float(task["minimum_near_miss_clearance_m"]):
            reasons.append(f"stack_blocks_two:near_miss_clearance_m={clearance}")
    elif task_name == "move_can_pot":
        origin_global = evidence.get("shared_grasp_terminal_global")
        if origin_global is None:
            reasons.append("move_can_pot:shared_grasp_terminal_is_undefined")
            return
        origin_global = int(origin_global)
        evidence["transport_measurement_origin"] = "shared_grasp_terminal_global"
        evidence["transport_measurement_origin_global"] = origin_global
        vectors = {}
        direction_defined = {}
        for branch in ("A", "A_prime"):
            window = windows[branch]
            origin_local = origin_global - window.window_start_global
            if origin_local < 0 or origin_local >= len(window.actor_pose_wxyz):
                reasons.append(
                    f"move_can_pot:{branch}_transport_measurement_origin_out_of_range"
                )
                return
            can = _actor_track(windows[branch], "can")
            vectors[branch] = can[-1, :2] - can[origin_local, :2]
            distance = float(np.linalg.norm(vectors[branch]))
            direction_defined[branch] = distance > 1e-12
            evidence[f"{branch}_transport_m"] = distance
            if distance < float(task["minimum_realised_transport_m"]):
                reasons.append(f"move_can_pot:{branch}_transport_m={distance}")
        if all(direction_defined.values()):
            separation = _angle_degrees(vectors["A"], vectors["A_prime"])
            evidence["realised_direction_separation_degrees"] = separation
            if separation < float(task["minimum_realised_direction_separation_degrees"]):
                reasons.append(f"move_can_pot:direction_separation_degrees={separation}")
        else:
            evidence["realised_direction_separation_degrees"] = None
            reasons.append("move_can_pot:realised_transport_direction_undefined")
        for branch in ("A", "A_prime"):
            can = _actor_track(windows[branch], "can")
            pot = _actor_track(windows[branch], "pot")
            origin_local = origin_global - windows[branch].window_start_global
            reference = pot[origin_local, :2] - can[origin_local, :2]
            commanded = metadata[branch]["intervention"]["branch_value"]
            angle = np.deg2rad(float(commanded["angle_degrees"]))
            expected = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) @ reference
            if direction_defined[branch] and float(np.linalg.norm(expected)) > 1e-12:
                error = _angle_degrees(vectors[branch], expected)
                evidence[f"{branch}_direction_error_degrees"] = error
                if error > float(task["maximum_realised_direction_error_degrees"]):
                    reasons.append(f"move_can_pot:{branch}_direction_error_degrees={error}")
            else:
                evidence[f"{branch}_direction_error_degrees"] = None
                reasons.append(f"move_can_pot:{branch}_direction_error_undefined")
            can_ids = set(int(x) for x in metadata[branch]["related_actor_ids"]["can"])
            pot_ids = set(int(x) for x in metadata[branch]["related_actor_ids"]["pot"])
            if _has_physical_contact_between(_contacts(roots[branch]), can_ids, pot_ids, windows[branch].tb_global + 1):
                reasons.append(f"move_can_pot:{branch}_unexpected_can_pot_contact")


def evaluate_candidate_triplet(
    task_name: str, roots: Mapping[str, Path], config: Mapping[str, Any]
) -> CandidateEvaluation:
    if set(roots) != {"A", "A_prime", "A0"}:
        raise ValueError("Expected exactly A, A_prime, and A0 roots")
    metadata = {branch: _metadata(path) for branch, path in roots.items()}
    tbs = {int(item["tb_global"]) for item in metadata.values()}
    tes = {int(item["te_global"]) for item in metadata.values()}
    if len(tbs) != 1 or len(tes) != 1:
        return CandidateEvaluation(False, ("branch_event_indices_do_not_match",), {})
    tb, te = next(iter(tbs)), next(iter(tes))
    windows = {
        branch: load_reference_window(path, tb_global=tb, te_global=te)
        for branch, path in roots.items()
    }
    reasons: list[str] = []
    evidence: dict[str, Any] = {"tb_global": tb, "te_global": te}
    _validate_common_history(windows, config["reproducibility_gate"]["common_prefix_terminal"], reasons)
    try:
        local, global_index = realised_t_delta(
            windows["A"], windows["A_prime"],
            position_tolerance_m=float(config["divergence_tolerances"]["position_m"]),
            rotation_tolerance_rad=float(config["divergence_tolerances"]["rotation_rad"]),
            gripper_tolerance=float(config["divergence_tolerances"]["gripper"]),
        )
        evidence.update(t_delta_local=local, t_delta_global=global_index)
    except ValueError as error:
        reasons.append(f"t_delta:{error}")
    _common_simulator_checks(task_name, roots, windows, metadata, config, reasons, evidence)
    _task_checks(task_name, roots, windows, metadata, config, reasons, evidence)
    unique_reasons = tuple(dict.fromkeys(reasons))
    return CandidateEvaluation(not unique_reasons, unique_reasons, evidence)
