import json
from pathlib import Path

import numpy as np
import yaml

from bwm_smoke.simulator_sidecar import Stage3SidecarWriter
from bwm_smoke.stage3_reproducibility import evaluate_reproducibility


def _config():
    path = Path(__file__).parents[1] / "configs" / "stage3_simulator.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write_repeat(root, terminal_actor_x=0.0):
    writer = Stage3SidecarWriter(
        root,
        actor_names=["target"],
        actor_id_map={"name_to_ids": {"target": [17]}, "id_to_name": {"17": "target"}},
        frame_shape=(2, 3),
        metadata={"task": "adjust_bottle", "seed": 0, "tb_global": 1},
    )
    for frame, step in ((0, 0), (1, 8)):
        actor_x = terminal_actor_x if frame == 1 else 0.0
        writer.append_frame(
            frame_index=frame,
            physics_step=step,
            simulator_time_seconds=step / 250,
            rgb=np.zeros((2, 3, 3), dtype=np.uint8),
            actor_id_mask=np.full((2, 3), 17, dtype=np.uint32),
            actor_pose_wxyz={"target": np.array([actor_x, 0, 0.8, 1, 0, 0, 0])},
            left_eef_pose_wxyz=np.array([0, 0, 0.9, 1, 0, 0, 0]),
            right_eef_pose_wxyz=np.array([0, 0, 0.9, 1, 0, 0, 0]),
            left_gripper=0.0,
            right_gripper=1.0,
            camera_intrinsic_cv=np.eye(3),
            camera_extrinsic_cv=np.eye(4)[:3],
            camera_cam2world_gl=np.eye(4),
        )
    finalized = writer.finalize(status="repro_prefix_complete", reason="unit_test")
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["canonical_common_prefix"] = {
        "commands_sha256": finalized["commands.jsonl"]
    }
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))


def test_five_repeat_gate_passes_only_when_every_repeat_passes(tmp_path):
    roots = [tmp_path / f"repeat_{index}" for index in range(5)]
    for root in roots:
        _write_repeat(root)
    result = evaluate_reproducibility(roots, _config(), task="adjust_bottle", seed=0)
    assert result.passed
    assert len(result.repeats) == 5
    assert all(item.passed for item in result.repeats)


def test_five_repeat_gate_reports_terminal_actor_drift(tmp_path):
    roots = [tmp_path / f"repeat_{index}" for index in range(5)]
    for index, root in enumerate(roots):
        _write_repeat(root, terminal_actor_x=0.01 if index == 4 else 0.0)
    result = evaluate_reproducibility(roots, _config(), task="adjust_bottle", seed=0)
    assert not result.passed
    assert "terminal:actor_translation_m_max" in result.repeats[4].failures
