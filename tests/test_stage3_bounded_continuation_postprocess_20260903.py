from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts/diagnostics/postprocess_stage3_bounded_continuation_20260903.py"
SPEC = importlib.util.spec_from_file_location("bounded_continuation_postprocess", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_postprocessor_is_cpu_only_and_does_not_generate_simulator_frames() -> None:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imports.update(
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    )
    assert not any(
        forbidden in name
        for name in imports
        for forbidden in ("torch", "curobo", "sapien", "sam2", "stage4")
    )
    text = SCRIPT.read_text(encoding="utf-8")
    assert '"simulator_frames_regenerated": 0' in text
    assert '"input_artifact_modified": False' in text


def test_frozen_mask_metrics_implementation_is_hash_pinned() -> None:
    assert MODULE.FROZEN_POSTPROCESSOR_SHA256 == "0c60e906ccc6f63593fdb6ff6aa70babfc7254f17c8ba80ca7ad87232736d81b"
    assert MODULE.FROZEN_POSTPROCESSOR == "postprocess_stage3_professor_approved_endpoint.py"


def test_csv_contains_required_per_frame_fields(tmp_path: Path) -> None:
    trajectory = {
        "frame_index": [0],
        "physics_step": [0],
        "simulator_time_seconds": [0.0],
        "phase": ["shared_history"],
        "active_eef_pose_wxyz": [[0, 0, 1, 1, 0, 0, 0]],
        "inactive_eef_pose_wxyz": [[0, 0, 1, 1, 0, 0, 0]],
        "active_gripper": [0.2],
        "inactive_gripper": [0.3],
        "target_pose_wxyz": [[0, 0, 1, 1, 0, 0, 0]],
        "target_minus_active_eef_xyz_m": [[0, 0, 0]],
        "target_active_eef_distance_m": [0.0],
        "target_mask_metrics": [
            {"centroid_xy": [10.0, 20.0], "area_px": 30, "border_touch": False}
        ],
    }
    source = tmp_path / "trajectory.json"
    source.write_text(json.dumps(trajectory), encoding="utf-8")
    output = tmp_path / "trajectory.csv"
    MODULE.write_trajectory_csv(source, output)
    text = output.read_text(encoding="utf-8")
    assert "target_minus_active_eef_x" in text
    assert "target_mask_border_touch" in text
    assert "shared_history" in text
