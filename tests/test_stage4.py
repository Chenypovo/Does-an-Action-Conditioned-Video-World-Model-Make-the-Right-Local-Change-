import json

import pytest

from bwm_smoke.stage4 import build_generation_plan, write_new_json


def _manifest():
    references = []
    states = {
        "adjust_bottle": "adjust_bottle_seed_000_lift_00",
        "stack_blocks_two": "stack_blocks_two_seed_000_contact_nearmiss_01",
        "move_can_pot": "move_can_pot_seed_000_direction_d08_p00",
    }
    for task, state_id in states.items():
        for branch in ("A", "A_prime", "A0"):
            references.append(
                {
                    "reference_id": f"{state_id}_{branch}",
                    "state_id": state_id,
                    "task": task,
                    "branch": branch,
                    "seed": 0,
                }
            )
    return {"reference_count": 9, "references": references}


def _protocol():
    return {
        "selection": {
            "base_generation_seed": 42,
            "matched_generation_seeds": [42, 43, 44],
            "matched_state_id": "adjust_bottle_seed_000_lift_00",
        }
    }


def test_generation_plan_is_exactly_nine_base_plus_six_extras():
    plan = build_generation_plan(_manifest(), _protocol())
    assert len(plan) == 15
    assert len({row.run_id for row in plan}) == 15
    assert sum(row.set_kind == "base" for row in plan) == 9
    assert sum(row.set_kind == "matched_seed_extra" for row in plan) == 6
    assert {row.generation_seed for row in plan if row.state_id.startswith("adjust")} == {
        42,
        43,
        44,
    }
    assert {row.generation_seed for row in plan if not row.state_id.startswith("adjust")} == {42}


def test_generation_plan_rejects_base_seed_outside_matched_set():
    protocol = _protocol()
    protocol["selection"]["matched_generation_seeds"] = [7, 8, 9]
    with pytest.raises(ValueError, match="base generation seed"):
        build_generation_plan(_manifest(), protocol)


def test_write_new_json_never_overwrites(tmp_path):
    path = tmp_path / "evidence.json"
    write_new_json(path, {"first": True})
    with pytest.raises(FileExistsError):
        write_new_json(path, {"second": True})
    assert json.loads(path.read_text()) == {"first": True}
