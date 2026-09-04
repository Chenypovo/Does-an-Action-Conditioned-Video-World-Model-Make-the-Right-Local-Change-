# Does an Action-Conditioned Video World Model Make the Right Local Change?

This repository tests a narrow question: given the same visual history and two
different realised absolute end-effector (EEF) state trajectories, does BWM
move the intended object in the right way without changing the rest of the
scene? The current result is a three-state smoke test, not a full evaluation.

## Results at a glance

| Stage | What was checked | Result |
| --- | --- | --- |
| 1. Official BWM demo | Environment, model loading, repeatability, runtime and GPU memory | Two complete runs; byte-identical 141-frame outputs |
| 2. RoboTwin-to-BWM conversion | EEF14 conversion, normalisation, RGB/state alignment and nine-frame history | 84 tests and 122 paired-data checks passed |
| 3. Simulator references | Simulator-only state selection and reproducibility | Three accepted states; nine A/A′/A0 references; 15/15 repeats passed |
| 4. Custom BWM inference | 15 frozen outputs, target tracking and provisional metrics | 15/15 outputs and 15/15 tracks complete; action direction matched in 2/3 base cases |

## Stage 1 — official BWM demo

<p align="center">
  <img src="docs/assets/stage1_official_demo.gif" width="448" alt="Official BWM demo output">
</p>

The pinned official demo completed twice on an H800. The runs took 94.75 s
and 94.57 s, used 17.93 GiB peak allocated and 22.40 GiB peak reserved PyTorch
GPU memory, and produced byte-identical outputs.

[Summary](artifacts/smoke_test/official_demo/SUMMARY.md) ·
[execution record](artifacts/smoke_test/official_demo/official_demo_execution_summary.json) ·
[reproduction](docs/official_demo_reproduction.md)

## Stage 2 — EEF conversion and alignment

RoboTwin poses are converted to
`[L_xyz, L_euler_xyz, L_gripper, R_xyz, R_euler_xyz, R_gripper]` in the SAPIEN
world frame. The frozen contract uses `wxyz` quaternions, static XYZ Euler
angles (`Rz @ Ry @ Rx`), float32 p01/p99 normalisation, RGB/state offset 0,
index-preserving alignment and nine consecutive real history frames.

Episodes 40, 41 and 42 matched the official BWM targets exactly: 6,104 raw
values and 6,104 normalised values. The gate passed all 122 real-data checks.
No custom video was generated in this stage.

[Summary](artifacts/smoke_test/conversion_validation/SUMMARY.md) ·
[gate report](artifacts/smoke_test/conversion_validation/stage2_gate_report.json) ·
[reproduction](docs/stage2_reproduction.md)

## Stage 3 — simulator references

The accepted Adjust Bottle state is shown below. A and A′ share the same
history and grasp, then use different lift heights; A0 holds the EEF poses and
gripper states from the boundary frame.

| A: 0.10 m lift | A′: 0.04 m lift | A0: held state |
| :---: | :---: | :---: |
| <img src="docs/assets/stage3_adjust_bottle_A.gif" width="256" alt="Adjust Bottle simulator branch A"> | <img src="docs/assets/stage3_adjust_bottle_A_prime.gif" width="256" alt="Adjust Bottle simulator branch A prime"> | <img src="docs/assets/stage3_adjust_bottle_A0.gif" width="256" alt="Adjust Bottle simulator branch A0"> |

| Task | Accepted state, seed 0 | A | A′ |
| --- | --- | --- | --- |
| Adjust Bottle | `lift_00` | 0.10 m lift | 0.04 m lift |
| Stack Blocks Two | `contact_nearmiss_01` | 0.01 m contact offset | 0.07 m near-miss offset |
| Move Can Pot | `direction_d08_p00` | 0°, 0.08 m | 90°, 0.08 m |

All nine references contain 141 aligned frames, a shared nine-frame history,
EEF14 conditioning, raw actor-ID masks and contact logs. The reproducibility
gate passed five independent repeats for each task.

[Accepted states](artifacts/smoke_test/stage3/accepted_states.json) ·
[reproducibility gate](artifacts/smoke_test/stage3/reproducibility_gate.json) ·
[reference manifest](artifacts/smoke_test/stage3/stage3_manifest.json) ·
[reproduction](docs/stage3_reproduction.md)

## Stage 4 — custom RoboTwin-conditioned BWM outputs

The same Adjust Bottle state is shown for BWM generation seed 42. The model
receives the nine real history frames and the realised absolute EEF state
trajectory conditioning from Stage 3.

| A | A′ | A0 |
| :---: | :---: | :---: |
| <img src="docs/assets/stage4_adjust_bottle_A_seed42.gif" width="256" alt="Adjust Bottle BWM output branch A"> | <img src="docs/assets/stage4_adjust_bottle_A_prime_seed42.gif" width="256" alt="Adjust Bottle BWM output branch A prime"> | <img src="docs/assets/stage4_adjust_bottle_A0_seed42.gif" width="256" alt="Adjust Bottle BWM output branch A0"> |

Exactly 15 outputs were generated: nine base-seed outputs across the three
states, plus six extra outputs for Adjust Bottle with matched seeds 42, 43 and
44. Every inference completed on its first attempt, and all 15 SAM2 target
tracks were complete.

| Base-seed state | Action-effect error ↓ | Action-insensitive null | Direction matched | A0 stationary |
| --- | ---: | ---: | :---: | :---: |
| Adjust Bottle | 1.0856 | 0.9638 | No | Yes |
| Stack Blocks Two | 0.4837 | 0.9693 | Yes | No |
| Move Can Pot | 0.6888 | 0.9842 | Yes | No |

The matched three-seed ratio was `R_seed = 0.2977`. Median provisional
simulator-corrected pairwise non-local distance was `0.000567`; median
per-branch common drift was `0.000976`. These preservation values use
normalised RGB masked mean absolute distance, not final temporal LPIPS, and no
post-output pass threshold was added.

Median profiled runtime was 88.30 s per output. Maximum peak allocated and
reserved PyTorch GPU memory were 17.93 GiB and 22.40 GiB on an H800.

[Short summary](artifacts/smoke_test/stage4/SUMMARY.md) ·
[metrics](artifacts/smoke_test/stage4/metrics_report.json) ·
[centroid tracks](artifacts/smoke_test/stage4/centroid_tracks.json) ·
[execution manifest](artifacts/smoke_test/stage4/execution_manifest.json) ·
[final manifest](artifacts/smoke_test/stage4/stage4_final_manifest.json) ·
[reproduction](docs/stage4_reproduction.md)

## Professor-requested bounded follow-up

A later two-task, one-seed simulator diagnostic tested stable post-grasp
conditioning for Stack Blocks Two and Move Can Pot before authorising any new
BWM generation. Four of six branch references passed, but neither task produced
a complete valid `A`/`A_prime`/`A0` triplet: both `A_prime` and both `A0`
references passed, while Stack `A` failed persistent target--EEF rotation
retention and Move `A` failed after the registered direction drove the can into
the pot. The failures were preserved without retrying, changing seeds or
relaxing thresholds. This follow-up therefore remains at Stage 3; it did not
authorise or run Stage 4.

[`4/6` branch and `0/2` task summary](artifacts/smoke_test/stage3/professor_two_task_pilot_final_package/PROFESSOR_PACKAGE_README.md) ·
[execution handoff](docs/stage3_professor_approved_bounded_continuation_20260903_handoff.md) ·
[machine-readable gate](docs/stage3_professor_approved_bounded_continuation_20260903_gate.json) ·
[Stack A forensic report](docs/stage3_stack_A_relative_rotation_forensic.md) ·
[Move A forensic report](docs/stage3_move_A_physical_failure_forensic.md)

## Scope

The smoke test covers three accepted simulator states. It preserves failed
calibrations and negative results, including two A0 stationary failures. It
does not include Wan2.2, the proposed 40-state evaluation, repeated-seed
rollouts at full scale or bootstrap testing.

The main entry points are
[`validate_stage2_gate.py`](scripts/validate_stage2_gate.py),
[`run_stage3_workflow.py`](scripts/run_stage3_workflow.py),
[`validate_stage4_gate.py`](scripts/validate_stage4_gate.py),
[`run_stage4_inference.py`](scripts/run_stage4_inference.py) and
[`analyse_stage4_outputs.py`](scripts/analyse_stage4_outputs.py).
