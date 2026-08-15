# Stage 2: EEF conversion and alignment

## Scope

This gate validates the CPU-side contract needed to translate official
RoboTwin end-effector observations into the 14-D realised absolute EEF state
trajectory conditioning consumed by BWM. It does not run BWM inference,
evaluate generated video, select simulator states, or expand the smoke-test
sample.

## Frozen contract

- source and target frame: SAPIEN world;
- source position unit: metre;
- source quaternion order: `wxyz`;
- target rotation: framewise canonical static/extrinsic XYZ Euler angles in
  radians, with `R = Rz(z) @ Ry(y) @ Rx(x)`;
- target order:
  `[L_xyz, L_euler_xyz, L_gripper, R_xyz, R_euler_xyz, R_gripper]`;
- output and normalised dtype: little-endian `float32`;
- normalisation: BWM `stat.json` state p01/p99, epsilon `1e-8`, then clip
  to `[-1, 1]`;
- RGB/state offset: zero;
- source cadence: index-preserving 30 fps with no temporal resampling;
- metadata end index: inclusive;
- valid sequence length: joint tail crop to the largest `4n+1`;
- history: nine consecutive real frames ending at `t_b`;
- first predicted frame: `t_b + 1`.

## Official paired evidence

The gate pairs RoboTwin2.0 Clean-50 HDF5 episodes 40, 41, and 42 with the
corresponding files in the pinned BWM demo. The source dataset revision is
`c15cc97be71e35244b6605d2d84c187f8565cc4d`; the BWM revision is
`44acfd1b06f35f365f02f7bb2fc5da6beafcd6bc`.

| Episode | Raw rows | Effective rows | Raw float32 | Normalised float32 | RGB/state offset |
| --- | ---: | ---: | --- | --- | ---: |
| 40 | 143 | 141 | exact | exact | 0 |
| 41 | 150 | 149 | exact | exact | 0 |
| 42 | 143 | 141 | exact | exact | 0 |

Across the three episodes, all 6,104 converted scalar values
(`436 * 14`) and all 6,104 normalised values match the independent BWM
targets exactly after `float32` conversion. The quaternion/Euler comparison
covers 872 end-effector rotations.

For RGB alignment, each decoded BWM MP4 was compared with the official
RoboTwin `head_camera` images over offsets -2, -1, 0, +1, and +2 on common
support. Offset 0 was uniquely best for both full-sequence and motion-only
comparisons in all three episodes. This is an independent alignment check;
state-to-state equality alone is not used to infer the RGB offset.

The real MP4 integration check records nine decoded source indices, frame
timestamps, per-frame hashes, paired state hashes, tensor time order,
rollout initialisation, and every autoregressive window's history, future,
and conditioning indices.

## Verification

Executed on AutoDL in CPU-only mode with Python 3.10.20:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python scripts/validate_stage2_gate.py \
  --robotwin-fixture-dir /root/autodl-tmp/stage2/fixtures \
  --bwm-root /root/autodl-tmp/stage1/upstreams/boundless-world-model \
  --output artifacts/smoke_test/conversion_validation/stage2_gate_report.json
```

Results:

- unit/integration tests: 84 passed;
- official paired-data gate: 122 required checks passed;
- deliberate missing-fixture probe: exit code 1 and
  `overall_pass: false`;
- custom RoboTwin-conditioned BWM outputs generated: none.

The machine-readable evidence is
[stage2_gate_report.json](stage2_gate_report.json).

## Limitations

The three real trajectories do not cross the Euler +/-pi branch boundary and
do not contain an exact gimbal-lock pose. Independent synthetic oracle tests
cover both cases. The official BWM inference script's default single-frame
initialisation is not accepted for later custom generation; the validated
nine-frame adapter must be used.

