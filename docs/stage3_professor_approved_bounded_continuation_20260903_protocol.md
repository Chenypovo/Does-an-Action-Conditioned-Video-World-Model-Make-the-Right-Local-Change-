# Stage 3 professor-approved bounded continuation protocol (2026-09-03)

## Authority and status

The user reported explicit professor approval on 2026-09-03. The frozen status
label for this run is:

`professor_approved_as_reported_by_user_20260903`

This continuation is limited to completing the already registered Stack Blocks
Two diagnostic set and one corrected Move Can Pot retreat/branch sequence. It
does not authorise BWM, Stage 4, SAM2, Wan2.2, a different simulator state, or
an additional seed.

## Immutable prior evidence

- The existing Stack A remains `Scientific FAIL under the executed frozen
  protocol` because target--active-EEF relative rotation drift reached
  `0.0473629901 rad`, above the unchanged `0.0174532925 rad` gate.
- Stack A is not rerun, overwritten, deleted, or reclassified.
- All earlier Stack/Move failures and their raw artifacts remain immutable.

## Registered executions

The total simulator-execution ceiling is six, with zero scientific retries:

1. Stack A_prime once, from the exact saved Stack checkpoint/history.
2. Stack A0 once, from the same exact checkpoint/history.
3. Move geometry retreat feasibility once.
4. Move A once, only if the retreat passes.
5. Move A_prime once, only if the retreat passes.
6. Move A0 once, only if the retreat passes.

Stack A_prime retains the registered `+0.07 m` near-miss endpoint. Stack A0
holds both realised EEF poses and both gripper drive targets from the saved
boundary. The source checkpoint SHA256 is
`049ac597e1ac65a75431a48d191bf1b82e6e91811f4b225ef73de34d8b70b214`.
The two new Stack references must reuse the saved nine real history frames
byte-for-byte, and a final cross-artifact gate compares them with immutable
Stack A.

Move uses simulator seed 0, the registered camera/state, and the immutable
geometry-derived retreat vector `[-0.14435981543051055, 0, 0] m` (reported
distance `0.1443598154 m`, world `-x`). The retreat may be executed once only.
Its nine post-retreat history frames must pass the existing retention, contact,
relative-pose, visibility/border, workspace, penetration, gripper, EEF14,
finite, and zero-clipping gates before any Move branch runs.

## Corrected Move retention measurement

The unchanged cumulative-retention threshold is `>= 0.03 m`. It is evaluated
from frame 0 of the hash-pinned guard-fix source episode to that source
boundary's `t_pg_global`. The calculation is independently recomputed from the
source sidecar and must exactly match the stored boundary value. The new
retreat sidecar separately records displacement from its restored-checkpoint
frame 0 to the new post-retreat `t_pg_global`.

These are deliberately separate quantities:

- `source cumulative retention lift`: physical vertical lift already achieved
  before the retreat;
- `incremental retreat displacement`: displacement during the horizontal
  retreat and its settling/history interval.

No incremental vertical lift is required from the retreat. Live contact,
object--EEF stability, full visibility, workspace, penetration, gripper and
normalisation gates remain mandatory and unchanged.

## Scientific gates and stopping rules

- Every reference is float32 `141 x 14`, finite, aligned with offset 0, and
  satisfies `4n+1`; actual p01/p99 clipping must be zero in all 14 dimensions.
- Commands, contacts, RGB, actor-ID masks, actor maps, camera calibration,
  object poses, both EEFs and grippers use aligned frame indices.
- Stack A_prime must be a physical near miss. Stack A0 must satisfy the strict
  no-op hold gates.
- Move A/A_prime/A0 share one post-retreat checkpoint and the same nine real
  history frames. Full-frame can visibility remains a hard gate.
- A scientific branch failure is preserved and never retried. The other
  preregistered branch may continue when the failure is branch-specific.
- A source, environment, checkpoint/history identity, logging, or engineering
  integrity failure stops the entire continuation immediately.
- Even if all newly run references pass, Stage 4 is not run automatically.
  Because immutable Stack A remains failed, the overall Stack three-branch set
  cannot be reported as complete or valid.

## Diagnostics package

The frozen simulator runner saves the original sidecars and raw masks. A separate
CPU-only post-processor recomputes `mask_metrics` from those masks and creates
per-frame target/reference-object trajectories, EEF/gripper and relative-pose
trajectories, contact timing, target-mask contact sheets, and motion/terminal-
hold plots. It never regenerates simulator frames or changes scientific gates.
