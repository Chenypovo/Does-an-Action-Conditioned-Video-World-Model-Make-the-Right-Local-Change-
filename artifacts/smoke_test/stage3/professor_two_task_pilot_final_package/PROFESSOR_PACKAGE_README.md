# Stage 3 two-task pilot: professor evidence package

## Bottom line

This package reports the frozen Stage 3 simulator-reference evidence for
`Stack Blocks Two` and `Move Can Pot`, each with branches `A`, `A_prime`, and
`A0` at simulator seed 0.

- Branch-level result: **4/6 PASS**.
- Complete task triplets: **0/2 PASS**.
- Stack Blocks Two: `A` FAIL, `A_prime` PASS, `A0` PASS.
- Move Can Pot: `A` FAIL, `A_prime` PASS, `A0` PASS.
- Stage 3 is **not satisfied**, and Stage 4 is **not authorised**.

The two failures remain scientific failures under the executed frozen gates.
No threshold was relaxed and no result was reclassified.

`A0 PASS` means only that the **simulator reference** successfully held the
realised dual-arm EEF poses and gripper states from the post-grasp boundary. It
does **not** mean that a BWM-generated no-op video passed; no BWM output is
included or evaluated here.

## Six-branch result table

All references contain 141 frames: shared real history at local frames 0–8,
followed by active motion and/or terminal hold through local frame 140.

| Task | Branch | Verdict | Active motion | Completion | Terminal hold | Main evidence |
|---|---|---|---|---:|---|---|
| Stack Blocks Two | A | **FAIL** | frames 9–31 | frame 31, `1.032 s` | frames 32–140 | Persistent target–EEF relative rotation: peak `0.047363 rad` (`2.714°`) at frame 24; terminal `0.040691 rad` (`2.331°`), above the frozen `1°` gate |
| Stack Blocks Two | A_prime | **PASS** | frames 9–27 | frame 27, `0.900 s` | frames 28–140 | Near miss clearance `0.020291 m`; red–green impulse `0`; zero EEF14 clipping |
| Stack Blocks Two | A0 | **PASS** | none | boundary frame 8, `0.268 s` | frames 9–140 | Simulator EEF/gripper hold passed; zero EEF14 clipping |
| Move Can Pot | A | **FAIL** | frames 9–24 | frame 24, `0.800 s` | frames 25–140 | Can–pot penetration `0.099527 m` at frame 16, grasp loss, first empty mask at frame 20, and collision-driven ejection |
| Move Can Pot | A_prime | **PASS** | frames 9–34 | frame 34, `1.132 s` | frames 35–140 | Transport `0.080050 m`; direction error `0.023886°`; full visibility; zero EEF14 clipping |
| Move Can Pot | A0 | **PASS** | none | boundary frame 8, `0.268 s` | frames 9–140 | Simulator EEF/gripper hold and visibility passed; zero EEF14 clipping |

## Phase-specific interpretation

### Stack Blocks Two A

The red block first exceeds the frozen one-degree target–EEF relative-rotation
gate at frame 22 during red–green contact. The peak occurs at frame 24. The
rotation does not recover: every terminal-hold frame 32–140 remains above one
degree. Independent quaternion and rotation-matrix calculations exclude a
quaternion sign, Euler-wrap, or coordinate-conversion error. The branch
therefore remains a persistent post-contact relative-orientation retention
failure, not a contact-only transient.

### Move Can Pot A

The active EEF follows the registered A endpoint direction. The direction
points from the can towards the pot centre and is physically incompatible with
this scene. At frame 16, pot link 0 actor 68 penetrates can actor 69 by
`0.099527 m`, with impulse norm `6.167747`. Retention fails from frame 17;
can–gripper contact is absent at frame 18; the can first leaves the image at
frame 20 and is permanently absent from frame 25. The recorded `5.240294 m`
planar displacement is the real simulator actor trajectory after collision,
not a label, actor-ID, sidecar-splice, or metric error.

## Shared history and numerical conditioning

Within each task, `A`, `A_prime`, and `A0` reuse the same nine real history
frames byte-for-byte for:

- RGB;
- raw actor-ID masks and actor poses;
- camera intrinsics and extrinsics;
- left/right EEF poses and gripper states;
- physics-step indices.

For all six references, EEF14 is `float32`, shape `141 × 14`, finite, aligned
with RGB at offset 0, satisfies `4n+1`, and has zero actual clipping against the
frozen p01/p99 statistics in every dimension. These numerical checks do not
override the two physical scientific failures.

## Package contents

`professor_core_package.zip` is the email-oriented package. It contains:

- this README and compact result/timing tables;
- six per-frame trajectory CSV/JSON pairs;
- one trajectory plot and one target-mask contact sheet per branch;
- a small set of representative existing overlays per branch;
- Stack A and Move A forensic reports, JSON evidence, and figures;
- shared-history, normalisation, execution, reference, and SHA256 manifests;
- an internal SHA256 manifest.

`professor_full_overlays.zip` is the separate large visual supplement. It
contains the **846 existing per-frame overlay PNGs** (`6 × 141`), plus an index
and internal SHA256 manifest. No simulator frame was regenerated.

The packages intentionally exclude weights, checkpoints, caches, complete
sidecars, raw videos, BWM outputs, and unrelated artifacts.

## Verification and provenance

- Remote artifact manifest: `204/204` entries verified.
- Remote diagnostics manifest: `883/883` entries verified.
- Overlay count: `846/846`.
- Simulator, GPU, BWM, Stage 4, SAM2, and Wan2.2 executions during packaging:
  `0`.
- Scientific verdict changes during packaging: `0`.

Use `PACKAGE_SHA256SUMS` beside the archives to verify the final files and
`package_inventory.csv` to inspect package membership and source hashes.
