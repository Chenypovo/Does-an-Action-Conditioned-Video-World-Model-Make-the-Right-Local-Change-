# Stage 3 professor-approved bounded continuation handoff (2026-09-03)

## Outcome

The bounded continuation finished within its registered scope. Its authority
label is `professor_approved_as_reported_by_user_20260903`.

**Stage 3 is not satisfied.** Four of the logical six Stack/Move references
pass. The two immutable failures are:

- Stack Blocks Two A: the earlier scientific failure remains unchanged because
  target--active-EEF relative rotation drift was `0.047362990118469166 rad`,
  above the frozen `0.017453292519943295 rad` limit.
- Move Can Pot A: the newly executed branch underwent a severe physical
  failure, including loss of the can mask, workspace violations, deep
  penetration, unintended contacts, large gripper drift and an incorrect
  realised direction.

No retry, alternate seed/state, BWM, Stage 4, SAM2 or Wan2.2 execution was
performed.

## Environment and accounting

- Host: `autodl-container-5b4042a86d-7a934bf5`
- GPU: physical NVIDIA GeForce RTX 3080 Ti, compute capability 8.6
- PyTorch/CUDA: `2.4.1+cu121` / CUDA 12.1
- Vulkan: RTX 3080 Ti was explicitly listed
- Simulator executions: `6 / 6`
- Scientific launches: `5` (the Move retreat is feasibility, not a scientific
  branch)
- Scientific retries: `0`
- Total child-process runtime: `580.93283861503 s` (`9.6822 min`)
- Peak GPU memory: `4402 MiB`
- Artifact bytes: `872,969,622`
- Diagnostics bytes: `136,686,108`
- Combined new storage: `1,009,655,730 bytes`
- Data-disk free space before/after: `19,741,163,520` / `18,728,857,600`

The final CPU suite passed `323` tests in `8.59 s`. The frozen artifact
manifest verifies `204/204` entries, and the diagnostics manifest verifies
`883/883` entries.

## Reference results

| Task | Branch | Result | Completion / hold | Main simulator evidence |
|---|---|---:|---|---|
| Stack Blocks Two | A | **FAIL, immutable** | local completion 31 in the earlier run | Relative rotation `0.0473629901 rad > 0.0174532925`; not rerun or reclassified |
| Stack Blocks Two | A_prime | PASS | completion 27; hold 28--140 | Near-miss clearance `0.0202914046 m`; red--green impulse `0`; zero clipping |
| Stack Blocks Two | A0 | PASS | completion 8; hold 9--140 | Strict hold passed; active gripper drift `0.0002325597`; zero clipping |
| Move Can Pot | retreat | PASS | new boundary history frames 23--31 | Source cumulative lift `0.0998796225 m`; retreat displacement `[-0.143679604, -0.001011033, 0.001065552] m` |
| Move Can Pot | A | **FAIL** | completion 24; hold 25--140 | Can mask empty from frame 25 onward and also 20--21; direction error `83.4217 deg`; penetration `0.0995271 m` |
| Move Can Pot | A_prime | PASS | completion 34; hold 35--140 | Transport `0.0800499017 m`; direction error `0.0238863 deg`; fully visible; zero clipping |
| Move Can Pot | A0 | PASS | completion 8; hold 9--140 | Strict hold, full visibility and zero clipping passed |

Every new reference has EEF14 dtype `float32`, shape `141 x 14`, finite values,
RGB/state offset `0`, a valid `4n+1` length and zero actual p01/p99 clipping in
all 14 dimensions. These conversion results do not override a physical gate
failure.

## Stack details

### A_prime

- Near miss: PASS; terminal clearance `0.020291404559453552 m`
- Red--green maximum impulse: `0`
- Maximum penetration: `0.0009369682520627975 m`
- Active gripper drift: `0.008733875372193167`
- Active EEF orientation drift: `0.004280011996477157 rad`
- Red-block orientation drift: `0.013585294534246877 rad`
- Incidental active-EEF off-axis xy / z motion:
  `0.0029743755074440555 / 0.0005500912666320801 m`
- Incidental red-block off-axis xy / z motion:
  `0.0035389898414185266 / 0.0005612373352050781 m`

### A0

- Active/inactive gripper drift: `0.0002325597134503754 / 0`
- Active EEF / red-block orientation drift:
  `0.0005122659615537813 / 0.012688685526161132 rad`
- Active EEF / red-block z drift:
  `0.000021159648895263672 / 0.00003141164779663086 m`
- Maximum penetration: `0.0009369682520627975 m`

The immutable A, new A_prime and new A0 histories are byte-identical for the
first nine RGB frames, raw actor-ID masks, actor poses, camera intrinsics and
extrinsics, both EEFs, both grippers and physics-step indices. The common
checkpoint SHA256 remains
`049ac597e1ac65a75431a48d191bf1b82e6e91811f4b225ef73de34d8b70b214`.

## Move details

### Corrected retreat feasibility

The cumulative and incremental measurements were kept separate:

- Source cumulative retention lift: `0.09987962245941162 m`, measured from
  source episode frame 0 to frame 281 (physics step 2342); threshold `0.03 m`.
- Incremental retreat can displacement:
  `[-0.14367960393428802, -0.001011032611131668,
  0.0010655522346496582] m`, measured from the restored checkpoint frame 0 to
  new boundary frame 31 (physics step 258).
- Target--EEF relative translation / rotation variation:
  `0.000368738380644449 m / 0.0002952962962319707 rad`.
- Active gripper variation: `0.006701864979483885`.
- Maximum penetration: `0.0012681587832048535 m`.
- EEF endpoint translation / rotation error:
  `0.0019803238299581504 m / 0.005478589979217511 rad`.

The retreat passed and produced one hash-pinned checkpoint and one real
nine-frame history. Move A, A_prime and A0 then reused that same history
byte-for-byte for RGB, masks, actor poses, camera, both EEFs/grippers and
physics steps.

### A scientific failure

Move A is retained as a negative result. Its hard-gate failures include:

- empty can mask at frames `20`, `21`, and every frame `25--140`;
- can mask touching the image border at frames `18`, `19`, `22`, `23`;
- target workspace failures on all three axes;
- penetration `0.09952708333730698 m`;
- unintended robot--can, can--table and can--pot contacts;
- active gripper drift `0.7298859682950107`;
- direction error `83.42169403516552 deg`;
- target--EEF terminal distance `5.2708311003064345 m` and implausible target
  transport `5.240294129241863 m`.

Its EEF14 conversion still passed with zero clipping. This only shows that the
conditioning tensor was numerically valid; it does not make the physical
reference valid.

### A_prime and A0

Move A_prime passed with transport `0.08004990171423196 m`, direction error
`0.023886300262755514 deg`, no empty/border-touch masks, no can--pot contact,
maximum penetration `0.0012420063139870763 m`, and active gripper drift
`0.004209036176854863`. Incidental active-EEF off-axis xy/z/orientation motion
was `0.0022320793638638857 m`, `0.006281733512878418 m`, and
`0.02237494791880226 rad`; all are reported rather than hidden under the
approved standard-endpoint diagnostic.

Move A0 passed strict hold, visibility and zero-clipping gates. Active/inactive
gripper drift was `0.00260770320892334 / 0`; active EEF and can orientation
drift was `0.0004984282361850498 / 0.002388274255227272 rad`.

## Diagnostics and provenance

The independent CPU post-processor generated `846` per-frame raw-mask
overlays plus six trajectory JSON/CSV sets. It regenerated no simulator frame.
Inputs and outputs are fully represented in the diagnostics manifest.

Two engineering-only issues were preserved in logs:

1. Before any simulator launch, a self-referential no-clamp source assertion
   failed and was corrected without changing scientific logic.
2. After all six raw executions were saved, finalisation initially addressed
   an HDF5 camera group as if it were a dataset. A CPU-only finalisation repair
   directly hashed the underlying raw datasets. No simulator branch was
   rerun.

## Authoritative remote paths

- Artifact root:
  `/root/autodl-tmp/stage3/artifacts/stage3_professor_approved_bounded_continuation_seed000_20260903_01`
- Diagnostics root:
  `/root/autodl-tmp/stage3/diagnostics/stage3_bounded_continuation_20260903_01`

Key SHA256 values:

- Main gate: `493609301cd5be8f5326b1395e5195034da8ab54fc878de45d378f8cc8ddacbc`
- Reference manifest: `c5497669941838a135d6ee5aa20055e272aabc21563d9f42953f81ae1efaa045`
- Execution manifest: `244226fba061c1e0a198dc23afe582f04e54ff3a3d1805874b9d98b4fc5175bb`
- Artifact SHA256SUMS: `fab1676b7f9bb3b572ff51b30e3ffe86ffa74eccee66957a66f051b91ee2830d`
- Post-processing manifest: `dd7c1c27a165ee74f855bcdeb01b38765178fd00a0a581a73a6b71bb0e028ea8`
- Diagnostics SHA256SUMS: `731dc0a6edf46af312cc9a970cd1fe5cdbef3827d7f4007c99c1c8ba1de225a7`
- Execution runner: `df24cdb490d3011f0f87553f24baf937398f226bd70232c048b53282336ffa42`
- Finalise-only runner: `5151cd7e6f5c606b8bcd1831c920b3c0dda26457679ed37d852fd405a3d0ed8b`
- Final CPU suite log: `39dbd4b85b24ebbd30c5a1307e9ecf99993f707c90b21f9698595761d805c798`

## Decision boundary

The logical two-task set contains four valid references out of six. Therefore
this run does **not** satisfy Stage 3 and does **not** qualify for a Stage 4
one-generation-seed pilot. The immutable failures must be reported to the
master; no automatic repair, rerun or scope expansion is authorised.
