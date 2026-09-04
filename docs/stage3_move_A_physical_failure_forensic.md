# Stage 3 Move Can Pot A physical-failure forensic audit

## Status and scope

This was a CPU-only, read-only audit of the already saved `Move Can Pot`
`A`, `A_prime`, and `A0` evidence. It launched no simulator, GPU workload,
BWM, Stage 4, SAM2, or branch rerun.

The outcome is immutable:

- `Move Can Pot A = Scientific FAIL`;
- the current Stage 3 result remains `4/6` valid references;
- this audit does not reclassify, replace, or authorise a rerun.

Authoritative artifact root:

`/root/autodl-tmp/stage3/artifacts/stage3_professor_approved_bounded_continuation_seed000_20260903_01`

## Root cause

The root cause is **the current A direction being physically incompatible
with this scene geometry**, followed by **can-pot collision and grasp loss**.

`A` was deliberately defined as the world-xy direction from the can centre to
the pot centre. The standard endpoint planner correctly moved the active EEF
along that direction. At local frame 16, the carried can entered the pot
geometry: penetration reached `0.0995270833 m` and the can-pot impulse reached
`6.1677465444`. The can began separating from the EEF at frame 17, had no
sampled gripper contact at frame 18, and first left the image at frame 20.

This is not evidence of a reversed planner command, label swap, axis error,
actor-ID error, frame splice error, or faulty transport metric.

## Intended, planned, and realised EEF direction

At the common post-grasp boundary, the can and pot world-xy centres were used
to define the A axis:

`unit(pot_xy - can_xy) = [-0.9646416247, -0.2635650505]`.

| Quantity | World-frame result |
|---|---|
| Intended A displacement | `[-0.0771713300, -0.0210852040] m` (`0.08 m`, angle `-164.718295°`) |
| Planned A endpoint | start `[0.1645494252, 0.0108866263, 1.0458078384]` → `[0.0873780953, -0.0101985777, 1.0458078384] m` |
| Realised A EEF at completion frame 24 | delta `[-0.0752971470, -0.0210974915, +0.0008512735] m`, xy angle `-164.347671°` |
| Realised A EEF at terminal frame 140 | delta `[-0.0769866258, -0.0210063653, +0.0000392199] m`, xy angle `-164.737946°` |
| Terminal endpoint error | `0.0002046201 m` |

The full planned Cartesian FK trace was not saved; the evidence contains the
approved endpoint plan and the applied joint-target sequence. That is enough
to establish the planned endpoint direction, but intermediate planned
Cartesian waypoints are `unavailable`. The realised EEF nevertheless matches
the intended endpoint direction. The previously reported `83.421694°`
direction error is the **ejected can's terminal motion direction**, not the
EEF's motion direction.

For comparison, `A_prime` requested the perpendicular vector
`[+0.0210852040, -0.0771713300] m` (angle `-74.718295°`) and its realised
terminal EEF angle was `-74.624818°`. This branch retained the can and passed.

## First failure and event sequence

| Local frame | Time | Evidence | Interpretation |
|---:|---:|---|---|
| 13 | `0.432 s` | A gripper readback drift first exceeds `0.01`: `0.0114771`; A′ is `0.0026256` | Earliest hard-gate difference, but the can is still retained and can-pot impulse is zero |
| 14 | `0.468 s` | pot link 1–can manifold, separation `+0.0171996 m`, impulse `0` | Proximity record, not yet a physical collision |
| 15 | `0.500 s` | pot link 0–can separation `+0.0135451 m`, impulse `0` | Can continues toward pot |
| **16** | **`0.532 s`** | **pot link 0 actor 68 vs can actor 69; penetration `0.0995271 m`; can-pot impulse `6.16775`; can-gripper impulse `0.630807`** | **First decisive physical fault and first penetration-gate failure** |
| 17 | `0.568 s` | can moves `0.143107 m` in one sample; target–EEF relative drift becomes `0.145436 m` | Grasp/retention failure begins; residual finger contact still exists |
| 18 | `0.600 s` | no can-gripper contact; first mask border touch; first can-table impulse; gripper drift `0.132691` | Can has detached from gripper |
| 19 | `0.632 s` | maximum sampled can step `0.227311 m`; border-touch mask | High-energy ejection continues |
| 20 | `0.668 s` | can mask first becomes empty | First complete image exit |
| 22–24 | `0.732–0.800 s` | tiny border-truncated masks briefly reappear (`409`, `713`, `76 px`) | Ballistic re-entry, not restored retention |
| 25 | `0.832 s` | terminal hold starts; can mask remains empty through frame 140 | Permanent image absence begins |
| 28 | `0.932 s` | gripper readback reaches `0.1818182`; drift `0.7298860` | Maximum drift, then persists |
| 140 | `4.668 s` | can pose `[0.9304721, -5.1423793, 0.1908170] m`; planar displacement `5.2402941 m` | Terminal ejected state |

The sidecar's sampled physics step for frame 16 is `133`; the deepest contact
record inside that frame is physics step `135` at world point
`[0.0653417, 0.0342133, 0.9274116] m`.

## Is the 5.240294 m transport real?

It is a real simulator-recorded **can actor world-xy displacement**, not a
valid controlled transport and not a metric/splice/identity error.

The number is

`||can_xy(frame 140) - can_xy(frame 8)|| = 5.2402941292 m`.

The corresponding 3-D displacement is `5.2805199307 m`. The following checks
exclude a bookkeeping error:

- actor map identifies `105_sauce-can` as actor ID `69`;
- sidecar actor index 0 byte-matches the gate's target-pose array;
- raw mask ID 69 tracks the same can until it exits the camera;
- reference frames 9–140 are byte-identical to raw suffix frames 1–132;
- the history/suffix transition is continuous: target jump `0.000162136 m`,
  EEF jump `0.000049625 m`;
- frame and physics-step indices are monotonic;
- the can displacement accumulates after the frame-16 collision with finite
  poses; no NaN, Inf, or isolated coordinate jump occurs.

Thus the 5.24 m value records a collision-driven, high-energy PhysX ejection.
It is not normal physical feasibility, but it is not a corrupted metric.

## Penetration pair

The `0.0995270833 m` penetration begins and peaks at local frame 16:

- pot `link_0`, actor ID `68`;
- `105_sauce-can`, actor ID `69`;
- contact physics step `135`;
- separation `-0.0995270833 m`;
- impulse norm `6.1677465444`.

The frozen penetration limit is `0.005 m`, so this is an immediate hard FAIL.

## Active gripper drift

The `0.7298859683` value is a physical realised-state readback after collision
and grasp loss, not a commanded gripper change and not a calculation error.

- local-frame-8 readback: `0.9117041501`;
- minimum readback, first reached at frame 28: `0.1818181818`;
- difference: `0.7298859683`;
- command change count: `0`;
- the branch suffix contains no new non-null gripper command;
- terminal hold contains no gripper re-anchor command.

The catastrophic change starts after contact is lost: frame 18 has no
can-gripper contact and drift `0.1326908`; frame 20 drift is `0.3543847`.
The drive target remained unchanged while the realised finger state changed
after the can was ejected.

## A versus passing A_prime

The first nine history frames are byte-identical. The branches then differ by
their pre-registered directions.

The earliest hard-gate divergence is frame 13, when A's gripper readback drift
exceeds `0.01`. The first **decisive physical divergence** is frame 16:

| Frame 16 evidence | A | A_prime |
|---|---:|---:|
| can-pot penetration | `0.0995271 m` | `0` |
| can-pot impulse | `6.1677465` | `0` |
| target–EEF relative translation drift | `0.0005545 m` | `0.0028131 m` |
| gripper drift | `0.0121844` | `0.0035991` |

At frame 17, A target–EEF relative drift jumps to `0.1454357 m`, while A′
remains at `0.0028208 m`. Over the complete reference:

| Metric | A | A_prime |
|---|---:|---:|
| Peak target–EEF relative translation drift | `5.2720755 m` | `0.0041397 m` |
| Peak post-history gripper readback drift | `0.7298860` | `0.0042090` |
| Terminal target xy transport | `5.2402941 m` | `0.0800499 m` |
| Can-pot nonzero impulse frames | `[16]` | none |

This comparison identifies the pot collision—not the planner—as the event
that determines the outcome.

## Error exclusions and classification

| Candidate explanation | Result | Direct evidence |
|---|---|---|
| Implementation error in EEF direction | Excluded | Realised EEF follows the planned A endpoint within `0.000205 m` terminal error |
| A/A_prime label swap | Excluded | Metadata, endpoint plan, hashes, and realised EEF directions match each branch |
| World/local axis mix | Excluded | World-frame can/pot xy defined the world-frame EEF endpoint; realised world EEF agrees |
| Degree/radian mistake | Excluded | A′ is stored as the exact planar perpendicular of A |
| Direction-sign mistake | Excluded | A points toward the pot and A′ is orthogonal |
| Actor-ID mistake | Excluded | Can ID 69 and pot IDs 66/67/68 agree across poses, masks, contacts, and actor map |
| Frame alignment/splice error | Excluded | Exact 0–140 indices, byte-identical raw suffix, continuous boundary |
| Transport metric error | Excluded | The reported number exactly equals the can's frame-8 to frame-140 world-xy displacement |
| Independent data-level numerical explosion | Not supported | All poses are finite; the high-energy motion starts immediately after a measured deep collision |

Final classification:

1. **Primary:** current A direction is incompatible with this scene geometry;
2. **Mechanism:** can-pot collision followed by grasp/retention loss;
3. **Outcome:** collision-driven high-energy PhysX ejection.

## Decision boundary

This is **not** a repairable engineering bug under the frozen A definition.
Changing the A direction, endpoint, distance, or state geometry changes the
scientific intervention. A new A definition therefore requires explicit
professor approval before any new simulator execution.

The evidence does not authorise a rerun and does not make Stage 3 eligible for
Stage 4.

## Evidence hashes

Key Move A hashes:

- `sidecar.hdf5`: `2bdd7bb1519f227e904bffff24035d9805c01f697f01462f92afb53d2bbb6ba9`
- `commands.jsonl`: `9cd033e733b24490459376c81db46549547c211274913b5f91c86207d48c85b5`
- `contacts.jsonl`: `9b73a28d4cf8c074595aa38198dc0b2c38c1061f0a1b494580294226b8f05521`
- `actor_id_map.json`: `c16d1e9a994fe2d8970e77417675cdbee2094c6e5405a11f3ed471a2e8cb64e5`
- `metadata.json`: `ab14e75b6d875f71831f754f37c0d1ea35b0e6c1737f56683666c3fcb7ebd2ad`
- `phase_provenance.json`: `3d533bdff76fcc70844bac00e53cf85f3df2938d0f2a3a35ecb77dd39fbaac08`
- `gate.json`: `9962af1cb377e6b4036451d1c2af57b620f4f2530d60ae4b3bb874625d34dc19`
- raw A suffix `sidecar.hdf5`: `9b36f6897809d7d01c914855ea21179d081f0411af2e083877e63ff92db9aef6`
- A endpoint plan: `eacbed9a8a47217500a8fd8b18385b84ae274b6dbcf56fb5cfd8abdb75cdc474`
- A′ endpoint plan: `1ef95a0e8900dc04a2607ddcd6c21b122db8bc1a78b5c539a7c5c8587b0b974c`

Machine-readable findings:
`docs/stage3_move_A_physical_failure_forensic.json`.

Figure:
`docs/figures/stage3_move_A_physical_failure_forensic.png`.
