# Stage 3 Stack A relative-rotation forensic audit

Date: 2026-09-02  
Status: CPU-only, read-only audit; original Scientific FAIL remains immutable

## Verdict

Classification: **B — persistent post-contact object slip / relative-orientation
retention failure**.

The red block first exceeds the frozen 1-degree target-to-active-EEF relative
rotation limit at local frame 22, during red-green contact. The peak is local
frame 24 at `0.04736299011845042 rad` (`2.7136994389070317 deg`). The rotation
does not recover after contact: all `109/109` terminal-hold frames remain above
1 degree, and frame 140 is still `0.040691323299859875 rad`
(`2.3314410878843206 deg`). This is not the temporal signature of a contact-only
transient.

The evidence does not support classification C. Three independent calculations
agree within `4.02e-10 rad`, and the independently recomputed peak differs from
the stored gate by only `-1.87e-14 rad`. There are no quaternion sign flips,
non-finite values or norm failures.

This audit does **not** change the executed result:

> `Stack A = Scientific FAIL under the executed frozen protocol`

## Authoritative inputs and integrity

Current reference:

`/root/autodl-tmp/stage3/artifacts/stage3_professor_confirmed_stack_active_compliance_seed000_20260902_01/references/stack_blocks_two/A`

Prior corrective reference used only for byte-identity comparison:

`/root/autodl-tmp/stage3/artifacts/stage3_user_authorized_corrective_seed000_20260902_01/references/stack_blocks_two/A`

| Evidence | Current SHA256 | Prior SHA256 | Result |
| --- | --- | --- | --- |
| Assembled `sidecar.hdf5` | `fdb43f9087f0464f782ca0414916c9be665981088f725125b886a64a4cf87e63` | `fdb43f9087f0464f782ca0414916c9be665981088f725125b886a64a4cf87e63` | byte-identical; both manifests match |
| Raw shared-history sidecar | `5e466240f3ee2a047cabab656b178a658d5fa032d6d2c30e48177f2596e0a1fd` | same | actual files match both provenance records |
| Raw branch-suffix sidecar | `8adbd35a654c8efbc5da33d8d31190b9120c975882f2a78f1785af42b783bb76` | same | actual files match both provenance records |

The two process records are distinct: the prior launch began at
`2026-09-02T07:20:33.044969+00:00`; the professor-confirmed launch began at
`2026-09-02T14:10:14.402328+00:00`, from different package and artifact paths.
The hashes prove that their saved HDF5 trajectory content is byte-for-byte
identical. They do not, by themselves, identify whether the equality arose from
deterministic regeneration or an internal copy; the process commands and phase
provenance establish separate recorded launches and separate source paths.

The current `commands.jsonl`, `contacts.jsonl`, metadata and phase-provenance
files have different hashes from the earlier corrective package because the
confirmed protocol added exact drive-target telemetry and updated provenance.
That does not change the fact that the complete sampled RGB/masks/actors/EEF
trajectory stored in the sidecar is byte-identical.

## Quaternion and coordinate audit

The sidecar datasets are explicitly named:

- `frames/actors/pose_wxyz`;
- `frames/eef/left_pose_wxyz`.

The Stage 3 configuration also declares `actor_xyz_quaternion_wxyz` and
`left_eef_xyz_quaternion_wxyz`. The sidecar adapter stores each pose as
`[x,y,z,qw,qx,qy,qz]`. The active arm is the left arm and the target is actor
`red_block` (actor ID 66).

For every frame, the audit normalised the source quaternions and calculated the
target orientation in active-EEF coordinates as:

`q_relative(t) = inverse(q_left_EEF_world(t)) * q_red_world(t)`.

Drift is measured relative to local frame 8 using the sign-invariant geodesic:

`theta(t) = 2 acos(clamp(abs(dot(unit(q_relative(8)), unit(q_relative(t)))), 0, 1))`.

Two independent checks were also applied:

1. quaternion delta: `inverse(q_relative(8)) * q_relative(t)`, followed by
   `2 atan2(norm(vector), abs(scalar))`;
2. rotation matrices: `R_relative = R_EEF_world^T R_red_world`, followed by the
   trace-angle formula.

Validation results:

| Check | Result |
| --- | ---: |
| Red raw quaternion norm range | `0.999999955976413` to `1.0000001209199127` |
| Active EEF raw quaternion norm range | `0.9999999999999994` to `1.0000000000000004` |
| Non-finite inputs | none |
| Red/EEF/relative adjacent `q/-q` sign flips | none |
| Direct-dot vs quaternion-delta maximum difference | `4.019897737907948e-10 rad` |
| Quaternion vs rotation-matrix maximum difference | `3.890496758518338e-10 rad` |
| Recomputed peak minus stored gate | `-1.874889132835733e-14 rad` |

Consequently, Euler wrapping is irrelevant: no Euler angles are used. Absolute
dot products handle `q` and `-q` equivalence, and the matrix calculation confirms
the quaternion multiplication/order and coordinate convention.

## Phase-by-phase result

All frame ranges below are inclusive.

| Phase | Frames | Maximum relative rotation | Peak frame | First `>1 deg` | Final value |
| --- | --- | ---: | ---: | ---: | ---: |
| History | 0–8 | `0.000004533 rad` (`0.000260 deg`) | 7 | none | `0 rad` |
| Pre-contact active motion | 9–20 | `0.012310100 rad` (`0.705317 deg`) | 9 | none | `0.012226377 rad` (`0.700520 deg`) |
| Red-green contact | 21–27 | `0.047362990 rad` (`2.713699 deg`) | 24 | 22 | `0.041496104 rad` (`2.377552 deg`) |
| Post-contact movement | 28–31 | `0.040690102 rad` (`2.331371 deg`) | 31 | 28 | `0.040690102 rad` (`2.331371 deg`) |
| Terminal hold | 32–140 | `0.040692862 rad` (`2.331529 deg`) | 91 | 32 | `0.040691323 rad` (`2.331441 deg`) |

There are 119 frames above 1 degree: frames 22–140. All 113 post-contact
frames 28–140, including all 109 terminal-hold frames, remain above the gate.

## Frame-aligned physical evidence

| Frame | Phase/event | Relative rotation | Red world rotation | EEF world rotation | Translation drift | Gripper drift | Red-green max impulse |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 21 | first contact | `0.676592 deg` | `0.526104 deg` | `0.430027 deg` | `0.000458965 m` | `0.00752932` | `0.0120941` |
| 22 | first `>1 deg` | `1.027156 deg` | `0.713147 deg` | `0.516763 deg` | `0.000386638 m` | `0.00837953` | `0.0253300` |
| 23 | impulse and gripper peaks | `1.853760 deg` | `1.477989 deg` | `0.536238 deg` | `0.000520155 m` | `0.01069981` | `0.0293463` |
| 24 | relative/red/translation peaks | `2.713699 deg` | `2.405864 deg` | `0.522072 deg` | `0.000945905 m` | `0.01034036` | `0.0243768` |
| 27 | final contact frame | `2.377552 deg` | `2.163588 deg` | `0.329544 deg` | `0.000696410 m` | `0.00800033` | `0.00801790` |
| 28 | first no-contact frame | `2.331010 deg` | `2.164415 deg` | `0.261612 deg` | `0.000545991 m` | `0.00408515` | `0` |
| 32 | terminal hold begins | `2.331258 deg` | `2.218501 deg` | `0.179760 deg` | `0.000498082 m` | `0.00182028` | `0` |
| 140 | terminal final | `2.331441 deg` | `2.342336 deg` | `0.083059 deg` | `0.000505884 m` | `0.00192289` | `0` |

The peak impulse and active-gripper drift coincide at frame 23. Relative
rotation peaks one sampled frame later, at frame 24. After contact, the active
EEF returns close to its frame-8 world orientation (`0.083 deg` at frame 140),
while the red block remains rotated (`2.342 deg`). The resulting persistent
relative rotation is therefore dominated by red-block reorientation, not a
persistent rotation of the EEF.

The translation-retention gate remains within its separate `0.002 m` limit;
this does not cancel the independent orientation-retention failure.

## Classification and protocol implication

- **A, contact-only transient:** rejected. The drift does not return below 1
  degree after contact.
- **B, persistent post-contact slip/retention failure:** supported. Contact
  triggers the rotation, and the changed relative orientation persists through
  every terminal-hold frame.
- **C, computation/conversion error:** rejected by sign-invariant quaternion,
  quaternion-delta and independent rotation-matrix agreement.
- **D, unresolved:** not needed for the requested A/B/C/D classification. The
  exact micro-mechanism inside the gripper/contact solver is not identifiable
  from sampled sidecar data, but the persistent relative reorientation itself
  is directly observed.

This result does **not** support asking the professor to treat it as a merely
transient contact compliance event. A prospective request could instead ask
whether persistent contact-induced reorientation of up to this magnitude is
acceptable for the technical-validity diagnostic, but that would be a new
scientific protocol decision, not a clarification of transient compliance.
The current 1-degree gate must remain unchanged unless such a prospective
decision is explicitly approved.

## Outputs and scope

- Machine-readable per-frame evidence:
  `docs/stage3_stack_A_relative_rotation_forensic.json`
- Figure:
  `docs/figures/stage3_stack_A_relative_rotation_forensic.png`
- Read-only audit implementation:
  `scripts/diagnostics/audit_stage3_stack_A_relative_rotation.py`
- Figure renderer:
  `scripts/diagnostics/render_stage3_stack_A_relative_rotation_forensic.py`

The earlier independent `mask_metrics` CPU post-processing package remains
unchanged. This rotation audit did not require mask reconstruction and did not
modify the scientific runner, source artifacts, thresholds or classifications.
Simulator/GPU/Move/A-prime/A0/BWM/SAM2/Stage 4 executions: `0`.
