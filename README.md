# BWM x RoboTwin local-change smoke test

This repository implements a small, auditable evaluation of whether the
public Boundless World Model (BWM), when conditioned on two matched realised
absolute end-effector (EEF) state trajectories, reproduces the corresponding
local RoboTwin object-outcome difference while preserving unrelated scene
content.

## Current status

Phase 1 is local preparation only. No BWM generation, accepted simulator
state, or experimental result exists yet. The repository currently contains:

- the professor checkpoint and scope decisions;
- pinned candidate upstream and checkpoint metadata;
- the smoke-test manifest schema;
- CPU-only conversion, alignment, normalisation, and metric primitives;
- tests and a static auditor for the public BWM demo assets.

The official BWM GPU demo has **not** been run. Consequently, no command in
this repository is yet the final clean-clone smoke-test reproduction command.

## Fixed smoke-test count

- 3 accepted initial states: one each for Adjust Bottle, Stack Blocks Two, and
  Move Can Pot;
- 3 simulator branches per state: `A`, `A_prime`, and held-pose `A0`;
- 9 simulator references and 9 base-seed BWM outputs;
- 6 additional BWM outputs for a three-seed check on one preselected state;
- 15 unique BWM outputs in total.

## Local checks

The preparation tests do not require a GPU or model weights:

```bash
python3 -m pytest
```

To audit the small demo files bundled with a checked-out BWM repository:

```bash
python3 scripts/audit_official_demo.py \
  --bwm-repo /path/to/boundless-world-model \
  --output artifacts/smoke_test/conversion_validation/official_demo_inventory.json
```

This checks files and alignment metadata only. It does not run inference and
does not validate the missing RoboTwin quaternion-to-BWM Euler correspondence.

## Research boundary

This is an evaluation protocol and trajectory-conditioned diagnostic, not a
new generator, robot controller, proof of model-internal causality, or claim
about general real-world causal understanding.

See `docs/context_and_decisions.md`, `docs/phase_1_plan.md`, and
`docs/official_demo_reproduction.md` before running any experiment.

