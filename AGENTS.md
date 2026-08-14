# Repository operating rules

This repository contains the BWM x RoboTwin experiment. Do not put experiment
code in `/Users/starrystark/research note track`.

## Authority order

Resolve conflicts in this order and record the decision in
`docs/context_and_decisions.md`:

1. the professor's latest checkpoint email;
2. `docs/进展.md` in the track repository;
3. the final research-note PDF;
4. `action_and_task_audit.md`, `bwm_feasibility.md`, and `related_work.md`;
5. `research_note_v1.md` (history only).

## Current scope

- Run only the nine-example smoke test: three accepted simulator states, with
  branches `A`, `A_prime`, and `A0` for each state.
- Produce nine base-seed BWM outputs and six additional outputs for a matched
  three-seed check on one state: 15 unique BWM outputs in total.
- Do not run Wan2.2, the full evaluation, a 40-state/120-rollout experiment,
  60 repeated-seed rollouts, or a bootstrap hypothesis test.
- Select accepted states from simulator evidence only, before viewing custom
  BWM outputs.

## Terminology and hard gates

- Call the BWM condition a `realised absolute EEF state trajectory
  conditioning`; do not call it a low-level control command.
- `A0` holds both EEF poses and gripper states from `t_b`; it is not a zero
  14-D vector.
- Call label swapping a `permutation control`, not a physical counterfactual
  baseline.
- Do not generate custom RoboTwin-conditioned BWM outputs until the 14-D
  conversion, normalisation, frame alignment, and real nine-frame history
  tests pass.
- Keep pairwise non-local preservation and common-drift preservation separate.

## Evidence and Git safety

- Preserve raw actor-ID masks, actor mappings, centroid tracks, object poses,
  EEF/gripper states, contacts, commands, timings, hashes, and rejection logs.
- Never claim a command is reproducible until it has run successfully from a
  clean checkout and its log is saved.
- Do not commit weights, tokens, keys, `.env` files, large caches, or
  unnecessary raw frames.
- Do not push, change branches, rent compute, or download more than about
  10 GB without explicit user approval. Show the proposed files and diff
  before any push.
- Record failures and negative results; do not expand the sample to improve the
  result.

