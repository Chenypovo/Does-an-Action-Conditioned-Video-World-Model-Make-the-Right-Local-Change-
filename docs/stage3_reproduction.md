# Stage 3 reproduction

This procedure reproduces the simulator-only Stage 3 hard gate, state
screening and reference generation. It performs five independent repeats for
each of the three frozen tasks, selects one accepted simulator state per task
using simulator evidence only, then independently generates the nine
`A`/`A_prime`/`A0` references.

It never imports or runs custom BWM inference and never runs Wan2.2.

The frozen Stage 3 implementation is commit
`82b3c33a61ca77ec3fc29aed35902305e90ff913`. The helper is maintained on the
current repository branch and verifies the Stage 3 source files against the
published manifest before starting.

## One-command run

On the preserved AutoDL Stage 3 instance, the defaults point to the pinned
Python environment, RoboTwin checkout, assets, Vulkan configuration and BWM
normalisation statistics:

```bash
cd /path/to/this/repository
bash scripts/reproduce_stage3.sh
```

This is a long GPU simulator run. Run the same command inside a persistent
`screen` session if the SSH connection may close:

```bash
screen -S stage3-reproduction
bash scripts/reproduce_stage3.sh
```

The default output is a new timestamped directory under
`/root/autodl-tmp/stage3/artifacts/`. The helper refuses a non-empty output
directory and never writes over the accepted `attempt_09_shared_command_replay`
evidence.

Each run records:

- `preflight.txt`, `packages.txt`, `nvidia-smi.txt` and
  `vulkan-summary.txt` for the environment;
- `pytest.log` for the Stage 3-specific tests;
- `gate.log`, `screen.log` and `generate.log` for the three frozen phases;
- all raw simulator sidecars, rejected candidates and process logs produced by
  the workflow;
- `reproducibility_gate.json`, `accepted_states.json` and
  `stage3_manifest.json`;
- `reproduction_summary.json` and `SHA256SUMS` for the compact result.

The command fails closed if the checkout is dirty, a frozen Stage 3 source
hash differs, Python or an input is missing, RoboTwin is at the wrong commit,
the patched SAPIEN/MPLib runtime differs, the GPU/driver/Vulkan/CUDA
environment differs, free space is below 8 GiB, any test fails, the 15-repeat
gate fails, the accepted states differ from the published selection, or the
nine-reference contract fails.

## Custom paths

Use options only to point to an equivalent pinned installation and a new empty
output directory:

```bash
bash scripts/reproduce_stage3.sh \
  --python /data/envs/robotwin/bin/python \
  --robotwin-root /data/RoboTwin \
  --stat-json /data/boundless-world-model/demo/stat.json \
  --output-dir /data/results/stage3-reproduction
```

Run `bash scripts/reproduce_stage3.sh --help` for all options. `--skip-tests`
skips only the local Stage 3 pytest preflight; it does not skip the simulator
reproducibility gate. `--allow-dirty` is for development only and must not be
used for a reported reproduction. `--min-free-gib` may raise the storage
guard; values below the 8 GiB safety floor are rejected.

## Pinned runtime and assets

The strict reproduction matches the accepted AutoDL runtime:

- RoboTwin commit `cffb78057724c6899fbae7b71ec4cfb249fbc225`;
- RoboTwin asset revision `b5230d8b4c348769f0c2402b73c88852f093b011`;
- Python 3.10.20 with `environment/stage3_requirements.txt`;
- NVIDIA GeForce RTX 3080 Ti, driver 580.76.05 and CUDA 12.8;
- the pinned NVIDIA Vulkan ICD and the recorded SAPIEN/MPLib runtime patch;
- BWM `demo/stat.json` SHA256
  `77bd14fad80f855a28bb6767e379aac44660a1a588568ed0a2f8f2806a68c06c`.

The required RoboTwin object archive is approximately 3.74 GB and the
embodiment archive is approximately 220 MB. The helper does not download or
modify these assets. A fresh machine must prepare them from the revisions and
hashes in `configs/stage3_simulator.yaml` before running the command. Switching
GPU, downloading more than 10 GB or expanding storage remains a separately
approved infrastructure action.

The published Stage 3 artifacts occupy several gigabytes. Keep at least the
default 8 GiB free before starting, retain every rejection and failure, and do
not delete or overwrite the published result to make room.

## Frozen execution order

The helper calls the existing workflow without changing its protocol:

```text
gate -> screen -> generate
```

1. `gate` runs five independent common-prefix repeats for each task and must
   pass 15/15 repeats.
2. `screen` uses seeds 0-49 and the frozen first-seed/first-candidate rule. It
   cannot run unless the gate passed.
3. `generate` independently regenerates `A`, `A_prime` and `A0` for each
   accepted state and validates synchronised 141-frame references.

`A0` holds both EEF poses and gripper states from `t_b`; it is not a zero
14-D vector. The saved BWM-facing state remains the realised absolute EEF
state trajectory conditioning, not the low-level command log.

## Expected result

A successful reproduction must select the same frozen cases:

| Task | Seed | Candidate |
| --- | ---: | --- |
| Adjust Bottle | 0 | `lift_00` |
| Stack Blocks Two | 0 | `contact_nearmiss_01` |
| Move Can Pot | 0 | `direction_d08_p00` |

It must then produce exactly nine unique references, each with 141 aligned
frames, nine real consecutive history frames, raw actor-ID masks, EEF14 state,
actor poses, contacts and command logs. A successful run ends with:

```text
Stage 3 reproduction PASSED
Evidence directory: ...
Final manifest: .../stage3_manifest.json
```

If the same rendering or simulator hang occurs twice, the frozen workflow
stops and preserves its logs. Do not weaken the gate, expand the seed range or
silently rerun under a changed protocol.

## Published evidence

- [Accepted states](../artifacts/smoke_test/stage3/accepted_states.json)
- [Reproducibility gate](../artifacts/smoke_test/stage3/reproducibility_gate.json)
- [Reference manifest](../artifacts/smoke_test/stage3/stage3_manifest.json)
- [Frozen configuration](../configs/stage3_simulator.yaml)

The published manifest SHA256 is
`281c26b9b1695504245ca989eb66bc51f2af9619b87e18235277e68ef03bb965`.
The helper verifies implementation and simulator reproducibility on the pinned
runtime; it does not claim cross-GPU bit-exact rendering.
