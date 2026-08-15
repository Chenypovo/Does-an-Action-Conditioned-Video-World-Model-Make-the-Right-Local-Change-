# Does an Action-Conditioned Video World Model Make the Right Local Change?

This repository contains a staged smoke test of action-conditioned video world
models under realised absolute end-effector state trajectory conditioning. The
current scope is limited to a nine-example smoke test; it is not a full
evaluation.

## Stage results

### Stage 1: official BWM demo reproduction

#### Provenance

| Component | Pinned value |
| --- | --- |
| Experiment code used for execution | `67f0016d5d6f87b833adbeefe6b54fa6b7450bca` |
| Boundless World Model | `44acfd1b06f35f365f02f7bb2fc5da6beafcd6bc` |
| Python | 3.10.20 |
| PyTorch / CUDA runtime | 2.8.0+cu128 / 12.8 |
| GPU / driver | NVIDIA H800 PCIe 80 GB / 580.82.07 |

All five required model files matched their pinned SHA256 values before
execution. Both repositories were clean at the recorded revisions.

#### Execution results

| Attempt | Status | Valid runtime | Peak allocated | Peak reserved | Output |
| --- | --- | ---: | ---: | ---: | --- |
| `run_001` | operator-interrupted load audit | no | -- | -- | none |
| `run_002` | complete | 94.7486 s | 17.9305 GiB | 22.3965 GiB | `episode0.mp4` |
| `run_003` | complete | 94.5661 s | 17.9305 GiB | 22.3965 GiB | `episode0.mp4` |

`run_001` was retained with exit code 130 after the loader reported four
missing DiT keys and four missing action-encoder keys. A key-level audit found
that these were the unused `text_embedding.*` and `action_embedding.*`
parameters for the configured text-off/`adaln` path. No critical missing or
unexpected key was found. The incomplete profile is not treated as a valid
runtime or memory result.

The two complete outputs each contain 141 frames at 896 x 672 and 24 fps,
encoded as H.264. Each file is 306,005 bytes and has SHA256:

```text
cedb6bb3cd8dc26e900c0efc3a0e726df903702dfdbc98260313404b4aae1f27
```

The files are byte-identical, and their measured runtimes differ by 0.183 s.
The memory values are peaks reported by the PyTorch CUDA allocator; they are
not measurements of total device memory reported by `nvidia-smi`.

#### Interpretation and limitations

The result establishes that the pinned official demo command completes twice
with stable runtime, allocator memory, and byte-identical output on the same
host. It also validates the same-process runtime profiler used for later
experiments. It does not establish visual quality, physical correctness,
cross-host reproducibility, or action-effect consistency. No custom
RoboTwin-conditioned BWM output was generated in this stage.

Matched three-seed evaluation on an accepted RoboTwin state remains
outstanding and will use the same memory and runtime measurements.

#### Evidence and reproduction

- [Stage 1 evidence summary](artifacts/smoke_test/official_demo/SUMMARY.md)
- [Reproduction procedure](docs/official_demo_reproduction.md)
- [Load-key audit](artifacts/smoke_test/official_demo/load_key_gate.json)
- [Repeat comparison](artifacts/smoke_test/official_demo/repeat_comparison.json)
- [Combined execution record](artifacts/smoke_test/official_demo/official_demo_execution_summary.json)
