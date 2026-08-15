# Official BWM demo — Stage 1 result

## Outcome

The pinned official BWM demo completed successfully twice on 2026-08-15. The
two same-seed outputs are byte-identical. This closes the official-demo
execution gate; it is not a result for the custom RoboTwin-conditioned smoke
test.

## Provenance

- Experiment repository: `67f0016d5d6f87b833adbeefe6b54fa6b7450bca`.
- Boundless World Model repository:
  `44acfd1b06f35f365f02f7bb2fc5da6beafcd6bc`.
- Python 3.10.20, PyTorch 2.8.0+cu128, CUDA runtime 12.8.
- NVIDIA H800 PCIe 80 GB, driver 580.82.07.
- All five model files matched the pinned SHA256 values before execution.
- Both repositories were clean detached worktrees for the executed command.

## Attempt history

`run_001` was deliberately interrupted when the upstream loader printed four
missing DiT keys and four missing action-encoder keys without their names. It
produced no video and is retained as a failed attempt with exit code 130.

The subsequent key-level gate found:

- the four DiT omissions are `text_embedding.*`, unused because text embedding
  is disabled;
- the four action-encoder omissions are `action_embedding.*`, unused by the
  configured `adaln` path;
- all eight required `action_mlp1.*` and `action_mlp2.*` checkpoint keys are
  present;
- no unexpected keys or critical missing keys exist.

`run_002` and `run_003` then completed normally.

## Successful execution measurements

| Measure | `run_002` | `run_003` |
| --- | ---: | ---: |
| Exit code | 0 | 0 |
| Runtime | 94.7486 s | 94.5661 s |
| Peak PyTorch allocated memory | 17.9305 GiB | 17.9305 GiB |
| Peak PyTorch reserved memory | 22.3965 GiB | 22.3965 GiB |
| Frames | 141 | 141 |
| Resolution | 896 x 672 | 896 x 672 |
| Frame rate | 24 fps | 24 fps |
| Codec | H.264 | H.264 |
| File size | 306,005 bytes | 306,005 bytes |

Both videos have SHA256
`cedb6bb3cd8dc26e900c0efc3a0e726df903702dfdbc98260313404b4aae1f27`.
The runtime difference is 0.183 seconds.

## Evidence layout

- `environment/`: commits, model hashes, package lock, Python/CUDA, GPU, RAM,
  and disk evidence.
- `run_001/`: the operator-stopped audit attempt.
- `run_002/` and `run_003/`: full logs, profiler JSON, output metadata, hashes,
  and videos.
- `load_key_gate.json`: exact missing/unexpected-key decision.
- `repeat_comparison.json`: machine-readable repeat comparison.
- `official_demo_execution_summary.json`: combined execution record.

## Limitations and next gate

The videos decode with the recorded structural properties, but this package
does not make a visual-quality judgement. The reusable output-validator code
is also still pending. No custom RoboTwin-conditioned BWM output was generated.
The next stage may now freeze the demonstrated profile and begin the 14-D
conversion and real nine-frame loader integration work.
