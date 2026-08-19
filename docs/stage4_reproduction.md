# Stage 4 reproduction

This procedure verifies the completed Stage 4 smoke test from its preserved
artifacts. It does not regenerate the 15 BWM outputs, rerun SAM2, start a
simulator, load model weights or use a GPU.

The frozen Stage 4 implementation is commit
`58879c14a2b2210d173838f1a9628dd4ae05b2e6`. The helper is maintained on the
current repository branch and checks that the 13 Stage 4 source files still
match the packaging-time manifest.

## One-command run

On the preserved AutoDL instance, the defaults point to the existing Python
environment and Stage 4 evidence:

```bash
cd /path/to/this/repository
bash scripts/reproduce_stage4.sh
```

The command uses CPU-only OpenCV decoding and creates a new timestamped
directory under `/tmp`. It contains:

- `preflight.txt`: resolved paths, project commit and Python version;
- `packages.txt`: packages observed during the run;
- `pytest.log`: the eight Stage 4-specific tests;
- `verification.log`: artifact and video checks;
- `stage4_verification_report.json`: all machine-readable checks;
- `reproduction_summary.json`: the compact result;
- `SHA256SUMS`: hashes for the files above.

The command fails if the checkout is dirty, a frozen source or published
artifact has changed, a preserved artifact is missing, the 15-run plan differs
from nine base outputs plus six matched-seed extras, an MP4 hash differs, a
video cannot decode to 141 frames at 672 x 896 and 24 fps, a track is
incomplete, or a published metric/gate contract differs.

## What is required

The default paths are:

```text
Python:              /root/autodl-tmp/stage3/envs/robotwin-venv/bin/python
Stage 4 artifacts:   /root/autodl-tmp/stage4/artifacts/stage4_bwm_smoke_test
Reproduction report: /root/autodl-tmp/stage4/reproduction/reproduction_report.json
```

The Stage 4 artifact directory must be the preserved completed directory,
including `protocol/`, `runs/`, `metrics/`, `final_attempt_03/`, the input and
generation manifests, and all 15 MP4 outputs. The packaging-time reproduction
report is stored separately and is therefore passed as its own path.

Use explicit paths after copying those artifacts to another machine:

```bash
bash scripts/reproduce_stage4.sh \
  --python /data/envs/stage4/bin/python \
  --stage4-root /data/stage4_bwm_smoke_test \
  --reproduction-report /data/reproduction_report.json \
  --output-dir /data/results/stage4-reproduction
```

The Python environment must be 3.10 and contain NumPy, pytest and OpenCV. A
minimal fresh environment can be prepared with:

```bash
python3.10 -m venv /data/envs/stage4
/data/envs/stage4/bin/python -m pip install --upgrade pip
/data/envs/stage4/bin/python -m pip install -e '.[audit,test]' \
  opencv-python-headless==4.10.0.84
```

No BWM checkout, BWM/Wan weights, SAM2 checkpoint, Stage 3 simulator assets or
CUDA installation is needed. The completed Stage 4 artifact directory is not
published in full because the repository contains only compact evidence and
README GIFs; it must be copied from the preserved experiment storage.

Run `bash scripts/reproduce_stage4.sh --help` for all options. `--skip-tests`
skips only the eight unit tests and never skips artifact or video validation.
`--allow-dirty` is for script development and should not be used for a
reported reproduction.

## Expected result

A successful run ends with output similar to:

```text
8 passed
Stage 4 artifact verification PASSED: 13 checks
Stage 4 reproduction verification PASSED
```

The verification confirms:

- three accepted states and branches A, A′ and A0;
- nine base-seed outputs and six matched-seed extras, all first attempts;
- 15 unique MP4 hashes and 15 successful CPU decodes;
- 15 complete frozen-SAM2 centroid tracks;
- the original 12-check pre-inference gate and its execution-manifest binding;
- provisional three-state metrics, with pairwise non-local preservation kept
  separate from per-branch common drift.

The original pre-inference gate is not rerun. Its `no_pre_gate_bwm_outputs`
check must fail after outputs exist; the immutable passing report and the
expected post-run revalidation are verified instead.

## Published evidence

- [Stage 4 summary](../artifacts/smoke_test/stage4/SUMMARY.md)
- [Execution manifest](../artifacts/smoke_test/stage4/execution_manifest.json)
- [Final manifest](../artifacts/smoke_test/stage4/stage4_final_manifest.json)
- [Metrics report](../artifacts/smoke_test/stage4/metrics_report.json)
- [Centroid tracks](../artifacts/smoke_test/stage4/centroid_tracks.json)
- [Frozen configuration](../configs/stage4_bwm.yaml)

The helper writes only to its new output directory. It does not modify the
repository or the preserved Stage 4 artifact directory.
