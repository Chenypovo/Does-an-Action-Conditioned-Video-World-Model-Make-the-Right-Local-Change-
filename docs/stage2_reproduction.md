# Stage 2 reproduction

This procedure reproduces the CPU-only RoboTwin-to-BWM conversion and
alignment gate. It validates EEF14 conversion, float32 normalisation,
RGB/state alignment, `4n+1` sequence lengths and nine distinct real history
frames. It does not load BWM weights, use a GPU or generate video.

The frozen Stage 2 implementation is commit
`cbd69b5dce44d51bdacca5b697d128ab73a02848`. The helper below is maintained on
the current repository branch and validates the same frozen data contract.

## One-command run

On the preserved AutoDL instance, the defaults already point to the pinned
Python environment and data:

```bash
cd /path/to/this/repository
bash scripts/reproduce_stage2.sh
```

Each run creates a new timestamped directory under `/tmp`. It contains:

- `preflight.txt`: resolved versions, commits and input paths;
- `packages.txt`: the complete Python package lock observed by the run;
- `pytest.log`: Stage 2-specific unit and integration tests;
- `gate.log`: the real-data validation log;
- `stage2_gate_report.json`: all machine-readable gate evidence;
- `reproduction_summary.json`: the compact run result;
- `SHA256SUMS`: hashes for the files above.

The command fails closed if the checkout is dirty, the Python version is not
3.10, a dependency or input is missing, an input hash differs, the BWM commit
is wrong, the frozen Stage 2 implementation has drifted, a test fails, or any
of the 122 required checks fails.

## Custom paths

Use command-line options on another machine:

```bash
bash scripts/reproduce_stage2.sh \
  --python /data/envs/stage2/bin/python \
  --fixture-dir /data/robotwin-stage2-fixtures \
  --bwm-root /data/boundless-world-model \
  --output-dir /data/results/stage2-reproduction
```

Run `bash scripts/reproduce_stage2.sh --help` for all options. `--skip-tests`
skips only the 47 Stage 2-specific tests; it never skips the 122-check
real-data gate. `--allow-dirty` exists only for development and should not be
used for a reported reproduction.

## Fresh-machine preparation

### 1. Project environment

Use Python 3.10 and install the repository's pinned audit/test dependencies:

```bash
git clone https://github.com/Chenypovo/Does-an-Action-Conditioned-Video-World-Model-Make-the-Right-Local-Change-.git
cd Does-an-Action-Conditioned-Video-World-Model-Make-the-Right-Local-Change-

python3.10 -m venv /data/envs/stage2
/data/envs/stage2/bin/python -m pip install --upgrade pip
/data/envs/stage2/bin/python -m pip install -e '.[audit,test]'
```

No CUDA, model checkpoint or BWM/Wan weight download is required.

### 2. Pinned BWM demo assets

The small MP4, Parquet and `stat.json` inputs are tracked by the official BWM
repository:

```bash
git clone https://github.com/boundless-large-model/boundless-world-model.git \
  /data/boundless-world-model
git -C /data/boundless-world-model checkout \
  44acfd1b06f35f365f02f7bb2fc5da6beafcd6bc
```

The reproduction script requires exactly episodes 40, 41 and 42 under
`demo/adjust_bottle/` and checks every MP4, Parquet and statistics-file hash.

### 3. Pinned RoboTwin HDF5 fixtures

Download the official Adjust Bottle Clean-50 archive at dataset revision
`c15cc97be71e35244b6605d2d84c187f8565cc4d` (298,659,710 bytes), then extract
only three episodes:

```bash
mkdir -p /data/robotwin-download /data/robotwin-stage2-fixtures

curl --fail --location --retry 3 \
  --output /data/robotwin-download/aloha-agilex_clean_50.zip \
  'https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/c15cc97be71e35244b6605d2d84c187f8565cc4d/dataset/adjust_bottle/aloha-agilex_clean_50.zip?download=true'

unzip -j \
  /data/robotwin-download/aloha-agilex_clean_50.zip \
  aloha-agilex_clean_50/data/episode40.hdf5 \
  aloha-agilex_clean_50/data/episode41.hdf5 \
  aloha-agilex_clean_50/data/episode42.hdf5 \
  -d /data/robotwin-stage2-fixtures
```

Expected fixture hashes:

```text
a872ec1d6dc3b3b29a9ec707dbb968582e2d01eada2c7f37faef0a4c73722c12  episode40.hdf5
3724e586fdd07da0754c0848f850b00bc7f8575c51a20a855c1fdd67b4cbe70c  episode41.hdf5
97e4c841b6eaded301725c9100ce6d3b821d6746024c523e60f8760ea2768619  episode42.hdf5
```

The script verifies these hashes before decoding any video.

## Expected result

A successful run ends with output similar to:

```text
47 passed
Stage 2 gate PASSED: 122 required checks
Stage 2 reproduction PASSED
```

The published run validated 436 paired frames across episodes 40, 41 and 42.
All 6,104 raw EEF14 values and all 6,104 normalised values matched the
independent BWM targets exactly after float32 conversion. RGB/state offset 0
was uniquely best for all three episodes.

The original Stage 2 checkout reported 84 tests because that count included
the earlier Stage 1 test files as well. The helper intentionally runs the 47
tests owned by the four Stage 2 modules, then separately runs the definitive
122-check real-data gate.

## Published evidence

- [Stage 2 summary](../artifacts/smoke_test/conversion_validation/SUMMARY.md)
- [Published gate report](../artifacts/smoke_test/conversion_validation/stage2_gate_report.json)
- [Frozen configuration](../configs/smoke_test.yaml)

Do not write a reproduction run over the published report. The helper rejects
output directories inside the repository so that evidence and source remain
separate.
