# Official BWM demo reproduction design

Status: **planned, not yet executed**. This document is not evidence that the
demo works.

## Pinned inputs

- BWM source: `44acfd1b06f35f365f02f7bb2fc5da6beafcd6bc`.
- BWM model repository revision:
  `738a8d3c008e637b8b1b18d5e98a82f6de9c04aa`.
- BWM checkpoint: `step-12000.safetensors`, 10,051,484,872 bytes, SHA256
  `75f863b9474d6e74934db45bb85728fef0adece3d123c667b78349bdade9c7f3`.
- Wan base repository revision:
  `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`.
- Candidate environment: Python 3.10.20, PyTorch 2.8.0,
  torchvision 0.23.0, torchaudio 2.8.0, CUDA 12.8, and
  `diffsynth==2.0.11`.

All file-level hashes and sizes available without downloading weights are in
`artifacts/smoke_test/upstream_manifest.json`.

## Upstream command path

The pinned README instructs users to copy `scripts/local.example.sh`, set
machine-local paths, and run `bash scripts/infer_example.sh`. To avoid editing
the pinned checkout, the first run will provide the same variables directly:

```bash
cd /path/to/boundless-world-model

CUDA_VISIBLE_DEVICES=0 \
LOCAL_CONFIG=/dev/null \
CONFIG_PATH=configs/infer/infer.yaml \
PATH=/path/to/python-3.10-environment/bin:$PATH \
PYTHON_BIN=/path/to/bwm-robotwin-smoke/scripts/profiled_python.py \
BWM_PROFILE_OUTPUT=/data/runs/bwm_official_demo/run_001/cuda_profile.json \
MODEL_PATHS=/data/models/Wan2.2-TI2V-5B \
CKPT_PATH=/data/checkpoints/BLM/step-12000.safetensors \
DATASET_BASE_PATH=demo \
DATASET_METADATA_PATH=demo/demo.jsonl \
ACTION_STAT_PATH=demo/stat.json \
OUTPUT_PATH=/data/runs/bwm_official_demo/run_001/outputs \
MAX_SAMPLES=1 \
bash scripts/infer_example.sh
```

This is the first planned experiment command. It must not be presented as the
final reproduction command until it succeeds on the pinned environment and a
clean checkout with a saved log.

## Pre-run gates

1. Verify the checked-out source commit and all downloaded SHA256 values.
2. Save OS, Python, package lock, PyTorch, CUDA, driver, GPU, system RAM, and
   free-disk evidence.
3. Require one NVIDIA A800/A100/H800-class 80 GB GPU, about 120 GB system RAM,
   and at least 150--200 GB free data disk.
4. Record the exact resolved config before constructing the pipeline.
5. Capture the two `strict=False` load summaries and fail the run if critical
   DiT or action-encoder keys are missing or unexpected.
6. Use `scripts/profiled_python.py` through the upstream `PYTHON_BIN` hook so
   the pinned `scripts/infer.py` runs in the profiler's Python process. Reset
   and record `torch.cuda.max_memory_allocated()` and
   `torch.cuda.max_memory_reserved()`, synchronized wall-clock runtime, output
   to `cuda_profile.json`. The profiler is CPU-mock tested but is not
   GPU-validated evidence until this exact command succeeds on the target host.
   Its memory values cover the PyTorch CUDA allocator, not total device memory
   reported by `nvidia-smi`.
7. Repeat the same sample and base seed once after the first successful run,
   using separate `run_001` and `run_002` output/log directories so that
   `episode0.mp4` is never overwritten.
8. Pending follow-up work: validate output frame count, fps, resolution, and
   SHA256. These checks are not implemented by the CUDA profiler.

## Official behaviour to preserve in this run

- Use the bundled `demo/demo.jsonl`, videos, Parquet files, and `demo/stat.json`.
- Use unmodified `configs/infer/infer.yaml`: 896 x 672, 57-frame chunks,
  9 history slots, 50 sampling steps, bf16, output 24 fps, and base seed 42.
  The pinned code increments the generation seed by the zero-based window
  index, so 141 effective frames use seeds 42/43/44 and 149 frames use
  42/43/44/45.
- Do not introduce the custom RoboTwin converter or nine-real-frame loader in
  this run.

## Static findings that the GPU run must clarify

- The three bundled source videos are 640 x 480 at 30 fps with 143, 150, and
  143 frames. The GitHub inference config writes output at 24 fps.
- The first autoregressive window starts with one real video frame and builds
  all nine history slots from that frame. This is acceptable only for the
  unmodified official demo; it does not satisfy the research protocol.
- Metadata declares an inclusive `end_frame`, but the pinned video loader's
  full-clip count treats that value as exclusive while the action loader uses
  `end-start+1`. The official entry point asks the video loader for only one
  frame, so the demo's first-frame input is unaffected; the custom real-history
  loader must correct and test this mismatch.
- The public source uses `strict=False` for both DiT and action-encoder loads.
- The output length is floored to `4n+1`; the effective lengths for the three
  public examples are 141, 149, and 141 frames.
- GitHub and Hugging Face disagree on resolution, fps, and frame count. The
  smoke-test configuration remains unfrozen until the official run is
  inspected and one coherent profile is selected.

## Resource estimate before approval

- BWM checkpoint: about 10.05 GB decimal.
- Wan diffusion shards plus VAE required by the text-off path: about 22.82 GB
  decimal; the official full Wan repository is larger because it also includes
  text assets.
- Plan for roughly 35--45 GB of model downloads and at least 150--200 GB total
  working space including caches, environment, assets, and outputs.
- Initial paid reservation: 2--4 hours on one 80 GB A800/A100/H800-class GPU.
  The [official AutoDL price page](https://autodl.com/) observed on 2026-08-14
  listed A800 80 GB at CNY 4.98/hour and H800 80 GB at CNY 8.88/hour. That is
  approximately CNY 9.96--19.92 for A800 or CNY 17.76--35.52 for H800 before
  storage and any membership discount. The static audit estimate is 3--8
  minutes per rollout after warm-up, but the first session includes setup and
  debugging. Recheck price, host RAM, disk, and inventory at rental time.
