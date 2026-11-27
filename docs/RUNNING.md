# Setup and running

## Requirements

- WSL2 or Linux
- Python 3.11
- `uv`
- NVIDIA GPU and a compatible Windows/Linux driver for GPU execution
- AMdataset checked out beside this project

Expected layout:

```text
3d-defect-detection/
├── AMdataset/
│   ├── dataset/
│   └── Augmented_data/
├── study3_data/
│   ├── defected/
│   └── no_defected/
└── resnet50-reproduction/
```

The image data and pretrained/downloaded weights are not included in the
repository.

Before running validation or training, obtain the three fixed split CSV files
using the source URLs and SHA-256 checks in `data/README.md`. The CSV files are
intentionally not redistributed by this repository.

## Environment

The completed experiments used Python 3.11.18, TensorFlow 2.21.0, Keras
3.15.1, NumPy 2.4.6, h5py 3.14.0, Matplotlib 3.11.2, and an RTX 3060 6 GB.

One reproducible `uv` setup is:

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python \
  "tensorflow[and-cuda]==2.21.0" \
  "numpy==2.4.6" "h5py==3.14.0" "matplotlib==3.11.2"
export VENV_DIR="$PWD/.venv"
```

The local completed project used a sibling `../.venv`; `scripts/run_gpu.sh`
supports either arrangement through `VENV_DIR`. It assembles
`LD_LIBRARY_PATH` from the NVIDIA wheels in the selected environment and does
not install packages.

## Preflight checks

```bash
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh verify_gpu.py
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh validate_manifest.py
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh smoke_test.py
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh study_two_smoke_test.py
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh study_three_smoke_test.py
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh partial_finetune_smoke_test.py
```

The Study Two and Study Three smoke tests verify the frozen and partial branches, expected
trainable parameters, conv5 weight updates, frozen-layer stability, and frozen
BatchNormalization state.

## Single run

Example Study One Adam run:

```bash
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh train.py \
  --study one --protocol reproduction --optimizer adam \
  --learning-rate 0.001 --seed 42 --epochs 50 --batch-size 30 \
  --run-name A1-adam-seed42
```

Add `--resume` only when the matching run directory contains a valid
`training_backup`. The trainer will not silently overwrite a completed run.

## Completed pipelines

```bash
# Study One A, B, and paired C0/C1
./scripts/run_stage_a.sh
./scripts/run_stage_b.sh
./scripts/run_stage_c.sh

# Study Two all 12 runs
./scripts/run_study_two.sh

# Study Three all 12 runs
./scripts/run_study_three.sh
```

The pipelines are sequential, skip completed runs, resume interrupted runs
when recovery state exists, and stop on the first failure. They do not prevent
Windows sleep.

To start the Study Two pipeline in tmux on a fresh output directory:

```bash
./scripts/launch_study_two_tmux.sh
tmux attach -t resnet50-studytwo
```

Study Three uses the corresponding launcher and session:

```bash
./scripts/launch_study_three_tmux.sh
tmux attach -t resnet50-studythree
```

## Evaluation and analysis

`evaluate.py` is the independent Study One evaluator:

```bash
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh evaluate.py \
  --protocol official_frozen \
  --weights runs/B1-official-frozen-seed42/best-val-loss.weights.h5 \
  --output-dir runs/B1-official-frozen-seed42/independent-evaluation
```

Aggregate reports can be regenerated from the retained local run directories:

```bash
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh analysis/summarize_stage_a.py
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh analysis/summarize_stage_b.py
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh analysis/summarize_stage_c.py
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh analysis/summarize_study_two.py
VENV_DIR="$PWD/.venv" ./scripts/run_gpu.sh analysis/summarize_study_three.py
```

These commands are not required to inspect the committed aggregate CSV files
and figures.

