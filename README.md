# SUDARSHANchakra - Acoustic UAV Threat Detection System

> Named after the divine discus weapon of Lord Vishnu, this system serves as a protective guardian against aerial threats.

A production-grade deep learning system for detecting drone/UAV acoustic signatures using Mel-Spectrogram analysis and Convolutional Neural Networks.

## Mission

Develop an acoustic surveillance system for ground-based defense units that can:
- Listen to environmental audio in real-time
- Detect the specific acoustic signature of drone propellers
- Classify audio as **Threat (Drone)** or **Safe (Background)**

## Features

- **Audio-to-Vision Pipeline**: Converts raw audio waveforms to Mel-Spectrograms for CNN analysis
- **Custom CNN Architecture**: 4-layer network optimized for acoustic pattern recognition
- **Defense-Grade Metrics**: Prioritizes Recall (minimizing missed threats) over Precision
- **Production Ready**: Modular Python package with inference API
- **Auto-Ingestion**: Automatically downloads and prepares the DroneAudioDataset

## Project Structure

```
SudarshanChakra/
├── configs/
│   └── config.py           # Central configuration parameters
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py   # Auto-clone dataset from GitHub
│   ├── data_loader.py      # PyTorch Dataset & DataLoader
│   ├── model.py            # CNN architectures
│   ├── train.py            # Training pipeline with early stopping
│   └── inference.py        # Real-time threat detection
├── outputs/
│   ├── models/             # Saved model checkpoints
│   ├── plots/              # Confusion matrix, training curves
│   └── logs/               # Training reports (JSON)
├── data/                   # Auto-downloaded dataset
├── main.py                 # Main entry point
├── pyproject.toml           # Poetry project and dependency metadata
└── README.md
```

## Quick Start

### 1. Setup Environment

The project uses Poetry for dependency and package management. Install Poetry,
then create the project environment and install the development dependencies:

```bash
poetry install --with dev,gpu
```

Run commands inside the managed environment with `poetry run`.

```bash
# Show the current configuration
poetry run python main.py --config
```

### 2. Train the Model

```bash
# Complete pipeline: download data -> train -> evaluate
poetry run python main.py --train
```

This will:
1. Clone the DroneAudioDataset from GitHub
2. Print the dataset directory structure
3. Auto-discover Drone/Background audio paths
4. Train the CNN with early stopping
5. Generate confusion matrix and training plots
6. Save the best model to `outputs/models/best_model.pth`

### 3. Run Inference

```bash
# Analyze a single audio file
poetry run python main.py --detect path/to/audio.wav

# With custom threshold (lower = more sensitive)
poetry run python main.py --detect recording.wav --threshold 0.3

# Run demo on sample data
poetry run python main.py --demo
```

## Configuration

Edit `configs/config.py` to modify system parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SAMPLE_RATE` | 22050 Hz | Audio sampling rate |
| `DURATION` | 2.0 s | Analysis window |
| `N_MELS` | 128 | Mel frequency bins |
| `BATCH_SIZE` | 32 | Training batch size |
| `LEARNING_RATE` | 1e-4 | Adam optimizer LR |
| `THREAT_CONFIDENCE_THRESHOLD` | 0.4 | Detection sensitivity |

## Dataset

**Source**: [DroneAudioDataset by Sara Al-Emadi](https://github.com/saraalemadi/DroneAudioDataset)

The system automatically:
1. Clones the repository to `data/DroneAudioDataset/`
2. Scans for `Binary_Drone_Audio` folder structure
3. Discovers Drone and Background/Unknown audio directories
4. Validates WAV file integrity

## Model Architecture

### DroneDetectorCNN (Default)

```
Input: Mel-Spectrogram (1, 128, 87)
    ↓



## GPU-Optimized Feature Loading

On CUDA hosts, training performs a preflight check and, when there is enough
free disk space, precomputes the Mel-spectrograms into
`data/feature_cache/`. The cached tensors are reused across epochs, avoiding
repeated audio decoding and `librosa` transforms. CPU and MPS hosts, or hosts
where the cache check fails, automatically retain the original on-demand
pipeline.

The optimized path can be controlled with environment variables:

- `UAV_ENABLE_GPU_FEATURE_CACHE=false` disables the optimized path.
- `UAV_FEATURE_CACHE_DIR=/path/to/cache` changes the cache location.
- `UAV_FEATURE_CACHE_MIN_FREE_GB=1` sets the required free disk space.

The first run pays the one-time feature-cache build cost; subsequent epochs
should be substantially faster. Cache keys include the audio-file metadata and
transform parameters, so stale features are not reused.

## Bootstrap and Dependency Timing

The GPU.ai bootstrap script logs timings before training starts. Look for these lines in the job log:

- `timing dataset_clone_seconds=...`
- `timing dependency_install_seconds=...`
- `timing cuda_validation_seconds=...`
- `timing pre_training_seconds=...`
- `training_started`

The dependency timing covers `poetry check` and `poetry install --without gpu`; the GPU image's preinstalled CUDA/PyTorch stack is intentionally preserved. The pre-training timing is the total bootstrap time from process start until the training command is launched.

For a local, verbose bootstrap diagnostic:

```bash
BOOTSTRAP_REPO_DIR="$PWD" \
  bash -x scripts/gpuai_bootstrap.sh 2>&1 | tee bootstrap-debug.log
```

For a GPU.ai run, stream and save the submitter output, then extract the timing markers:

```bash
python3 scripts/submit_gpuai_training_job.py \
  --epochs 1 --batch-size 2 --workers 0 \
  --wait --download-outputs artifacts/gpuai-smoke \
  2>&1 | tee gpuai-smoke.log

rg "timing|training_started|Device:" gpuai-smoke.log
```

The submitter prints the selected GPU, candidate prices, job ID, and streamed bootstrap logs. This makes capacity wait, dataset download, dependency installation, and training startup distinguishable.
