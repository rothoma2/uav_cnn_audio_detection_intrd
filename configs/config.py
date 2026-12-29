"""
SudarshanChakra - Configuration Module
Defense-Grade Acoustic UAV Threat Detection System

All system parameters centralized for operational deployment.
"""

import os
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


class Config:
    """Central configuration for the acoustic threat detection system."""

    PROJECT_ROOT = Path(
        os.environ.get("UAV_PROJECT_ROOT", Path(__file__).parent.parent)
    )
    DATA_DIR = Path(os.environ.get("UAV_DATA_DIR", PROJECT_ROOT / "data"))
    OUTPUT_DIR = Path(os.environ.get("UAV_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
    MODEL_DIR = OUTPUT_DIR / "models"
    PLOTS_DIR = OUTPUT_DIR / "plots"
    LOGS_DIR = OUTPUT_DIR / "logs"
    FEATURE_CACHE_DIR = Path(
        os.environ.get("UAV_FEATURE_CACHE_DIR", DATA_DIR / "feature_cache")
    )

    DATASET_REPO_URL = os.environ.get(
        "UAV_DATASET_URL",
        "https://github.com/saraalemadi/DroneAudioDataset.git",
    )
    DATASET_NAME = os.environ.get("UAV_DATASET_NAME", "DroneAudioDataset")

    SAMPLE_RATE = 22050
    DURATION = 2.0
    N_SAMPLES = int(SAMPLE_RATE * DURATION)

    N_FFT = 2048
    HOP_LENGTH = 512
    N_MELS = 128
    F_MIN = 20
    F_MAX = 8000

    MODEL_TYPE = "custom_cnn"
    INPUT_CHANNELS = 1
    NUM_CLASSES = 2
    DROPOUT_RATE = 0.5

    BATCH_SIZE = _env_int("UAV_BATCH_SIZE", 32)
    NUM_EPOCHS = _env_int("UAV_NUM_EPOCHS", 50)
    LEARNING_RATE = _env_float("UAV_LEARNING_RATE", 1e-4)
    WEIGHT_DECAY = 1e-5

    EARLY_STOPPING_PATIENCE = 10
    EARLY_STOPPING_MIN_DELTA = 1e-4

    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15

    THREAT_CONFIDENCE_THRESHOLD = 0.4

    CLASS_NAMES = ["Safe", "Threat"]
    SAFE_LABEL = 0
    THREAT_LABEL = 1

    RANDOM_SEED = _env_int("UAV_RANDOM_SEED", 42)
    NUM_WORKERS = _env_int("UAV_NUM_WORKERS", 4)
    PIN_MEMORY = _env_bool("UAV_PIN_MEMORY", True)
    ENABLE_GPU_FEATURE_CACHE = _env_bool("UAV_ENABLE_GPU_FEATURE_CACHE", True)
    FEATURE_CACHE_MIN_FREE_GB = _env_float(
        "UAV_FEATURE_CACHE_MIN_FREE_GB", 1.0
    )

    @classmethod
    def create_directories(cls):
        """Create all necessary project directories."""
        directories = [
            cls.DATA_DIR,
            cls.OUTPUT_DIR,
            cls.MODEL_DIR,
            cls.PLOTS_DIR,
            cls.LOGS_DIR,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_device(cls):
        """Get the best available compute device."""
        import torch

        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @classmethod
    def print_config(cls):
        """Display current configuration."""
        print("\n" + "=" * 60)
        print("SUDARSHANchakra - SYSTEM CONFIGURATION")
        print("=" * 60)
        print(f"Sample Rate:      {cls.SAMPLE_RATE} Hz")
        print(f"Duration:         {cls.DURATION} s")
        print(f"Mel Bins:         {cls.N_MELS}")
        print(f"Frequency Range:  {cls.F_MIN}-{cls.F_MAX} Hz")
        print(f"Batch Size:       {cls.BATCH_SIZE}")
        print(f"Epochs:           {cls.NUM_EPOCHS}")
        print(f"Learning Rate:    {cls.LEARNING_RATE}")
        print(f"Workers:          {cls.NUM_WORKERS}")
        print(f"Device:           {cls.get_device()}")
        print("=" * 60 + "\n")
