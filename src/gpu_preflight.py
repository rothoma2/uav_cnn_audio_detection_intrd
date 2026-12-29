"""GPU capability checks used to select the accelerated data path."""

from dataclasses import dataclass
from pathlib import Path
import shutil

@dataclass(frozen=True)
class GPUPreflight:
    """Result of the host checks for the cached feature path."""

    use_feature_cache: bool
    reason: str
    device_name: str = "none"
    free_gpu_mb: int = 0
    free_cache_gb: float = 0.0


def run_gpu_preflight(
    cache_dir: Path,
    *,
    enabled: bool = True,
    minimum_cache_free_gb: float = 1.0,
) -> GPUPreflight:
    """Check whether this host can use the optimized feature-cache path.

    The cache path is selected only when CUDA is available. CPU and MPS runs
    retain the original on-demand librosa pipeline.
    """
    if not enabled:
        return GPUPreflight(False, "disabled by configuration")

    try:
        import torch
    except ImportError:
        return GPUPreflight(False, "PyTorch is not installed")

    if not torch.cuda.is_available():
        return GPUPreflight(False, "CUDA is not available")

    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        device_name = torch.cuda.get_device_name(0)
    except RuntimeError as error:
        return GPUPreflight(False, f"CUDA preflight failed: {error}")

    cache_parent = cache_dir if cache_dir.exists() else cache_dir.parent
    try:
        free_cache_gb = shutil.disk_usage(cache_parent).free / (1024**3)
    except OSError as error:
        return GPUPreflight(False, f"cache disk check failed: {error}")

    if free_cache_gb < minimum_cache_free_gb:
        return GPUPreflight(
            False,
            "insufficient disk space for the feature cache",
            device_name=device_name,
            free_gpu_mb=free_bytes // (1024**2),
            free_cache_gb=free_cache_gb,
        )

    return GPUPreflight(
        True,
        "CUDA host supports cached feature batches",
        device_name=device_name,
        free_gpu_mb=free_bytes // (1024**2),
        free_cache_gb=free_cache_gb,
    )
