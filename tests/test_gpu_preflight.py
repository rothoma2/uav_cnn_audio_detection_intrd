import importlib.util
from pathlib import Path


def _load_preflight_module():
    path = Path(__file__).parents[1] / "src" / "gpu_preflight.py"
    spec = importlib.util.spec_from_file_location("gpu_preflight", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gpu_feature_cache_can_be_disabled(tmp_path):
    module = _load_preflight_module()
    result = module.run_gpu_preflight(
        tmp_path / "cache",
        enabled=False,
    )

    assert result.use_feature_cache is False
    assert "disabled" in result.reason
