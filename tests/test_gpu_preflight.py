from src.gpu_preflight import run_gpu_preflight


def test_gpu_feature_cache_can_be_disabled(tmp_path):
    result = run_gpu_preflight(tmp_path / "cache", enabled=False)

    assert result.use_feature_cache is False
    assert "disabled" in result.reason
