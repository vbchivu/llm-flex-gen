import pytest
from src.config_loader import load_config
from src.generator import generate_once


def test_smoke_cpu_or_gpu():
    cfg = load_config("config.yaml")
    # force CPU for CI if needed:
    # cfg["runtime"]["device_preference"] = "cpu"
    text = generate_once(cfg, "Say 'OK' and nothing else.")
    assert isinstance(text, str)
    assert len(text) > 0
