import torch

from configs.config import Config
from src.model import get_model


def test_binary_classifier_configuration():
    assert Config.NUM_CLASSES == 2
    assert Config.CLASS_NAMES == ["Safe", "Threat"]


def test_custom_cnn_forward_shape():
    model = get_model("custom_cnn")
    sample = torch.randn(2, Config.INPUT_CHANNELS, Config.N_MELS, 87)

    output = model(sample)

    assert output.shape == (2, Config.NUM_CLASSES)
