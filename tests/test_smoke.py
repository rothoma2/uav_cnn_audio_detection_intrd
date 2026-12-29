from configs.config import Config


def test_binary_classifier_configuration():
    assert Config.NUM_CLASSES == 2
    assert Config.CLASS_NAMES == ["Safe", "Threat"]
