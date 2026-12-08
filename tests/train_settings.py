"""The settings of a training run, for the tests that drive the Trainer itself (plan T-02)."""
from neural_mi.defaults import base_settings


def train_settings(**overrides):
    """The mapping that ``Trainer.train`` reads: the defaults of the schema with ``overrides``."""
    return base_settings(overrides)
