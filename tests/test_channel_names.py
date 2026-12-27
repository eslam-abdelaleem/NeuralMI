# tests/test_channel_names.py
"""The channel names of the records of a signal and of a result of pairs."""
from dataclasses import fields

import numpy as np

import neural_mi as nmi
from neural_mi import Model, Training, Output

_MODEL = Model(embedding_dim=4, hidden_dim=16, n_layers=1)
N = 300


def _training(**over):
    """Base training config with per-test overrides (e.g. use_mixed_precision)."""
    return Training(max_epochs=3, learning_rate=1e-3, batch_size=64, patience=2, **over)


class TestNamedVariables:
    """Tests for the channel names of the records of a signal."""

    def test_no_names_leaves_params_clean(self):
        """Omitting names does not add spurious keys to result.settings."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, n_channels=2, mi=0.5)
        r = nmi.mi(x, y, model=_MODEL, training=_training(), n_workers=1)
        assert 'channel_names_x' not in r.settings

    def test_channel_names_of_x_in_pairwise_details_self(self):
        """The channel names of the record of X appear as channel_names_x and channel_names_y in the details of
        the pairs of its channels."""
        x_3ch = np.random.randn(N, 3)
        names = ['alpha', 'mi_weight', 'gamma']
        r = nmi.mi(nmi.Continuous(x_3ch, channel_names=names), pairwise=True, window_size=1, model=_MODEL,
                   training=_training(), n_workers=1)
        assert r.get('channel_names_x') == names
        assert r.get('channel_names_y') == names

    def test_channel_names_fallback_integer_when_omitted(self):
        """Without channel_names, pairwise details contain no channel_names keys."""
        x_3ch = np.random.randn(N, 3)
        r = nmi.mi(x_3ch, pairwise=True, model=_MODEL, training=_training(), n_workers=1)
        # The details have no channel_names_x
        assert 'channel_names_x' not in r.details[0]
        assert 'channel_names_y' not in r.details[0]

    def test_channel_names_are_settings_of_the_records(self):
        """channel_names is a setting of each record of a signal. Output has no channel names."""
        assert all('channel_names' in {f.name for f in fields(cls)}
                   for cls in (nmi.Continuous, nmi.Spikes, nmi.Categorical))
        assert not any(f.name.startswith('channel_names') for f in fields(Output))
