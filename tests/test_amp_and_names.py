# tests/test_amp_and_names.py
"""Tests for use_mixed_precision and named variable support."""
from dataclasses import fields

import numpy as np

import neural_mi as nmi
from neural_mi import Model, Training, Output

_MODEL = Model(embedding_dim=4, hidden_dim=16, n_layers=1)
N = 300


def _training(**over):
    """Base training config with per-test overrides (e.g. use_mixed_precision)."""
    return Training(max_epochs=3, learning_rate=1e-3, batch_size=64, patience=2, **over)


class TestAMP:
    """Tests for the use_mixed_precision parameter."""

    def test_use_amp_auto_cpu_completes(self):
        """use_mixed_precision='auto' on CPU runs without error and returns a finite MI."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, dim=2, mi=0.5)
        r = nmi.mi(x, y, model=_MODEL, training=_training(use_mixed_precision='auto'), n_workers=1)
        assert r.mi_estimate is not None
        assert np.isfinite(r.mi_estimate)

    def test_use_amp_false_completes(self):
        """use_mixed_precision=False runs without error on CPU."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, dim=2, mi=0.5)
        r = nmi.mi(x, y, model=_MODEL, training=_training(use_mixed_precision=False), n_workers=1)
        assert np.isfinite(r.mi_estimate)

    def test_use_amp_true_cpu_no_crash(self):
        """use_mixed_precision=True on CPU must not raise (AMP silently no-ops on CPU)."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, dim=2, mi=0.5)
        r = nmi.mi(x, y, model=_MODEL, training=_training(use_mixed_precision=True), n_workers=1)
        assert r.mi_estimate is not None

    def test_use_amp_in_base_params_schema(self):
        """use_mixed_precision is in BASE_PARAMS_SCHEMA with default 'auto'."""
        from neural_mi.defaults import BASE_PARAMS_SCHEMA
        assert 'use_mixed_precision' in BASE_PARAMS_SCHEMA
        assert BASE_PARAMS_SCHEMA['use_mixed_precision']['default'] == 'auto'

    def test_use_amp_is_training_field(self):
        """use_mixed_precision is a field on the Training config with an unset (None) default."""
        f = {f.name: f for f in fields(Training)}
        assert 'use_mixed_precision' in f
        assert f['use_mixed_precision'].default is None  # unset -> schema default 'auto' applies

    def test_use_amp_via_training_dict(self):
        """use_mixed_precision can also be set via a plain training dict without error."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, dim=2, mi=0.5)
        r = nmi.mi(x, y, model=_MODEL, training=nmi.Training(max_epochs=3, batch_size=64, use_mixed_precision=False),
                   n_workers=1)
        assert np.isfinite(r.mi_estimate)

    def test_use_amp_sweep_mode(self):
        """use_mixed_precision='auto' works with a grid."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, dim=2, mi=0.5)
        r = nmi.mi(x, y, sweep_grid={'embedding_dim': [4, 8]}, model=_MODEL, training=_training(use_mixed_precision='auto'),
                   n_workers=1)
        assert r.dataframe is not None


class TestNamedVariables:
    """Tests for the channel names of the records of a signal."""

    def test_no_names_leaves_params_clean(self):
        """Omitting names does not add spurious keys to result.params."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, dim=2, mi=0.5)
        r = nmi.mi(x, y, model=_MODEL, training=_training(), n_workers=1)
        assert 'channel_names_x' not in r.params

    def test_channel_names_of_x_in_pairwise_details_self(self):
        """The channel names of the record of X appear as variable_names_x and variable_names_y in the details of
        the pairs of its channels."""
        x_3ch = np.random.randn(N, 3)
        names = ['alpha', 'mi_weight', 'gamma']
        r = nmi.mi(nmi.Continuous(x_3ch, channel_names=names), pairwise=True, window_size=1, model=_MODEL,
                   training=_training(), n_workers=1)
        assert r.get('variable_names_x') == names
        assert r.get('variable_names_y') == names

    def test_channel_names_fallback_integer_when_omitted(self):
        """Without channel_names, pairwise details contain no variable_names keys."""
        x_3ch = np.random.randn(N, 3)
        r = nmi.mi(x_3ch, pairwise=True, model=_MODEL, training=_training(), n_workers=1)
        # The details should not have variable_names_x injected
        assert 'variable_names_x' not in r.details[0]
        assert 'variable_names_y' not in r.details[0]

    def test_channel_names_are_settings_of_the_records(self):
        """channel_names is a setting of each record of a signal. Output has no channel names."""
        assert all('channel_names' in {f.name for f in fields(cls)}
                   for cls in (nmi.Continuous, nmi.Spikes, nmi.Categorical))
        assert not any(f.name.startswith('channel_names') for f in fields(Output))
