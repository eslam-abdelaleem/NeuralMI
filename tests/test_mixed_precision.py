# tests/test_mixed_precision.py
"""The setting `Training(use_mixed_precision=...)`."""
from dataclasses import fields

import numpy as np

import neural_mi as nmi
from neural_mi import Model, Training

_MODEL = Model(embedding_dim=4, hidden_dim=16, n_layers=1)
N = 300


def _training(**over):
    """Base training config with per-test overrides (e.g. use_mixed_precision)."""
    return Training(max_epochs=3, learning_rate=1e-3, batch_size=64, patience=2, **over)


class TestMixedPrecision:
    """Tests for the use_mixed_precision parameter."""

    def test_mixed_precision_auto_on_the_cpu_completes(self):
        """use_mixed_precision='auto' on CPU runs without error and returns a finite MI."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, n_channels=2, mi=0.5)
        r = nmi.mi(x, y, model=_MODEL, training=_training(use_mixed_precision='auto'), n_workers=1)
        assert r.estimate is not None
        assert np.isfinite(r.estimate)

    def test_mixed_precision_off_completes(self):
        """use_mixed_precision=False runs without error on CPU."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, n_channels=2, mi=0.5)
        r = nmi.mi(x, y, model=_MODEL, training=_training(use_mixed_precision=False), n_workers=1)
        assert np.isfinite(r.estimate)

    def test_mixed_precision_on_the_cpu_runs(self):
        """use_mixed_precision=True on CPU must not raise (AMP silently no-ops on CPU)."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, n_channels=2, mi=0.5)
        r = nmi.mi(x, y, model=_MODEL, training=_training(use_mixed_precision=True), n_workers=1)
        assert r.estimate is not None

    def test_mixed_precision_is_in_the_schema(self):
        """use_mixed_precision is in BASE_PARAMS_SCHEMA with default 'auto'."""
        from neural_mi.defaults import BASE_PARAMS_SCHEMA
        assert 'use_mixed_precision' in BASE_PARAMS_SCHEMA
        assert BASE_PARAMS_SCHEMA['use_mixed_precision']['default'] == 'auto'

    def test_mixed_precision_is_a_setting_of_training(self):
        """use_mixed_precision is a field on the Training config with an unset (None) default."""
        f = {f.name: f for f in fields(Training)}
        assert 'use_mixed_precision' in f
        assert f['use_mixed_precision'].default is None  # unset -> schema default 'auto' applies

    def test_mixed_precision_reaches_the_settings_of_the_call(self):
        """use_mixed_precision can also be set via a plain training dict without error."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, n_channels=2, mi=0.5)
        r = nmi.mi(x, y, model=_MODEL, training=nmi.Training(max_epochs=3, batch_size=64, use_mixed_precision=False),
                   n_workers=1)
        assert np.isfinite(r.estimate)

    def test_mixed_precision_with_a_grid(self):
        """use_mixed_precision='auto' works with a grid."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, n_channels=2, mi=0.5)
        r = nmi.mi(x, y, sweep_grid={'embedding_dim': [4, 8]}, model=_MODEL, training=_training(use_mixed_precision='auto'),
                   n_workers=1)
        assert r.dataframe is not None
