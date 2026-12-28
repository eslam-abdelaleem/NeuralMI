# tests/helpers.py
"""The settings, the data and the small functions that several test files use."""
import warnings

import numpy as np

import neural_mi as nmi

# A small network that trains for three epochs. Its estimate is far below the information. The tests that use it compare
# two calls or read the form of a result.
FAST = dict(model=nmi.Model(embedding_dim=4, hidden_dim=16, n_layers=1),
            training=nmi.Training(max_epochs=3, batch_size=64), device='cpu', seed=0, show_progress=False)
# Two estimators that train no network and take a few milliseconds.
KSG = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)
GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False)


def quietly(call, *args, **kwargs):
    """The result of ``call``. Its warnings are not shown."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return call(*args, **kwargs)


def with_warnings(call, *args, **kwargs):
    """The result of ``call`` and the texts of its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = call(*args, **kwargs)
    return result, [str(w.message) for w in caught]


def noisy_copy(n=1000, n_channels=2, noise=1.0, seed=0):
    """Two arrays of independent rows. Y is X with Gaussian noise."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, n_channels))
    return x, x + noise * rng.standard_normal((n, n_channels))


def spike_trains(n_neurons=2, duration=60.0, rate=5.0, seed=0):
    """Spike times of independent neurons that fire at random times."""
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(0, duration, int(rate * duration))) for _ in range(n_neurons)]
