# tests/test_data_check_routes.py
"""Every route through run() runs the data check on the rows that reach the estimator.

The report on the rows (analysis.estimate._warn_small_sample) says how many rows reach
the estimator and warns when they are few. It used to skip a processor grid in a sweep, which windowed
inside each task, and transfer entropy on every route. Each route now reaches
it, and a processor grid reaches it once per setting, with that setting's rows.
"""
import warnings

import numpy as np
import pytest

import neural_mi as nmi

# The module of the report on the rows, whose function every route calls.
import neural_mi.analysis.estimate as check_module

RNG = np.random.default_rng(0)
X = (np.cumsum(RNG.standard_normal((1200, 2)), axis=0) * 0.1).astype(np.float32)
Y = (X + RNG.standard_normal((1200, 2))).astype(np.float32)
W = (X[:, :1] + RNG.standard_normal((1200, 1))).astype(np.float32)
QUICK = dict(training=nmi.Training(n_epochs=1), show_progress=False, seed=0, n_workers=1)


@pytest.fixture
def checked(monkeypatch):
    """The (count, unit) of every data check the call runs."""
    seen = []
    original = check_module._warn_small_sample

    def spy(n_samples, unit, *args, **kwargs):
        seen.append((n_samples, unit))
        return original(n_samples, unit, *args, **kwargs)

    monkeypatch.setattr(check_module, '_warn_small_sample', spy)
    return seen


def _quietly(call):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return call()


@pytest.mark.parametrize('mode, config', [('estimate', {}), ('lag', {'lag': [0, 2]}),
                                          ('conditional', {})])
def test_a_grid_of_windows_checks_the_rows_of_each_window(checked, mode, config):
    grid = {'window_size': [5, 10], 'run_id': [0]}
    if mode == 'conditional':
        _quietly(lambda: nmi.conditional_mi(nmi.Continuous(X), nmi.Continuous(Y), given=nmi.Continuous(W),
                                            sweep_grid=grid, **QUICK))
    else:
        _quietly(lambda: nmi.mi(nmi.Continuous(X), nmi.Continuous(Y), sweep_grid=grid, **config, **QUICK))
    # A list of lags prepares every window at every lag.
    counts = [n for n, _ in checked]
    assert len(counts) == (4 if mode == 'lag' else 2) and counts[0] > counts[1] > 0


@pytest.mark.parametrize('route', ['series', 'records'])
def test_transfer_entropy_checks_the_histories_it_trains_on(checked, route):
    if route == 'records':
        _quietly(lambda: nmi.transfer_entropy(source=nmi.Continuous(X), target=nmi.Continuous(Y), history_window=3,
                                              **QUICK))
    else:
        _quietly(lambda: nmi.transfer_entropy(source=X, target=Y, history_window=3, **QUICK))
    # Three steps of each past and one of Y's future: one history per step but the first three, on
    # every route. Records put the signals on a grid of rows one step wide, one row per sample.
    assert checked == [(len(X) - 3, 'samples')]
