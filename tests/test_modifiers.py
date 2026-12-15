"""The modifiers apply wherever they have a meaning.

Every analysis makes its estimates through one function (``estimate.estimates``). The rigorous correction, the
grid and a quantity of several terms therefore reach the lag and the pairs as they reach a single estimate.
A lag moves X against Y and W, and a pair keeps W whole.
"""
import warnings
from collections import OrderedDict

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.analysis.analyses import produce
from neural_mi.analysis.quantity import QUANTITIES
from neural_mi.data.plan import RowPlan, resolve_stream

_FAST = dict(model=nmi.Model(embedding_dim=4, hidden_dim=8), training=nmi.Training(max_epochs=2, batch_size=64),
             window_size=1, seed=0, show_progress=False, verbose=False)


@pytest.fixture(scope='module')
def streams():
    """Three continuous streams and the resolved parameters of a call that reads them."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    n = 300
    x = rng.standard_normal((n, 2)).astype(np.float32)
    w = rng.standard_normal((n, 1)).astype(np.float32)
    y = (np.roll(x, 2, axis=0) + 0.5 * w + 0.5 * rng.standard_normal((n, 2))).astype(np.float32)
    params = dict(nmi.conditional_mi(x, y, given=w, **_FAST).settings)
    return x, w, y, params


def _plan(x, w, y, params):
    # The engine hands the producer the plan of the records of the three streams (data.plan.Stream).
    window = {'window_size': _FAST['window_size']}
    return RowPlan(OrderedDict((name, resolve_stream(data, None, 'continuous', window))
                               for name, data in (('x', x), ('w', w), ('y', y))))


def _rows(mode, plan, params, grid=None, **ctx):
    produced = produce(mode, plan, params, grid,
                       ctx={'rigorous': None, 'quantity': QUANTITIES['conditional_mi'], **ctx},
                       to_bits=False, n_workers=1)
    return produced['rows']


def test_a_lag_moves_x_against_y_and_w(streams):
    """Each lag of a list is the call on the streams with X moved against Y and W by that lag."""
    x, w, y, _ = streams
    lagged = nmi.conditional_mi(x, y, given=w, lag=[0, 2], **_FAST)
    assert lagged.repeats['lag'].tolist() == [0, 2]
    by_hand = nmi.conditional_mi(x[:-2], y[2:], given=w[2:], **_FAST)
    as_they_are = nmi.conditional_mi(x, y, given=w, **_FAST)
    assert lagged.repeats['estimate_raw'].iloc[0] == pytest.approx(as_they_are.repeats['estimate_raw'].iloc[0], rel=1e-9)
    assert lagged.repeats['estimate_raw'].iloc[1] == pytest.approx(by_hand.repeats['estimate_raw'].iloc[0], rel=1e-9)


def test_a_pair_keeps_w_whole(streams):
    x, w, y, params = streams
    [pair] = _rows('pairwise', _plan(x, w, y, params), params, pairs=[(0, 1)])
    [by_hand] = _rows('estimate', _plan(x[:, [0]], w, y[:, [1]], params), params)
    assert (pair['channel_x'], pair['channel_y']) == (0, 1)
    assert pair['estimate_raw'] == pytest.approx(by_hand['estimate_raw'], rel=1e-9)


def test_every_lag_has_its_own_ladder(streams):
    """Each lag is a configuration of the result with a ladder of its own."""
    import warnings
    x, _, y, _ = streams
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(x, y, lag=[0, 1], rigorous=nmi.Rigorous(n_chunks=[1, 2], min_fit_points=2), **_FAST)
    assert result.repeats['lag'].tolist() == [0, 1]
    assert all(c in result.repeats.columns for c in ('is_reliable', 'estimate_error'))
    assert sorted(result.details) == [0, 1]
    assert all(len(result.details[c]['trainings']) == 3 for c in (0, 1))


def test_the_number_of_networks_multiplies_every_part_of_a_call():
    """One corrected estimate trains 55 networks, a corrected conditional MI trains 110 and 21 corrected lags
    train 55 each. The runs of a permutation test count, and the grid of dimensionality that the reference
    fit chooses makes its number a lower bound. The number of each configuration counts its own terms and pairs."""
    from neural_mi.analysis.analyses import networks_of
    assert networks_of('estimate', None, {}, rigorous={}) == ([55], True)
    assert networks_of('estimate', None, {}, rigorous={}, n_terms=2) == ([110], True)
    assert networks_of('estimate', {'lag': list(range(-10, 11))}, {}, rigorous={}) == ([55] * 21, True)
    assert networks_of('estimate', None, {}, rigorous={'n_chunks': range(1, 4)}, both_directions=True,
                       n_terms=2) == ([24], True)
    assert networks_of('estimate', {'repeat_id': [0, 1]}, {}, n_permutations=10) == ([22], True)
    assert networks_of('pairwise', None, {}, n_pairs=6) == ([6], True)
    assert networks_of('dimensionality', None, {}) == ([4], False)
    assert networks_of('estimate', {'history_window': [0, 2], 'repeat_id': [0, 1]}, {}, n_terms=[1, 2]) == ([2, 4], True)
    assert networks_of('pairwise', {'lag': [0, 2]}, {}, n_pairs=[3, 6]) == ([3, 6], True)


def test_a_call_warns_above_warn_networks_above_and_runs():
    x = np.random.default_rng(0).standard_normal((200, 2)).astype(np.float32)
    with pytest.warns(UserWarning, match=r"This call trains 3 networks, more than mi\(warn_networks_above=2\)\."):
        result = nmi.mi(x, x, n_repeats=3, warn_networks_above=2, **_FAST)
    assert len(result.repeats) == 3


def test_the_record_holds_the_threshold_of_the_call():
    x = np.random.default_rng(0).standard_normal((200, 2))
    result = nmi.mi(x, x + np.random.default_rng(1).standard_normal((200, 2)), warn_networks_above=50,
                    estimator=nmi.Estimator('gaussian'), show_progress=False)
    assert result.settings['warn_networks_above'] == 50


def test_warn_networks_above_is_a_positive_int():
    with pytest.raises(ValueError, match=r"warn_networks_above=... must be a whole number of at least 1. It is 0."):
        nmi.mi(np.zeros((50, 2)), np.zeros((50, 2)), warn_networks_above=0)


@pytest.fixture(scope='module')
def corrected():
    """A lag analysis and a pairwise analysis, each with the rigorous correction."""
    import warnings
    rng = np.random.default_rng(1)
    x = rng.standard_normal((400, 2)).astype(np.float32)
    y = (np.roll(x, 1, axis=0) + 0.5 * rng.standard_normal((400, 2))).astype(np.float32)
    ladder = nmi.Rigorous(n_chunks=[1, 2], min_fit_points=2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lag = nmi.mi(x, y, lag=[0, 1], rigorous=ladder, **_FAST)
        pairs = nmi.mi(x, pairwise=[(0, 1)], rigorous=ladder, **_FAST)
    return lag, pairs


def test_a_corrected_lag_draws_the_half_width_of_each_fit(corrected, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    import neural_mi.results as results_module
    lag, _ = corrected
    assert lag.settings.get('rigorous') is True
    # The tiny fits of the fixture resolve nothing, so the half-widths are set here.
    lag.dataframe['estimate_error'] = [0.01, 0.02]
    seen = {}
    monkeypatch.setattr(results_module, 'plot_sweep_curve', lambda frame, **kwargs: seen.update(kwargs))
    lag.plot(show=False)
    assert seen['std_col'] == 'estimate_error' and seen['param_col'] == 'lag'


def test_a_corrected_pair_writes_the_half_width_of_its_fit(corrected, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    from neural_mi.visualize import plot as plot_module
    _, pairs = corrected
    pairs.dataframe['estimate_error'] = [0.05]
    seen = {}
    real = plot_module._heatmap

    def spy(ax, values, **kwargs):
        seen['errors'] = kwargs.get('errors')
        return real(ax, values, **kwargs)

    monkeypatch.setattr(plot_module, '_heatmap', spy)
    pairs.plot(show=False)
    assert seen['errors'].shape == (2, 2) and seen['errors'][0, 1] == pytest.approx(0.05)


@pytest.mark.parametrize('estimator', ['ksg', 'gaussian'])
def test_an_estimator_that_trains_nothing_adds_no_network(estimator):
    """The count of the networks keeps the configurations whose estimator trains one. A grid of a trained and an
    untrained estimator counts the trained configuration alone."""
    x = np.random.default_rng(0).standard_normal((300, 2)).astype(np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(x[:, :1], x[:, 1:], n_repeats=3, warn_networks_above=2, estimator=nmi.Estimator(estimator),
               seed=0, show_progress=False)
    assert not [w for w in caught if 'networks' in str(w.message)]
    with pytest.warns(UserWarning, match=r"This call trains 3 networks, more than mi\(warn_networks_above=2\)\."):
        nmi.mi(x[:, :1], x[:, 1:], n_repeats=3, warn_networks_above=2,
               sweep_grid={'estimator': ['infonce', estimator]}, **_FAST)
