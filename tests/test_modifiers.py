"""The modifiers apply wherever they have a meaning.

Every analysis makes its estimates through one function (``estimate.estimate_steps``). The rigorous correction, the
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


def _rows(analysis, plan, params, grid=None, **ctx):
    ctx = {'rigorous': None, 'quantity': QUANTITIES['conditional_mi'], **ctx}
    [produced] = produce(analysis, [(plan, params, grid, ctx)], to_bits=False, n_workers=1)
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
    # A trial of a permutation test runs one direction of transfer entropy.
    assert networks_of('estimate', None, {}, n_permutations=10, both_directions=True, n_terms=2) == ([24], True)
    assert networks_of('pairwise', None, {}, n_pairs=6) == ([6], True)
    assert networks_of('dimensionality', None, {}) == ([4], False)
    # Without a signal Y the default split draws 5 divisions of the channels of X, or as many as the channels have.
    assert networks_of('dimensionality', None, {}, has_y=False, n_channels=8) == ([20], False)
    assert networks_of('dimensionality', None, {}, has_y=False, n_channels=3) == ([12], False)
    assert networks_of('estimate', {'history_window': [0, 2], 'repeat_id': [0, 1]}, {}, n_terms=[1, 2]) == ([2, 4], True)
    assert networks_of('pairwise', {'lag': [0, 2]}, {}, n_pairs=[3, 6]) == ([3, 6], True)


@pytest.mark.parametrize('settings, has_y, n_channels, splits', [
    ({}, True, 8, 1),                                        # with `y` the two views are X and Y
    ({}, False, 8, 5),                                       # the default number of random splits
    ({'n_channel_splits': 3}, False, 8, 3),
    ({}, False, 3, 3),                                       # 3 channels divide in 3 ways
    ({'n_channel_splits': 10}, False, 4, 3),                 # 4 channels divide in 3 ways
    ({}, False, 2, 1),
    ({'channel_split_method': 'spatial'}, False, 8, 1),
    ({'channel_split_method': 'lagged'}, False, 8, 1),
    ({'first_side_channels': [0, 1, 2]}, False, 8, 1),
])
def test_dimensionality_counts_the_networks_of_every_split(settings, has_y, n_channels, splits):
    """One estimate of dimensionality() trains ``n_restarts`` networks at the reference dimension and at every value
    of ``embedding_dims``, for every split of the channels that it fits."""
    from neural_mi.analysis.analyses import analysis_settings, networks_of
    from neural_mi.analysis.dimensionality import n_splits
    assert n_splits(analysis_settings('dimensionality', settings), has_y, n_channels) == splits
    given = {'embedding_dims': [1, 2, 3], 'reference_dim': 16, 'n_restarts': 2, **settings}
    assert networks_of('dimensionality', None, given, has_y=has_y, n_channels=n_channels) == ([2 * 4 * splits], True)
    assert networks_of('dimensionality', None, {**given, 'embedding_dims': 'auto'}, has_y=has_y,
                       n_channels=n_channels) == ([2 * splits], False)
    # The reference fit can run a second time at a larger dimension that the call chooses.
    assert networks_of('dimensionality', None, {**given, 'reference_dim': 'auto'}, has_y=has_y,
                       n_channels=n_channels) == ([2 * 4 * splits], False)


def _announced_and_trained(monkeypatch, call):
    """The lines of the log of ``call`` and the number of the networks that it trains."""
    import logging
    from neural_mi.analysis import task as task_module
    trained, lines = [], []
    train = task_module._train

    def counting(task, *args, **kwargs):
        # A task that only times training steps trains no network of the result.
        if not task.time_steps:
            trained.append(1)
        return train(task, *args, **kwargs)

    monkeypatch.setattr(task_module, '_train', counting)
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    nmi.logger.addHandler(handler)
    nmi.set_verbosity('info')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            call()
    finally:
        nmi.set_verbosity('warning')
        nmi.logger.removeHandler(handler)
    return lines, len(trained)


@pytest.mark.parametrize('kind, settings, announced', [
    ('rows of 8 channels', {}, 15),
    ('rows of 8 channels', {'n_channel_splits': 3}, 9),
    ('rows of 3 channels', {}, 9),
    ('rows of 4 channels', {'n_channel_splits': 10}, 9),
    ('rows of 8 channels', {'channel_split_method': 'spatial'}, 3),
    ('rows of 8 channels', {'first_side_channels': [0, 1, 2]}, 3),
    ('rows of 8 channels with y', {}, 3),
    ('spike times of 4 trains', {'window_size': 0.3}, 9),
    ('record of 4 channels', {'window_size': 0.3}, 9),
    ('images of 6 channels', {}, 15),
])
def test_dimensionality_announces_the_networks_that_it_trains(monkeypatch, kind, settings, announced):
    """The announced number is the number of the networks that the call trains, for each split of the channels and
    for each kind of signal."""
    rng = np.random.default_rng(0)
    t = np.arange(0, 60, 0.01)
    x = {'rows of 8 channels': lambda: rng.normal(size=(300, 8)).astype(np.float32),
         'rows of 8 channels with y': lambda: rng.normal(size=(300, 8)).astype(np.float32),
         'rows of 3 channels': lambda: rng.normal(size=(300, 3)).astype(np.float32),
         'rows of 4 channels': lambda: rng.normal(size=(300, 4)).astype(np.float32),
         'spike times of 4 trains': lambda: nmi.Spikes([np.sort(rng.uniform(0, 60, 600)) for _ in range(4)],
                                                       bin_size=0.05),
         'record of 4 channels': lambda: nmi.Continuous(np.sin(t)[:, None] + 0.1 * rng.normal(size=(len(t), 4)),
                                                        timestamps=t),
         'images of 6 channels': lambda: rng.normal(size=(300, 6, 4, 4)).astype(np.float32)}[kind]()
    y = rng.normal(size=(300, 3)).astype(np.float32) if kind.endswith('with y') else None
    lines, trained = _announced_and_trained(monkeypatch, lambda: nmi.dimensionality(
        x, y, embedding_dims=[1, 2], reference_dim=4, n_restarts=1, n_workers=1, seed=0,
        model=nmi.Model(hidden_dim=8), training=nmi.Training(max_epochs=1, batch_size=64), show_progress=False,
        **settings))
    assert f"This call trains {announced} networks." in lines
    assert trained == announced


@pytest.mark.parametrize('settings, announced', [
    ({}, 6), ({'both_directions': True}, 8), ({'both_directions': True, 'n_repeats': 2}, 16),
    ({'both_directions': True, 'pairwise': True}, 32), ({'both_directions': True, 'lag': [0, 1]}, 16),
    ({'both_directions': True, 'sweep_grid': {'hidden_dim': [4, 8]}}, 16),
    ({'both_directions': True, 'rigorous': nmi.Rigorous(n_chunks=[1, 2], min_fit_points=2)}, 24),
], ids=lambda value: ', '.join(value) or 'one direction' if isinstance(value, dict) else None)
def test_transfer_entropy_announces_the_networks_of_its_permutation_test(monkeypatch, settings, announced):
    """Each trial of the test estimates the direction from the source to the target, also in a call that estimates
    both directions. The announced number is the number of the networks that the call trains, and the announced cost
    of the test is the cost of this direction."""
    x, y = np.random.default_rng(0).standard_normal((2, 200, 2)).astype(np.float32)
    lines, trained = _announced_and_trained(monkeypatch, lambda: nmi.transfer_entropy(
        source=x, target=y, history_window=1, permutation=nmi.Permutation(n_permutations=2, warn_permutations_below=1),
        model=nmi.Model(hidden_dim=8, embedding_dim=2), training=nmi.Training(max_epochs=1, batch_size=64), n_workers=1,
        seed=0, show_progress=False, **settings))
    assert trained == announced and f"This call trains {announced} networks." in lines
    [cost] = [line for line in lines if 'Each permutation reruns' in line]
    assert ('the direction from `source` to `target`' in cost and 'costs 2 times the estimate of this direction' in cost
            if 'both_directions' in settings else 'the whole call' in cost and 'costs 2 times the call itself' in cost)


@pytest.mark.parametrize('function, settings, announced, cost', [
    (nmi.mi, {'lag': [0, 1]}, 9, 'Each permutation reruns the whole call with all 2 configurations of sweep_grid. The '
                                 'test costs 2 times the call itself.'),
    (nmi.transfer_entropy, {'history_window': 1, 'both_directions': True}, 8,
     'Each permutation reruns the direction from the first channel of each pair to the second. The test costs 2 times '
     'the estimate of this direction.'),
], ids=['two lags', 'both directions'])
def test_the_pairs_of_one_recording_announce_the_networks_of_their_permutation_test(monkeypatch, function, settings,
                                                                                    announced, cost):
    """A recording of two channels has one pair at the lag 0 and one pair for each order at another lag. Each of these
    three estimates trains a network for its value and one for each of the two trials. A transfer entropy trains two
    networks for each direction and for each trial. Its cost names the two channels of a pair."""
    x = np.random.default_rng(0).standard_normal((200, 2)).astype(np.float32)
    lines, trained = _announced_and_trained(monkeypatch, lambda: function(
        x, pairwise=True, permutation=nmi.Permutation(n_permutations=2, warn_permutations_below=1),
        model=nmi.Model(hidden_dim=8, embedding_dim=2), training=nmi.Training(max_epochs=1, batch_size=64), n_workers=1,
        seed=0, show_progress=False, **settings))
    assert trained == announced and f"This call trains {announced} networks." in lines
    assert cost in lines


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
