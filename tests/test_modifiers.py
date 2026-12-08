"""The modifiers apply wherever they have a meaning (step E-08 of the plan).

Every analysis makes its estimates through one function (``modes.estimates``). The rigorous correction, the
grid and a quantity of several terms therefore reach the lag and the pairs as they reach a single estimate.
A lag moves X against Y and W, and a pair keeps W whole (plan/part2/established/e08_lag_and_pairs_of_a_difference.py).
"""
from collections import OrderedDict

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.analysis.modes import produce
from neural_mi.analysis.quantity import QUANTITIES
from neural_mi.data.plan import RowPlan, resolve_stream
from neural_mi.defaults import rigorous_settings

_FAST = dict(model=nmi.Model(embedding_dim=4, hidden_dim=8), training=nmi.Training(n_epochs=2, batch_size=64),
             processing=nmi.Processing(x='continuous', x_params={'window_size': 1}),
             seed=0, show_progress=False, verbose=False)


@pytest.fixture(scope='module')
def streams():
    """Three continuous streams and the resolved parameters of a call that reads them."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    n = 300
    x = rng.standard_normal((n, 2)).astype(np.float32)
    w = rng.standard_normal((n, 1)).astype(np.float32)
    y = (np.roll(x, 2, axis=0) + 0.5 * w + 0.5 * rng.standard_normal((n, 2))).astype(np.float32)
    params = dict(nmi.run(x, y, mode='conditional', conditional=nmi.Conditional(w_data=w), **_FAST)
                  .params['base_params'])
    return x, w, y, params


def _plan(x, w, y, params):
    window = params['processor_params_x']
    return RowPlan(OrderedDict((name, resolve_stream(data, None, 'continuous', window))
                               for name, data in (('x', x), ('w', w), ('y', y))))


def _rows(mode, plan, params, grid=None, **ctx):
    produced = produce(mode, plan, None, None, params, grid,
                       ctx={'rigorous': None, 'quantity': QUANTITIES['conditional'], **ctx},
                       to_bits=False, n_workers=1)
    return produced['rows']


def test_a_lag_moves_x_against_y_and_w(streams):
    x, w, y, params = streams
    lagged = _rows('lag', _plan(x, w, y, params), params, lag_range=[0, 2])
    assert [row['lag'] for row in lagged] == [0, 2]
    by_hand = _rows('conditional', _plan(x[:-2], w[2:], y[2:], params), params)
    as_they_are = _rows('conditional', _plan(x, w, y, params), params)
    assert lagged[0]['mi_raw'] == pytest.approx(as_they_are[0]['mi_raw'], rel=1e-9)
    assert lagged[1]['mi_raw'] == pytest.approx(by_hand[0]['mi_raw'], rel=1e-9)


def test_a_pair_keeps_w_whole(streams):
    x, w, y, params = streams
    [pair] = _rows('pairwise', _plan(x, w, y, params), params, pairs=[(0, 1)])
    [by_hand] = _rows('conditional', _plan(x[:, [0]], w, y[:, [1]], params), params)
    assert (pair['ch_x'], pair['ch_y']) == (0, 1)
    assert pair['mi_raw'] == pytest.approx(by_hand['mi_raw'], rel=1e-9)


def test_every_lag_has_its_own_ladder(streams):
    x, w, y, params = streams
    settings = rigorous_settings({'gamma_range': [1, 2], 'min_gamma_points': 2})
    with pytest.warns(UserWarning):
        produced = produce('lag', _plan(x, w, y, params), None, None, params, None,
                           ctx={'rigorous': settings, 'quantity': QUANTITIES['mi'], 'lag_range': [0, 1]},
                           to_bits=False, n_workers=1)
    assert [row['lag'] for row in produced['rows']] == [0, 1]
    assert all('is_reliable' in row and 'mi_error' in row for row in produced['rows'])
    trainings = produced['details'][0]['trainings']
    assert sorted(set(trainings['lag'])) == [0, 1] and len(trainings) == 2 * 3
    # Each lag of the configuration has its own half-width of the fit.
    assert set(produced['row_scalars']) == {(0, 0), (1, 0)}
