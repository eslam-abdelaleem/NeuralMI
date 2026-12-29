# tests/test_known_answers.py
"""Every function gives the known value of its quantity.

Most data come from a linear Gaussian model that gives the exact value of every quantity in bits
(:class:`neural_mi.generators.LatentGaussian`). The other data come from generators that return the exact value.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.generators import LatentGaussian
from tests.helpers import GAUSSIAN, KSG, quietly


def past(name):
    return [(name, -2), (name, -1)]


# The call of each function and the variables of its quantity I(A; B | C), as pairs of a signal and a step in time.
FUNCTIONS = {
    'mi': (lambda m, **s: nmi.mi(m.x, m.y, **s), [('x', 0)], [('y', 0)], []),
    'mi of windows': (lambda m, **s: nmi.mi(m.x, m.y, window_size=2, **s),
                      [('x', 0), ('x', 1)], [('y', 0), ('y', 1)], []),
    'mi at a lag': (lambda m, **s: nmi.mi(m.x, m.y, lag=2, **s), [('x', 0)], [('y', 2)], []),
    'conditional_mi': (lambda m, **s: nmi.conditional_mi(m.x, m.y, given=m.w, **s), [('x', 0)], [('y', 0)], [('w', 0)]),
    'active_information_storage': (lambda m, **s: nmi.active_information_storage(m.x, history_window=2, **s),
                                   past('x'), [('x', 0)], []),
    'predictive_information': (lambda m, **s: nmi.predictive_information(m.x, history_window=2, **s),
                               past('x'), [('x', 0), ('x', 1)], []),
    'cross_predictive_information': (
        lambda m, **s: nmi.cross_predictive_information(source=m.x, target=m.y, history_window=2, **s),
        past('x'), [('y', 0), ('y', 1)], []),
    'transfer_entropy': (lambda m, **s: nmi.transfer_entropy(source=m.x, target=m.y, history_window=2, **s),
                         past('x'), [('y', 0)], past('y')),
    'transfer_entropy to two steps': (
        lambda m, **s: nmi.transfer_entropy(source=m.x, target=m.y, history_window=2, future_window=2, **s),
        past('x'), [('y', 0), ('y', 1)], past('y')),
    'conditional_transfer_entropy': (
        lambda m, **s: nmi.conditional_transfer_entropy(source=m.x, target=m.y, given=m.w, history_window=2, **s),
        past('x'), [('y', 0)], past('y') + past('w')),
    'instantaneous_exchange': (lambda m, **s: nmi.instantaneous_exchange(m.x, m.y, history_window=2, **s),
                               [('x', 0)], [('y', 0)], past('x') + past('y')),
    'directed_information_rate': (
        lambda m, **s: nmi.directed_information_rate(source=m.x, target=m.y, history_window=2, **s),
        past('x') + [('x', 0)], [('y', 0)], past('y')),
    'mi_rate': (lambda m, **s: nmi.mi_rate(m.x, m.y, history_window=2, half_window_x=1, **s),
                [('x', -1), ('x', 0), ('x', 1)], [('y', 0)], past('y')),
    'custom_quantity': (
        lambda m, **s: nmi.custom_quantity({'x': m.x, 'y': m.y, 'w': m.w},
                                           {'A': [('x', -1)], 'B': [('y', 0)], 'C': [('w', -3)]}, **s),
        [('x', -1)], [('y', 0)], [('w', -3)]),
}


@pytest.fixture(scope='module')
def model():
    """Three series of one latent process and the exact value of every quantity between them."""
    data, oracle = nmi.generators.generate_shared_latent_gaussian(
        n_samples=5000, n_channels={'x': 1, 'y': 1, 'w': 1}, seed=1)
    return SimpleNamespace(**data, exact=oracle.exact)


@pytest.mark.parametrize('settings', [KSG, GAUSSIAN], ids=['ksg', 'gaussian'])
@pytest.mark.parametrize('name', FUNCTIONS)
def test_each_function_gives_the_exact_value(model, name, settings):
    call, a, b, given = FUNCTIONS[name]
    assert call(model, **settings).estimate == pytest.approx(model.exact(a, b, given), rel=0.2, abs=0.03)


@pytest.mark.parametrize('settings', [KSG, GAUSSIAN], ids=['ksg', 'gaussian'])
def test_interaction_information_is_negative_for_three_readouts_of_one_latent(settings):
    """Each signal is the latent with noise of its own, so W says again what X says about Y."""
    readouts = LatentGaussian(Phi=[[0.0]], proj={name: np.ones((1, 1)) for name in 'xyw'}, noise=0.6)
    x, y, w = [('x', 0)], [('y', 0)], [('w', 0)]
    exact = readouts.exact(x + w, y) - readouts.exact(x, y) - readouts.exact(w, y)
    data = readouts.sample(4000, seed=0)
    estimate = nmi.interaction_information(data['x'], data['y'], data['w'], **settings).estimate
    assert exact < -0.2 and estimate == pytest.approx(exact, abs=0.05)


def test_interaction_information_is_positive_for_an_exclusive_or():
    """Neither input alone says anything about the output of an exclusive or. The two inputs together give its bit."""
    inputs, output, exact = nmi.generators.generate_xor_pair(n_samples=3000, noise=0.05, seed=0)
    r = quietly(nmi.interaction_information, inputs[:, :1], output, inputs[:, 1:], **KSG)
    assert exact == pytest.approx(1.0, abs=0.01) and r.estimate == pytest.approx(exact, abs=0.25)


def test_the_two_directions_of_transfer_entropy(model):
    """The index of the direction is the difference of the two values divided by their sum."""
    r = nmi.transfer_entropy(source=model.x, target=model.y, history_window=2, both_directions=True, **GAUSSIAN)
    there, back, index = r.dataframe[['estimate_mean', 'estimate_reverse_mean', 'directionality_index_mean']].iloc[0]
    assert back == pytest.approx(model.exact(past('y'), [('x', 0)], past('x')), abs=0.03)
    assert index == pytest.approx((there - back) / (there + back), abs=1e-6)


def test_the_matrix_of_the_pairs_of_channels(model):
    matrix = nmi.mi(np.hstack([model.x, model.y, model.w]), pairwise=True, **GAUSSIAN).details[0]['estimate_matrix']
    for (i, a), (j, b) in ((p, q) for p in enumerate('xyw') for q in enumerate('xyw') if p[0] < q[0]):
        assert matrix[i, j] == matrix[j, i] == pytest.approx(model.exact([(a, 0)], [(b, 0)]), rel=0.15, abs=0.03)


@pytest.mark.parametrize('settings', [KSG, GAUSSIAN], ids=['ksg', 'gaussian'])
def test_independent_signals_have_no_information(settings):
    """KSG measures a value below 0 in each of the three calls. No call reports one."""
    x, y, w = np.random.default_rng(3).standard_normal((3, 3000, 1))
    for r in (quietly(nmi.mi, x, y, **settings), quietly(nmi.conditional_mi, x, y, given=w, **settings),
              quietly(nmi.transfer_entropy, source=x, target=y, history_window=2, **settings)):
        assert 0 <= r.estimate < 0.03 and (r.repeats['estimate_raw'][0] < 0) == (settings is KSG)


def test_the_estimate_is_largest_at_the_lag_of_the_data():
    x, y, _ = nmi.generators.generate_lagged_pair(n_samples=4000, lag=3, seed=0)
    r = nmi.mi(x, y, lag=list(range(-5, 6)), **KSG)
    assert r.dataframe['lag'][r.dataframe['estimate_mean'].idxmax()] == 3


@pytest.mark.parametrize('settings', [
    *({'estimator': nmi.Estimator(name)} for name in ('infonce', 'smile', 'tuba', 'nwj')),
    {'model': nmi.Model(critic='hybrid', use_variational=True)}],
    ids=['infonce', 'smile', 'tuba', 'nwj', 'a variational hybrid critic'])
def test_a_network_reads_the_information_of_gaussian_rows(settings):
    x, y, exact = nmi.generators.generate_correlated_gaussians(n_samples=3000, n_channels=3, mi=1.5, seed=0)
    r = quietly(nmi.mi, x, y, seed=0, show_progress=False, **settings)
    assert r.estimate == pytest.approx(exact, abs=0.3)


def test_a_network_reads_the_information_of_spike_counts():
    x, y, exact = nmi.generators.generate_spike_pair(n_windows=2000, coding='count', seed=0)
    r = quietly(nmi.mi, nmi.Spikes(x, bin_size=1.0), nmi.Spikes(y, bin_size=1.0), window_size=1.0, seed=0,
                show_progress=False)
    assert r.estimate == pytest.approx(exact, abs=0.25)


def test_a_network_reads_the_information_of_labels():
    x, y, exact = nmi.generators.generate_categorical_pair(n_samples=3000, seed=0)
    r = quietly(nmi.mi, nmi.Categorical(x), nmi.Categorical(y), window_size=1, seed=0, show_progress=False)
    assert r.estimate == pytest.approx(exact, abs=0.2)


def test_a_network_reads_no_transfer_beyond_the_past_of_the_target():
    """The past of X is a copy of the past of Y, so it adds nothing to it. The two terms of the difference train
    separate networks on the same rows."""
    model = LatentGaussian.shared(n_channels={'y': 2}, latent_dim=1, phi=0.95, coupling=3.0, seed=0)
    y = model.sample(3000, seed=0)['y']
    r = quietly(nmi.transfer_entropy, source=y, target=y, history_window=2, seed=0, show_progress=False)
    assert r.dataframe['mi_target_past_target_future_mean'][0] > 0.4 and r.estimate < 0.1


def test_the_correction_removes_the_bias_of_few_samples():
    """The Gaussian estimator reads 0.1 bits too much from 600 rows of 8 channels. ``rigorous=True`` extrapolates the
    estimate to infinite data. The test compares the means over ten data sets."""
    plain, corrected = [], []
    for seed in range(10):
        x, y, exact = nmi.generators.generate_correlated_gaussians(n_samples=600, n_channels=8, mi=1.0, seed=seed)
        plain.append(nmi.mi(x, y, **GAUSSIAN).estimate)
        corrected.append(quietly(nmi.mi, x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4]),
                                 split=nmi.Split(split_method='random'), **GAUSSIAN).estimate)
    assert np.mean(plain) - exact > 0.1 and abs(np.mean(corrected) - exact) < 0.06
