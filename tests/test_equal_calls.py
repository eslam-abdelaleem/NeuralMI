# tests/test_equal_calls.py
"""Two calls that ask for the same thing give the same number.

Each pair of calls has the same seed. Their results agree in every digit, or up to the rounding of the processor where
the tests say so.
"""
import numpy as np
import pandas as pd
import pytest
import torch

import neural_mi as nmi
from tests.helpers import FAST, KSG, noisy_copy, quietly, spike_trains

X, Y = noisy_copy(n=600, n_channels=1)
W = np.random.default_rng(5).standard_normal((600, 1))


def estimate(call, *args, **kwargs):
    return quietly(call, *args, **{**FAST, **kwargs}).estimate


@pytest.fixture(scope='module')
def plain():
    return estimate(nmi.mi, X, Y)


@pytest.fixture(scope='module')
def windows_of_four():
    return estimate(nmi.mi, X, Y, window_size=4)


class TestTwoWaysToWriteOneCall:
    def test_the_same_seed(self, plain):
        assert estimate(nmi.mi, X, Y) == plain
        assert estimate(nmi.mi, X, Y, seed=1) != plain

    def test_the_first_of_several_repeats(self, plain):
        r = quietly(nmi.mi, X, Y, n_repeats=2, **FAST)
        assert r.repeats['estimate'][0] == plain and r.repeats['estimate'][1] != plain

    def test_windows_of_one_sample(self, plain):
        assert estimate(nmi.mi, X, Y, window_size=1) == plain

    def test_bits_and_nats(self, plain):
        assert estimate(nmi.mi, X, Y, output=nmi.Output(units='nats')) == pytest.approx(plain * np.log(2), rel=1e-6)

    def test_a_lag_of_zero(self, windows_of_four):
        assert estimate(nmi.mi, X, Y, window_size=4, lag=[0]) == windows_of_four

    def test_the_pair_of_two_channels(self, plain):
        assert estimate(nmi.mi, np.hstack([X, Y]), pairwise=True) == plain

    def test_a_grid_and_one_call_for_each_value(self, windows_of_four):
        grid = quietly(nmi.mi, X, Y, sweep_grid={'window_size': [2, 4]}, **FAST).dataframe
        assert list(grid['estimate_mean']) == [estimate(nmi.mi, X, Y, window_size=2), windows_of_four]

    def test_a_grid_over_the_network_and_one_call_for_each_value(self):
        grid = quietly(nmi.mi, X, Y, sweep_grid={'embedding_dim': [2, 3]}, **FAST).dataframe
        alone = [estimate(nmi.mi, X, Y, model=nmi.Model(embedding_dim=k, hidden_dim=16, n_layers=1)) for k in (2, 3)]
        assert list(grid['estimate_mean']) == alone

    def test_a_list_of_history_windows_and_one_call_for_each_value(self):
        rows = quietly(nmi.active_information_storage, X, history_window=[1, 2], **FAST).dataframe
        assert list(rows['estimate_mean']) == [estimate(nmi.active_information_storage, X, history_window=k)
                                               for k in (1, 2)]

    @pytest.mark.parametrize('call', [
        lambda **s: nmi.instantaneous_exchange(X, Y, **s), lambda **s: nmi.mi_rate(X, Y, half_window_x=0, **s),
        lambda **s: nmi.directed_information_rate(source=X, target=Y, **s)], ids=['exchange', 'mi_rate', 'directed'])
    def test_a_rate_without_a_history(self, plain, call):
        assert estimate(call, history_window=0) == plain

    def test_conditional_mi_and_the_custom_quantity(self):
        spec = {'A': [('x', 0)], 'B': [('y', 0)], 'C': [('w', 0)]}
        assert (estimate(nmi.conditional_mi, X, Y, given=W)
                == estimate(nmi.custom_quantity, {'x': X, 'y': Y, 'w': W}, spec))

    def test_transfer_entropy_and_the_custom_quantity(self):
        spec = {'A': [('x', -2), ('x', -1)], 'B': [('y', 0)], 'C': [('y', -2), ('y', -1)]}
        one_way = estimate(nmi.transfer_entropy, source=X, target=Y, history_window=2)
        assert one_way == estimate(nmi.custom_quantity, {'x': X, 'y': Y}, spec)
        assert one_way == estimate(nmi.transfer_entropy, source=X, target=Y, history_window=2, both_directions=True)

    def test_the_two_halves_of_the_channels(self):
        x = np.random.default_rng(0).standard_normal((300, 6))
        call = dict(embedding_dims=[1, 2], reference_dim=3, n_restarts=1, **FAST)
        spatial, named = (quietly(nmi.dimensionality, x, **halves, **call).repeats['estimate']
                          for halves in ({'channel_split_method': 'spatial'}, {'first_side_channels': [0, 1, 2]}))
        assert list(spatial) == list(named)

    def test_a_setting_written_at_its_default(self, plain):
        assert estimate(nmi.mi, X, Y, split=nmi.Split(split_method='blocked', train_fraction=0.9)) == plain


class TestTheFormOfTheData:
    @pytest.mark.parametrize('form', [
        list, torch.from_numpy, pd.DataFrame, np.asfortranarray, lambda a: a.astype(np.float32), lambda a: a[:, 0],
        lambda a: a[:, 0].tolist()],
        ids=['list of rows', 'tensor', 'table', 'Fortran order', '32 bits', 'one axis', 'list of numbers'])
    @pytest.mark.parametrize('window', [{}, {'window_size': 1}], ids=['rows', 'windows'])
    def test_the_numbers_in_another_form(self, form, window):
        x, y = X.astype(np.float32).astype(np.float64), Y.astype(np.float32).astype(np.float64)
        plain = nmi.mi(x, y, **window, **KSG).estimate
        assert nmi.mi(form(x), form(y), **window, **KSG).estimate == plain
        if window:
            assert nmi.mi(nmi.Continuous(form(x)), nmi.Continuous(form(y)), **window, **KSG).estimate == plain

    def test_a_sample_rate_and_time_stamps(self):
        t = np.arange(600) / 100.0
        rate = nmi.mi(*(nmi.Continuous(a, sample_rate=100.0) for a in (X, Y)), window_size=0.02, **KSG)
        stamps = nmi.mi(nmi.Continuous(X, timestamps=t), nmi.Continuous(Y, timestamps=t), window_size=0.02, **KSG)
        samples = nmi.mi(X, Y, window_size=2, **KSG)
        assert rate.estimate == stamps.estimate == samples.estimate

    @pytest.mark.parametrize('kept, settings, window_size', [
        (np.arange(600), {}, 0.002), (np.arange(600), {}, 0.0025),
        (np.arange(600), {'interpolation_method': 'previous'}, 0.002),
        (np.flatnonzero(np.arange(600) % 20), {'gap_factor': 2.0}, 0.005)],
        ids=['two samples', 'two samples and a half', 'the last value', 'missing samples'])
    def test_a_recording_that_starts_at_another_time(self, kept, settings, window_size):
        """The time of the first sample plays no part, also for the time stamps of a clock that counts from 1970."""
        t = np.arange(600) / 1000.0
        values = [quietly(nmi.mi, nmi.Continuous(X[kept], timestamps=t[kept] + start, **settings),
                          nmi.Continuous(Y, timestamps=t + start), window_size=window_size, **KSG).estimate
                  for start in (0.0, -3.0, 1.7e9)]
        assert values[0] == values[1] == values[2]

    @pytest.mark.parametrize('lag', [0.0, -0.003, 0.0055, 0.024])
    def test_a_small_error_of_one_time_stamp(self, lag):
        """Windows on regular clocks are cut by sample number. One uneven time stamp puts them on a grid in time."""
        t = np.arange(600) / 100.0
        uneven = t + 1e-4 * (np.arange(600) == 300)
        even, other = (quietly(nmi.mi, nmi.Continuous(X, timestamps=t), nmi.Continuous(Y, timestamps=stamps), lag=lag,
                               window_size=0.02, **KSG) for stamps in (t, uneven))
        assert even.estimate == other.estimate
        assert even.repeats['train_eval_rows'][0] == other.repeats['train_eval_rows'][0]

    def test_spike_times_in_any_order(self):
        x, y = spike_trains(seed=0), spike_trains(seed=1)
        mixed = [np.random.default_rng(0).permutation(train) for train in x]
        call = dict(window_size=1.0, **KSG)
        assert (quietly(nmi.mi, nmi.Spikes(mixed, bin_size=0.5), nmi.Spikes(y, bin_size=0.5), **call).estimate
                == quietly(nmi.mi, nmi.Spikes(x, bin_size=0.5), nmi.Spikes(y, bin_size=0.5), **call).estimate)

    def test_labels_as_words_and_as_numbers(self):
        numbers = np.random.default_rng(0).integers(0, 3, 600)
        words = np.array(['left', 'right', 'up'])[numbers]
        y = numbers[:, None] + 0.5 * np.random.default_rng(1).standard_normal((600, 1))
        values = [estimate(nmi.mi, nmi.Categorical(labels), nmi.Continuous(y), window_size=1)
                  for labels in (numbers, words)]
        assert values[0] == values[1]

    @pytest.mark.parametrize('unit', [1e-6, 1e6])
    @pytest.mark.parametrize('settings', [KSG, FAST], ids=['ksg', 'network'])
    def test_the_unit_of_a_signal(self, unit, settings):
        """A network trains on values in 32 bits, so its estimates agree up to the rounding."""
        assert (quietly(nmi.mi, unit * X, Y, **settings).estimate
                == pytest.approx(quietly(nmi.mi, X, Y, **settings).estimate, abs=0.01))


class TestTheWorkersOfACall:
    """One worker and two workers give the same numbers up to the rounding of the processor."""

    def test_the_configurations_of_a_grid(self):
        grids = [quietly(nmi.mi, X, Y, sweep_grid={'embedding_dim': [2, 3]}, n_repeats=2, n_workers=n, **FAST).repeats
                 for n in (1, 2)]
        np.testing.assert_allclose(grids[0]['estimate'], grids[1]['estimate'], rtol=1e-3)

    def test_the_chunks_of_the_correction(self):
        fits = [quietly(nmi.mi, X, Y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), n_workers=n, **KSG).estimate
                for n in (1, 2)]
        assert fits[0] == pytest.approx(fits[1], rel=1e-6)
