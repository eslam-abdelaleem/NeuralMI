# tests/test_sweeps.py
"""A call over several values of a setting, over several repeats, over the pairs of channels and over several lags.

``tests/test_equal_calls.py`` checks that a call over a list gives the values of one call for each entry.
"""
import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.data import create_dataset
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly, spike_trains, with_warnings

X, Y = noisy_copy(n=400)


class TestAGrid:
    def test_it_has_one_row_for_each_combination(self):
        r = quietly(nmi.mi, X, Y, window_size=[1, 4], sweep_grid={'n_neighbors': [3, 5]}, **KSG)
        assert sorted(zip(r.dataframe['window_size'], r.dataframe['n_neighbors'])) == [(1, 3), (1, 5), (4, 3), (4, 5)]
        assert r.config_ids == [0, 1, 2, 3] and r.estimate is None

    def test_each_combination_has_its_repeats(self):
        r = quietly(nmi.mi, X, Y, sweep_grid={'embedding_dim': [2, 4]}, n_repeats=3, **FAST)
        assert r.repeats.groupby('config_id').size().to_dict() == {0: 3, 1: 3}
        assert (r.dataframe['n_repeats'] == 3).all() and r.repeats['estimate'].nunique() > 1

    @pytest.mark.parametrize('grid, words', [
        ({'embeding_dim': [2, 4]}, 'embedding_dim'), ({'embedding_dim': []}, 'embedding_dim'),
        ({'embedding_dim': [2, 'four']}, 'embedding_dim')], ids=['an unknown setting', 'no value', 'a wrong value'])
    def test_what_it_refuses(self, grid, words):
        with pytest.raises((TypeError, ValueError), match=words):
            nmi.mi(X, Y, sweep_grid=grid, **FAST)

    def test_the_best_configuration_has_the_highest_held_out_value(self):
        """A network that is not trained learns nothing. A network that is trained reads the dependence."""
        x, y = noisy_copy(n=1000, noise=0.3)
        settings = {**FAST, 'training': nmi.Training(max_epochs=15, batch_size=64)}
        r = quietly(nmi.mi, x, y, sweep_grid={'learning_rate': [1e-9, 5e-3]}, **settings)
        assert r.best['learning_rate'].iloc[0] == 5e-3
        assert r.best['test_mi_mean'].iloc[0] == r.dataframe['test_mi_mean'].max()

    def test_estimates_without_a_network_have_no_best_configuration(self):
        with pytest.raises(ValueError, match='held-out'):
            nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 5]}, **KSG).best

    def test_a_call_that_trains_many_networks_says_how_many(self):
        _, texts = with_warnings(nmi.mi, X[:100], Y[:100], sweep_grid={'embedding_dim': [2, 4]}, n_repeats=2,
                                 warn_networks_above=3, **{**FAST, 'training': nmi.Training(max_epochs=1)})
        assert any('4 networks' in text for text in texts)

    def test_equal_rows_for_every_configuration(self):
        """A longer window gives fewer rows, and an estimate depends on the number of rows."""
        call = dict(window_size=[2, 20], step_size=1, split=nmi.Split(split_method='random'), **FAST)
        own, equal = (quietly(nmi.mi, X, Y, equalize_rows=e, **call).repeats['train_eval_rows'].tolist()
                      for e in (False, True))
        assert own[0] > own[1] and equal == [own[1], own[1]]


class TestPairsOfChannels:
    DATA = np.hstack([X, Y])                    # channel 2 repeats channel 0 with noise, and channel 3 channel 1

    def test_every_pair_of_one_recording(self):
        r = nmi.mi(self.DATA, pairwise=True, **GAUSSIAN)
        matrix = r.details[0]['estimate_matrix']
        assert len(r.dataframe) == 6 and np.allclose(matrix, matrix.T)
        assert matrix[0, 2] > 0.3 < matrix[1, 3] and matrix[0, 1] < 0.05 > matrix[0, 3]

    def test_every_channel_of_x_with_every_channel_of_y(self):
        r = nmi.mi(X, Y, pairwise=True, **GAUSSIAN)
        assert r.details[0]['estimate_matrix'].shape == (2, 2) and len(r.dataframe) == 4

    def test_a_list_of_pairs(self):
        r = nmi.mi(self.DATA, pairwise=[(0, 2), (1, 3)], **GAUSSIAN)
        assert list(zip(r.dataframe['channel_x'], r.dataframe['channel_y'])) == [(0, 2), (1, 3)]
        with pytest.raises((IndexError, ValueError), match='channel'):
            nmi.mi(self.DATA, pairwise=[(0, 9)], **GAUSSIAN)

    @pytest.mark.parametrize('pairs', ['all', (0, 1), [(0, 1, 2)], [(0, 'a')], []], ids=str)
    def test_a_value_that_names_no_pairs_stops(self, pairs):
        with pytest.raises(TypeError, match='pairs of channel indices'):
            nmi.mi(self.DATA, pairwise=pairs, **GAUSSIAN)

    def test_both_directions_of_a_quantity_over_time(self):
        """Channel 0 drives channel 1 one step later."""
        source = np.random.default_rng(0).standard_normal((2000, 1))
        target = np.r_[np.zeros((1, 1)), source[:-1]] + np.random.default_rng(1).standard_normal((2000, 1))
        r = nmi.transfer_entropy(np.hstack([source, target]), history_window=1, pairwise=True, both_directions=True,
                                 **GAUSSIAN)
        matrix = r.details[0]['estimate_matrix']
        assert matrix[0, 1] > 0.3 and matrix[1, 0] < 0.05

    @pytest.mark.parametrize('window_size', [0.5, [0.5]], ids=['one window', 'a list of one window'])
    def test_every_pair_of_spike_trains_reads_as_many_windows_when_the_caller_asks_for_it(self, window_size):
        """A pair has the windows in which both trains fire. It reads the first ones, as many as the pair with the
        fewest has. The first spike of a recording starts its windows, so every train has a spike at time 0."""
        trains = [np.r_[0, spike_trains(1, rate=rate, seed=n)[0]] for n, rate in enumerate((1.5, 3.0, 5.0))]
        r = quietly(nmi.mi, nmi.Spikes(trains, bin_size=0.25), pairwise=True, window_size=window_size,
                    equalize_rows=True, **GAUSSIAN).repeats
        fewest, most = r['n_windows_retained'].min(), r['n_windows_retained'].max()
        alone = []
        for pair in zip(r['channel_x'], r['channel_y']):
            rows = quietly(create_dataset, *(nmi.Spikes([trains[n]], bin_size=0.25) for n in pair), window_size=0.5)
            alone.append(quietly(nmi.mi, rows.x_data[:fewest], rows.y_data[:fewest], **GAUSSIAN).estimate)
        assert fewest < most and min(alone) > 0 and list(r['estimate']) == alone


class TestALag:
    def test_it_pairs_x_with_a_later_y(self):
        """Y repeats the X of three samples earlier."""
        x, y = X[:-3], X[3:]
        r = quietly(nmi.mi, y, x, lag=range(-4, 5), **KSG)
        assert r.dataframe['lag'][r.dataframe['estimate_mean'].idxmax()] == 3

    def test_it_is_a_time_for_a_signal_with_a_clock(self):
        early, late = (nmi.Continuous(a, sample_rate=10.0) for a in (X[3:], X[:-3]))
        r = nmi.mi(early, late, window_size=0.1, lag=[0.0, 0.3], **KSG)
        assert r.dataframe['estimate_mean'][1] > r.dataframe['estimate_mean'][0] + 1

    def test_a_lag_that_leaves_no_row_stops(self):
        with pytest.raises(ValueError, match='lag'):
            nmi.mi(X, Y, lag=400, **KSG)

    @pytest.mark.parametrize('call', [dict(lag=[1, 4, -3]), dict(lag=[1, 4, -3], window_size=2),
                                      dict(lag=[1, 4, -3], pairwise=True), dict(lag=2, window_size=[2, 4])],
                             ids=['rows', 'windows', 'pairs', 'a list of windows'])
    def test_the_result_has_the_lag_that_each_signal_read(self, call):
        """The call cuts the rows of a lag to the rows of the lag with the fewest. The record keeps the lag."""
        r = quietly(nmi.mi, X, Y, equalize_rows=True, **call, **GAUSSIAN).repeats
        assert list(r['row_lags']) == [{'x': 0, 'y': lag} for lag in r['lag']]

    @pytest.mark.parametrize('call', [
        lambda x, y, **s: nmi.transfer_entropy(source=x, target=y, **s),
        lambda x, y, **s: nmi.transfer_entropy(source=x, target=y, pairwise=True, **s),
        lambda x, y, **s: nmi.conditional_transfer_entropy(source=x, target=y, given=x * y, **s)],
        ids=['two signals', 'pairs', 'a condition'])
    def test_both_directions_read_as_many_rows_when_the_caller_asks_for_it(self, call):
        """At a lag of two steps the direction from the target to the source has one row more. Without its last row it
        is this direction in the recording without its last step. At the lag 0 both directions have the same rows."""
        settings = dict(history_window=3, both_directions=True, **GAUSSIAN)
        own, shorter = (quietly(call, X[:n], Y[:n], lag=2, **settings).repeats for n in (400, 399))
        equal, texts = with_warnings(call, X, Y, lag=2, equalize_rows=True, **settings)
        assert list(equal.repeats['estimate']) == list(own['estimate'])
        assert list(equal.repeats['estimate_reverse']) == list(shorter['estimate_reverse'])
        assert not any('equalize_rows' in text for text in texts)
        _, texts = with_warnings(call, X, Y, equalize_rows=True, **settings)
        assert any('equalize_rows=True has no effect' in text for text in texts)
