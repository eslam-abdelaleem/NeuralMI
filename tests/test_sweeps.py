# tests/test_sweeps.py
"""A call over several values of a setting, over several repeats, over the pairs of channels and over several lags.

``tests/test_equal_calls.py`` checks that a call over a list gives the values of one call for each entry.
"""
import numpy as np
import pytest

import neural_mi as nmi
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly, with_warnings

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
