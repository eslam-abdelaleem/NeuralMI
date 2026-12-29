# tests/test_sweeps.py
"""A call over several values of a setting, over several repeats and over the pairs of channels.

``tests/test_equal_calls.py`` checks that a call over a list gives the values of one call for each entry.
"""
import numpy as np
import pytest

import neural_mi as nmi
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


class TestPairsOfChannels:
    DATA = np.hstack([X, Y])                    # channel 2 repeats channel 0 with noise, and channel 3 channel 1

    def test_every_channel_of_x_with_every_channel_of_y(self):
        r = nmi.mi(X, Y, pairwise=True, **GAUSSIAN)
        assert r.details[0]['estimate_matrix'].shape == (2, 2) and len(r.dataframe) == 4

    def test_a_list_of_pairs(self):
        for pairs in ([(0, 2), (1, 3)], np.array([[0, 2], [1, 3]])):
            r = nmi.mi(self.DATA, pairwise=pairs, **GAUSSIAN)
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


class TestEqualRows:
    """An estimate depends on the number of its rows. ``equalize_rows=True`` gives every estimate the same number."""
    NEURONS = nmi.Spikes([spike_trains(1, rate=rate, seed=k)[0] for k, rate in enumerate((1.5, 3, 5))], bin_size=0.25)

    @pytest.mark.parametrize('call', [
        lambda **s: nmi.mi(X, Y, window_size=[2, 20], step_size=1, **s), lambda **s: nmi.mi(X, Y, lag=[0, 50], **s),
        lambda **s: nmi.mi(TestEqualRows.NEURONS, window_size=0.5, pairwise=True, **s)],
        ids=['windows', 'lags', 'pairs of neurons'])
    def test_each_estimate_has_as_many_rows_as_the_one_with_the_fewest(self, call):
        """The estimate with the fewest rows reads the same rows as without the setting."""
        own, equal = (quietly(call, equalize_rows=e, **GAUSSIAN).repeats for e in (False, True))
        rows, fewest = own['train_eval_rows'], own['train_eval_rows'].idxmin()
        assert rows.nunique() > 1 and set(equal['train_eval_rows']) == {rows[fewest]}
        assert equal['estimate'][fewest] == own['estimate'][fewest] > 0

    def test_the_two_directions_of_transfer_entropy(self):
        """At a lag of two steps the direction from the target to the source has one row more. Without its last row it
        is this direction in the recording without its last step."""
        call = dict(history_window=3, lag=2, both_directions=True, **GAUSSIAN)
        equal = quietly(nmi.transfer_entropy, source=X, target=Y, equalize_rows=True, **call).repeats
        shorter = quietly(nmi.transfer_entropy, source=X[:-1], target=Y[:-1], **call).repeats
        assert list(equal['estimate_reverse']) == list(shorter['estimate_reverse'])
