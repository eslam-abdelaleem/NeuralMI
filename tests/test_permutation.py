# tests/test_permutation.py
"""The permutation test (``permutation=True``): the value of data whose X moved against the rest."""
import numpy as np
import pytest

import neural_mi as nmi
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly, spike_trains, with_warnings


class TestThePValue:
    def test_signals_that_depend_on_each_other(self):
        r = quietly(nmi.mi, *noisy_copy(n=500), permutation=True, **KSG)
        null = r.details[0]['null_distribution']
        assert len(null) == 25 and max(null) < r.estimate and r.dataframe['p_value'][0] == pytest.approx(1 / 26)

    def test_signals_that_do_not(self):
        p = [quietly(nmi.mi, *np.random.default_rng(s).standard_normal((2, 300, 1)), permutation=True, **GAUSSIAN)
             .dataframe['p_value'][0] for s in range(12)]
        assert 0.25 < np.mean(p) < 0.75

    def test_two_slow_signals_that_do_not(self):
        """Slow signals look alike by chance. The null keeps the time course of each signal, so it does as well."""
        p = []
        for seed in range(10):
            noise = np.random.default_rng(seed).standard_normal((2, 1500))
            x, y = (np.convolve(a, np.ones(50), 'valid')[:, None] for a in noise)
            p.append(quietly(nmi.mi, x, y, window_size=1, permutation=True, **GAUSSIAN).dataframe['p_value'][0])
        assert np.mean(np.array(p) < 0.05) <= 0.2

    def test_each_configuration_and_each_pair_has_its_own_test(self):
        x, y = noisy_copy(n=500, n_channels=1)
        independent = np.random.default_rng(7).standard_normal((500, 1))
        r = quietly(nmi.mi, np.hstack([x, y, independent]), pairwise=True, permutation=True, **GAUSSIAN)
        p = r.dataframe.set_index(['channel_x', 'channel_y'])['p_value']
        assert p[0, 1] < 0.05 < min(p[0, 2], p[1, 2])


class TestTheNull:
    @pytest.mark.parametrize('method', ['circular', 'block'])
    @pytest.mark.parametrize('signals', [
        lambda: noisy_copy(n=600),
        lambda: [nmi.Spikes(spike_trains(seed=s), bin_size=0.5) for s in (0, 1)]], ids=['continuous', 'spikes'])
    def test_each_way_to_move_x(self, method, signals):
        permutation = nmi.Permutation(n_permutations=5, shuffle_method=method)
        r = quietly(nmi.mi, *signals(), window_size=1, permutation=permutation, **KSG)
        assert len(r.details[0]['null_distribution']) == 5 and len(set(r.details[0]['null_distribution_raw'])) == 5

    def test_the_link_between_the_other_signals_stays(self):
        """Y repeats W and X is noise. A null that moved W too would lose what W says about Y."""
        rng = np.random.default_rng(0)
        w, x = rng.standard_normal((2, 1000, 1))
        y = w + 0.3 * rng.standard_normal((1000, 1))
        r = quietly(nmi.conditional_mi, x, y, given=w, permutation=nmi.Permutation(n_permutations=10), **GAUSSIAN)
        assert np.abs(r.details[0]['null_distribution_raw']).max() < 0.02

    def test_x_moves_inside_the_rows_that_a_call_keeps(self):
        """equalize_rows keeps as many rows of the lag 0 as the lag of 20 s has. The null is that of the recording that
        ends with these rows. It ends one window later, because a call leaves one step at its end for the random
        offset of the windows."""
        trains = [np.r_[0, spike_trains(1, rate=20.0, seed=s)[0]] for s in (0, 1)]
        settings = dict(window_size=1.0, permutation=nmi.Permutation(n_permutations=5), **KSG)
        kept = quietly(nmi.mi, *(nmi.Spikes([train], bin_size=0.5, duration=60.0) for train in trains), lag=[0, 20],
                       equalize_rows=True, **settings)
        end = kept.repeats['test_eval_rows'][0] + 1.0
        short = quietly(nmi.mi, *(nmi.Spikes([train[train < end]], bin_size=0.5, duration=end) for train in trains),
                        **settings)
        assert kept.details[0]['null_distribution_raw'] == short.details[0]['null_distribution_raw']

    def test_a_network_is_trained_for_each_trial(self):
        r = quietly(nmi.mi, *noisy_copy(n=300), permutation=nmi.Permutation(n_permutations=2), **FAST)
        assert len(r.details[0]['null_distribution']) == 2


def test_too_few_trials_for_the_usual_level_give_a_warning():
    _, texts = with_warnings(nmi.mi, *noisy_copy(n=300), permutation=nmi.Permutation(n_permutations=5), **GAUSSIAN)
    assert any('n_permutations' in text for text in texts)


@pytest.mark.parametrize('function', [nmi.dimensionality, nmi.coding_precision])
def test_the_measurements_have_no_permutation_test(function):
    with pytest.raises(TypeError, match='permutation'):
        function(*noisy_copy(), permutation=True)
