# tests/test_estimators.py
"""The estimators below the public functions: the bounds on the scores of a critic, KSG and the Gaussian estimator."""
import numpy as np
import pytest
import torch
from scipy.signal import lfilter
from sklearn.feature_selection import mutual_info_regression

import neural_mi as nmi
from neural_mi.estimators import ESTIMATORS, bounds, ksg
from neural_mi.estimators.gaussian import gaussian_cmi, gaussian_mi
from neural_mi.estimators.ksg import ksg_cmi, ksg_mi
from neural_mi.exceptions import InsufficientDataError
from tests.helpers import GAUSSIAN, noisy_copy, quietly, with_warnings


def true_scores(information, n, n_channels, rng):
    """The scores log p(y|x) / p(y) of every pair of ``n`` new rows. The Gaussian signals share ``information`` nats."""
    rho = np.sqrt(1 - np.exp(-2 * information / n_channels))
    x = rng.standard_normal((n, n_channels))
    y = rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal((n, n_channels))
    squares = (y ** 2).sum(1)
    distances = squares - 2 * rho * x @ y.T + rho ** 2 * (x ** 2).sum(1)[:, None]
    return torch.as_tensor(information - distances / (2 * (1 - rho ** 2)) + squares / 2)


class TestTheBounds:
    """The scores of a critic are a matrix. The pairs that belong together are on its diagonal."""

    def test_the_scores_of_the_true_density_give_the_information(self):
        """At the scores log p(y|x) / p(y) every bound is tight for many rows."""
        exact = 0.5
        scores = true_scores(exact, 3000, 1, np.random.default_rng(0))
        for bound, shift in ((bounds.infonce_lower_bound, 0), (bounds.smile_lower_bound, 0),
                             (bounds.tuba_lower_bound, 0), (bounds.nwj_lower_bound, 1)):
            assert float(bound(scores + shift)) == pytest.approx(exact, abs=0.05), bound.__name__

    def test_which_of_them_are_lower_bounds(self):
        """20 channels share 10 bits. The clip of SMILE lets its value lie above the information."""
        exact, rng = 10 * np.log(2), np.random.default_rng(1)
        samples = [true_scores(exact, 600, 20, rng) for _ in range(20)]
        for name, estimator in ESTIMATORS.items():
            if estimator.trains_network:
                value = np.mean([float(estimator.fn(scores + (name == 'nwj'))) for scores in samples])
                assert (value < exact + 0.3) == estimator.is_lower_bound, (name, value)

    def test_infonce_never_exceeds_the_logarithm_of_the_number_of_rows(self):
        assert float(bounds.infonce_lower_bound(100 * torch.eye(16))) == pytest.approx(np.log(16), abs=1e-4)

    def test_equal_scores_give_no_information(self):
        for name in ('infonce', 'smile', 'tuba'):
            assert float(getattr(bounds, f'{name}_lower_bound')(torch.zeros(20, 20))) == pytest.approx(0, abs=1e-6)

    def test_the_clip_of_smile_limits_the_scores_of_the_pairs_that_do_not_belong_together(self):
        scores = 8 * torch.ones(10, 10)
        assert float(bounds.smile_lower_bound(scores, clip=2.0)) != float(bounds.smile_lower_bound(scores, clip=None))


class TestKSG:
    def test_it_agrees_with_scikit_learn(self):
        x, y = noisy_copy(n=1500, n_channels=1)
        other = mutual_info_regression(x, y.ravel(), n_neighbors=4, random_state=0)[0]
        assert ksg_mi(x, y, gaussianize=False, exclusion_window=0) == pytest.approx(other, abs=0.03)

    def test_a_monotone_change_of_a_channel_changes_nothing(self):
        """The estimate reads the ranks of each channel, so one broken value changes one rank."""
        x, y = noisy_copy(n=1500, n_channels=1)
        broken = y.copy()
        broken[broken.argmax()] = 1e10
        assert len({ksg_mi(x, a, exclusion_window=0, seed=0) for a in (y, np.exp(3 * y), y ** 21, broken)}) == 1

    def test_samples_that_follow_each_other_are_no_neighbours(self):
        """Rows of a slow signal are alike when they are close in time. ``exclusion_window`` leaves such rows out."""
        noise = np.random.default_rng(0).standard_normal((2, 6000))
        x, y = (np.convolve(a, np.ones(100), 'valid')[:, None] for a in noise)
        assert ksg_mi(x, y, exclusion_window=0) > ksg_mi(x, y) + 0.15

    def test_the_two_ways_to_search_the_neighbours_agree(self, monkeypatch):
        """Trees answer the search. In a worker of a call with many channels, every row is compared with every other."""
        x, y = noisy_copy(n=300, n_channels=3)
        z = np.random.default_rng(1).standard_normal((300, 2))
        values = []
        for trees in (True, False):
            monkeypatch.setattr(ksg, '_trees_answer', lambda n_dims: trees)
            values.append((ksg_mi(x, y), ksg_cmi(x, y, z)))
        assert values[0] == pytest.approx(values[1], abs=1e-9)

    def test_equal_values_give_a_warning(self):
        x, y = noisy_copy(n=500, n_channels=1)
        _, texts = with_warnings(ksg_mi, np.round(x), y)
        assert any('of the values of `x` tie' in text for text in texts), texts
        _, texts = with_warnings(nmi.conditional_mi, x, y, given=np.round(x), estimator=nmi.Estimator('ksg'), seed=0)
        assert any('of the values of `given` tie' in text for text in texts), texts
        _, texts = with_warnings(nmi.transfer_entropy, source=np.round(x), target=y, history_window=1,
                                 both_directions=True, estimator=nmi.Estimator('ksg'), show_progress=False)
        assert any('`source` tie' in text for text in texts) and not any('`target` tie' in text for text in texts)

    def test_too_few_rows_for_the_neighbours_stop(self):
        with pytest.raises(InsufficientDataError, match='n_neighbors'):
            quietly(nmi.mi, *noisy_copy(n=10), estimator=nmi.Estimator('ksg', n_neighbors=10), show_progress=False)


class TestTheGaussianEstimator:
    @staticmethod
    def rows(kind):
        """The rows of X, of one channel Y and of a third signal Z."""
        rng = np.random.default_rng(0)
        if kind == 'slow':                      # two oscillations of 3 Hz at 1000 samples per second, over time
            noise, poles = rng.standard_normal((2, 20000)), [1, -2 * 0.999 * np.cos(2 * np.pi * 3 / 1000), 0.999 ** 2]
            x = lfilter([1], poles, noise[0])
            y = lfilter([1], poles, noise[1] + 0.002 * np.append(0, x[:-1]))
            past_x, past_y = (np.stack([v[3 - i:-i] for i in (1, 2, 3)], axis=1) for v in (x, y))
            return past_x, y[3:, None], past_y
        x, z = rng.standard_normal((2, 2000, 3))
        y = x[:, :1] + z[:, :1] + rng.standard_normal((2000, 1))
        if kind == 'mixed':
            x, z = (signals @ rng.standard_normal((3, 300)) for signals in (x, z))
        return x, y, z

    @pytest.mark.parametrize('kind, rel', [('plain', 1e-4), ('slow', 1e-2), ('mixed', 1e-4)])
    def test_the_value_is_the_one_of_two_regressions(self, kind, rel):
        """The value compares what Z leaves of the variance of Y with what X and Z leave of it. The neighbouring samples
        of a slow signal are almost equal. The 300 mixed channels of X and of Z are combinations of three signals."""
        x, y, z = (a - a.mean(axis=0) for a in self.rows(kind))
        left = [np.var(y - a @ np.linalg.lstsq(a, y, rcond=None)[0]) for a in (z, np.hstack([x, z]))]
        value, both, one = (quietly(*call) for call in (
            (gaussian_cmi, x, y, z), (gaussian_mi, np.hstack([x, z]), y), (gaussian_mi, z, y)))
        assert value == pytest.approx(0.5 * np.log(left[0] / left[1]), rel=rel) == pytest.approx(both - one, rel=rel)

    @pytest.mark.parametrize('signal, words, as_condition', [
        (nmi.Spikes([np.arange(0.05, 100, 0.3)]), 'spike times padded', True),
        (nmi.Categorical(np.arange(1000) % 3, sample_rate=10), 'hold labels', False)], ids=['spike times', 'labels'])
    def test_rows_whose_covariance_does_not_give_the_information_warn(self, signal, words, as_condition):
        """Labels as the condition of a conditional quantity are fine, because they only divide the rows into groups."""
        x, y = (nmi.Continuous(a, sample_rate=10) for a in noisy_copy(n=1000, n_channels=1))
        for call, signals, warns in ((nmi.mi, dict(y=signal), True),
                                     (nmi.conditional_mi, dict(y=y, given=signal), as_condition)):
            _, texts = with_warnings(call, x, **signals, window_size=1.0, **GAUSSIAN)
            assert any(words in text for text in texts) == warns, texts

    def test_no_more_rows_than_dimensions_stop(self):
        with pytest.raises(InsufficientDataError):
            quietly(nmi.mi, *noisy_copy(n=15, n_channels=10), **GAUSSIAN)


def test_an_option_that_the_estimator_does_not_have_is_refused():
    with pytest.raises((TypeError, ValueError), match='n_neighbors'):
        nmi.Estimator('ksg', neighbors=3)


def test_an_unknown_estimator_is_refused_with_the_names():
    with pytest.raises(ValueError, match='infonce'):
        nmi.mi(*noisy_copy(), estimator=nmi.Estimator('mine'), show_progress=False)
