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
from neural_mi.generators import LatentGaussian
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly, with_warnings

LN2 = np.log(2)


class TestTheBounds:
    """The scores of a critic are a matrix. The pairs that belong together are on its diagonal."""

    def test_the_scores_of_the_true_density_give_the_information(self):
        """At the scores log p(y|x) / p(y) every bound is tight for many rows."""
        rho, n = 0.8, 3000
        rng = np.random.default_rng(0)
        x = rng.standard_normal(n)
        y = rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
        scores = torch.as_tensor(-0.5 * np.log(1 - rho ** 2)
                                 - (y[None] - rho * x[:, None]) ** 2 / (2 * (1 - rho ** 2)) + y[None] ** 2 / 2)
        exact = -0.5 * np.log(1 - rho ** 2)
        for bound, shift in ((bounds.infonce_lower_bound, 0), (bounds.smile_lower_bound, 0),
                             (bounds.tuba_lower_bound, 0), (bounds.nwj_lower_bound, 1)):
            assert float(bound(scores + shift)) == pytest.approx(exact, abs=0.05), bound.__name__

    def test_infonce_never_exceeds_the_logarithm_of_the_number_of_rows(self):
        assert float(bounds.infonce_lower_bound(100 * torch.eye(16))) == pytest.approx(np.log(16), abs=1e-4)

    def test_equal_scores_give_no_information(self):
        for name in ('infonce', 'smile', 'tuba'):
            assert float(getattr(bounds, f'{name}_lower_bound')(torch.zeros(20, 20))) == pytest.approx(0, abs=1e-6)

    def test_the_clip_of_smile_limits_the_scores_of_the_pairs_that_do_not_belong_together(self):
        scores = 8 * torch.ones(10, 10)
        assert float(bounds.smile_lower_bound(scores, clip=2.0)) != float(bounds.smile_lower_bound(scores, clip=None))


@pytest.mark.parametrize('name', ESTIMATORS)
def test_every_estimator_runs_by_its_name(name):
    r = quietly(nmi.mi, *noisy_copy(n=300), **{**FAST, 'estimator': nmi.Estimator(name)})
    assert np.isfinite(r.estimate) and r.settings['estimator'] == name


class TestKSG:
    def test_it_agrees_with_scikit_learn(self):
        x, y = noisy_copy(n=1500, n_channels=1)
        other = mutual_info_regression(x, y.ravel(), n_neighbors=4, random_state=0)[0]
        assert ksg_mi(x, y, gaussianize=False, exclusion_window=0) == pytest.approx(other, abs=0.03)

    def test_the_conditional_form_gives_the_exact_value(self):
        model = LatentGaussian.shared(n_channels={'x': 1, 'y': 1, 'z': 1}, phi=0.0, noise=0.6, seed=0)
        data = model.sample(5000, seed=0)
        exact = model.exact([('x', 0)], [('y', 0)], [('z', 0)]) * LN2
        assert ksg_cmi(data['x'], data['y'], data['z']) == pytest.approx(exact, abs=0.03)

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
        assert any('tie' in text for text in texts)

    @pytest.mark.parametrize('seed', [None, 0])
    def test_the_noise_that_orders_equal_values_is_no_copy_of_the_data(self, seed):
        """The data come from a generator with the seed 0."""
        draws = np.random.default_rng(0).standard_normal((3, 1000, 1))
        assert max(quietly(ksg_mi, x, np.ones((1000, 1)), exclusion_window=0, seed=seed) for x in draws) < 0.1

    def test_too_few_rows_for_the_neighbours_stop(self):
        with pytest.raises(InsufficientDataError, match='n_neighbors'):
            quietly(nmi.mi, *noisy_copy(n=10), estimator=nmi.Estimator('ksg', n_neighbors=10), show_progress=False)

    def test_a_value_below_zero_is_reported_as_zero(self):
        for seed in range(20):
            x, y = np.random.default_rng(seed).standard_normal((2, 200, 1))
            r = quietly(nmi.mi, x, y, **KSG)
            if r.repeats['estimate_raw'][0] < 0:
                assert r.estimate == 0
                return
        pytest.fail('no seed gave a value below zero')


class TestTheGaussianEstimator:
    def test_one_channel_gives_the_formula_of_the_correlation(self):
        x, y = noisy_copy(n=500, n_channels=1)
        r = np.corrcoef(x[:, 0], y[:, 0])[0, 1]
        assert gaussian_mi(x, y) == pytest.approx(-0.5 * np.log(1 - r ** 2), rel=1e-4)

    def test_the_chain_rule_holds(self):
        x, y = noisy_copy(n=2000)
        z = x[:, :1] + np.random.default_rng(3).standard_normal((2000, 1))
        assert gaussian_mi(np.hstack([x, z]), y) == pytest.approx(gaussian_mi(z, y) + gaussian_cmi(x, y, z), abs=1e-4)

    def test_a_slow_signal_that_is_sampled_often_gives_the_value_of_a_regression(self):
        """The neighbouring samples of two oscillations of 3 Hz are almost equal at 1000 samples per second. The default
        ridge keeps the small differences between them."""
        noise = np.random.default_rng(0).standard_normal((2, 20000))
        poles = [1, -2 * 0.999 * np.cos(2 * np.pi * 3 / 1000), 0.999 ** 2]
        x = lfilter([1], poles, noise[0])
        y = lfilter([1], poles, noise[1] + 0.002 * np.append(0, x[:-1]))
        own, both = (np.stack([v[3 - i:-i] for v in signals for i in (1, 2, 3)], axis=1) for signals in ((y,), (y, x)))
        left = [np.var(y[3:] - past @ np.linalg.lstsq(past, y[3:], rcond=None)[0]) for past in (own, both)]
        estimate = quietly(nmi.transfer_entropy, source=x, target=y, history_window=3, **GAUSSIAN).estimate
        assert estimate == pytest.approx(0.5 * np.log2(left[0] / left[1]), rel=0.02)

    def test_many_channels_that_mix_few_signals_have_the_information_of_the_signals(self):
        rng = np.random.default_rng(0)
        signals = rng.standard_normal((2000, 3))
        copy = signals + rng.standard_normal((2000, 3))
        x, y = signals @ rng.standard_normal((3, 300)), copy @ rng.standard_normal((3, 300))
        assert quietly(gaussian_mi, x, y) == pytest.approx(gaussian_mi(signals, copy), rel=1e-4)

    def test_no_more_rows_than_dimensions_stop(self):
        with pytest.raises(InsufficientDataError):
            quietly(nmi.mi, *noisy_copy(n=15, n_channels=10), **GAUSSIAN)


def test_an_option_that_the_estimator_does_not_have_is_refused():
    with pytest.raises((TypeError, ValueError), match='n_neighbors'):
        nmi.Estimator('ksg', neighbors=3)


def test_an_unknown_estimator_is_refused_with_the_names():
    with pytest.raises(ValueError, match='infonce'):
        nmi.mi(*noisy_copy(), estimator=nmi.Estimator('mine'), show_progress=False)
