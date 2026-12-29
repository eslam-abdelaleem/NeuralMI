# tests/test_preprocessing.py
"""The transforms of ``nmi.Preprocessing`` and the data check of a call.

A call changes no data unless a transform is set. The data check describes the data and warns.
"""
import re

import numpy as np
import pytest
from scipy.signal import lfilter
from scipy.stats import norm, rankdata

import neural_mi as nmi
from neural_mi.transforms import PCA, ZCA, ARWhitening, Copula, Standardize, Transform
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly, spike_trains, with_warnings


@pytest.fixture(scope='module')
def mixed():
    """Three channels that covary, in different units and away from zero."""
    rng = np.random.default_rng(0)
    return rng.standard_normal((2000, 3)) @ rng.normal(size=(3, 3)) * [1.0, 50.0, 0.1] + [5.0, 0.0, 1.0]


class TestTheTransforms:
    def test_std_gives_each_channel_the_mean_0_and_the_spread_1(self, mixed):
        out = Standardize().fit(mixed).transform(mixed)
        np.testing.assert_allclose([out.mean(axis=0), out.std(axis=0)], [[0] * 3, [1] * 3], atol=1e-9)

    def test_zca_gives_channels_that_do_not_covary(self, mixed):
        out = ZCA().fit(mixed).transform(mixed)
        np.testing.assert_allclose(np.cov(out.T), np.eye(3), atol=1e-6)

    def test_pca_orders_the_components_by_their_variance_and_keeps_as_many_as_asked(self, mixed):
        out = PCA(n_components=2).fit(mixed).transform(mixed)
        covariance = np.cov(out.T)
        assert out.shape == (2000, 2) and covariance[0, 0] > covariance[1, 1] and abs(covariance[0, 1]) < 1e-6

    def test_copula_maps_the_ranks_of_a_channel_to_normal_values(self, mixed):
        out = Copula().fit(mixed).transform(mixed)
        np.testing.assert_allclose(out[:, 0], norm.ppf((rankdata(mixed[:, 0]) - 0.5) / 2000), atol=1e-6)

    def test_ar_removes_what_the_past_of_a_channel_predicts(self):
        series = lfilter([1.0], [1.0, -0.9], np.random.default_rng(0).standard_normal(5000))[:, None]
        out = ARWhitening().fit(series).transform(series)
        lag_one = [np.corrcoef(a[100:-1, 0], a[101:, 0])[0, 1] for a in (series, out)]
        assert lag_one[0] > 0.85 and abs(lag_one[1]) < 0.05 and len(out) == len(series)

    @pytest.mark.parametrize('make', [Standardize, ZCA, PCA, ARWhitening, Copula])
    def test_a_constant_channel_becomes_0(self, make):
        """The second constant comes out of a computation, so its values differ by their rounding."""
        angle, noise = np.random.default_rng(0).standard_normal((2, 2000))
        for constant in (np.full(2000, 0.1), np.sin(angle) ** 2 + np.cos(angle) ** 2):
            data = np.c_[noise, constant]
            assert np.all(make().fit(data).transform(data)[:, 1] == 0)


class TestInACall:
    @pytest.mark.parametrize('transform', ['std', 'zca', 'copula'])
    def test_the_units_of_the_channels_play_no_part(self, mixed, transform):
        y = mixed + np.random.default_rng(1).standard_normal(mixed.shape) * mixed.std(axis=0)
        call = dict(preprocessing=nmi.Preprocessing(channel_transform=transform), **GAUSSIAN)
        assert (nmi.mi(mixed * [1e-6, 1.0, 1e6], y, **call).estimate
                == pytest.approx(nmi.mi(mixed, y, **call).estimate, abs=1e-3))

    def test_a_channel_in_a_small_unit_keeps_its_information(self):
        """A channel in a small unit beside one in a large unit is no constant channel."""
        x, y = noisy_copy(n=2000, seed=3)
        for settings in (KSG, FAST):
            plain = quietly(nmi.mi, x, y, **settings).estimate
            assert quietly(nmi.mi, x * [1e-13, 1.0], y, **settings).estimate == pytest.approx(plain, abs=0.01)

    def test_a_transform_of_the_caller(self):
        class Square(Transform):
            domain = 'channel'

            def fit(self, data):
                return self

            def transform(self, data):
                return np.asarray(data) ** 2
        x = np.random.default_rng(0).standard_normal((3000, 1))
        y = x ** 2 + 0.1 * np.random.default_rng(1).standard_normal((3000, 1))
        plain = nmi.mi(x, y, **GAUSSIAN).estimate
        square = nmi.Preprocessing(channel_transform=Square())
        squared = quietly(nmi.mi, x, y, preprocessing=square, **GAUSSIAN).estimate
        assert plain < 0.05 and squared > 0.5

    def test_a_signal_without_its_own_memory(self):
        """``time_transform='ar'`` leaves the part of each sample that the past of its channel does not predict."""
        noise = np.random.default_rng(0).standard_normal((2, 6000, 1))
        x, y = (lfilter([1.0], [1.0, -0.95], n, axis=0) for n in noise)
        call = dict(window_size=1, **GAUSSIAN)
        slow = nmi.active_information_storage(x, history_window=1, **GAUSSIAN).estimate
        white = quietly(nmi.active_information_storage, x, history_window=1,
                        preprocessing=nmi.Preprocessing(time_transform='ar'), **GAUSSIAN).estimate
        assert slow > 1 and white < 0.01 and quietly(nmi.mi, x, y, **call).estimate < 0.05

    def test_spikes_take_no_transform(self):
        x, y = (nmi.Spikes(spike_trains(seed=s), bin_size=0.5) for s in (0, 1))
        call = dict(window_size=1.0, **KSG)
        assert (quietly(nmi.mi, x, y, preprocessing=nmi.Preprocessing(channel_transform='std'), **call).estimate
                == quietly(nmi.mi, x, y, **call).estimate)

    def test_an_unknown_transform_is_refused(self):
        with pytest.raises(ValueError, match='channel_transform'):
            nmi.mi(*noisy_copy(), preprocessing=nmi.Preprocessing(channel_transform='log'), **GAUSSIAN)


class TestTheDataCheck:
    @pytest.mark.parametrize('change, words', [
        (lambda x: np.c_[x, np.full(len(x), 2.0)], r'constant channel\(s\) \[2\]'),
        (lambda x: x * [1.0, 1e5], 'warn_scale_spread_above'), (lambda x: np.r_[x[:-5], 1e4 * x[-5:]], 'copula')],
        ids=['constant', 'two units', 'heavy tail'])
    def test_it_warns_about_a_channel_that_changes_how_a_result_reads(self, change, words):
        x, y = noisy_copy(n=1000)
        _, texts = with_warnings(nmi.mi, change(x), y, **FAST)
        assert any(re.search(words, text) for text in texts), texts

    @pytest.mark.parametrize('signal', [nmi.Spikes([*spike_trains(), np.array([])], bin_size=0.5),
                                        nmi.Categorical(np.ones(200, dtype=int), sample_rate=1.0)],
                             ids=['a neuron without a spike', 'one label'])
    def test_it_warns_about_a_signal_that_never_changes(self, signal):
        y = nmi.Continuous(np.random.default_rng(0).standard_normal((200, 1)), sample_rate=1.0)
        _, texts = with_warnings(nmi.mi, signal, y, window_size=1.0, **GAUSSIAN)
        assert any('constant' in text for text in texts), texts

    @pytest.mark.parametrize('settings, limit', [(GAUSSIAN, 30), (KSG, 1e5)], ids=['gaussian', 'ksg'])
    def test_it_warns_about_a_mean_far_from_zero(self, settings, limit):
        """The Gaussian estimator reads small differences between channels. The rounding of a call to 32 bits reaches
        them at a smaller mean."""
        x, y = noisy_copy(n=1000)
        said = [any('standard deviations from zero' in text for text in with_warnings(
            nmi.mi, x / x.std(axis=0) + mean, y, **settings)[1]) for mean in (0.9 * limit, 1.1 * limit)]
        assert said == [False, True]

    @pytest.mark.parametrize('call', [
        lambda x, y: nmi.mi(x, y, **FAST), lambda x, y: nmi.mi(x, y, window_size=2, **FAST),
        lambda x, y: nmi.transfer_entropy(source=x, target=y, history_window=2, **FAST)],
        ids=['rows', 'windows', 'time'])
    def test_it_warns_about_few_rows_in_every_kind_of_call(self, call):
        _, texts = with_warnings(call, *noisy_copy(n=150))
        assert any('warn_rows_below' in text for text in texts), texts

    def test_it_says_nothing_about_plain_data(self):
        _, texts = with_warnings(nmi.mi, *noisy_copy(n=2000), **GAUSSIAN)
        assert texts == []
