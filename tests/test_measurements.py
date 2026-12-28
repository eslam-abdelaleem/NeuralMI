# tests/test_measurements.py
"""The two measurements: ``dimensionality`` finds how many dimensions two signals share, and ``coding_precision``
finds the resolution at which a signal carries its information.
"""
import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.analysis import dimensionality as steps
from neural_mi.data.corruption import corrupt
from tests.helpers import FAST, noisy_copy, quietly, with_warnings

SMALL = dict(device='cpu', seed=0, show_progress=False)


class TestDimensionality:
    @pytest.mark.parametrize('n_shared', [2, 3])
    def test_the_number_of_shared_dimensions(self, n_shared):
        """The six channels of each signal read ``n_shared`` independent latents. The dimension of the embedding that
        reads all of the information is an upper bound of that number, and the participation ratio is close to it."""
        rng = np.random.default_rng(0)
        latent = rng.standard_normal((2000, n_shared))
        x, y = (np.repeat(latent, 6 // n_shared, axis=1) + 0.5 * rng.standard_normal((2000, 6)) for _ in range(2))
        details = quietly(nmi.dimensionality, x, y, embedding_dims=[1, 2, 3, 4, 5], reference_dim=8, n_restarts=1,
                          model=nmi.Model(hidden_dim=32, n_layers=1),
                          training=nmi.Training(max_epochs=20, learning_rate=3e-3, batch_size=64), **SMALL).details[0]
        assert n_shared <= details['dimension_at_most'] <= n_shared + 1
        assert details['participation_ratio_singular'] == pytest.approx(n_shared, abs=0.7)

    def test_one_signal_is_split_into_two_halves(self):
        x = np.random.default_rng(0).standard_normal((300, 4))
        r = quietly(nmi.dimensionality, x, embedding_dims=[1, 2], reference_dim=4, n_restarts=1, n_channel_splits=2,
                    **FAST)
        assert sorted(r.dataframe['channel_split_id'].unique()) == [0, 1]
        assert set(r.details[0]['dimension_at_most_per_split']) == {0, 1}

    def test_the_number_of_random_halves(self):
        """The call draws five divisions of the channels when it names no number, and no division twice."""
        for n_channels, n_divisions in ((6, 5), (4, 3)):
            x = np.random.default_rng(0).standard_normal((200, n_channels))
            r = quietly(nmi.dimensionality, x, embedding_dims=[1], reference_dim=2, n_restarts=1, **FAST)
            assert len(r.details[0]['dimension_at_most_per_split']) == n_divisions

    @pytest.mark.parametrize('method, x', [
        ('spatial', (300, 4)), ('lagged', (300, 4)), ('horizontal', (120, 1, 8, 8)), ('vertical', (120, 1, 8, 8)),
        ('row_interleaved', (120, 1, 8, 8)), ('column_interleaved', (120, 1, 8, 8)), ('diagonal', (120, 1, 8, 8)),
        ('antidiagonal', (120, 1, 8, 8))])
    def test_each_way_to_split_one_signal(self, method, x):
        encoder = 'cnn2d' if len(x) == 4 and 'diagonal' not in method else 'mlp'      # a triangle is no image
        r = quietly(nmi.dimensionality, np.random.default_rng(0).standard_normal(x), channel_split_method=method,
                    embedding_dims=[1, 2], reference_dim=4, n_restarts=1,
                    **{**FAST, 'model': nmi.Model(encoder=encoder, hidden_dim=8, n_layers=1)})
        assert np.isfinite(r.dataframe['estimate_mean']).all()

    @pytest.mark.parametrize('method, first', [
        ('horizontal', [0, 1, 2, 3, 4, 5, 6, 7]), ('vertical', [0, 1, 4, 5, 8, 9, 12, 13]),
        ('row_interleaved', [0, 1, 2, 3, 8, 9, 10, 11]), ('column_interleaved', [0, 2, 4, 6, 8, 10, 12, 14]),
        ('diagonal', [0, 1, 2, 3, 5, 6, 7, 10, 11, 15]), ('antidiagonal', [0, 1, 2, 3, 4, 5, 6, 8, 9, 12])])
    def test_the_two_halves_of_an_image(self, method, first):
        """The value of each pixel of this image is its number. The second half has the other pixels."""
        image = torch.arange(16.0).reshape(1, 1, 4, 4)
        halves = [half.ravel().tolist() for half in steps._image_halves(image, {'encoder': 'mlp'}, method)]
        assert halves == [first, [k for k in range(16) if k not in first]]

    def test_a_critic_that_overstates_the_dimension_gives_a_warning(self):
        call = dict(embedding_dims=[1, 2], reference_dim=4, n_restarts=1, training=FAST['training'], **SMALL)
        for critic, warns in (('separable', True), ('hybrid', False)):
            _, texts = with_warnings(nmi.dimensionality, *noisy_copy(n=300), model=nmi.Model(critic=critic), **call)
            assert any('overstates the dimension' in text for text in texts) == warns

    def test_the_caller_can_name_the_channels_of_one_side(self):
        """Channel 3 repeats channel 0, and the other channels are noise."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((1000, 4))
        x[:, 3] = x[:, 0] + 0.1 * rng.standard_normal(1000)
        call = dict(embedding_dims=[4], reference_dim=5, n_restarts=1, model=nmi.Model(hidden_dim=16, n_layers=1),
                    training=nmi.Training(max_epochs=15, batch_size=64, learning_rate=3e-3), **SMALL)
        apart, together = (quietly(nmi.dimensionality, x, first_side_channels=side, **call).dataframe['estimate_mean']
                           .max() for side in ([0, 1], [0, 3]))
        assert apart > 1 and together < 0.1


class TestTheReadingOfTheCurve:
    """Networks with known values take the place of the trained ones, so the rule that reads the curve is exact."""

    @pytest.fixture
    def read(self, monkeypatch):
        def read(curve, **settings):
            fitted = []

            def fit(views, dims, n_restarts):
                fitted.append(list(dims))
                return [dict(channel_split_id=split, embedding_dim=k, repeat_id=restart,
                             train_mi=curve(k), test_mi=curve(k),
                             test_eval_rows=1000, n_test_eval_blocks=1, participation_ratio_singular=3.0,
                             participation_ratio_eig=3.0, best_epoch=5, test_mi_history=[0.0] * 20)
                        for split, _, _ in views for k in dims for restart in range(n_restarts)]
                yield                           # the step of the library is a generator
            monkeypatch.setattr(steps, '_fit', fit)
            x, y = noisy_copy(n=300, n_channels=6)
            return quietly(nmi.dimensionality, x, y, **settings, **FAST).details[0], fitted
        return read

    def test_it_is_the_first_dimension_near_the_value_of_the_reference(self, read):
        details, _ = read(lambda k: 3.0 * min(k, 5) / 5)
        assert details['dimension_at_most'] == 5
        details, _ = read(lambda k: 3.0 * min(k, 5) / 5, plateau_fraction=0.7)
        assert details['dimension_at_most'] == 4

    def test_the_default_grid_stops_when_the_plateau_is_confirmed(self, read):
        details, fitted = read(lambda k: 3.0 * min(k, 3) / 3)
        assert fitted[1:] == [[1, 2, 3], [4, 5, 6]] and details['has_stopped_early']

    def test_the_grid_of_the_caller_is_fitted_in_full(self, read):
        _, fitted = read(lambda k: 3.0, embedding_dims=[1, 2, 3, 4, 5, 6, 7])
        assert fitted[1:] == [[1, 2, 3, 4, 5, 6, 7]]


class TestCodingPrecision:
    X, Y = noisy_copy(n=2000, n_channels=1, noise=0.1)
    TRAINED = dict(model=nmi.Model(hidden_dim=32, n_layers=1), training=nmi.Training(max_epochs=30), **SMALL)

    @pytest.mark.parametrize('method', ['rounding', 'noise'])
    def test_the_information_falls_as_the_signal_gets_coarser(self, method):
        """The two signals differ by noise of size 0.1, so a step far below 0.1 costs nothing and a step of 1 does."""
        r = quietly(nmi.coding_precision, self.X, self.Y, corruption_levels=[0, 0.01, 0.3, 1.0, 3.0],
                    corruption_method=method, n_noise_draws=5, **self.TRAINED)
        values = r.dataframe['estimate_mean'].to_numpy()
        assert values[1] == pytest.approx(values[0], abs=0.02) and np.all(np.diff(values[1:]) < 0)
        assert 0.1 < r.details[0]['coding_precision'] <= 1.0

    def test_a_value_of_zero_gets_noise_like_every_other_value(self):
        """X is 0 or 1. Noise of the size 2 hides which one it is from the network, which learned the clean values."""
        x = np.random.default_rng(0).integers(0, 2, (2000, 1)).astype(float)
        r = quietly(nmi.coding_precision, x, x + 0.1 * self.Y, corruption_levels=[0, 2.0], corruption_method='noise',
                    **self.TRAINED)
        whole, hidden = r.dataframe['estimate_mean']
        assert whole > 0.7 and hidden < 0.1

    def test_each_threshold_has_its_own_reading(self):
        r = quietly(nmi.coding_precision, self.X, self.Y, corruption_levels=[0, 0.1, 0.3, 1.0, 3.0],
                    threshold_fraction=[0.9, 0.5], **self.TRAINED)
        by_threshold = r.details[0]['coding_precision_by_threshold']
        assert by_threshold[0.9]['coding_precision'] < by_threshold[0.5]['coding_precision']

    def test_the_two_ways_to_corrupt_a_signal(self):
        x = torch.randn(500, 1, 1, generator=torch.Generator().manual_seed(0))
        rounded, noisy = (corrupt(x, 0.5, method) for method in ('rounding', 'noise'))
        torch.testing.assert_close(rounded, 0.5 * (torch.floor(x / 0.5) + 0.5))
        assert 0.2 < (noisy - x).abs().max() <= 0.25 + 1e-6 and len(noisy.unique()) == 500

    @pytest.mark.parametrize('method', ['rounding', 'noise'])
    def test_an_unused_slot_of_a_window_of_spike_times_stays_unused(self, method):
        out = corrupt(torch.tensor([[[0.2, 0.7, 0.0, 0.0]]]), 0.5, method, empty_value=0.0)
        assert (out != 0).tolist() == [[[True, True, False, False]]]

    def test_it_needs_a_network(self):
        with pytest.raises((TypeError, ValueError), match='ksg'):
            quietly(nmi.coding_precision, self.X, self.Y, corruption_levels=[0, 1], estimator=nmi.Estimator('ksg'),
                    **SMALL)
