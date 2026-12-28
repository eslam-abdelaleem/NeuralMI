"""Changes to the data before rows are built are opt-in, and the data check changes nothing.

``Preprocessing(channel_transform=..., time_transform=...)`` transforms each continuous stream, X, Y
and W apart. The channel transforms are invertible and leave every quantity
unchanged; autoregressive whitening leaves the rate quantities unchanged and
warns elsewhere. Spike-time and categorical streams take neither, and rows
passed in take the channel transform only.
"""
import logging
import warnings

import numpy as np
import pytest
import torch
from scipy.stats import norm, rankdata

import neural_mi as nmi
from neural_mi.data.plan import Stream
from neural_mi.data.check import check_streams
from neural_mi.transforms import ARWhitening, Copula, PCA, Transform, ZCA, Standardize, apply_preprocessing



# The record of a stream of spike times (data.plan.Stream), and how the encoders scale it as a call decides.
_SPIKE_TIMES = {'x': Stream(None, None, 'spike', {})}


def _spike_scales(params):
    from neural_mi.data.processors import scaled_streams, stream_kind_of
    from neural_mi.analysis.report import scaled_inputs
    return scaled_inputs({**params, '_scaled_streams': scaled_streams(params, {'x': stream_kind_of('spike', {})})})

def _ar2(n=4000, seed=0, channels=2):
    """A smooth AR(2) series per channel, its own past predicting most of its variance."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n + 200, channels))
    e = rng.standard_normal((n + 200, channels))
    for t in range(2, n + 200):
        x[t] = 1.6 * x[t - 1] - 0.8 * x[t - 2] + e[t]
    return x[200:]


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in caught]


class TestTransforms:

    def test_std_centres_and_scales_and_leaves_a_constant_channel_unscaled(self):
        data = np.c_[np.random.default_rng(0).normal(5, 3, 500), np.full(500, 7.0)]
        out = Standardize().fit(data).transform(data)
        assert out[:, 0].mean() == pytest.approx(0, abs=1e-12) and out[:, 0].std() == pytest.approx(1)
        assert np.all(out[:, 1] == 0)

    @pytest.mark.parametrize('make', [Standardize, ZCA, PCA, ARWhitening])
    def test_a_constant_that_varies_by_its_rounding_is_0_after_centring(self, make):
        noise, angle = np.random.default_rng(0).standard_normal((2, 2000))
        computed = np.sin(angle) ** 2 + np.cos(angle) ** 2
        assert computed.std() > 0
        out = make().fit(np.c_[noise, computed]).transform(np.c_[noise, computed])
        alone = make().fit(np.c_[noise]).transform(np.c_[noise])
        assert np.all(out[:, 1] == 0)
        np.testing.assert_allclose(np.abs(out[:, 0]), np.abs(alone[:, 0]), rtol=1e-9)

    def test_a_column_is_judged_by_its_own_values(self):
        """A constant that comes out of a computation varies by the rounding of its values. The standard deviation of
        2000 values of 0.1 is 1.4e-17 for the same reason. Such columns are constant. A column in a small unit and a
        column far from zero vary, whatever stands beside them."""
        from neural_mi.transforms import CONSTANT_SHARE, constant_channels, constant_columns
        noise, angle = np.random.default_rng(0).standard_normal((2, 2000))
        constant = [np.full(2000, value) for value in (0.0, 0.1, 1e6 + 0.1)] + [np.sin(angle) ** 2 + np.cos(angle) ** 2]
        varies = [noise, 1e-13 * noise, 1e-30 * noise, 1e9 + noise, np.where(noise > 3, 1e10, noise)]
        assert constant_columns(np.stack(constant + varies, axis=1)).tolist() == [True] * 4 + [False] * 5
        assert constant_columns(np.empty((0, 2))).tolist() == [True, True]
        assert constant_channels(np.array([1.0, 1.0]), np.array([0.0, 0.0]), np.array([0.5, 2.0]) / CONSTANT_SHARE
                                 ).tolist() == [False, True]
        # Without the two ends the spread is about zero, so only a channel of zeros has none.
        assert constant_channels(np.array([0.0, 1e-30, 1.0])).tolist() == [True, False, False]

    @pytest.mark.parametrize('estimator', ['gaussian', 'ksg', 'infonce'])
    def test_the_unit_of_a_channel_changes_no_estimate(self, estimator):
        """A magnetic field in tesla beside a voltage in volts. ``reference/PARAMETERS.md`` says that the input is
        scaled "so that an estimate does not depend on the units of the data"."""
        rng = np.random.default_rng(1)
        x = rng.standard_normal((600, 2))
        y = x + 0.5 * rng.standard_normal((600, 2))
        settings = dict(estimator=nmi.Estimator(estimator), seed=0, show_progress=False)
        if estimator == 'infonce':
            settings.update(training=nmi.Training(max_epochs=5), device='cpu')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            warnings.filterwarnings('error', message='.*constant channel')
            alike, apart = (nmi.mi(x * np.array(units), y, **settings).estimate for units in ([1, 1], [1e-13, 2e-5]))
        assert apart == pytest.approx(alike, rel=1e-3) and alike > 0.05

    @pytest.mark.parametrize('dtype', [np.float64, np.float32])
    @pytest.mark.parametrize('value', [0.1, 0.3, 0.7, 5.0, 1e6 + 0.1])
    def test_std_leaves_a_channel_of_one_value_unscaled_whatever_its_value(self, value, dtype):
        """A channel of one value is constant, so Standardize centres it and divides it by 1. The channel is then 0 in
        every row. The arithmetic gives such a channel a mean that is not its value and a standard deviation above
        zero for many values, as 1.4e-17 for 2000 values of 0.1 in 64 bits. The channel is alone, beside noise of the
        scale 1 or beside noise of the scale 1e-9."""
        noise = np.random.default_rng(0).standard_normal(2000)
        column = np.full(2000, value)
        for data in (np.c_[column], np.c_[column, noise], np.c_[column, 1e-9 * noise], np.c_[column, column]):
            data = data.astype(dtype)
            fitted = Standardize().fit(data)
            assert fitted.scale_[0] == 1.0
            assert np.all(fitted.transform(data)[:, 0] == 0)
        varies = np.c_[column, noise].astype(dtype)
        fitted = Standardize().fit(varies)
        assert fitted.scale_[1] == pytest.approx(varies[:, 1].std()) and fitted.mean_[1] == varies.mean(axis=0)[1]

    @pytest.mark.parametrize('scale', [1.0, 1e-9])
    @pytest.mark.parametrize('value', [0.1, 0.3, 0.7, 5.0])
    def test_zca_and_ar_centre_a_channel_of_one_value_only(self, value, scale):
        """A channel of one value has no variance to sphere and no past to predict from. ZCA and ARWhitening centre it,
        so it is 0 in every row, alone and beside noise. Each gives the other channels what it gives them without the
        channel."""
        noise = scale * _ar2(n=2000, seed=1)
        column = np.full((2000, 1), value)
        for make in (ZCA, ARWhitening, lambda: ARWhitening(order=3)):
            assert np.all(make().fit(column).transform(column) == 0)
            out = make().fit(np.hstack([column, noise])).transform(np.hstack([column, noise]))
            assert np.all(out[:, 0] == 0)
            assert np.allclose(out[:, 1:], make().fit(noise).transform(noise), rtol=1e-9, atol=0)
        fitted = ARWhitening().fit(np.hstack([column, noise]))
        assert len(fitted.coefficients_[0]) == 0 and fitted.predicted_[0] == 0.0 and fitted.predicted_[1] > 0.5

    def test_ar_centres_a_channel_of_one_value_beside_rows_without_a_value(self):
        """A row without a value (NaN) takes no part in the fit. A channel with one value in every other row is
        centred only. The filter gives it 0 in each row with a value."""
        series = _ar2(n=600, seed=2)
        series[[5, 77, 300]] = np.nan
        data = np.c_[np.where(np.isnan(series[:, 0]), np.nan, 0.1), series[:, 1]]
        out = ARWhitening().fit(data).transform(data)
        assert np.all(out[np.isfinite(data[:, 0]), 0] == 0) and np.isnan(out[[5, 77, 300], 0]).all()

    @pytest.mark.parametrize('value', [0.1, 0.3, 0.7, 5.0, 1e6 + 0.1])
    @pytest.mark.parametrize('scale', [1.0, 1e-9])
    def test_pca_gives_a_channel_of_one_value_the_component_without_variance(self, value, scale):
        """A channel of one value is 0 in every row once it is centred, so it adds no variance to any axis. PCA gives
        it the last component, 0 in every row. The other components are the components of the other channels alone.
        The sign of a component is free, so the sizes are compared."""
        noise = scale * np.random.default_rng(0).standard_normal((2000, 2))
        data = np.c_[np.full(2000, value), noise]
        out, alone = PCA().fit(data).transform(data), PCA().fit(noise).transform(noise)
        assert np.all(out[:, 2] == 0)
        assert np.allclose(np.abs(out[:, :2]), np.abs(alone), rtol=1e-9, atol=1e-12 * scale)
        column = np.full((2000, 1), value)
        assert np.all(PCA().fit(column).transform(column) == 0)

    def test_zca_spheres(self):
        rng = np.random.default_rng(1)
        data = rng.standard_normal((2000, 3)) @ np.array([[2, 0, 0], [1, 1, 0], [0, 3, 0.5]])
        out = ZCA().fit(data).transform(data)
        assert np.allclose(np.cov(out, rowvar=False), np.eye(3), atol=1e-6)

    def test_pca_rotates_and_cuts_only_when_asked(self):
        rng = np.random.default_rng(2)
        data = rng.standard_normal((500, 4)) * [5, 3, 1, 0.5]
        full = PCA().fit(data).transform(data)
        centred = data - data.mean(axis=0)
        assert np.allclose(np.linalg.norm(full, axis=1), np.linalg.norm(centred, axis=1))
        cut = PCA(n_components=2).fit(data)
        assert cut.transform(data).shape == (500, 2) and not cut.invertible

    def test_copula_is_the_rank_transform_ksg_used(self):
        data = np.random.default_rng(3).standard_normal((300, 2)) ** 3
        expected = norm.ppf((rankdata(data, axis=0) - 0.5) / len(data))
        assert np.allclose(Copula().fit(data).transform(data), expected)

    def test_ar_whitening_removes_the_own_past_and_keeps_the_length(self):
        x = _ar2(channels=1)
        fitted = ARWhitening().fit(x)
        assert len(fitted.coefficients_[0]) >= 2 and fitted.predicted_[0] > 0.9
        out = fitted.transform(x)
        assert out.shape == x.shape
        lag1 = np.corrcoef(out[10:-1, 0], out[11:, 0])[0, 1]
        assert abs(lag1) < 0.05
        assert len(ARWhitening(order=3).fit(x).coefficients_[0]) == 3

    def test_the_spectrum_and_ksg_use_the_same_transforms(self):
        from neural_mi.estimators.ksg import NOISE, prepare
        from neural_mi.training.spectrum import _whiten
        z = np.random.default_rng(4).standard_normal((200, 3)) * [1, 2, 3]
        z = z - z.mean(axis=0)
        assert np.allclose(_whiten(z, 'std'), z / z.std(axis=0))
        a = np.random.default_rng(5).standard_normal((100, 2)) * 4 + 1
        expected = (a - a.mean(axis=0)) / a.std(axis=0)
        noise = NOISE * np.random.default_rng(6).standard_normal(a.shape)
        assert np.allclose(prepare(a, False, np.random.default_rng(6)), expected + noise)


class TestApplying:

    def test_channel_transforms_remove_the_units(self):
        x = np.random.default_rng(7).standard_normal((400, 3)).astype(np.float32)
        a = apply_preprocessing({'x': x}, {}, nmi.Preprocessing(channel_transform='std'), quantity='q', rate=False)
        b = apply_preprocessing({'x': x * 1e3}, {}, nmi.Preprocessing(channel_transform='std'), quantity='q', rate=False)
        assert a['x'].dtype == np.float32 and np.allclose(a['x'], b['x'], atol=1e-5)

    @pytest.mark.parametrize('transform', ['std', 'zca', 'pca', 'copula'])
    @pytest.mark.parametrize('kind', [torch.int64, torch.int32, torch.bool, torch.float64, torch.float32])
    def test_a_tensor_of_any_type_takes_the_transformed_values_of_the_array(self, transform, kind):
        """The transformed values of integers are no whole numbers. A tensor of integers or of bools gets them as
        floats, as an array of integers does. A tensor of floats keeps its type."""
        counts = np.random.default_rng(9).poisson(4.0, size=(600, 2))
        counts[:, 1] += counts[:, 0]
        tensor = torch.tensor(counts > 4) if kind is torch.bool else torch.tensor(counts, dtype=kind)
        settings = dict(quantity='q', rate=False)
        of_array = apply_preprocessing({'x': tensor.numpy()}, {}, nmi.Preprocessing(channel_transform=transform),
                                       **settings)['x']
        of_tensor = apply_preprocessing({'x': tensor}, {}, nmi.Preprocessing(channel_transform=transform),
                                        **settings)['x']
        assert torch.is_tensor(of_tensor) and of_tensor.is_floating_point()
        assert of_tensor.dtype == (kind if tensor.is_floating_point() else torch.float64)
        np.testing.assert_allclose(of_tensor.numpy(), np.asarray(of_array, dtype=float), atol=1e-5)

    def test_rows_passed_in_take_the_channel_transform_only(self):
        rows = torch.randn(50, 2, 5) * 100
        (out,), messages = _caught(lambda: apply_preprocessing(
            {'x': rows}, {}, nmi.Preprocessing(channel_transform='std', time_transform='ar'), quantity='q', rate=True).values())
        assert torch.is_tensor(out) and out.shape == rows.shape
        assert np.allclose(out.permute(0, 2, 1).reshape(-1, 2).std(dim=0, unbiased=False).numpy(), 1, atol=1e-4)
        assert any('leaves `x` as it is in time' in m for m in messages)

    def test_spike_and_categorical_streams_take_nothing(self):
        spikes = [np.sort(np.random.default_rng(8).uniform(0, 10, 50))]
        out, messages = _caught(apply_preprocessing, {'x': spikes}, {'x': 'spike'},
                                nmi.Preprocessing(channel_transform='std'), quantity='q', rate=False)
        assert out['x'] is spikes
        assert any("a nmi.Spikes() signal, as it is" in m and "use_input_scaling=True), the default" in m for m in messages)

    def test_a_time_transform_warns_outside_the_rate_quantities(self):
        x = _ar2()
        _, rate = _caught(apply_preprocessing, {'x': x}, {}, nmi.Preprocessing(time_transform='ar'), quantity='q', rate=True)
        _, other = _caught(apply_preprocessing, {'x': x}, {}, nmi.Preprocessing(time_transform='ar'), quantity='q', rate=False)
        assert not any('changes what' in m for m in rate)
        assert any('changes what q measures' in m for m in other)

    def test_a_cut_by_pca_warns(self):
        x = np.random.default_rng(9).standard_normal((300, 4))
        out, messages = _caught(apply_preprocessing, {'x': x}, {}, nmi.Preprocessing(channel_transform=PCA(n_components=2)),
                                quantity='q', rate=False)
        assert out['x'].shape == (300, 2) and any('PCA keeps 2 of the 4 components of `x`' in m for m in messages)

    def test_a_transform_of_your_own(self):
        class Square(Transform):
            def transform(self, data):
                return data ** 2

        x = np.random.default_rng(10).standard_normal((100, 2))
        out, messages = _caught(apply_preprocessing, {'x': x}, {}, nmi.Preprocessing(channel_transform=Square()),
                                quantity='q', rate=False)
        assert np.allclose(out['x'], x ** 2) and any('a transform of your own' in m for m in messages)
        with pytest.raises(ValueError, match="whose domain is 'channel'"):
            apply_preprocessing({'x': x}, {}, nmi.Preprocessing(time_transform=Square()), quantity='q', rate=False)
        with pytest.raises(ValueError, match=r"nmi.Preprocessing\(channel_transform=...\) must be .* or a Transform of your own. It is 'whiten'."):
            apply_preprocessing({'x': x}, {}, nmi.Preprocessing(channel_transform='whiten'), quantity='q', rate=False)


class TestThroughTheCalls:

    def test_run_applies_and_records_it(self, monkeypatch):
        import neural_mi.engine as run_module
        seen = {}

        def capture(analysis, values, *args, **kwargs):
            seen['x'] = values[0][0]
            raise RuntimeError('captured')

        monkeypatch.setattr(run_module, 'produce', capture)
        x = np.random.default_rng(11).standard_normal((300, 2)).astype(np.float32) * 1e3
        with pytest.raises(RuntimeError, match='captured'):
            nmi.mi(x, x, preprocessing=nmi.Preprocessing(channel_transform='std'), show_progress=False)
        # The call hands the producer the plan of the call, whose rows are the transformed series.
        rows = seen['x'].rows()['windows']['x']
        assert np.allclose(np.asarray(rows).std(axis=0), 1, atol=1e-4)

    def test_the_call_records_what_it_applied(self):
        x = np.random.default_rng(12).standard_normal((300, 2))
        result = nmi.mi(x, x + np.random.default_rng(13).standard_normal((300, 2)),
                        estimator=nmi.Estimator('ksg'), preprocessing=nmi.Preprocessing(channel_transform='copula'),
                        show_progress=False)
        assert result.settings['preprocessing'] == {'channel_transform': 'copula'}

    def test_a_named_quantity_transforms_its_series_once(self):
        x, y = _ar2(seed=1), _ar2(seed=2)
        result, messages = _caught(nmi.mi_rate, x, y, history_window=2, half_window_x=1, estimator=nmi.Estimator('ksg'), show_progress=False,
                                   preprocessing=nmi.Preprocessing(time_transform='ar'))
        assert result.settings['preprocessing'] == {'time_transform': 'ar'}
        assert not any('changes what' in m or 'as it is in time' in m for m in messages)
        _, messages = _caught(nmi.active_information_storage, x, history_window=2, estimator=nmi.Estimator('ksg'), show_progress=False,
                              preprocessing=nmi.Preprocessing(time_transform='ar'))
        assert any('changes what active_information_storage() measures' in m for m in messages)

    def test_transfer_entropy_takes_it_as_a_rate_quantity(self):
        x, y = _ar2(seed=3), _ar2(seed=4)
        result, messages = _caught(nmi.transfer_entropy, source=x, target=y, history_window=2, estimator=nmi.Estimator('ksg'),
                                   show_progress=False, preprocessing=nmi.Preprocessing(time_transform='ar'))
        assert result.settings['preprocessing'] == {'time_transform': 'ar'}
        assert not any('changes what' in m for m in messages)


class TestTheCheck:

    def test_it_warns_about_what_needs_attention(self):
        rng = np.random.default_rng(14)
        bad = np.c_[rng.standard_normal(200), np.full(200, 3.0)]
        _, messages = _caught(check_streams, {'x': bad}, {}, quantity='q', rate=False)
        assert any('The signal `x` has constant channel(s) [1]' in m for m in messages)
        # A value that is not finite stops the call. A call refuses it in a signal before any work, so the check
        # meets one only when a transform made it.
        nan = rng.standard_normal((200, 2))
        nan[5, 1] = np.nan
        with pytest.raises(ValueError, match="holds 1 value that is NaN or infinite, in channel 1"):
            check_streams({'x': nan}, {}, quantity='q', rate=False)

    def test_it_warns_about_units_unless_a_channel_transform_is_set(self):
        x = np.random.default_rng(15).standard_normal((200, 2)) * 1e3
        _, messages = _caught(check_streams, {'x': x}, {}, quantity='q', rate=False)
        assert any('typical scale of' in m and "Preprocessing(channel_transform='std')" in m for m in messages)
        _, messages = _caught(check_streams, {'x': x}, {}, quantity='q', rate=False,
                              preprocessing=nmi.Preprocessing(channel_transform='std'))
        assert not any('typical scale' in m for m in messages)

    def test_its_report_names_the_own_past_for_a_rate_quantity(self, caplog):
        x = _ar2()
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            check_streams({'x': x, 'y': x}, {}, quantity="transfer_entropy()", rate=True)
        assert "Data check for transfer_entropy()" in caplog.text
        assert 'own past predicts up to' in caplog.text and "Preprocessing(time_transform='ar')" in caplog.text

    def test_it_changes_nothing(self):
        x = np.random.default_rng(16).standard_normal((100, 2)) * 1e3
        before = x.copy()
        _caught(check_streams, {'x': x}, {}, quantity='q', rate=True)
        assert np.array_equal(x, before)


class TestTheRowsPartOfTheCheck:

    @staticmethod
    def _spike_call(params, use_input_scaling=False):
        """The scale warnings of a run on spike rows, which the encoders leave as they are under
        use_input_scaling=False and divide by one number under the default."""
        rng = np.random.default_rng(17)
        spikes = [np.sort(rng.uniform(0, 20, 400)) for _ in range(3)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            window = {key: params[key] for key in ('window_size', 'step_size') if key in params}
            settings = {key: value for key, value in params.items() if key not in window}
            nmi.mi(nmi.Spikes(spikes, **settings), nmi.Spikes(spikes, **settings), **window,
                   model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1, use_input_scaling=use_input_scaling),
                   training=nmi.Training(max_epochs=1, use_random_window_offset=False), show_progress=False, seed=0)
        return [str(w.message) for w in caught if 'typical scale' in str(w.message)]

    def test_it_reports_the_rows_their_held_out_count_and_scale(self, caplog):
        x = np.random.default_rng(18).standard_normal((300, 2)).astype(np.float32)
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            nmi.mi(x, x, model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                   training=nmi.Training(max_epochs=1), show_progress=False, seed=0)
        # 30 held-out rows are fewer than one default batch of 128, which the line says.
        assert ('Data check: 300 rows reach the estimator, 30 of them held out in 5 blocks of 6 rows, with a gap '
                'of 3 rows on each side of each block, fewer than one training batch (Training(batch_size=128)). '
                'Their scale is `x` 1') in caplog.text

    def test_spike_times_far_from_unit_scale_warn(self):
        messages = self._spike_call({'window_size': 0.01})
        assert messages and 'spike times within each window' in messages[0]
        assert "Model(use_input_scaling=True), the default, divides them by one number" in messages[0]
        assert not self._spike_call({'window_size': 0.01}, use_input_scaling=True)

    def test_rates_from_fine_bins_warn_and_name_the_counts(self):
        messages = self._spike_call({'window_size': 0.1, 'bin_size': 0.001, 'convert_counts_to_rates': True})
        assert messages and 'nmi.Spikes(convert_counts_to_rates=False) keeps the counts' in messages[0]

    def test_rows_the_tasks_cut_are_checked_too(self, caplog):
        """With use_random_window_offset on, the default, each task cuts and moves its own rows. The check reads the
        rows at offset 0, so the call still reports their scale and warns."""
        rng = np.random.default_rng(17)
        spikes = [np.sort(rng.uniform(0, 20, 400)) for _ in range(3)]
        with warnings.catch_warnings(record=True) as caught, caplog.at_level(logging.INFO, logger='neural_mi'):
            warnings.simplefilter('always')
            nmi.mi(nmi.Spikes(spikes), nmi.Spikes(spikes), window_size=0.01, model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1, use_input_scaling=False), training=nmi.Training(max_epochs=1), show_progress=False, seed=0)
        assert any('spike times within each window' in str(w.message) for w in caught)
        assert 'Their scale is `x` ' in caplog.text


class TestTheCheckFindsAChannelOfOneValue:
    """The check warns about a constant channel. A channel of one value is constant in 64 bits and in 32 bits, whatever
    the arithmetic gives as its standard deviation, alone and beside another channel."""

    @staticmethod
    def _signal(value, beside, dtype, shape):
        noise = np.random.default_rng(3).standard_normal(2000)
        columns = [np.full(2000, value)] + ([] if beside is None else [beside * noise])
        data = np.c_[tuple(columns)].astype(dtype)
        return data if shape == 'rows' else np.repeat(data[:400, :, None], 5, axis=2)

    @pytest.mark.parametrize('shape', ['rows', 'windows'])
    @pytest.mark.parametrize('dtype', [np.float64, np.float32])
    @pytest.mark.parametrize('beside', [None, 1.0, 1e-9])
    @pytest.mark.parametrize('value', [0.1, 0.3, 0.7, 5.0])
    def test_in_every_precision_and_beside_every_channel(self, value, beside, dtype, shape):
        _, messages = _caught(check_streams, {'x': self._signal(value, beside, dtype, shape)}, {}, quantity='q',
                              rate=False)
        assert any('The signal `x` has constant channel(s) [0]' in m for m in messages)
        # The warnings about the offset and about one repeated value are for channels that vary.
        assert not any('channel 0' in m.lower() and 'constant channel' not in m for m in messages)

    @pytest.mark.parametrize('rows_at_once', [300, 500, 2000, 100000])
    def test_over_several_stretches_of_rows(self, rows_at_once):
        """The check reads the rows in stretches. A channel of one value over every stretch is constant. A channel
        with one value in each half of the rows varies."""
        checks = nmi.Preprocessing(check_rows_at_once=rows_at_once)
        _, messages = _caught(check_streams, {'x': self._signal(0.1, None, np.float64, 'rows')}, {}, quantity='q',
                              rate=False, preprocessing=checks)
        assert any('The signal `x` has constant channel(s) [0]' in m for m in messages)
        halves = np.where(np.arange(2000)[:, None] < 1000, 0.1, 0.2)
        _, messages = _caught(check_streams, {'x': halves}, {}, quantity='q', rate=False, preprocessing=checks)
        assert not any('constant channel' in m for m in messages)

    @pytest.mark.parametrize('call', ['rows as given', 'a window', 'a quantity over time', 'the standard transform',
                                      'zca', 'the autoregressive whitening'])
    def test_on_each_route_of_a_call(self, call):
        """A call warns about the channel on each of its routes: rows as given, a series that the window cuts, a
        series of a quantity over time and a signal behind each transform that scales or filters a channel. The
        channel has the value 0.1 in 64 bits and lies beside a channel of the scale 1e-9, so its standard deviation in
        floating point is more than a share of 1e-8 of the largest. The estimate of the Gaussian estimator is that of
        the signal without the channel."""
        rng = np.random.default_rng(5)
        x = 1e-9 * rng.standard_normal((600, 1))
        y = 1e9 * x + rng.standard_normal((600, 1))
        with_channel = np.c_[x, np.full(600, 0.1)]
        kwargs = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=1)
        run = {'rows as given': lambda data: nmi.mi(data, y, **kwargs),
               'a window': lambda data: nmi.mi(data, y, window_size=2, **kwargs),
               'a quantity over time': lambda data: nmi.transfer_entropy(source=data, target=y, history_window=2, **kwargs),
               'the standard transform': lambda data: nmi.mi(
                   data, y, preprocessing=nmi.Preprocessing(channel_transform='std'), **kwargs),
               'zca': lambda data: nmi.mi(data, y, preprocessing=nmi.Preprocessing(channel_transform='zca'), **kwargs),
               'the autoregressive whitening': lambda data: nmi.mi(
                   data, y, window_size=2, preprocessing=nmi.Preprocessing(time_transform='ar'), **kwargs)}[call]
        result, messages = _caught(run, with_channel)
        assert any('The signal `' in m and 'has constant channel(s) [1]' in m for m in messages)
        assert not any('warn_offset_above' in m or 'warn_constant_fraction_above' in m for m in messages)
        alone, _ = _caught(run, x)
        assert result.estimate == pytest.approx(alone.estimate, abs=1e-9)


class TestTheCheckOnLargeStreams:

    def test_it_reads_every_row_one_stretch_at_a_time(self):
        from neural_mi.data.check import _channel_moments
        rng = np.random.default_rng(19)
        x = rng.standard_normal((100, 2))
        x[:40, 1] = 2.0                       # constant over the first stretch only
        finite, mean, std, lowest, highest = _channel_moments(x, 40)
        assert finite.all() and np.allclose(mean, x.mean(axis=0)) and np.allclose(std, x.std(axis=0))
        assert np.array_equal(lowest, x.min(axis=0)) and np.array_equal(highest, x.max(axis=0))
        _, messages = _caught(check_streams, {'x': x}, {}, quantity='q', rate=False,
                              preprocessing=nmi.Preprocessing(check_rows_at_once=40))
        assert not any('constant channel' in m for m in messages)
        x[90, 0] = np.inf                     # in the last stretch
        with pytest.raises(ValueError, match="holds 1 value that is NaN or infinite, in channel 0"):
            check_streams({'x': x}, {}, quantity='q', rate=False)


class TestTheCheckSettings:
    """The data check's thresholds are settings of Preprocessing(...), its warnings name them, and they
    change no stream."""

    def test_scale_band(self):
        x = np.random.default_rng(21).standard_normal((200, 2)) * 30
        _, messages = _caught(check_streams, {'x': x}, {}, quantity='q', rate=False)
        assert any('Preprocessing(warn_scale_factor_above=10)' in m for m in messages)
        _, messages = _caught(check_streams, {'x': x}, {}, quantity='q', rate=False,
                              preprocessing=nmi.Preprocessing(warn_scale_factor_above=100))
        assert not any('typical scale' in m for m in messages)

    def test_predicted_share(self, caplog):
        x = _ar2()
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            check_streams({'x': x, 'y': x}, {}, quantity="transfer_entropy()", rate=True,
                          preprocessing=nmi.Preprocessing(warn_predictable_fraction_above=1.0))
        assert 'own past predicts up to' in caplog.text and "Preprocessing(time_transform='ar')" not in caplog.text

    def test_sample_rows(self):
        from neural_mi.analysis.report import report_rows
        # The first ten rows are a thousand times smaller than the rest.
        rows = {'x': torch.cat([torch.rand(10, 3, 5) * 1e-3, torch.rand(990, 3, 5)])}
        unscaled = {'use_input_scaling': False}
        scales = _spike_scales(unscaled)
        _, every = _caught(report_rows, 1000, 'windows', unscaled, rows, _SPIKE_TIMES, encoder_scales=scales)
        _, first = _caught(report_rows, 1000, 'windows', {'check_first_rows': 10, **unscaled}, rows, _SPIKE_TIMES,
                           encoder_scales=scales)
        assert not any('typical scale' in m for m in every)
        assert any('typical scale' in m and 'Preprocessing(warn_scale_factor_above=10)' in m for m in first)

    def test_they_reach_the_check_through_run_and_change_no_stream(self):
        """With the encoders' scaling off, the stream's scale warns, and a wider warn_scale_factor_above silences it."""
        x = np.random.default_rng(22).standard_normal((300, 2)).astype(np.float32) * 30
        kwargs = dict(model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1, use_input_scaling=False),
                      training=nmi.Training(max_epochs=1), show_progress=False, seed=0)
        _, plain = _caught(nmi.mi, x, x, **kwargs)
        result, wide = _caught(nmi.mi, x, x, preprocessing=nmi.Preprocessing(warn_scale_factor_above=100), **kwargs)
        assert any('typical scale' in m for m in plain) and not any('typical scale' in m for m in wide)
        assert not result.settings.get('preprocessing')

    def test_a_named_quantity_passes_them_to_both_checks(self):
        x = (np.random.default_rng(23).standard_normal((400, 1)) * 30).astype(np.float32)
        kwargs = dict(model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1, use_input_scaling=False),
                      training=nmi.Training(max_epochs=1), show_progress=False)
        _, plain = _caught(nmi.mi, x, x, window_size=1, **kwargs)
        _, wide = _caught(nmi.mi, x, x, window_size=1, preprocessing=nmi.Preprocessing(warn_scale_factor_above=100), **kwargs)
        assert any('typical scale' in m for m in plain) and not any('typical scale' in m for m in wide)


class TestTheChecksOfInputScaling:
    """The data check says which streams the encoders scale, warns about the data that channel-by-channel
    scaling serves badly, and warns about scales far from unit scale in a stream that the encoders leave as it
    is, as they do under use_input_scaling=False. Each warning names its setting of Preprocessing(...)."""

    @staticmethod
    def _messages(x, scaled=True, **settings):
        _, messages = _caught(check_streams, {'x': x}, {}, quantity='q', rate=False, encoder_scales={'x': scaled},
                              preprocessing=nmi.Preprocessing(**settings) if settings else None)
        return messages

    def test_the_report_marks_a_scaled_stream_and_says_how_to_turn_it_off(self, caplog):
        x = np.random.default_rng(30).standard_normal((300, 2))
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            check_streams({'x': x, 'y': x}, {}, quantity='q', rate=False, encoder_scales={'x': True, 'y': False})
        assert '`x`: 2 channels, scale' in caplog.text and 'centred and scaled channel by channel' in caplog.text
        assert caplog.text.count('by its encoder') == 1
        assert "Model(use_input_scaling=False) turns the encoders' scaling off." in caplog.text

    def test_far_from_unit_scale_warns_only_when_the_encoder_leaves_the_stream(self):
        x = np.random.default_rng(31).standard_normal((300, 2))
        assert not any('typical scale' in m for m in self._messages(x * 1e3))
        messages = self._messages(x * 1e3, scaled=False)
        assert any('typical scale of' in m and "Model(use_input_scaling=True), the default, centres and scales" in m
                   for m in messages)
        messages = self._messages(x + 300, scaled=False)
        assert any('typical mean of' in m and 'Preprocessing(warn_scale_factor_above=10)' in m for m in messages)

    def test_channel_scales_that_spread_widely(self):
        x = np.random.default_rng(32).standard_normal((300, 3)) * [1.0, 1.0, 30.0]
        scaled = [m for m in self._messages(x) if 'span a factor of' in m]
        assert scaled and 'Preprocessing(warn_scale_spread_above=10)' in scaled[0] and 'same weight' in scaled[0]
        assert "Model(use_input_scaling=False) keeps the channels' relative scales" in scaled[0]
        kept = [m for m in self._messages(x, scaled=False) if 'span a factor of' in m]
        assert kept and 'loudest' in kept[0] and "Model(use_input_scaling=True), the default, scales each" in kept[0]
        assert 'quiet because it carries little' in kept[0]
        assert not any('span a factor of' in m for m in self._messages(x, warn_scale_spread_above=100.0))

    def test_a_mean_too_far_from_zero_for_single_precision(self):
        x = np.random.default_rng(33).standard_normal((300, 2))
        x[:, 1] += 1e7
        messages = [m for m in self._messages(x) if 'single precision' in m]
        assert messages and messages[0].startswith('Channel 1 of the signal `x`') and 'Preprocessing(warn_offset_above=100000)' in messages[0]
        assert not any('single precision' in m for m in self._messages(x, warn_offset_above=1e8))

    def test_mostly_one_value_warns_when_the_stream_is_scaled(self):
        x = np.random.default_rng(34).standard_normal((400, 2))
        x[:380, 0] = 0.0                                     # padded or sparse: 95% zeros
        messages = [m for m in self._messages(x) if 'one repeated value' in m]
        assert messages and messages[0].startswith('In channel 0 of the signal `x`') and 'warn_constant_fraction_above=0.9' in messages[0]
        assert not any('one repeated value' in m for m in self._messages(x, scaled=False))
        assert not any('one repeated value' in m for m in self._messages(x, warn_constant_fraction_above=0.99))

    def test_heavy_tails_suggest_the_copula(self):
        rng = np.random.default_rng(35)
        heavy = [m for m in self._messages(np.exp(1.5 * rng.standard_normal((2000, 2)))) if 'heavy tails' in m]
        assert heavy and "Preprocessing(channel_transform='copula')" in heavy[0] and 'warn_heavy_tail_above=1.5' in heavy[0]
        assert not any('heavy tails' in m for m in self._messages(rng.standard_normal((2000, 2))))
        assert not any('heavy tails' in m for m in self._messages(np.exp(1.5 * rng.standard_normal((2000, 2))),
                                                                  warn_heavy_tail_above=10.0))

    def test_one_heavy_tailed_channel_is_named_in_the_singular(self):
        rng = np.random.default_rng(35)
        x = np.column_stack([np.exp(1.5 * rng.standard_normal(2000)), rng.standard_normal(2000)])
        heavy = [m for m in self._messages(x) if 'heavy tails' in m]
        assert heavy and heavy[0].startswith('Channel 0 of the signal `x` has heavy tails. In it, the standard')

    def test_a_channel_transform_settles_what_it_transforms(self):
        """The check reads the streams after Preprocessing, so a copula leaves no heavy tail to warn about."""
        rng = np.random.default_rng(36)
        x = np.exp(1.5 * rng.standard_normal((2000, 2)))
        _, messages = _caught(nmi.mi, x, x, model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                              training=nmi.Training(max_epochs=1), show_progress=False, seed=0,
                              preprocessing=nmi.Preprocessing(channel_transform='copula'))
        assert not any('heavy tails' in m for m in messages)


class TestEncodersThatScaleTheirInputs:
    """With Model(use_input_scaling=...) the encoders scale what they receive, so the scale is no warning."""

    def test_the_stream_check_leaves_the_scale_to_them(self):
        x = np.random.default_rng(20).standard_normal((200, 2)) * 1e3
        _, messages = _caught(check_streams, {'x': x}, {}, quantity='q', rate=False, encoder_scales={'x': True})
        assert not any('typical scale' in m for m in messages)

    def test_the_rows_check_leaves_the_scale_to_them(self):
        from neural_mi.analysis.report import report_rows
        rows = {'x': torch.rand(100, 3, 5) * 1e-3}
        none = {'use_input_scaling': False}
        _, plain = _caught(report_rows, 100, 'windows', none, rows, _SPIKE_TIMES, encoder_scales=_spike_scales(none))
        _, scaled = _caught(report_rows, 100, 'windows', {}, rows, _SPIKE_TIMES, encoder_scales=_spike_scales({}))
        assert any('typical scale' in m for m in plain) and not any('typical scale' in m for m in scaled)

    def test_a_named_quantity_passes_it_to_its_check(self, monkeypatch):
        """The engine checks the series of a quantity defined by time offsets before it builds the rows, with
        the scaling of its encoders."""
        import neural_mi.analysis.estimate as estimate_module

        class Built(Exception):
            pass

        def stop(*args, **kwargs):
            raise Built()
        monkeypatch.setattr(estimate_module, 'plan_by_offsets', stop)
        x = torch.randn(300, 2) * 1e3
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with pytest.raises(Built):
                nmi.active_information_storage(x, history_window=1, show_progress=False, verbose=False)
        assert not any('typical scale' in str(w.message) for w in caught)


class TestPCAWithMoreComponentsThanChannels:
    """The library warns where it caps a setting at what the data have, as Training(batch_size=...) at the training
    rows. The message names the signal in the words of the call."""

    @staticmethod
    def _warning(count, name):
        return (f"PCA(n_components=10) exceeds the {count} of `{name}`, so PCA keeps every component. A signal has as "
                f"many components as channels.")

    @staticmethod
    def _signals():
        rng = np.random.default_rng(11)
        x = rng.standard_normal((300, 3))
        return x, x + rng.standard_normal((300, 3))

    def _call(self, n_components, **more):
        x, y = self._signals()
        preprocessing = nmi.Preprocessing(channel_transform=PCA(n_components=n_components))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.mi(x, y, preprocessing=preprocessing, estimator=nmi.Estimator('gaussian'), seed=0,
                            show_progress=False, **more)
        return result, [str(w.message) for w in caught]

    @pytest.mark.parametrize('more', [{}, {'pairwise': True}])
    def test_a_call_warns_once_for_each_signal(self, more):
        _, messages = self._call(10, **more)
        assert messages == [self._warning('3 channels', 'x'), self._warning('3 channels', 'y')]

    def test_the_message_names_the_signals_of_the_call(self):
        x, y = self._signals()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.transfer_entropy(source=x, target=y[:, :1], history_window=1, show_progress=False,
                                 preprocessing=nmi.Preprocessing(channel_transform=PCA(n_components=10)),
                                 estimator=nmi.Estimator('gaussian'))
        assert [str(w.message) for w in caught] == [self._warning('3 channels', 'source'),
                                                    self._warning('1 channel', 'target')]

    def test_a_grid_that_prepares_the_data_twice_shows_the_warning_once_and_counts_it(self):
        _, messages = self._call(10, lag=[0, 1])
        assert messages[:2] == [self._warning('3 channels', 'x'), self._warning('3 channels', 'y')]
        assert all('was raised 2 times' in m for m in messages[2:]) and len(messages) == 4

    @pytest.mark.parametrize('n_components', [None, 3])
    def test_a_count_up_to_the_channels_gives_no_message(self, n_components):
        assert self._call(n_components)[1] == []

    def test_a_count_above_the_channels_gives_the_number_of_every_component(self):
        assert self._call(10)[0].estimate == self._call(None)[0].estimate
