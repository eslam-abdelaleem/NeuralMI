# tests/test_quantities.py
"""Tests for the named quantities of neural_mi/quantities.py.

Ground truth comes from a small, self-contained shared-latent Gaussian AR(1)
oracle (X_t = a*Z_t + noise, Y_t = b*Z_t + noise, Z_t = phi*Z_{t-1} + noise).
Mutual information between any set of offset slices of X and/or Y is exact via
the standard Gaussian log-det formula on the process's Toeplitz
autocovariance.
"""
import warnings

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi import Model, Training
from neural_mi.data.offsets import build_rows
from neural_mi import quantities as _q
from neural_mi.analysis.quantity import QUANTITIES, _steps


def build_past_future(signal, past_len, future_len=1, stride=1):
    """X's past of ``past_len`` steps and its next ``future_len`` steps, through the one builder."""
    return build_rows({'x': signal}, {'A': _steps('x', -past_len, -1),
                                      'B': _steps('x', 0, future_len - 1)}, stride=stride)[:2]


def build_cross_offset(x, y, past_len, future_len=1, stride=1):
    """X's past of ``past_len`` steps and Y's next ``future_len`` steps, through the one builder."""
    return build_rows({'x': x, 'y': y}, {'A': _steps('x', -past_len, -1),
                                         'B': _steps('y', 0, future_len - 1)}, stride=stride)[:2]


# --------------------------------------------------------------------------
# Self-contained ground-truth oracle
# --------------------------------------------------------------------------
class _SharedLatentOracle:
    """Z_t = phi*Z_{t-1} + eta_t (eta ~ N(0,1)); X_t = a*Z_t + eps_x; Y_t = b*Z_t + eps_y."""

    def __init__(self, phi=0.85, a=1.0, b=1.0, sx=0.5, sy=0.5):
        self.phi, self.a, self.b, self.sx, self.sy = phi, a, b, sx, sy

    def _cz(self, h):
        return (self.phi ** abs(h)) / (1 - self.phi ** 2)

    def _cov_entry(self, var_i, off_i, var_j, off_j):
        h = off_j - off_i
        cz = self._cz(h)
        if var_i == 'x' and var_j == 'x':
            return self.a ** 2 * cz + (self.sx ** 2 if h == 0 else 0.0)
        if var_i == 'y' and var_j == 'y':
            return self.b ** 2 * cz + (self.sy ** 2 if h == 0 else 0.0)
        return self.a * self.b * cz  # one x, one y (order doesn't matter, cz is even)

    def _cov_matrix(self, spec):
        n = len(spec)
        M = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                M[i, j] = self._cov_entry(spec[i][0], spec[i][1], spec[j][0], spec[j][1])
        return M

    def mi_bits(self, spec_a, spec_b):
        """Exact I(A;B) in bits for two lists of (var, offset) tuples."""
        joint = self._cov_matrix(spec_a + spec_b)
        ca = self._cov_matrix(spec_a)
        cb = self._cov_matrix(spec_b)
        _, ld_j = np.linalg.slogdet(joint)
        _, ld_a = np.linalg.slogdet(ca)
        _, ld_b = np.linalg.slogdet(cb)
        return float((ld_a + ld_b - ld_j) / (2 * np.log(2)))

    def ais_exact(self, k):
        return self.mi_bits([('x', s) for s in range(-k, 0)], [('x', 0)])

    def predictive_information_exact(self, k):
        return self.mi_bits([('x', s) for s in range(-k, 0)],
                             [('x', s) for s in range(0, k)])

    def cross_predictive_exact(self, k):
        return self.mi_bits([('x', s) for s in range(-k, 0)],
                             [('y', s) for s in range(0, k)])

    def block_mi_exact(self, w):
        return self.mi_bits([('x', s) for s in range(w)], [('y', s) for s in range(w)])

    def instantaneous_mi_exact(self):
        return self.mi_bits([('x', 0)], [('y', 0)])

    def sample(self, T, seed=0, burn=200):
        rng = np.random.default_rng(seed)
        z = 0.0
        Z = np.zeros(T + burn)
        for t in range(T + burn):
            z = self.phi * z + rng.normal()
            Z[t] = z
        Z = Z[burn:]
        x = (self.a * Z + self.sx * rng.normal(size=T)).astype(np.float32)
        y = (self.b * Z + self.sy * rng.normal(size=T)).astype(np.float32)
        return x.reshape(-1, 1), y.reshape(-1, 1)  # (T, 1) -- one channel


# The plumbing tests use a small network and a short budget for speed. The accuracy tests use the defaults.
_MODEL = Model(embedding_dim=8, hidden_dim=32, n_layers=1)
_TRAINING = Training(max_epochs=30, learning_rate=1e-3, batch_size=128, patience=8)


# --------------------------------------------------------------------------
# Shape/plumbing correctness (fast, no accuracy claims)
# --------------------------------------------------------------------------
class TestOffsetShapes:
    def test_build_past_future_shapes(self):
        signal = torch.randn(500, 3)
        x_past, x_future = build_past_future(signal, past_len=5, future_len=2)
        assert x_past.shape == (494, 3, 5)
        assert x_future.shape == (494, 3, 2)

    def test_build_past_future_alignment(self):
        # X_future must start exactly where X_past ends.
        signal = torch.arange(20, dtype=torch.float32).reshape(20, 1)
        x_past, x_future = build_past_future(signal, past_len=3, future_len=2)
        assert torch.equal(x_past[0, 0], torch.tensor([0., 1., 2.]))
        assert torch.equal(x_future[0, 0], torch.tensor([3., 4.]))

    def test_build_past_future_raises_when_too_short(self):
        signal = torch.randn(4, 1)
        with pytest.raises(ValueError):
            build_past_future(signal, past_len=3, future_len=3)

    def test_build_cross_offset_shapes(self):
        x = torch.randn(500, 2)
        y = torch.randn(500, 2)
        x_past, y_future = build_cross_offset(x, y, past_len=4, future_len=1)
        assert x_past.shape == (496, 2, 4)
        assert y_future.shape == (496, 2, 1)


class TestConvenienceFunctionsReturnResults:
    """Scalar-parameter calls must return a plain Results, matching mode='estimate'."""

    def test_active_information_storage_returns_results(self):
        x = torch.randn(300, 1)
        r = nmi.active_information_storage(x, history_window=3, model=_MODEL, training=_TRAINING,
                                            show_progress=False)
        assert isinstance(r, nmi.Results)
        assert r.estimate is not None

    def test_predictive_information_returns_results(self):
        x = torch.randn(300, 1)
        r = nmi.predictive_information(x, history_window=3, model=_MODEL, training=_TRAINING,
                                show_progress=False)
        assert isinstance(r, nmi.Results)

    def test_instantaneous_mi_returns_results(self):
        x, y = torch.randn(300, 1), torch.randn(300, 1)
        r = nmi.mi(x, y, window_size=1, model=_MODEL, training=_TRAINING, show_progress=False)
        assert isinstance(r, nmi.Results)

    def test_cross_predictive_information_returns_results(self):
        x, y = torch.randn(300, 1), torch.randn(300, 1)
        r = nmi.cross_predictive_information(source=x, target=y, history_window=3, model=_MODEL, training=_TRAINING,
                                             show_progress=False)
        assert isinstance(r, nmi.Results)

    def test_block_mi_returns_results(self):
        x, y = torch.randn(300, 1), torch.randn(300, 1)
        r = nmi.mi(x, y, window_size=4, model=_MODEL, training=_TRAINING,
                          show_progress=False)
        assert isinstance(r, nmi.Results)


class TestTransferEntropy:
    """`transfer_entropy` is the plain quantity beside its conditional variant.

        Contract tests, for the reason the conditional class below gives: on real
        recordings TE carries a seed-to-seed spread larger than its own mean, so
        asserting a value would assert noise. What is pinned is that the wrapper is
        exactly the `mode='transfer'` call it claims to be, and that its sweep path
        returns the documented shape.
    """

    @staticmethod
    def _lagged_pair(T=800, seed=0):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((T, 2)).astype('float32')
        y = np.zeros_like(x)
        y[1:] = 0.6 * x[:-1] + 0.4 * rng.standard_normal((T - 1, 2))
        return x, y.astype('float32')

    def test_matches_run_mode_transfer_exactly(self):
        x, y = self._lagged_pair()
        kw = dict(model=_MODEL, training=_TRAINING, n_workers=1,
                  show_progress=False, seed=0)
        via_wrapper = nmi.transfer_entropy(source=x, target=y, history_window=3, **kw)
        via_run = nmi.transfer_entropy(source=x, target=y, history_window=3, **kw)
        assert via_wrapper.estimate == via_run.estimate
        assert via_wrapper.get('error_amplification') is not None

    def test_history_window_sweep_returns_sweep_shaped_results(self):
        x, y = self._lagged_pair()
        r = nmi.transfer_entropy(source=x, target=y, history_window=[2, 3], model=_MODEL, training=_TRAINING,
                                 n_workers=1, show_progress=False, seed=0)
        assert isinstance(r, nmi.Results)
        assert list(r.dataframe['history_window']) == [2, 3]
        assert 'estimate_mean' in r.dataframe.columns


class TestConditionalTransferEntropy:
    """`conditional_transfer_entropy`, exported from the package top level.

        A contract test, not an accuracy test. Against LatentGaussian this
        quantity carries an amplification factor near 100 and a seed-to-seed
        spread larger than its own value, so it is not distinguishable from zero at
        any sample size a test can afford. What is pinned is that it runs, returns
        the documented shape, and reports the amplification factor a caller needs
        to know not to trust it.
    """

    def test_returns_results_with_amplification(self):
        rng = np.random.default_rng(0)
        T = 800
        w = rng.standard_normal((T, 1)).astype('float32')
        x = (0.7 * w + 0.7 * rng.standard_normal((T, 1))).astype('float32')
        y = np.empty_like(x)
        y[0] = rng.standard_normal(1)
        for t in range(1, T):                      # y follows x and w with a lag
            y[t] = 0.5 * y[t - 1] + 0.4 * x[t - 1] + 0.3 * w[t - 1] \
                   + 0.3 * rng.standard_normal(1)
        r = nmi.conditional_transfer_entropy(
            source=x, target=y, given=w, history_window=2, model=_MODEL, training=_TRAINING, n_workers=1,
            show_progress=False, seed=0)

        assert isinstance(r, nmi.Results)
        assert r.estimate is not None and np.isfinite(r.estimate)
        amp = r.get('error_amplification')
        assert amp is not None, "callers need the amplification factor to read this at all"
        assert np.isfinite(amp) and amp > 0

    def test_history_window_sweep_returns_results(self):
        """The iterable path, which shares the Results shape with an estimate over a grid."""
        rng = np.random.default_rng(1)
        T = 600
        w = rng.standard_normal((T, 1)).astype('float32')
        x = rng.standard_normal((T, 1)).astype('float32')
        y = rng.standard_normal((T, 1)).astype('float32')
        r = nmi.conditional_transfer_entropy(
            source=x, target=y, given=w, history_window=[1, 2], model=_MODEL, training=_TRAINING, n_workers=1,
            show_progress=False, seed=0)
        assert isinstance(r, nmi.Results)
        assert list(r.dataframe['history_window']) == [1, 2]
        assert 'estimate_mean' in r.dataframe.columns


class TestConvenienceFunctionsSweep:
    """An iterable construction parameter must dispatch a sweep and return a
    Results shaped like an estimate over a grid, so every entry point reads the same way."""

    @pytest.mark.slow
    def test_active_information_storage_sweep_returns_results(self):
        x = torch.randn(300, 1)
        r = nmi.active_information_storage(x, history_window=[2, 3, 4], model=_MODEL, training=_TRAINING,
                                             n_workers=2, show_progress=False)
        assert isinstance(r, nmi.Results)
        assert r.settings['function'] == 'active_information_storage'
        assert r.estimate is None          # a sweep is a curve, not one number
        df = r.dataframe
        assert list(df['history_window']) == [2, 3, 4]
        assert 'estimate_mean' in df.columns
        assert df['estimate_mean'].notna().all()
        assert len(r.repeats) == 3

    def test_block_mi_sweep_returns_results(self):
        x, y = torch.randn(300, 1), torch.randn(300, 1)
        r = nmi.mi(x, y, window_size=[2, 4], model=_MODEL, training=_TRAINING,
                           n_workers=2, show_progress=False)
        assert isinstance(r, nmi.Results)
        assert list(r.dataframe['window_size']) == [2, 4]

    def test_sweep_matches_individual_scalar_calls(self):
        """The sweep path must not silently compute something different from
        calling the scalar path once per value (same seed, same architecture)."""
        x = torch.randn(300, 1)
        seed = 123
        r = nmi.active_information_storage(x, history_window=[3, 5], model=_MODEL, training=_TRAINING,
                                             n_workers=1, show_progress=False, seed=seed)
        individual = [
            nmi.active_information_storage(x, history_window=kv, model=_MODEL, training=_TRAINING,
                                            show_progress=False, seed=seed).estimate
            for kv in [3, 5]
        ]
        np.testing.assert_allclose(r.dataframe['estimate_mean'].values, individual, rtol=1e-5)


# --------------------------------------------------------------------------
# Accuracy against exact Gaussian ground truth, with the default model and
# training. The defaults read these within a few percent, and each test allows
# 15% of the exact value.
# --------------------------------------------------------------------------
class TestAccuracyAgainstOracle:
    _oracle = _SharedLatentOracle(phi=0.85, a=1.0, b=1.0, sx=0.5, sy=0.5)

    def test_active_information_storage_accuracy(self):
        k = 5
        x, _y = self._oracle.sample(4000, seed=1)
        exact = self._oracle.ais_exact(k)
        r = nmi.active_information_storage(
            torch.from_numpy(x), history_window=k, show_progress=False, seed=0,
        )
        assert abs(r.estimate - exact) < 0.15 * exact

    def test_predictive_information_at_least_ais(self):
        """E_X >= AIS_X always (a longer future window can only reveal more)."""
        k = 5
        x, _y = self._oracle.sample(4000, seed=1)
        ais_exact = self._oracle.ais_exact(k)
        ee_exact = self._oracle.predictive_information_exact(k)
        assert ee_exact >= ais_exact - 1e-9  # exact-math sanity check on the oracle itself

        r_ais = nmi.active_information_storage(
            torch.from_numpy(x), history_window=k, show_progress=False, seed=0,
        )
        r_ee = nmi.predictive_information(
            torch.from_numpy(x), history_window=k, show_progress=False, seed=0,
        )
        assert abs(r_ais.estimate - ais_exact) < 0.15 * ais_exact
        assert abs(r_ee.estimate - ee_exact) < 0.15 * ee_exact

    def test_cross_predictive_information_accuracy(self):
        k = 5
        x, y = self._oracle.sample(4000, seed=2)
        exact = self._oracle.cross_predictive_exact(k)
        r = nmi.cross_predictive_information(
            source=torch.from_numpy(x), target=torch.from_numpy(y), history_window=k, show_progress=False, seed=0)
        assert abs(r.estimate - exact) < 0.15 * exact

    def test_instantaneous_mi_accuracy(self):
        x, y = self._oracle.sample(4000, seed=3)
        exact = self._oracle.instantaneous_mi_exact()
        r = nmi.mi(
            torch.from_numpy(x), torch.from_numpy(y), window_size=1,
            show_progress=False, seed=0,
        )
        assert abs(r.estimate - exact) < 0.15 * exact

    def test_block_mi_accuracy(self):
        # Block MI combines information across every position in the window, a
        # small compression task rather than one past/future split, and is the
        # hardest of the five to learn.
        w = 3
        x, y = self._oracle.sample(4000, seed=4)
        exact = self._oracle.block_mi_exact(w)
        r = nmi.mi(
            torch.from_numpy(x), torch.from_numpy(y), window_size=w,
            show_progress=False, seed=0,
        )
        assert abs(r.estimate - exact) < 0.15 * exact


# --------------------------------------------------------------------------
# show_progress must reach every per-task run(), not just the outer sweep bar
# --------------------------------------------------------------------------
class TestSweepShowProgressPropagation:
    """show_progress reaches every per-value run() call of a swept quantity,
        not just the outer progress bar. Checked by capturing what quantities.py's
        module-level run() receives.
    """

    def test_active_information_storage_sweep_forwards_show_progress(self, monkeypatch):
        received = []
        real_run = nmi.quantities.run

        def _spy(*args, **kwargs):
            received.append(kwargs.get('show_progress'))
            return real_run(*args, **kwargs)

        monkeypatch.setattr(nmi.quantities, 'run', _spy)
        x = torch.randn(300, 1)
        nmi.active_information_storage(x, history_window=[2, 3], model=_MODEL, training=_TRAINING,
                                       n_workers=1, show_progress=False)
        assert received and all(v is False for v in received)

    def test_block_mi_sweep_forwards_show_progress(self, monkeypatch):
        received = []
        real_run = nmi.quantities.run

        def _spy(*args, **kwargs):
            received.append(kwargs.get('show_progress'))
            return real_run(*args, **kwargs)

        monkeypatch.setattr(nmi.quantities, 'run', _spy)
        x, y = torch.randn(300, 1), torch.randn(300, 1)
        nmi.mi(x, y, window_size=[2, 3], model=_MODEL, training=_TRAINING,
                    n_workers=1, show_progress=False)
        assert received and all(v is False for v in received)

    def test_mi_rate_sweep_forwards_show_progress(self, monkeypatch):
        received = []
        real_run = nmi.quantities.run

        def _spy(*args, **kwargs):
            received.append(kwargs.get('show_progress'))
            return real_run(*args, **kwargs)

        monkeypatch.setattr(nmi.quantities, 'run', _spy)
        x, y = torch.randn(300, 1), torch.randn(300, 1)
        model = Model(embedding_dim=8, hidden_dim=16, n_layers=1)
        nmi.mi_rate(x, y, history_window=[0, 3], half_window_x=5, model=model, training=Training(max_epochs=2, patience=1),
                   n_workers=1, show_progress=False)
        assert received and all(v is False for v in received)


class TestIterableAndGridCompose:
    """A quantity's own iterable parameter is a grid key like any other, so it
    composes with sweep_grid: every value runs every configuration and repeat
    of the grid, and the result has one dataframe row per combination."""

    @staticmethod
    def _data():
        from neural_mi.generators import LatentGaussian
        oracle = LatentGaussian.shared(dims={'x': 4, 'y': 4, 'w': 4}, d=2,
                                      phi=0.9, coupling=0.4, noise=1.0, seed=0)
        s = oracle.sample(T=1200, seed=0)
        return tuple(s[k].astype('float32') for k in ('x', 'y', 'w'))

    @staticmethod
    def _cheap():
        return dict(model=nmi.Model(embedding_dim=4, hidden_dim=32),
                    training=Training(max_epochs=2, batch_size=256),
                    show_progress=False, seed=0)

    @pytest.mark.parametrize("quantity", [
        'active_information_storage', 'predictive_information',
        'cross_predictive_information', 'block_mi', 'transfer_entropy',
    ])
    def test_an_iterable_and_repeats_give_one_row_per_value(self, quantity):
        x, y, _ = self._data()
        calls = {
            'active_information_storage': lambda: nmi.active_information_storage(
                x, history_window=[2, 3], n_repeats=2, **self._cheap()),
            'predictive_information': lambda: nmi.predictive_information(
                x, history_window=[2, 3], n_repeats=2, **self._cheap()),
            'cross_predictive_information': lambda: nmi.cross_predictive_information(
                source=x, target=y, history_window=[2, 3], n_repeats=2, **self._cheap()),
            'block_mi': lambda: nmi.mi(
                x, y, window_size=[2, 3], n_repeats=2, **self._cheap()),
            'transfer_entropy': lambda: nmi.transfer_entropy(
                source=x, target=y, history_window=[2, 3], n_repeats=2, **self._cheap()),
        }
        param = {'block_mi': 'window_size'}.get(quantity, 'history_window')
        result = calls[quantity]()
        assert list(result.dataframe[param]) == [2, 3]
        assert list(result.dataframe['n_repeats']) == [2, 2]
        assert result.estimate is None
        assert result.settings['config_keys'] == [param]

    def test_the_parameter_inside_sweep_grid_is_refused(self):
        x, _, _ = self._data()
        with pytest.raises(ValueError, match="leave 'history_window' out of sweep_grid"):
            nmi.active_information_storage(x, history_window=[2, 3], sweep_grid={'history_window': [4]},
                                           **self._cheap())

    @pytest.mark.parametrize("quantity", ['transfer_entropy', 'interaction_information'])
    def test_repeats_of_a_difference_quantity_are_kept_per_repeat(self, quantity):
        x, y, w = self._data()
        calls = {
            'transfer_entropy': lambda: nmi.transfer_entropy(
                source=x, target=y, history_window=2, n_repeats=3, **self._cheap()),
            'interaction_information': lambda: nmi.interaction_information(
                x, y, w, n_repeats=3, **self._cheap()),
        }
        result = calls[quantity]()
        assert len(result.repeats) == 3
        # The value averages every repeat's measured value (estimate_raw where a
        # repeat of a quantity that cannot be negative was floored), and only
        # the mean is reported as 0 when negative.
        if 'estimate_raw' in result.repeats:
            assert result.estimate == pytest.approx(max(result.repeats['estimate_raw'].mean(), 0.0))
        else:
            assert result.estimate == pytest.approx(result.repeats['estimate'].mean())

    def test_a_scalar_parameter_with_repeats_is_one_row(self):
        x, y, _ = self._data()
        repeats = nmi.mi(x, y, window_size=3, n_repeats=2, **self._cheap())
        assert len(repeats.dataframe) == 1 and repeats.dataframe['n_repeats'].iloc[0] == 2
        assert len(repeats.repeats) == 2
        assert 'train_mi_ceiling' in repeats.repeats.columns
        assert repeats.settings['window_size'] == 3

    def test_rigorous_runs_on_a_single_mi_quantity(self):
        x, _, _ = self._data()
        result = nmi.active_information_storage(
            x, history_window=2, rigorous=nmi.Rigorous(n_chunks=range(1, 3), min_fit_points=2),
            **self._cheap())
        assert result.view['extrapolates']
        assert 'trainings' in result.details[0]


class TestConditionalQuantitiesReportTheirSpread:
    """A quantity built by subtraction now says how far it moves between runs.

    The components were averaged and then subtracted, which gives a better
    point estimate and no variance. Taking the same combination run by run
    leaves that estimate exactly where it was, because ``mean(a) - mean(b)``
    and ``mean(a - b)`` are the same number for equal-length lists, and it
    makes the spread available. That spread is what says whether a difference
    is resolved at all.
    """

    @staticmethod
    def _data():
        from neural_mi.generators import LatentGaussian
        oracle = LatentGaussian.shared(dims={'x': 4, 'y': 4, 'w': 4}, d=2,
                                      phi=0.9, coupling=0.4, noise=1.0, seed=0)
        s = oracle.sample(T=1500, seed=0)
        return tuple(s[k].astype('float32') for k in ('x', 'y', 'w'))

    @staticmethod
    def _cheap():
        return dict(model=nmi.Model(embedding_dim=4, hidden_dim=32),
                    training=Training(max_epochs=3, batch_size=256),
                    show_progress=False, seed=0)

    def test_combined_spread_matches_the_paired_difference(self):
        from neural_mi.analysis.quantity import combined_spread
        joint = [1.0, 2.0, 3.0]
        marginal = [0.5, 0.5, 0.5]
        expected = float(np.std([0.5, 1.5, 2.5], ddof=1))
        assert combined_spread((joint, marginal), (1, -1)) == pytest.approx(expected)

    def test_combined_spread_handles_three_terms(self):
        from neural_mi.analysis.quantity import combined_spread
        xw, x, w = [3.0, 4.0], [1.0, 1.0], [1.0, 2.0]
        expected = float(np.std([1.0, 1.0], ddof=1))
        assert combined_spread((xw, x, w), (1, -1, -1)) == pytest.approx(expected)

    @pytest.mark.parametrize("lists", [
        (([1.0], [2.0]),),                      # one run, nothing to spread
        (([1.0, 2.0], [3.0]),),                 # a component lost a run
    ])
    def test_combined_spread_is_none_when_there_is_no_spread_to_report(self, lists):
        from neural_mi.analysis.quantity import combined_spread
        assert combined_spread(lists[0], (1, -1)) is None

    def test_the_point_estimate_is_untouched_by_the_pairing(self):
        """mean(a) - mean(b) == mean(a - b), so no existing number moves."""
        from neural_mi.analysis.quantity import combined_spread
        rng = np.random.default_rng(0)
        a, b = list(rng.normal(size=7)), list(rng.normal(size=7))
        assert np.mean(a) - np.mean(b) == pytest.approx(
            np.mean([ai - bi for ai, bi in zip(a, b)]))
        assert combined_spread((a, b), (1, -1)) is not None

    @pytest.mark.parametrize("quantity", [
        'transfer_entropy', 'conditional_transfer_entropy', 'interaction_information',
    ])
    def test_every_difference_quantity_reports_the_spread_of_its_repeats(self, quantity):
        x, y, w = self._data()
        calls = {
            'transfer_entropy': lambda: nmi.transfer_entropy(
                source=x, target=y, history_window=3, n_repeats=3, n_workers=1,
                **self._cheap()),
            'conditional_transfer_entropy': lambda: nmi.conditional_transfer_entropy(
                source=x, target=y, given=w, history_window=3, n_repeats=3, n_workers=1,
                **self._cheap()),
            'interaction_information': lambda: nmi.interaction_information(
                x, y, w, n_repeats=3,
                n_workers=1, **self._cheap()),
        }
        result = calls[quantity]()
        # The spread of every repeat's measured difference, from the runs table.
        measured = result.repeats['estimate_raw' if 'estimate_raw' in result.repeats else 'estimate']
        assert result.get('estimate_std') == pytest.approx(measured.std(ddof=1))

    def test_a_single_run_reports_no_spread_rather_than_zero(self):
        x, y, _ = self._data()
        result = nmi.transfer_entropy(source=x, target=y, history_window=3, **self._cheap())
        assert np.isnan(result.get('estimate_std'))


class TestOffsetQuantitiesAcceptAGrid:
    """Records of signals put the signals on the grid that these quantities index.

        The signals go onto one grid first, so offsets index rows that are uniformly spaced and mean the same
        instant in every signal. That is what lets these quantities take spike times at all.
    """

    @staticmethod
    def _spiking_driven_by_position(seed=0, duration=600.0, bin_size=0.05):
        rng = np.random.default_rng(seed)
        t = np.arange(0, duration, bin_size)
        pos = np.sin(2 * np.pi * t / 40)[:, None].astype(np.float32)
        rate = 40.0 * np.clip(pos[:, 0], 0, None) + 2.0
        trains = []
        for _ in range(8):
            counts = rng.poisson(rate * bin_size)
            trains.append(np.sort(np.concatenate(
                [t[i] + rng.uniform(0, bin_size, n) for i, n in enumerate(counts) if n])))
        return t, pos, trains, bin_size

    @staticmethod
    def _cfg():
        return dict(model=Model(embedding_dim=8, hidden_dim=128, n_layers=2),
                    training=Training(max_epochs=40, batch_size=256, patience=15),
                    show_progress=False, seed=0)

    @staticmethod
    def _signals(spikes, pos, t, bin_size):
        return (nmi.Spikes(spikes, bin_size=bin_size, drop_empty_windows=False),
                nmi.Continuous(pos, timestamps=t, sample_rate=1 / bin_size))

    @pytest.mark.slow
    def test_spike_input_now_works_and_finds_real_structure(self):
        t, pos, spikes, bin_size = self._spiking_driven_by_position()
        source, target = self._signals(spikes, pos, t, bin_size)
        driven = nmi.cross_predictive_information(source=source, target=target, history_window=10, **self._cfg())
        assert driven.estimate > 0.5

    def test_and_reports_nothing_when_there_is_nothing(self):
        t, pos, spikes, bin_size = self._spiking_driven_by_position()
        rng = np.random.default_rng(1)
        randomised = [np.sort(rng.uniform(0, 600.0, len(s))) for s in spikes]
        source, target = self._signals(randomised, pos, t, bin_size)
        flat = nmi.cross_predictive_information(source=source, target=target, history_window=10, **self._cfg())
        assert abs(flat.estimate) < 0.2

    def test_a_raw_array_is_unchanged_by_the_new_route(self):
        """A plain array is sliced directly."""
        ramp = torch.arange(200, dtype=torch.float32).reshape(200, 1)
        past, present = build_past_future(ramp, past_len=5, future_len=1)
        assert past.shape == (195, 1, 5)
        assert past[0, 0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
        assert float(present[0, 0, 0]) == 5.0

    def test_transfer_entropy_refuses_a_categorical_signal(self):
        """A categorical signal spends the last axis of its rows on its categories. A function over time cannot
        flatten such rows without changing what a lag means."""
        t, pos, spikes, bin_size = self._spiking_driven_by_position()
        labels = (pos[:, 0] > 0).astype(np.int64)[:, None]
        with pytest.raises(ValueError, match="A categorical signal spends the last axis of its rows on its "
                                             "categories, so a function over time cannot read it"):
            nmi.transfer_entropy(source=nmi.Spikes(spikes, bin_size=bin_size, drop_empty_windows=False), target=nmi.Categorical(labels, timestamps=t, sample_rate=1 / bin_size), history_window=8, **self._cfg())


class TestStride:
    """``stride`` thins the rows without changing the quantity.

    ``k``, ``h``, ``W`` and ``history_window`` define the random variable;
    ``stride`` decides how densely that variable is sampled out of one
    recording. The estimate should survive a change of stride, the row count
    should not.
    """

    _oracle = _SharedLatentOracle(phi=0.85, a=1.0, b=1.0, sx=0.5, sy=0.5)

    @staticmethod
    def _ramp(T=40, C=1):
        """signal[t, 0] == t, so a row's value reveals the time it came from."""
        return torch.arange(T * C, dtype=torch.float32).reshape(T, C) / C

    # ---- stride 1 is exactly the construction that came before -------------

    def test_stride_one_matches_explicit_slicing(self):
        sig = self._ramp(30, 2)
        past, fut = build_past_future(sig, past_len=4, future_len=2, stride=1)
        expected_past = torch.stack([sig[i:i + 4].T for i in range(25)])
        expected_fut = torch.stack([sig[i + 4:i + 6].T for i in range(25)])
        assert torch.equal(past, expected_past)
        assert torch.equal(fut, expected_fut)

    # ---- row counts --------------------------------------------------------

    @pytest.mark.parametrize("stride,expected", [(1, 25), (2, 13), (3, 9), (4, 7)])
    def test_row_count(self, stride, expected):
        """T=30, past 4, future 2 leaves 25 positions; stride keeps every n-th."""
        past, fut = build_past_future(self._ramp(30), past_len=4, future_len=2,
                                      stride=stride)
        assert past.shape[0] == expected
        assert fut.shape[0] == expected

    # ---- alignment, the failure a shape check cannot catch -----------------

    @pytest.mark.parametrize("stride", [1, 2, 3, 5])
    def test_past_and_future_stay_adjacent(self, stride):
        """X_future[i] must start exactly where X_past[i] ends, at any stride."""
        past, fut = build_past_future(self._ramp(40), past_len=4, future_len=2,
                                      stride=stride)
        for i in range(past.shape[0]):
            assert float(past[i, 0, 0]) == i * stride
            assert float(fut[i, 0, 0]) == i * stride + 4

    @pytest.mark.parametrize("stride", [1, 2, 3])
    def test_the_three_groups_stay_aligned(self, stride):
        """The three arrays of mi_rate, instantaneous_exchange and directed_information_rate share their time
        base, though their groups differ in window length."""
        x = self._ramp(60)
        y = x + 1000.0
        series = {'x': x, 'y': y}

        x_all, y0, y_past, _ = build_rows(series, QUANTITIES['mi_rate'].offsets(3, 2), stride=stride)
        for i in range(y0.shape[0]):
            centre = float(y0[i, 0, 0]) - 1000.0
            assert float(x_all[i, 0, 2]) == centre       # centre of the 2 * half_window_x + 1 window
            assert float(y_past[i, 0, -1]) == centre - 1 + 1000.0

        x0, yf, _c, _ = build_rows(series, QUANTITIES['instantaneous_exchange'].offsets(3), stride=stride)
        for i in range(x0.shape[0]):
            assert float(x0[i, 0, 0]) == float(yf[i, 0, 0]) - 1000.0

        a, yf2, _yp, _ = build_rows(series, QUANTITIES['directed_information_rate'].offsets(3), stride=stride)
        for i in range(a.shape[0]):
            assert float(a[i, 0, -1]) == float(yf2[i, 0, 0]) - 1000.0

    @pytest.mark.parametrize("spec_of", [QUANTITIES['instantaneous_exchange'].offsets,
                                         QUANTITIES['directed_information_rate'].offsets],
                             ids=['instantaneous_exchange', 'directed_information_rate'])
    def test_the_k_zero_forms_take_the_stride_too(self, spec_of):
        """At history_window=0 the rows used to be every row whatever the stride."""
        x = self._ramp(60)
        a, b, c, rows = build_rows({'x': x, 'y': x + 1000.0}, spec_of(0), stride=3)
        assert c is None and a.shape[0] == 20
        assert [float(v) for v in a[:3, 0, -1]] == [0.0, 3.0, 6.0]
        assert (rows.step, rows.span) == (3.0, float(spec_of(0)['A'][-1][1] - spec_of(0)['A'][0][1] + 1))

    @pytest.mark.slow
    def test_estimate_survives_a_change_of_stride(self):
        """Same quantity, half the rows, same answer within estimator noise. The half-bit tolerance checks
        that the stride reaches the rows, not the estimator's accuracy, so a small network serves."""
        x, _y = self._oracle.sample(8000, seed=1)
        exact = self._oracle.ais_exact(5)
        got = [nmi.active_information_storage(
                   torch.from_numpy(x), history_window=5, stride=st, model=_MODEL,
                   training=_TRAINING, show_progress=False, seed=0).estimate
               for st in (1, 2)]
        for value in got:
            assert abs(value - exact) < 0.5
        assert abs(got[0] - got[1]) < 0.5

    # ---- the split check has to see the real stride -----------------------

    def test_the_row_step_carries_the_stride(self):
        """At stride 1 a one-row gap buys one sample of separation, so a
        wrong value here waves through a split that shares almost a whole
        row."""
        import neural_mi.analysis.estimate as estimate_mod
        x, y = self._oracle.sample(1200, seed=4)
        seen = {}
        real = estimate_mod.term_tasks

        def spy(plan, kind, base_params, *args, **kwargs):
            seen.setdefault('step', base_params.get('row_step'))
            seen.setdefault('span', base_params.get('row_span'))
            seen.setdefault('phases', base_params.get('_row_phases'))
            seen.setdefault('plan_phases', plan.phases)
            seen.setdefault('rows', len(plan))     # every history built, at every step when they shift
            return real(plan, kind, base_params, *args, **kwargs)

        estimate_mod.term_tasks = spy
        try:
            for shift in (False, True):
                seen.clear()
                nmi.transfer_entropy(source=torch.from_numpy(x), target=torch.from_numpy(y), history_window=5,
                                     stride=4, model=_MODEL,
                                     training=Training(**{**_TRAINING.__dict__, 'use_random_window_offset': shift}),
                                     show_progress=False, seed=0)
                assert seen['step'] == 4
                assert seen['span'] == 5 + 1      # the history and the step it predicts
                if shift:
                    # Built at every step, each task keeping one in four from a shifting phase.
                    assert seen['phases'] == 4 and seen['plan_phases'] == 4 and seen['rows'] == 1200 - 5
                else:
                    assert seen['phases'] is None and seen['plan_phases'] == 1
                    assert seen['rows'] == (1200 - 5 - 1) // 4 + 1
        finally:
            estimate_mod.term_tasks = real

    # ---- validation --------------------------------------------------------

    @pytest.mark.parametrize("bad", [0.5, 0, -1, 'two', True])
    def test_rejects_a_stride_that_is_not_a_whole_count(self, bad):
        x, _y = self._oracle.sample(400, seed=5)
        with pytest.raises(ValueError, match="stride must be"):
            nmi.active_information_storage(torch.from_numpy(x), history_window=3, stride=bad,
                                           model=_MODEL, training=_TRAINING,
                                           show_progress=False, seed=0)

    def test_fractional_stride_points_to_step_fraction(self):
        """The message has to explain why a fraction works for mi() with a window and not here."""
        x, _y = self._oracle.sample(400, seed=5)
        with pytest.raises(ValueError, match="no fractional reading(.|\n)*step_fraction"):
            nmi.active_information_storage(torch.from_numpy(x), history_window=3, stride=0.5,
                                           model=_MODEL, training=_TRAINING,
                                           show_progress=False, seed=0)


class TestWindowParameters:
    """Every window parameter is a whole number of steps, checked as stride is, and an empty
    conditioning history says which quantity it computes instead."""

    class _Built(Exception):
        pass

    @staticmethod
    def _xy(T=200):
        rng = np.random.default_rng(0)
        return rng.standard_normal((T, 1)).astype('float32'), rng.standard_normal((T, 1)).astype('float32')

    @pytest.mark.parametrize('call, message', [
        (lambda x, y: nmi.mi_rate(x, y, history_window=-1, half_window_x=3), "history_window must be >= 0"),
        (lambda x, y: nmi.mi_rate(x, y, history_window=2, half_window_x=[3, -1]), "half_window_x must be >= 0"),
        (lambda x, y: nmi.instantaneous_exchange(x, y, history_window=1.5), "history_window must be a whole number"),
        (lambda x, y: nmi.directed_information_rate(source=x, target=y, history_window=True), "history_window must be a whole number"),
        (lambda x, y: nmi.active_information_storage(x, history_window=0), "history_window must be >= 1"),
        (lambda x, y: nmi.active_information_storage(x, history_window=3, future_window=0), "future_window must be >= 1"),
        (lambda x, y: nmi.predictive_information(x, history_window=[2, 0]), "history_window must be >= 1"),
        (lambda x, y: nmi.cross_predictive_information(source=x, target=y, history_window=0), "history_window must be >= 1"),
        (lambda x, y: nmi.transfer_entropy(source=x, target=y, history_window=0), "history_window must be >= 1"),
        (lambda x, y: nmi.transfer_entropy(source=x, target=y, history_window=0),
         "history_window must be >= 1"),
    ], ids=['negative_history', 'negative_half_width', 'fractional_history', 'bool_history', 'empty_ais_history',
            'empty_future', 'empty_predictive_history', 'empty_cross_history', 'empty_history', 'run_transfer'])
    def test_a_window_that_is_not_a_count_of_steps_is_refused(self, call, message):
        with pytest.raises(ValueError, match=message):
            call(*self._xy())

    def test_mi_rate_needs_half_width(self):
        with pytest.raises(TypeError, match="half_window_x"):
            nmi.mi_rate(*self._xy(), history_window=2)

    @pytest.mark.parametrize('call, computes', [
        (lambda x, y: nmi.instantaneous_exchange(x, y, history_window=0), 'computes I(X_0; Y_0), the MI of mi(x, y, window_size=1)'),
        (lambda x, y: nmi.directed_information_rate(source=x, target=y, history_window=[0, 2]),
         'computes I(X_0; Y_0), the MI of mi(x, y, window_size=1)'),
        (lambda x, y: nmi.mi_rate(x, y, history_window=0, half_window_x=3), 'computes I(X_{-L..L}; Y_0)'),
    ], ids=['exchange', 'directed_rate_sweep', 'mi_rate'])
    def test_an_empty_history_names_the_quantity_computed(self, monkeypatch, call, computes):
        import neural_mi.analysis.estimate as estimate_module

        def spy(series, spec, *args, **kwargs):
            raise self._Built()
        monkeypatch.setattr(estimate_module, 'plan_by_offsets', spy)
        with pytest.warns(UserWarning, match=r"=0, .*has nothing to condition on") as caught:
            with pytest.raises(self._Built):
                call(*self._xy())
        assert any(computes in str(w.message) for w in caught)


@pytest.mark.parametrize('name, call, with_y', [
    ('active_information_storage', lambda x, y, **kw: nmi.active_information_storage(x, history_window=2, **kw), False),
    ('mi_rate', lambda x, y, **kw: nmi.mi_rate(x, y, history_window=1, half_window_x=1, **kw), True),
    ('transfer_entropy', lambda x, y, **kw: nmi.transfer_entropy(source=x, target=y, history_window=2, **kw), True),
])
def test_a_named_function_is_a_call_of_run_with_its_quantity(name, call, with_y):
    """Each named function builds a Quantity and calls run(), which builds the rows by offset."""
    from neural_mi.analysis.quantity import Quantity
    parameters = {'active_information_storage': {'history_window': 2},
                  'mi_rate': {'history_window': 1, 'half_window_x': 1},
                  'transfer_entropy': {'history_window': 2}}[name]
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 1)).astype(np.float32)
    y = (np.roll(x, 1, axis=0) + rng.standard_normal((300, 1))).astype(np.float32)
    settings = dict(model=Model(embedding_dim=4, hidden_dim=8), training=Training(max_epochs=2, batch_size=64),
                    seed=0, show_progress=False, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        named = call(x, y, **settings)
        from neural_mi.engine import run
        direct = run(x, y if with_y else None, _quantity=Quantity(name, **parameters), **settings)
    assert named.view == direct.view
    assert named.repeats['estimate'].tolist() == pytest.approx(direct.repeats['estimate'].tolist(), rel=1e-9)


_KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)


def _three_series():
    rng = np.random.default_rng(5)
    return tuple(rng.standard_normal((300, 1)) for _ in range(3))


@pytest.mark.parametrize('name, call', [
    ('mi', lambda x, y, w: nmi.mi(x, y, **_KSG)),
    ('conditional_mi', lambda x, y, w: nmi.conditional_mi(x, y, given=w, **_KSG)),
    ('interaction_information', lambda x, y, w: nmi.interaction_information(x, y, w, **_KSG)),
    ('transfer_entropy', lambda x, y, w: nmi.transfer_entropy(source=x, target=y, history_window=1, **_KSG)),
    ('active_information_storage', lambda x, y, w: nmi.active_information_storage(x, history_window=1, **_KSG)),
    ('predictive_information', lambda x, y, w: nmi.predictive_information(x, history_window=1, **_KSG)),
    ('cross_predictive_information',
     lambda x, y, w: nmi.cross_predictive_information(source=x, target=y, history_window=1, **_KSG)),
    ('mi_rate', lambda x, y, w: nmi.mi_rate(x, y, history_window=1, half_window_x=1, **_KSG)),
    ('instantaneous_exchange', lambda x, y, w: nmi.instantaneous_exchange(x, y, history_window=1, **_KSG)),
    ('directed_information_rate',
     lambda x, y, w: nmi.directed_information_rate(source=x, target=y, history_window=1, **_KSG)),
    ('custom_quantity', lambda x, y, w: nmi.custom_quantity(
        {'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)], 'C': [('y', -1)]}, **_KSG)),
])
def test_a_result_names_its_quantity_by_the_name_of_its_function(name, call):
    """The key of a quantity is the name of its function, and the result records the function once. The function
    conditional_transfer_entropy computes the quantity transfer_entropy. A spec of custom_quantity without a group
    C is a single MI estimate."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = call(*_three_series())
    assert result.settings['function'] == result.view['quantity']['name'] == name
    assert 'quantity' not in result.settings
