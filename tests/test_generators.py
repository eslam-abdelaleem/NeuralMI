# tests/testnmi.generators.py
"""Every generator reports the quantity an estimate should be checked against.

These tests assert the reported value is right, not merely that data comes out
with the expected shape: a generator whose stated truth is wrong is worse than
no generator, since it silently invalidates whatever is validated against it.
"""
import inspect
import re
import warnings
from decimal import Decimal, localcontext

import numpy as np
import neural_mi as nmi
import pytest
import torch

from neural_mi.generators import (
    LatentGaussian,
    generate_categorical_pair,
    generate_correlated_gaussians,
    generate_lagged_pair,
    generate_nonlinear_from_latent,
    generate_spike_pair,
    generate_windowed_multichannel,
    generate_windowed_oscillatory,
    generate_xor_pair,
    mi_to_rho,
    pmf_mi_bits,
    symmetric_joint_pmf,
)


class TestPmfHelpers:
    def test_symmetric_pmf_is_a_distribution_with_uniform_marginals(self):
        p = symmetric_joint_pmf(4, 0.85)
        assert p.sum() == pytest.approx(1.0)
        assert p.sum(0) == pytest.approx(np.full(4, 0.25))
        assert p.sum(1) == pytest.approx(np.full(4, 0.25))

    def test_independence_gives_zero_mi(self):
        """rho = 1/n_levels makes the two independent, so the MI is exactly 0."""
        for k in (2, 3, 5):
            assert pmf_mi_bits(symmetric_joint_pmf(k, 1.0 / k)) == pytest.approx(0.0, abs=1e-12)

    def test_mi_rises_monotonically_towards_log2_levels(self):
        vals = [pmf_mi_bits(symmetric_joint_pmf(4, r)) for r in (0.3, 0.5, 0.7, 0.9, 0.99)]
        assert all(b > a for a, b in zip(vals, vals[1:]))
        assert vals[-1] < np.log2(4)


class TestSpikePair:
    @pytest.mark.parametrize('coding', ['count', 'timing'])
    def test_shapes_and_reported_mi(self, coding):
        x, y, mi = generate_spike_pair(n_windows=200, n_channels=5, coding=coding, seed=0)
        assert len(x) == len(y) == 5
        for spikes in x + y:
            assert isinstance(spikes, np.ndarray)
            assert np.all(np.diff(spikes) >= 0), "spike times must be sorted"
        assert mi == pytest.approx(pmf_mi_bits(symmetric_joint_pmf(4, 0.85)))

    def test_reported_mi_matches_the_latent_pmf(self):
        for n_levels, rho in ((2, 0.9), (4, 0.85), (6, 0.7)):
            _, _, mi = generate_spike_pair(n_windows=50, n_levels=n_levels, rho=rho, seed=0)
            assert mi == pytest.approx(pmf_mi_bits(symmetric_joint_pmf(n_levels, rho)))

    def test_spikes_stay_inside_their_windows(self):
        n_windows, w = 40, 0.5
        x, _, _ = generate_spike_pair(n_windows=n_windows, window_size=w, seed=0)
        for spikes in x:
            assert spikes.min() >= 0.0
            assert spikes.max() <= n_windows * w

    def test_count_coding_puts_the_information_in_the_rate(self):
        """Under 'count' the per-window spike count is the latent, so counts vary."""
        x, _, _ = generate_spike_pair(n_windows=300, n_channels=1, coding='count',
                                      window_size=1.0, seed=0)
        counts = np.bincount(x[0].astype(int), minlength=300)[:300]
        assert len(set(counts.tolist())) > 1

    def test_timing_coding_leaves_the_count_uninformative(self):
        """Under 'timing' the count is drawn independently for each population."""
        x, y, _ = generate_spike_pair(n_windows=400, n_channels=1, coding='timing',
                                      window_size=1.0, seed=0)
        cx = np.bincount(x[0].astype(int), minlength=400)[:400]
        cy = np.bincount(y[0].astype(int), minlength=400)[:400]
        # Independent draws: the two count series should be essentially uncorrelated.
        assert abs(np.corrcoef(cx, cy)[0, 1]) < 0.2

    def test_lag_delays_the_second_population(self):
        """Y's content starts `lag_windows` later than X's.

        Checked on a train other than the first: neuron 0 of each population
        carries an extra spike at t=0 that pins the window grid, so its minimum
        is 0 regardless of the lag.
        """
        x, y, _ = generate_spike_pair(n_windows=100, n_channels=3, lag_windows=5,
                                      window_size=1.0, seed=0)
        assert y[1].min() >= 5.0, "Y's content should begin after the lag"
        assert x[1].min() < 1.0, "X's content should begin in its first window"

    def test_window_grid_is_pinned_to_zero(self):
        """Spike windowing takes its origin from the earliest spike, so the
        generator places one at t=0. Without it the analysis grid lands
        mid-window and every window straddles two independent latent draws."""
        from neural_mi.data import create_dataset
        n_windows, w = 50, 1.0
        x, y, _ = generate_spike_pair(n_windows=n_windows, window_size=w,
                                      n_channels=2, coding='timing', seed=0)
        assert min(s.min() for s in x) == 0.0
        d = create_dataset(nmi.Spikes(x, duration=n_windows * w), nmi.Spikes(y, duration=n_windows * w), window_size=w)
        starts = np.asarray(d.window_times)
        assert np.allclose(starts % w, 0.0, atol=1e-9), "grid must align to the window size"
        # create_dataset builds the rows of a default call. Such a call keeps the last step for the offset of the
        # windows.
        assert len(d) == n_windows - 1, (
            f"expected {n_windows - 1} windows, got {len(d)}; a misaligned "
            f"grid silently drops windows and changes the estimand")

    @pytest.mark.parametrize('kwargs,match', [
        (dict(coding='rate'), "coding must be"),
        (dict(lag_windows=-1), "non-negative"),
        (dict(lag_windows=100, n_windows=100), "smaller than n_windows"),
        (dict(n_levels=1), "at least 2"),
        (dict(rho=1.5), r"rho must lie"),
    ])
    def test_rejects_invalid_arguments(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            generate_spike_pair(**{'n_windows': 100, **kwargs})


class TestXorPair:
    def test_mi_approaches_one_bit_as_noise_vanishes(self):
        _, _, mi = generate_xor_pair(200, noise=0.01, use_torch=False, seed=0)
        assert mi == pytest.approx(1.0, abs=1e-3)

    def test_mi_falls_as_noise_grows(self):
        vals = [generate_xor_pair(200, noise=n, use_torch=False, seed=0)[2]
                for n in (0.1, 0.3, 0.6, 1.0)]
        assert all(b < a for a, b in zip(vals, vals[1:]))
        assert vals[-1] > 0.0

    def test_y_is_the_xor_of_the_two_bits(self):
        x, y, _ = generate_xor_pair(300, noise=1e-6, use_torch=False, seed=0)
        assert np.allclose(np.round(y[:, 0]), np.bitwise_xor(x[:, 0], x[:, 1]))

    def test_neither_bit_alone_predicts_y(self):
        """The synergy: each single bit is independent of Y."""
        x, y, _ = generate_xor_pair(20000, noise=1e-6, use_torch=False, seed=0)
        for col in (0, 1):
            means = [y[x[:, col] == b, 0].mean() for b in (0, 1)]
            assert means[0] == pytest.approx(means[1], abs=0.05)

    def test_zero_noise_is_rejected_with_the_limit_named(self):
        with pytest.raises(ValueError, match="limiting value is 1 bit"):
            generate_xor_pair(10, noise=0.0)

    def test_torch_and_numpy_variants_agree_in_shape(self):
        xt, yt, _ = generate_xor_pair(50, use_torch=True, seed=0)
        xn, yn, _ = generate_xor_pair(50, seed=0)
        assert isinstance(xt, torch.Tensor) and isinstance(xn, np.ndarray)
        assert tuple(xt.shape) == xn.shape == (50, 2)
        assert tuple(yt.shape) == yn.shape == (50, 1)


class TestCategoricalPair:
    def test_reported_mi_matches_the_channel_pmf(self):
        for k, agree in ((3, 0.9), (4, 0.75), (2, 0.95)):
            _, _, mi = generate_categorical_pair(200, n_categories=k, agreement=agree,
                                                 use_torch=False, seed=0)
            joint = np.full((k, k), (1.0 - agree) / (k * k))
            np.fill_diagonal(joint, joint[0, 0] + agree / k)
            assert mi == pytest.approx(pmf_mi_bits(joint))

    def test_perfect_agreement_gives_log2_categories(self):
        _, _, mi = generate_categorical_pair(200, n_categories=4, agreement=1.0,
                                             use_torch=False, seed=0)
        assert mi == pytest.approx(np.log2(4))

    def test_empirical_agreement_matches_the_parameter(self):
        x, y, _ = generate_categorical_pair(20000, n_categories=3, agreement=0.9,
                                            use_torch=False, seed=0)
        # y copies x with probability `agreement`, else lands uniformly, so it
        # matches with probability agreement + (1 - agreement)/K.
        expected = 0.9 + 0.1 / 3
        assert (x == y).mean() == pytest.approx(expected, abs=0.02)

    def test_shape_dtype_and_alphabet(self):
        x, y, _ = generate_categorical_pair(100, n_channels=2, n_categories=3,
                                            use_torch=False, seed=0)
        assert x.shape == y.shape == (100, 2)
        assert x.dtype == int and x.max() < 3

    def test_rejects_invalid_agreement(self):
        with pytest.raises(ValueError, match="agreement must lie"):
            generate_categorical_pair(10, agreement=0.0)


class TestLaggedPair:
    @pytest.mark.parametrize('lag', [0, 10, 25])
    def test_cross_correlation_peaks_at_the_requested_lag(self, lag):
        x, y, _ = generate_lagged_pair(n_samples=3000, lag=lag, seed=0)
        n = len(x)
        span = range(-40, 41)
        corr = [abs(np.corrcoef(x[max(0, -L):n - max(0, L), 0],
                                y[max(0, L):n - max(0, -L), 0])[0, 1]) for L in span]
        assert list(span)[int(np.argmax(corr))] == lag

    def test_reported_mi_is_the_value_at_the_peak(self):
        x, y, mi = generate_lagged_pair(n_samples=2000, lag=15, seed=0)
        ref = LatentGaussian.shared(n_channels={'x': 1, 'y': 1}, latent_dim=1, phi=0.95,
                                   noise=0.5, coupling=3.0, seed=0)
        assert mi == pytest.approx(ref.exact(A=[('x', 0)], B=[('y', 0)]))

    def test_shapes_and_dtype(self):
        x, y, _ = generate_lagged_pair(n_samples=500, lag=10, n_channels=3, seed=0)
        assert x.shape == y.shape == (500, 3)
        assert x.dtype == np.float32

    def test_rejects_negative_lag(self):
        with pytest.raises(ValueError, match="non-negative"):
            generate_lagged_pair(lag=-1)


class TestGaussianGenerators:
    def test_correlated_gaussians_shape_and_type(self):
        x, y, _ = generate_correlated_gaussians(n_samples=100, n_channels=5, mi=2.0, use_torch=True)
        assert x.shape == (100, 5) and y.shape == (100, 5)
        assert isinstance(x, torch.Tensor)

    def test_correlated_gaussians_numpy(self):
        x, y, _ = generate_correlated_gaussians(n_samples=100, n_channels=5, mi=2.0, use_torch=False)
        assert isinstance(x, np.ndarray) and x.shape == (100, 5)

    def test_mi_to_rho_round_trips(self):
        """rho is chosen so the pair carries exactly the requested MI."""
        for dim, mi in ((1, 1.0), (5, 2.0), (8, 0.5)):
            rho = mi_to_rho(dim, mi)
            recovered = -0.5 * dim * np.log2(1 - rho ** 2)
            assert recovered == pytest.approx(mi)

    def test_nonlinear_from_latent_shapes(self):
        x, y, _ = generate_nonlinear_from_latent(100, 4, 50, 2.0)
        assert x.shape == (100, 50) and y.shape == (100, 50)
        xn, yn, _ = generate_nonlinear_from_latent(100, 4, 50, 2.0, use_torch=False)
        assert isinstance(xn, np.ndarray)


class TestWindowedGenerators:
    """Windowed generators that report their own analytically known MI."""

    def test_windowed_oscillatory_shape_and_dtype(self):
        X, Y, true_mi = generate_windowed_oscillatory(
            n_windows=20, n_channels=3, window_size=64, latent_mi=1.0)
        assert X.shape == (20, 3, 64) and Y.shape == (20, 3, 64)
        assert X.dtype == np.float32 and Y.dtype == np.float32
        assert isinstance(true_mi, float) and true_mi > 0

    def test_windowed_oscillatory_true_mi_scales_linearly_with_n_channels(self):
        """true_mi is a deterministic function of the parameters, so doubling
        n_channels must exactly double it."""
        _, _, mi_1ch = generate_windowed_oscillatory(n_windows=5, n_channels=1,
                                                     latent_mi=1.0, snr=2.0)
        _, _, mi_2ch = generate_windowed_oscillatory(n_windows=5, n_channels=2,
                                                     latent_mi=1.0, snr=2.0)
        assert mi_2ch == pytest.approx(2 * mi_1ch)

    def test_windowed_multichannel_shape_and_dtype(self):
        X, Y, true_mi = generate_windowed_multichannel(
            n_windows=15, n_channels=4, window_size=50, latent_mi=0.5)
        assert X.shape == (15, 4, 50) and Y.shape == (15, 4, 50)
        assert isinstance(true_mi, float) and true_mi > 0

    def test_windowed_multichannel_matches_oscillatory_for_one_channel(self):
        common = dict(window_size=200, sample_rate=500.0, latent_mi=0.5, snr=3.0)
        _, _, multichannel_mi = generate_windowed_multichannel(
            n_windows=10, n_channels=1, f_min_hz=4.0, f_max_hz=4.0, **common)
        _, _, oscillatory_mi = generate_windowed_oscillatory(
            n_windows=10, n_channels=1, f_carrier_hz=4.0, **common)
        assert multichannel_mi == pytest.approx(oscillatory_mi, rel=1e-5)


# ---------------------------------------------------------------------------
# One form for every generator
# ---------------------------------------------------------------------------

_PAIRS = {
    'generate_correlated_gaussians': lambda: nmi.generators.generate_correlated_gaussians(200, 2, 1.0),
    'generate_windowed_oscillatory': lambda: nmi.generators.generate_windowed_oscillatory(50),
    'generate_windowed_multichannel': lambda: nmi.generators.generate_windowed_multichannel(50),
    'generate_nonlinear_from_latent': lambda: nmi.generators.generate_nonlinear_from_latent(200, 2, 4, 1.0),
    'generate_spike_pair': lambda: nmi.generators.generate_spike_pair(n_windows=100),
    'generate_xor_pair': lambda: nmi.generators.generate_xor_pair(200),
    'generate_categorical_pair': lambda: nmi.generators.generate_categorical_pair(200),
    'generate_lagged_pair': lambda: nmi.generators.generate_lagged_pair(n_samples=500),
}


def test_every_generator_is_checked():
    exported = {name for name in nmi.generators.__all__ if name.startswith('generate_')}
    assert exported == set(_PAIRS) | {'generate_shared_latent_gaussian'}


@pytest.mark.parametrize('name', sorted(_PAIRS))
def test_a_generator_of_a_pair_returns_numpy_rows_and_the_exact_mi(name):
    """Every generator of a pair returns (x, y, mi) with the exact value in bits, and numpy arrays by default. The
    spike generator returns a list of arrays of spike times for each side."""
    x, y, exact = _PAIRS[name]()
    assert isinstance(exact, float) and exact >= 0.0
    for side in (x, y):
        if isinstance(side, list):
            assert all(isinstance(train, np.ndarray) for train in side)
        else:
            assert isinstance(side, np.ndarray)


def test_the_generator_of_the_oracle_returns_the_data_and_the_oracle():
    data, oracle = nmi.generators.generate_shared_latent_gaussian(n_samples=1000, n_channels={'x': 2, 'y': 2})
    assert set(data) == {'x', 'y'} and isinstance(oracle, nmi.generators.LatentGaussian)


# ---------------------------------------------------------------------------
# The exact value for every value that a generator accepts
# ---------------------------------------------------------------------------

# The mutual information of the XOR pair at each noise, from an integration with 40 digits.
_XOR_BITS = {1e-6: 1.0, 1e-5: 1.0, 2e-5: 1.0, 0.01: 1.0, 0.1: 0.99999875471474882, 0.3: 0.82399734485360113,
             1.0: 0.16074721979641687, 10.0: 0.0018011183354480800}


def _plug_in_bits(a, b):
    """The mutual information in bits of two series of labels from their table of counts, without its bias."""
    a, b = (np.unique(labels, return_inverse=True)[1] for labels in (a, b))
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    bias = (np.sum(table > 0) - sum(table.shape) + 1) / (2 * len(a) * np.log(2))
    return pmf_mi_bits(table / len(a)) - bias


class TestTheExactValue:
    """Every generator reports the quantity an estimate should be checked against. The exact value is therefore right
    for every value that a generator accepts."""

    @pytest.mark.parametrize('noise', _XOR_BITS)
    def test_the_xor_pair_at_every_noise(self, noise):
        """The docstring says that the value approaches exactly 1 bit as the noise goes to zero."""
        assert generate_xor_pair(2, noise=noise)[2] == pytest.approx(_XOR_BITS[noise], abs=1e-12)

    @pytest.mark.parametrize('noise', [1e-5, 0.1, 1.0])
    def test_the_draws_of_the_xor_pair(self, noise):
        """The data are two series of bits, their XOR and the noise, in the order of the draws."""
        x, y, _ = generate_xor_pair(50, noise=noise, seed=3)
        rng = np.random.default_rng(3)
        bits = np.stack([rng.integers(0, 2, size=50) for _ in range(2)], axis=1)
        assert np.array_equal(x, bits)
        assert np.array_equal(y[:, 0], (bits[:, 0] ^ bits[:, 1]).astype(float) + rng.normal(size=50) * noise)

    def test_levels_with_one_spike_count_are_one_symbol(self):
        """Two pairs of levels share a count, so the counts are the symbols of a pmf with two levels."""
        x, y, exact = generate_spike_pair(20000, n_channels=1, counts=[3, 3, 6, 6], rho=0.85, seed=0)
        assert exact == pytest.approx(pmf_mi_bits(symmetric_joint_pmf(2, 0.85 + 0.15 / 3)))
        # The spike at t=0 that pins the grid of the windows is no spike of the first window.
        counts = [np.bincount(trains[0][1:].astype(int), minlength=20000) for trains in (x, y)]
        assert _plug_in_bits(*counts) == pytest.approx(exact, abs=0.02)
        assert generate_spike_pair(10, counts=[4, 4, 4, 4])[2] == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize('n_channels, count_range, shown', [
        (1, (0, 2), 1 / 2), (2, (0, 2), 3 / 4), (1, (0, 5), 4 / 5), (4, (0, 1), 0.0), (1, (1, 3), 1.0)])
    def test_a_window_without_a_spike_shows_no_level(self, n_channels, count_range, shown):
        """``shown`` is the share of the windows in which a population has a spike. Both populations need one."""
        x, y, exact = generate_spike_pair(20000, coding='timing', n_channels=n_channels, count_range=count_range)
        assert exact == pytest.approx(shown ** 2 * pmf_mi_bits(symmetric_joint_pmf(4, 0.85)))

        def level(trains):
            spikes = np.concatenate([trains[0][1:], *trains[1:]])
            window = spikes.astype(int)
            number = np.bincount(window, minlength=20000)
            mean = np.bincount(window, spikes - window, minlength=20000) / np.maximum(number, 1)
            return np.where(number > 0, (4 * mean).astype(int), -1)
        assert _plug_in_bits(level(x), level(y)) == pytest.approx(exact, abs=0.02)

    @pytest.mark.parametrize('snr', [3.0, 1e4, 1e6])
    def test_the_windows_of_two_latents_with_a_high_information(self, snr):
        """The docstring gives the formula of the exact value. The test evaluates it with 60 digits."""
        exact = generate_windowed_oscillatory(2, latent_mi=20.0, snr=snr)[2]
        v = np.sum(np.sin(2 * np.pi * 10.0 * np.arange(256) / 512.0) ** 2)
        with localcontext() as context:
            context.prec = 60
            rho = (1 - Decimal(2) ** -40).sqrt() * Decimal(float(v)) / (Decimal(float(v)) + 1 / Decimal(snr) ** 2)
            expected = float(-(1 - rho ** 2).ln() / Decimal(2).ln() / 2)
        assert exact == pytest.approx(expected, rel=1e-9)

    def test_the_windows_without_noise(self):
        """Windows without noise have the information of their latents. A carrier of 0 Hz is 0 and has none."""
        assert generate_windowed_oscillatory(2, latent_mi=20.0, snr=np.inf)[2] == 20.0
        assert generate_windowed_oscillatory(2, latent_mi=np.inf, snr=np.inf)[2] == np.inf
        assert generate_windowed_multichannel(2, n_channels=3, f_min_hz=0.0, snr=np.inf)[2] == pytest.approx(2 * 0.5)

    @pytest.mark.parametrize('noise', [0.5, 1e-3, 1e-5, 1e-7, 1e-9, 1e-12])
    def test_the_lagged_pair_at_every_noise(self, noise):
        """The two channels read one latent. The test evaluates their information with 60 digits."""
        exact = generate_lagged_pair(20, lag=2, noise=noise)[2]
        proj = LatentGaussian.shared(n_channels={'x': 1, 'y': 1}, latent_dim=1, coupling=3.0).proj
        with localcontext() as context:
            context.prec = 60
            x, y = (Decimal(float(proj[v][0, 0])) ** 2 / (1 - Decimal(0.95) ** 2) for v in 'xy')
            r = Decimal(noise) ** 2
            expected = float(((x + r) * (y + r) / (r * (x + y + r))).ln() / Decimal(2).ln() / 2)
        assert exact == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize('n_channels', [1, 3])
    def test_the_lagged_pair_without_noise(self, n_channels):
        """The two signals are functions of one latent, so their information is infinite."""
        x, y, exact = generate_lagged_pair(20, lag=2, n_channels=n_channels, noise=0.0)
        assert exact == np.inf
        assert np.linalg.matrix_rank(np.c_[x[:-2], y[2:]], tol=1e-4) == 1


# ---------------------------------------------------------------------------
# The values of the arguments
# ---------------------------------------------------------------------------

# A small call of each generator of a pair.
_CALLS = {
    generate_correlated_gaussians: dict(n_samples=10, n_channels=2, mi=1.0),
    generate_windowed_oscillatory: dict(n_windows=3, window_size=16),
    generate_windowed_multichannel: dict(n_windows=3, n_channels=2, window_size=16),
    generate_nonlinear_from_latent: dict(n_samples=5, latent_dim=2, n_channels=3, mi=1.0),
    generate_spike_pair: dict(n_windows=10),
    generate_xor_pair: dict(n_samples=10),
    generate_categorical_pair: dict(n_samples=40, stay_probability=0.5),
    generate_lagged_pair: dict(n_samples=20, lag=2),
}
_TIMING = dict(coding='timing')


def _name(value):
    return getattr(value, '__name__', None) or repr(value)


def _data(function, **arguments):
    """The numbers of x and of y in a call of ``function``, and the exact value."""
    x, y, exact = function(**{**_CALLS[function], **arguments})[:3]
    return tuple(np.concatenate(side) if isinstance(side, list) else np.asarray(side) for side in (x, y)) + (exact,)


class TestTheValuesOfTheArguments:
    """The library refuses a call only when it cannot give it a meaningful answer. The message names the generator, the
    argument and what it must be. A value that gives right data with the right exact value runs without a message."""

    @pytest.mark.parametrize('function, name, value, others', [
        (generate_correlated_gaussians, 'mi', -1.0, {}), (generate_correlated_gaussians, 'mi', np.nan, {}),
        (generate_correlated_gaussians, 'n_channels', 0, {}), (generate_correlated_gaussians, 'n_samples', -1, {}),
        (generate_correlated_gaussians, 'n_samples', 2.5, {}), (generate_correlated_gaussians, 'seed', -1, {}),
        (generate_correlated_gaussians, 'seed', [-1], {}),
        (generate_windowed_oscillatory, 'latent_mi', -1, {}), (generate_windowed_oscillatory, 'snr', 0, {}),
        (generate_windowed_oscillatory, 'snr', np.nan, {}), (generate_windowed_oscillatory, 'snr', 1e-40, {}),
        (generate_windowed_oscillatory, 'sample_rate', 0, {}),
        (generate_windowed_oscillatory, 'f_carrier_hz', np.inf, {}),
        (generate_windowed_oscillatory, 'window_size', 2.5, {}),
        (generate_windowed_multichannel, 'latent_mi', np.nan, {}), (generate_windowed_multichannel, 'snr', 0, {}),
        (generate_windowed_multichannel, 'f_min_hz', np.nan, {}),
        (generate_windowed_multichannel, 'f_max_hz', '40', {}),
        (generate_windowed_multichannel, 'n_channels', -1, {}),
        (generate_nonlinear_from_latent, 'mi', -1.0, {}), (generate_nonlinear_from_latent, 'latent_dim', 0, {}),
        (generate_nonlinear_from_latent, 'n_channels', -1, {}),
        (generate_nonlinear_from_latent, 'hidden_dim', 2.5, {}),
        (generate_nonlinear_from_latent, 'seed', 2 ** 64, {}),
        (generate_spike_pair, 'window_size', 0, {}), (generate_spike_pair, 'window_size', np.nan, {}),
        (generate_spike_pair, 'window_size', 1e308, {}),
        (generate_spike_pair, 'n_channels', 0, {}), (generate_spike_pair, 'lag_windows', 1.5, {}),
        (generate_spike_pair, 'counts', [-1, 2, 3, 4], {}), (generate_spike_pair, 'counts', [1.5, 2, 3, 4], {}),
        (generate_spike_pair, 'count_range', (5, 5), _TIMING), (generate_spike_pair, 'count_range', (9,), _TIMING),
        (generate_spike_pair, 'count_range', (1.5, 3.5), _TIMING), (generate_spike_pair, 'burst_sd', -1, _TIMING),
        (generate_spike_pair, 'burst_sd', np.inf, _TIMING),
        (generate_xor_pair, 'noise', np.nan, {}), (generate_xor_pair, 'noise', np.inf, {}),
        (generate_xor_pair, 'noise', 1e39, dict(use_torch=True)), (generate_xor_pair, 'n_samples', -1, {}),
        (generate_categorical_pair, 'n_categories', 0, {}), (generate_categorical_pair, 'n_channels', 2.5, {}),
        (generate_categorical_pair, 'agreement', np.nan, {}), (generate_categorical_pair, 'stay_probability', 2, {}),
        (generate_lagged_pair, 'n_samples', -1, {}), (generate_lagged_pair, 'lag', 2.5, {}),
        (generate_lagged_pair, 'n_channels', -1, {}),
        (mi_to_rho, 'mi', -1, dict(n_channels=1)), (mi_to_rho, 'n_channels', 0, dict(mi=1)),
        (symmetric_joint_pmf, 'n_levels', 2.5, dict(rho=0.5)), (symmetric_joint_pmf, 'rho', np.nan, dict(n_levels=3)),
        (pmf_mi_bits, 'p', [[1.0, 1.0], [1.0, 1.0]], {}), (pmf_mi_bits, 'p', [[np.nan, 0.5], [0.5, 0.0]], {}),
        (pmf_mi_bits, 'p', [0.5, 0.5], {}),
    ], ids=_name)
    def test_a_value_without_a_meaning_is_refused_by_name(self, function, name, value, others):
        with pytest.raises((TypeError, ValueError), match=re.escape(f"{function.__name__}({name}=...) must be ")):
            function(**{**_CALLS.get(function, {}), **others, name: value})

    @pytest.mark.parametrize('name', ['coupling', 'noise'])
    def test_signals_beyond_the_range_of_float32_are_refused(self, name):
        with pytest.raises(ValueError, match=re.escape("generate_lagged_pair(coupling=..., noise=...) must be numbers "
                                                       "that keep the data within the range of float32. It is (")):
            generate_lagged_pair(20, lag=2, **{name: 1e39})

    @pytest.mark.parametrize('function, name, value, same', [
        (generate_windowed_oscillatory, 'snr', -3.0, 3.0),
        (generate_windowed_oscillatory, 'sample_rate', -512.0, 512.0),
        (generate_windowed_multichannel, 'snr', -3.0, 3.0), (generate_lagged_pair, 'noise', -0.5, 0.5),
        (generate_lagged_pair, 'coupling', -3.0, 3.0), (generate_categorical_pair, 'n_channels', 2, 1),
        (generate_correlated_gaussians, 'n_samples', 0, 10), (generate_windowed_oscillatory, 'n_windows', 0, 3),
        (generate_windowed_multichannel, 'n_windows', 0, 3), (generate_nonlinear_from_latent, 'n_samples', 0, 5),
        (generate_xor_pair, 'n_samples', 0, 10), (generate_lagged_pair, 'n_samples', 0, 20)], ids=_name)
    def test_a_value_that_leaves_the_exact_value_is_kept(self, function, name, value, same):
        """The sign of a noise has no meaning. A call without samples returns empty arrays."""
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert _data(function, **{name: value})[2] == _data(function, **{name: same})[2]

    @pytest.mark.parametrize('function', [generate_correlated_gaussians, generate_nonlinear_from_latent], ids=_name)
    def test_an_infinite_information_is_kept(self, function):
        x, y, exact = _data(function, mi=np.inf)
        assert exact == np.inf and np.isfinite(x).all() and np.isfinite(y).all()

    @pytest.mark.parametrize('function, name, value', [
        (generate_correlated_gaussians, 'n_samples', 10.0), (generate_correlated_gaussians, 'mi', np.array([1.0])),
        (generate_correlated_gaussians, 'n_channels', torch.tensor(2)), (generate_correlated_gaussians, 'seed', 0.0),
        (generate_windowed_oscillatory, 'sample_rate', torch.tensor(512.0)), (generate_lagged_pair, 'lag', 2.0),
        (generate_xor_pair, 'noise', np.array([0.1]))], ids=_name)
    def test_a_whole_float_and_an_array_of_one_number_are_the_number(self, function, name, value):
        number = np.asarray(value).item()
        for given, plain in zip(_data(function, **{name: value}), _data(function, **{name: type(number)(number)})):
            assert np.array_equal(given, plain)

    def test_the_empty_series_of_categories(self):
        x, y, exact = generate_categorical_pair(0, n_channels=2)
        assert x.shape == y.shape == (0, 2) and exact == generate_categorical_pair(10)[2]


class TestAnArgumentThatIsNotRead:
    """A setting that is accepted is read. A setting that the chosen path does not read produces a warning that names
    it."""

    @pytest.mark.parametrize('function, given, unread, reader', [
        (generate_spike_pair, dict(count_range=(100, 101), burst_sd=9),
         'generate_spike_pair(count_range=...) and generate_spike_pair(burst_sd=...)',
         "generate_spike_pair(coding='timing')"),
        (generate_spike_pair, dict(coding='timing', counts=[1]), 'generate_spike_pair(counts=...)',
         "generate_spike_pair(coding='count')"),
        (generate_windowed_multichannel, dict(n_channels=1, f_max_hz=np.nan),
         'generate_windowed_multichannel(f_max_hz=...)', 'two or more channels'),
    ], ids=['count coding', 'timing coding', 'one channel'])
    def test_the_warning_names_the_argument_and_its_reader(self, function, given, unread, reader):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            data = _data(function, **given)
        assert [str(w.message) for w in caught] == [
            f"These settings have no effect in this call and are ignored: {unread} ({reader} only)."]
        assert caught[0].category is UserWarning and caught[0].filename == __file__
        read = {name: value for name, value in given.items() if f'({name}=...)' not in unread}
        for one, other in zip(data, _data(function, **read)):
            assert np.array_equal(one, other)

    @pytest.mark.parametrize('function, given', [
        (generate_spike_pair, dict()), (generate_spike_pair, dict(count_range=[2, 9], burst_sd=0.035)),
        (generate_spike_pair, dict(coding='timing', counts=None, count_range=(0, 3), burst_sd=0.0)),
        (generate_windowed_multichannel, dict(n_channels=1)),
        (generate_windowed_multichannel, dict(n_channels=1, f_min_hz=4.0, f_max_hz=4.0)),
        (generate_windowed_multichannel, dict(n_channels=2, f_max_hz=9.0))], ids=_name)
    def test_a_default_and_an_argument_that_is_read_give_no_message(self, function, given):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _data(function, **given)


# ---------------------------------------------------------------------------
# The random streams
# ---------------------------------------------------------------------------

class TestTheRandomStreams:
    """A seed of None draws fresh randomness. A generator leaves the random streams of the caller as they are."""

    @pytest.mark.parametrize('function', _CALLS, ids=_name)
    def test_a_seed_repeats_the_draw_and_none_draws_afresh(self, function):
        assert np.array_equal(_data(function, seed=4)[0], _data(function, seed=4)[0])
        assert not np.array_equal(_data(function, seed=None)[0], _data(function, seed=None)[0])

    @pytest.mark.parametrize('seed', [7, None])
    @pytest.mark.parametrize('function', _CALLS, ids=_name)
    def test_the_streams_of_the_caller_stay_as_they_are(self, function, seed, monkeypatch):
        """The test reads the stream of NumPy and the ones of torch on the CPU and on MPS. It counts the calls that seed
        the CUDA devices, because torch makes such a call on a computer without a CUDA device as well."""
        seeded = []
        monkeypatch.setattr(torch.cuda, 'manual_seed_all', seeded.append)
        readers = [torch.get_rng_state, lambda: np.append(*np.random.get_state()[1:3])]
        readers += [torch.mps.get_rng_state] if torch.backends.mps.is_available() else []
        before = [read().tolist() for read in readers]
        _data(function, seed=seed)
        assert before == [read().tolist() for read in readers] and not seeded

    def test_the_seed_gives_the_two_networks(self):
        """The two networks are the ones that torch builds one after the other from the seed."""
        x, y, _, z_x, z_y = generate_nonlinear_from_latent(5, 2, 3, 1.0, seed=7, return_latents=True, use_torch=True)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(7)
            networks = [torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.Softplus(), torch.nn.Linear(64, 3))
                        for _ in range(2)]
        assert torch.equal(x, networks[0](z_x)) and torch.equal(y, networks[1](z_y))

    def test_the_defaults_of_torch_do_not_change_the_networks(self):
        """NumPy draws the latents. The networks have the device and the dtype of these latents."""
        plain = _data(generate_nonlinear_from_latent)
        try:
            torch.set_default_dtype(torch.float64)
            with torch.device('meta'):
                other = _data(generate_nonlinear_from_latent)
        finally:
            torch.set_default_dtype(torch.float32)
        assert all(np.array_equal(one, two) for one, two in zip(plain, other))


# ---------------------------------------------------------------------------
# The docstrings
# ---------------------------------------------------------------------------

class TestTheDocstrings:
    """The docstring of a generator describes each argument and gives the formulas of its code."""

    @pytest.mark.parametrize('function', [*_CALLS, LatentGaussian.shared, LatentGaussian.sample], ids=_name)
    def test_each_argument_is_described(self, function):
        section = inspect.getdoc(function).split('Parameters\n----------\n')[1].split('\nReturns\n-------')[0]
        described = {name for line in re.findall(r'^(\w+(?:, \w+)*) : ', section, re.M) for name in line.split(', ')}
        assert described == set(inspect.signature(function).parameters) - {'self'}

    def test_the_noise_of_the_windows_has_the_standard_deviation_of_the_formula(self):
        assert 'σ = 1 / snr' in generate_windowed_oscillatory.__doc__
        # Without a carrier the windows contain their noise alone.
        x = generate_windowed_oscillatory(200, f_carrier_hz=0.0, snr=4.0)[0]
        assert x.std() == pytest.approx(1 / 4, rel=0.02)
